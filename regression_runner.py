"""Re-execute isolated phase-three routes and audit output contracts."""
import argparse
import hashlib
import importlib
import json
import math
import random
from pathlib import Path

from warp_selector import select_warp_model

ROOT = Path(__file__).resolve().parent
THRESHOLDS = {
    "horizontal_angle_median": ("max", .5, True),
    "horizontal_angle_std": ("max", 1., True),
    "vertical_angle_median": ("max", .5, True),
    "vertical_angle_std": ("max", 1., True),
    "horizontal_spacing_difference_ratio": ("max", .02, False),
    "min_ink_margin_px": ("min", 12., False),
    "ink_coverage_retained": ("min", .995, False),
    "sharpness_roi_ratio": ("min", .95, False),
    "source_laplacian_variance": ("min", 50., True),
}
VOLATILE = {"timestamp", "duration_ms", "elapsed_ms", "started_at", "finished_at"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items() if key not in VOLATILE}
    if isinstance(value, list):
        return [canonical(item) for item in value]
    return value


def normalize(report, seed=None):
    normalized = dict(report)
    metrics = dict(report.get("final_metrics") or {})
    safety = dict(report.get("safety") or report.get("safety_invariants") or {})
    for target, alias in (("min_ink_margin_px", "min_safety_margin_px"), ("margin_threshold_px", "safety_margin_threshold_px")):
        if safety.get(target) is None and safety.get(alias) is not None:
            safety[target] = safety[alias]
    if safety.get("full_source_frame_preserved") and safety.get("verification_scope"):
        safety.setdefault("reference_space", "pre_warp_original_ink")
    if safety.get("reference_space") == "original_image":
        safety["reference_space"] = "pre_warp_original_ink"
    metrics.setdefault("sharpness_roi_ratio", metrics.get("sharpness_retention_ratio"))
    mode = report.get("geometry_mode")
    if mode == "SCREEN_DOCUMENT_HORIZONTAL_AXIS":
        mode = "POLY_AXIS_H"
    elif not mode:
        mode = "POLY_AXIS_HV" if report.get("axis_warps") else "HOMOGRAPHY" if report.get("transform") is not None or report.get("status") == "METRIC_RECTIFIED" else "REJECT"
    boundary = report.get("boundary") or {}
    normalized.update(source_sha256=report.get("source_sha256") or report.get("sha256"), geometry_mode=mode, safety=safety, final_metrics=metrics)
    if seed is not None:
        normalized["seed"] = seed
    normalized["metrics_validation"] = {"corner_fit_reprojection_error": boundary.get("corner_fit_reprojection_error"),
        "heldout_edge_p90_px": max((edge["heldout_p90_px"] for edge in boundary.get("edges", []) if edge.get("heldout_p90_px") is not None), default=None)}
    models = report.get("horizontal_models", []) + report.get("vertical_models", [])
    model_errors = [model["heldout_error_px"] for model in models if model.get("heldout_error_px") is not None]
    rigid_models = (report.get("roll_model") or {}).get("models", [])
    valid_rolls = [model for model in rigid_models if model.get("method") == "rigid_roll" and model.get("valid_folds") == (report.get("roll_model") or {}).get("row_count")]
    evidence = {**metrics, "vertical_reference_status": report.get("vertical_reference_status"), "physical_four_corners_verified": bool(boundary.get("edges") and len(boundary["edges"]) == 4 and all(edge.get("heldout_support_fraction",0)>=.85 for edge in boundary["edges"])), "quad_area":boundary.get("quad_area"), "rectangularity":boundary.get("rectangularity"), "heldout_edge_p90_px":normalized["metrics_validation"]["heldout_edge_p90_px"], "loocv_median_deg":valid_rolls[0].get("horizontal_angle_median") if valid_rolls else None}
    if models and model_errors:
        evidence["heldout_edge_p90_px"] = max(model_errors)
    selected, details = select_warp_model(evidence)
    normalized["selector_audit"] = {"model":selected.value,"evidence":details,"scope":"independent selector audit; does not override historical pipeline mode"}
    return normalized


def audit(report, case, image_hash):
    issues, flags, notes = [], [], []
    metrics, safety = report["final_metrics"], report["safety"]
    if report.get("source_sha256") != image_hash:
        issues.append("missing or mismatched source hash")
    if report.get("status") not in case["expected_status"]:
        issues.append("unexpected status: " + str(report.get("status")))
    if case.get("negative"):
        if report.get("output_mode") != "DIAGNOSTIC_ONLY":
            issues.append("negative control exposed as valid output")
        return issues, flags, notes
    for name, expected in (("passed", True), ("clipped_components_count", 0), ("dropped_components_count", 0)):
        if safety.get(name) != expected:
            issues.append("safety " + name + " missing or violated")
    crop = safety.get("crop_percent") or {}
    if not all(isinstance(crop.get(axis), (int,float)) and 0 <= crop[axis] <= .12 for axis in ("x","y")):
        issues.append("missing or unsafe dimensional crop")
    if safety.get("folding") is True or safety.get("det_H", 1) <= 0 or safety.get("jacobian_min", 1) <= 0:
        issues.append("nonpositive transform")
    required = {"horizontal_angle_median", "horizontal_angle_std", "min_ink_margin_px", "ink_coverage_retained"}
    if report["geometry_mode"] in ("HOMOGRAPHY", "POLY_AXIS_HV"):
        required.update(("vertical_angle_median", "vertical_angle_std", "horizontal_spacing_difference_ratio"))
    for name, (direction, threshold, strict) in THRESHOLDS.items():
        value = metrics.get(name) if metrics.get(name) is not None else safety.get(name)
        if value is None:
            if name in required:
                issues.append("missing metric: " + name)
            elif name in ("sharpness_roi_ratio", "source_laplacian_variance"):
                notes.append("unmeasured: " + name)
            continue
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value):
            issues.append("invalid numeric metric: " + name)
            continue
        passing = (value < threshold if strict else value <= threshold) if direction == "max" else (value > threshold if strict else value >= threshold)
        # Measure closeness relative to the feasible headroom, not the threshold itself,
        # so metrics sitting at a natural bound are not flagged as fragile.
        if 0 <= threshold <= 1 and 0 <= value <= 1:
            bound = 0.0 if direction == "max" else 1.0
            denom = abs(bound - threshold)
        else:
            denom = abs(threshold)
        if denom == 0:
            denom = 1.0
        distance = abs(value-threshold)/denom*100
        if distance <= 5:
            flags.append(dict(metric_name=name, measured=value, threshold=threshold, direction=direction, distance_pct=round(distance, 6), passing=passing))
        if not passing:
            issues.append(f"{name}={value} violates {direction} {threshold}")
    if case.get("ground_truth"):
        target = read(ROOT/case["ground_truth"])["aspect_ratio_true"]
        actual = metrics.get("aspect_ratio")
        error = abs(actual/target-1) if actual else None
        if error is None or error >= .02:
            issues.append("metric aspect error >= 2% or missing")
        report["metrics_validation"]["known_aspect_relative_error"] = error
    if case.get("require_loocv"):
        notes.append("NEEDS_STABILIZATION: independent text validation exists but true leave-one-row-out model evidence is not recorded")
    return issues, flags, notes


def run_case(case, image, destination, seed):
    import cv2
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    module = importlib.import_module(case["pipeline"])
    cv2.setRNGSeed(seed)
    if case["pipeline"] == "cascade":
        return module.process(image, destination, strict_metric=True, experience_path=destination.with_suffix(".sqlite"), seed=seed)
    if case["pipeline"] == "screen_axis_case":
        return module.execute(image, destination, seed=seed)
    return module.execute(image, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT/"regression_cases.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", default="42,1337,2026")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cases", nargs="*")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    seeds = [int(seed) for seed in args.seeds.split(",")]
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {"mode":"historical_audit" if args.offline else "fresh_execution","seeds":None if args.offline else seeds,"repeat":None if args.offline else args.repeat,"cases":[]}
    for case in read(args.manifest)["cases"]:
        if args.cases and case["id"] not in args.cases:
            continue
        image = ROOT/case["image"]
        image_hash = sha(image)
        row = dict(id=case["id"], runs=[], issues=[], fragile_flags=[], notes=[])
        for seed in ([None] if args.offline else seeds):
            previous = None
            for repeat in range(1 if args.offline else args.repeat):
                dest = args.out/f"{case['id']}_{seed}_{repeat}"
                try:
                    raw = read(ROOT/case["baseline"]/"report.json") if args.offline else run_case(case,image,dest,seed)
                    report = normalize(raw,seed)
                    issues, flags, notes = audit(report,case,image_hash)
                    report["fragile_flags"] = flags
                    artifact_dir = ROOT/case["baseline"] if args.offline else dest
                    artifacts = {file.name:sha(file) for file in artifact_dir.glob("*.png")}
                    if not artifacts:
                        issues.append("no PNG artifacts")
                    if sha(image) != image_hash:
                        issues.append("source changed")
                    fingerprint = (canonical(report), artifacts)
                    if previous is not None and fingerprint != previous:
                        issues.append("same-seed report or PNG differs")
                    previous = fingerprint
                    write(args.out/f"{case['id']}_{seed}_{repeat}.json",report)
                    row["runs"].append(dict(seed=seed,repeat=repeat,status=report.get("status"),geometry_mode=report["geometry_mode"],issues=issues,fragile_flags=flags,notes=notes,artifact_hashes=artifacts))
                    row["issues"].extend(issues)
                    row["fragile_flags"].extend(flags)
                    row["notes"].extend(notes)
                except Exception as error:
                    row["issues"].append(f"seed={seed} repeat={repeat}: {type(error).__name__}: {error}")
        row["verdict"] = "FAIL" if row["issues"] else "FRAGILE" if row["fragile_flags"] or row["notes"] else "PASS"
        summary["cases"].append(row)
        summary["counts"] = {verdict:sum(item["verdict"]==verdict for item in summary["cases"]) for verdict in ("PASS","FRAGILE","FAIL")}
        write(args.out/"regression_report.json",summary)
        lines = ["# Regression report", "", f"Mode: {summary['mode']}; seeds: {summary['seeds']}; repeat: {summary['repeat']}", "", "| Case | Verdict | Runs | Issues / notes |", "|---|---|---:|---|"]
        for result in summary["cases"]:
            lines.append(f"| {result['id']} | {result['verdict']} | {len(result['runs'])} | {'; '.join(dict.fromkeys(result['issues']+result['notes'])) or '-'} |")
        (args.out/"regression_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        print(case["id"],row["verdict"],flush=True)
    return 2 if summary.get("counts",{}).get("FAIL") else 0


if __name__ == "__main__":
    raise SystemExit(main())
