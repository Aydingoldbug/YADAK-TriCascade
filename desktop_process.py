"""Desktop adapter for the offline experimental rectification routes."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil

from PIL import Image, ImageOps

ROUTES = ("fold_mesh_case", "page_boundary_case", "boundary_mesh_case", "curved_case", "screen_document_case", "screen_axis_case", "full_frame_case", "cascade")
ACCEPTED = {"RECTIFIED_VISUAL_VALID", "ROLL_ALIGNED_VISUAL_VALID", "METRIC_RECTIFIED"}


def diagnostic_rank(report):
    """Prefer safe, independently measured two-axis candidates over the first available preview."""
    safety = report.get("safety") or report.get("safety_invariants") or {}
    metrics = report.get("final_metrics") or {}
    horizontal = metrics.get("horizontal_angle_median")
    vertical = metrics.get("vertical_angle_median")
    spacing = metrics.get("horizontal_spacing_difference_ratio")
    errors = [(horizontal, .5), (vertical, .5), (spacing, .02)]
    error = sum(min(100., abs(value)/threshold) if isinstance(value, (int,float)) else 10. for value, threshold in errors)
    return (safety.get("passed") is True, -error)


def run(source, output, route="auto"):
    source = source.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(source) as opened:
        ImageOps.exif_transpose(opened).convert("RGB").save(output/"original_preview.png")
    attempts = []
    chosen = None
    for name in ROUTES if route == "auto" else (route,):
        print("Processing: " + name, flush=True)
        destination = output/name
        try:
            module = importlib.import_module(name)
            report = module.process(source, destination, strict_metric=True, experience_path=output/"experience.sqlite") if name == "cascade" else module.execute(source, destination)
            safety = report.get("safety") or report.get("safety_invariants") or {}
            status = report.get("status")
            image = next((destination/file for file in ("corrected_candidate.png", "rectified.png", "diagnostic.png") if (destination/file).is_file()), None)
            if route == "fold_mesh_case" and status not in ACCEPTED:
                trials = [(index, item) for index, item in enumerate(report.get("six_face_trials", [])) if item.get("safety", {}).get("passed") and (destination/f"six_face_trial_{index}.png").is_file()]
                if trials:
                    index, item = min(trials, key=lambda pair: (pair[1]["geometry"].get("horizontal_angle_median") or 0, pair[1]["geometry"].get("horizontal_angle_std") or 0))
                    image = destination/f"six_face_trial_{index}.png"
                    report["desktop_preview"] = {"file": image.name, "geometry_mode": "FOLD_MESH_6F", "accepted": False, "trial": item}
                    (destination/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            valid = status in ACCEPTED and safety.get("passed") is True and image is not None
            attempts.append(dict(route=name, status=status, valid=valid, report=str(destination/"report.json")))
            if image and (chosen is None or valid or diagnostic_rank(report) > diagnostic_rank(chosen[1])):
                chosen = (image, report, name, valid)
            if valid:
                break
        except Exception as error:
            attempts.append(dict(route=name, status="ERROR", error=str(error)))
    if chosen:
        image, report, name, valid = chosen
        shutil.copyfile(image, output/"preview.png")
        shutil.copyfile(output/name/"report.json", output/"selected_report.json")
        status = report["status"] if valid else "DIAGNOSTIC_ONLY"
    else:
        shutil.copyfile(output/"original_preview.png", output/"preview.png")
        name, valid, status = None, False, "UNPROCESSABLE"
    summary = dict(status=status, route=name, accepted=valid, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), attempts=attempts, experimental=True)
    (output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output/"status.txt").write_text(status, encoding="utf-8")
    print(status, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--route", default="auto", choices=("auto", *ROUTES))
    args = parser.parse_args()
    run(args.source, args.output, args.route)
