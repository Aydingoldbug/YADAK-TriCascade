"""Repeat the six-image real benchmark and a negative control."""
import argparse
import hashlib
import json
from pathlib import Path

from cascade import LocalOCR, process


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(source_directory, negative, output):
    sources = sorted(path for path in source_directory.iterdir()
                     if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if len(sources) != 6:
        raise ValueError("Expected exactly six real images")
    output.mkdir(parents=True, exist_ok=False)
    sources.append(negative)
    ocr = LocalOCR()
    results = []
    for index, source in enumerate(sources, 1):
        name = f"image_{index:02d}" if index <= 6 else "negative_control"
        passes = []
        for repeat in ("a", "b"):
            destination = output / name / repeat
            print(f"START {name} {repeat}: {source.name}", flush=True)
            report = process(source, destination, strict_metric=False, experience_path=output/"experience.sqlite", ocr=ocr)
            image = next(destination.glob("*.png"))
            passes.append({"report": report, "report_sha256": hash_file(destination/"report.json"),
                           "image_sha256": hash_file(image), "image": str(image)})
        first, second = passes
        report = first["report"]
        metrics = report["final_metrics"]
        results.append({"id": name, "source": source.name, "source_sha256": report["sha256"],
                        "status": report["status"], "output_mode": report["output_mode"],
                        "metric": report["metric_identifiability"]["status"],
                        "safety": report["safety_invariants"], "root_cause": report["root_cause"],
                        "rejections": report["rejection_reasons"], "final_metrics": metrics,
                        "output_dimensions": metrics["output_dimensions"],
                        "report_identical": first["report_sha256"] == second["report_sha256"],
                        "image_identical": first["image_sha256"] == second["image_sha256"],
                        "report_sha256": first["report_sha256"], "image_sha256": first["image_sha256"]})
        (output/"summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"RESULT {name}: {report['output_mode']} {report['metric_identifiability']['status']} "
              f"repeat={results[-1]['report_identical'] and results[-1]['image_identical']}", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_directory", type=Path)
    parser.add_argument("negative", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source_directory, args.negative, args.output)
