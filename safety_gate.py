"""Geometry safety checks in the original pixel coordinate system."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def signature_key(value):
    return "sha256:" + hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def original_ink(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    local = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 31, 5)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colored = (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] <= 245)
    return np.uint8((local != 0) | colored) * 255


def _project(matrix, points):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = points @ matrix[2, :2] + matrix[2, 2]
        projected = (points @ matrix[:2, :2].T + matrix[:2, 2]) / denominator[:, None]
    return projected, (denominator > 1e-9) & np.isfinite(projected).all(axis=1)


def _inside(points, valid, rect):
    left, top, right, bottom = rect
    return valid & (points[:, 0] >= left) & (points[:, 0] <= right - 1) & (points[:, 1] >= top) & (points[:, 1] <= bottom - 1)


def _polygon(box):
    if isinstance(box, dict):
        confidence = box.get("confidence", box.get("conf", 1.0))
        polygon = box.get("polygon")
        if polygon is None:
            left, top, right, bottom = (box[key] for key in ("x1", "y1", "x2", "y2"))
            polygon = [[left, top], [right, top], [right, bottom], [left, bottom]]
    else:
        _, confidence, polygon = box
    return float(confidence), np.asarray(polygon, dtype=np.float64).reshape(-1, 2)


def check_safety_gate(doc_mask, ink_mask, ocr_boxes, matrix, output_size, crop_rect):
    """Check source-space coverage before scoring; bounds use exclusive right/bottom."""
    if doc_mask.ndim != 2 or doc_mask.shape != ink_mask.shape:
        raise ValueError("Document and ink masks must share a two-dimensional source space")
    width, height = map(int, output_size)
    left, top, right, bottom = map(int, crop_rect)
    rect = (left, top, right, bottom)
    violations = []

    def reject(code, metric, measured, threshold):
        violations.append(dict(code=code, metric=metric, measured=measured, threshold=threshold))

    result = dict(passed=False, reference_space="pre_warp_original_ink",
                  crop_percent={"x": None, "y": None}, safety_margin_px={side: None for side in ("left", "top", "right", "bottom")},
                  min_safety_margin_px=None, safety_margin_threshold_px=12,
                  ink_coverage_retained=None, ink_orig_count=0, ink_kept_orig_count=0,
                  det_H=None, jacobian_min=None, jacobian_condition_max=None,
                  clipped_components_count=0, dropped_components_count=0,
                  crop_rect_in_canvas=0 <= left < right <= width and 0 <= top < bottom <= height,
                  violations=violations)
    if not result["crop_rect_in_canvas"]:
        reject("CROP_RECT_OUT_OF_CANVAS", "crop_rect", list(rect), [0, 0, width, height])
    effective = (max(left, 0), max(top, 0), min(right, width), min(bottom, height))
    document = np.uint8(doc_mask != 0)
    ink = np.uint8((ink_mask != 0) & (document != 0))
    ink_y, ink_x = np.nonzero(ink)
    result["ink_orig_count"] = int(len(ink_x))
    if not len(ink_x):
        reject("DOCUMENT_INK_EMPTY", "ink_orig_count", 0, 1)
    if not np.any(document):
        reject("DOCUMENT_MASK_EMPTY", "document_pixels", 0, 1)
        return result
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        reject("HOMOGRAPHY_INVALID", "finite_normalizable_matrix", 0, 1)
        return result
    matrix = matrix / matrix[2, 2]
    determinant = float(np.linalg.det(matrix))
    result["det_H"] = determinant
    if determinant <= 0:
        reject("HOMOGRAPHY_INVALID", "det_H", determinant, 0)
        return result
    contours, _ = cv2.findContours(document, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = cv2.convexHull(np.concatenate(contours)).reshape(-1, 2)
    projected_doc, valid_doc = _project(matrix, outline)
    if not valid_doc.all():
        reject("HOMOGRAPHY_FOLDING", "valid_document_vertices", int(valid_doc.sum()), len(valid_doc))
        return result
    source_height, source_width = doc_mask.shape
    grid_x, grid_y = np.meshgrid(np.linspace(0, source_width - 1, 20), np.linspace(0, source_height - 1, 20))
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    projected_grid, valid_grid = _project(matrix, grid)
    if not valid_grid.all():
        reject("HOMOGRAPHY_FOLDING", "valid_grid_points", int(valid_grid.sum()), len(valid_grid))
        return result
    denominator = grid @ matrix[2, :2] + matrix[2, 2]
    jacobians = (matrix[:2, :2] - projected_grid[:, :, None] * matrix[2, :2]) / denominator[:, None, None]
    result["jacobian_min"] = float(np.min(np.linalg.det(jacobians)))
    condition = float(np.max(np.linalg.cond(jacobians)))
    result["jacobian_condition_max"] = condition if np.isfinite(condition) else None
    if result["jacobian_min"] <= 0:
        reject("HOMOGRAPHY_FOLDING", "jacobian_min", result["jacobian_min"], 0)
    if not np.isfinite(condition) or condition > 10:
        reject("HOMOGRAPHY_INVALID", "jacobian_condition_max", result["jacobian_condition_max"], 10)
    minimum, maximum = projected_doc.min(axis=0), projected_doc.max(axis=0)
    for axis, name, low, high in ((0, "x", effective[0], effective[2] - 1), (1, "y", effective[1], effective[3] - 1)):
        extent = max(1.0, maximum[axis] - minimum[axis] + 1)
        retained = max(0.0, min(high, maximum[axis]) - max(low, minimum[axis]) + 1)
        fraction = float(max(0, 1 - retained / extent))
        result["crop_percent"][name] = fraction
        if fraction > .12:
            reject("CROP_PERCENT_EXCEEDED", "crop_percent." + name, fraction, .12)
    content_min = np.array([np.inf, np.inf])
    content_max = np.array([-np.inf, -np.inf])
    def expand(points):
        nonlocal content_min, content_max
        if len(points):
            content_min = np.minimum(content_min, points.min(axis=0))
            content_max = np.maximum(content_max, points.max(axis=0))

    if len(ink_x):
        count, labels = cv2.connectedComponents(ink, connectivity=8)
        total = np.bincount(labels[ink_y, ink_x], minlength=count)
        kept = np.zeros(count, dtype=np.int64)
        for start in range(0, len(ink_x), 262144):
            stop = start + 262144
            yy, xx = ink_y[start:stop], ink_x[start:stop]
            points, valid = _project(matrix, np.column_stack((xx, yy)))
            inside = _inside(points, valid, effective)
            kept += np.bincount(labels[yy[inside], xx[inside]], minlength=count)
            expand(points[valid])
        result["ink_kept_orig_count"] = int(kept.sum())
        result["ink_coverage_retained"] = float(kept.sum() / len(ink_x))
        result["clipped_components_count"] = int(np.count_nonzero((kept[1:] > 0) & (kept[1:] < total[1:])))
        result["dropped_components_count"] = int(np.count_nonzero(kept[1:] == 0))
        if result["ink_coverage_retained"] < .995:
            reject("INK_COVERAGE_LOW", "ink_coverage_retained", result["ink_coverage_retained"], .995)
    for box in ocr_boxes:
        confidence, polygon = _polygon(box)
        if confidence <= .60:
            continue
        points, valid = _project(matrix, polygon)
        expand(points[valid])
        if _inside(points, valid, effective).all():
            continue
        if valid.all() and len(points) >= 3:
            crop_polygon = np.float32([[effective[0], effective[1]], [effective[2]-1, effective[1]],
                                       [effective[2]-1, effective[3]-1], [effective[0], effective[3]-1]])
            area, _ = cv2.intersectConvexConvex(cv2.convexHull(points.astype(np.float32)), crop_polygon)
        else:
            area = 0
        field = "clipped_components_count" if area > 0 else "dropped_components_count"
        result[field] += 1
    for code, field in (("CONTENT_CLIPPING", "clipped_components_count"), ("CONTENT_DROPPED", "dropped_components_count")):
        if result[field]:
            reject(code, field, result[field], 0)
    if np.isfinite(content_min).all():
        margins = dict(left=float(content_min[0] - effective[0]), top=float(content_min[1] - effective[1]),
                       right=float(effective[2] - 1 - content_max[0]), bottom=float(effective[3] - 1 - content_max[1]))
        result["safety_margin_px"] = margins
        result["min_safety_margin_px"] = min(margins.values())
        for side, value in margins.items():
            if value < 12 - 1e-7:
                reject("SAFETY_MARGIN_VIOLATION", "safety_margin_px." + side, value, 12)
    result["passed"] = not violations
    return result


class ExperienceStore:
    """Idempotent local negative examples keyed by context and exact action."""
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS experience (
                context_key TEXT, action_key TEXT, action_json TEXT, safety_passed INTEGER,
                violations_json TEXT, reward REAL, seed INTEGER,
                PRIMARY KEY(context_key, action_key))""")
            db.execute("""CREATE TABLE IF NOT EXISTS negative_safety (
                context_key TEXT, action_key TEXT, safety_json TEXT,
                PRIMARY KEY(context_key, action_key))""")

    def rejected(self, context_key, action):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT 1 FROM experience WHERE context_key=? AND action_key=? AND safety_passed=0",
                              (context_key, signature_key(action))).fetchone() is not None

    def negative_report(self, context_key, action):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT safety_json FROM negative_safety WHERE context_key=? AND action_key=?",
                             (context_key, signature_key(action))).fetchone()
        return json.loads(row[0]) if row else None

    def record(self, context_key, action, safety, reward, seed=42):
        passed = bool(safety["passed"])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""INSERT INTO experience VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(context_key,action_key) DO UPDATE SET safety_passed=excluded.safety_passed,
                violations_json=excluded.violations_json,reward=excluded.reward
                WHERE experience.safety_passed=1""",
                       (context_key, signature_key(action), canonical(action), int(passed),
                        canonical(safety["violations"]), float(reward) if passed and reward is not None else None, seed))
            if not passed:
                db.execute("INSERT OR IGNORE INTO negative_safety VALUES (?,?,?)",
                           (context_key, signature_key(action), canonical(safety)))
        return {"signature_key": context_key, "action_key": signature_key(action),
                "negative_example_saved": not passed, "seed": seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-image", required=True, type=Path)
    parser.add_argument("--document-mask", required=True, type=Path)
    parser.add_argument("--ink-mask", type=Path)
    parser.add_argument("--ocr-json", required=True, type=Path)
    parser.add_argument("--candidate-json", required=True, type=Path)
    parser.add_argument("--out-report", required=True, type=Path)
    parser.add_argument("--db", type=Path, default=Path("experience.sqlite"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    def read_image(path, flag):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        return image
    image = read_image(args.input_image, cv2.IMREAD_COLOR)
    doc = read_image(args.document_mask, cv2.IMREAD_GRAYSCALE)
    ink = read_image(args.ink_mask, cv2.IMREAD_GRAYSCALE) if args.ink_mask else original_ink(image)
    if image.shape[:2] != doc.shape:
        raise ValueError("Image and masks must share source coordinates")
    boxes = json.loads(args.ocr_json.read_text(encoding="utf-8-sig"))
    action = json.loads(args.candidate_json.read_text(encoding="utf-8-sig"))
    key = signature_key({"image": hashlib.sha256(args.input_image.read_bytes()).hexdigest(),
                         "doc": hashlib.sha256(doc.tobytes()).hexdigest(), "ink": hashlib.sha256(ink.tobytes()).hexdigest(),
                         "boxes": boxes})
    memory = ExperienceStore(args.db)
    safety = memory.negative_report(key, action)
    if safety is None:
        safety = check_safety_gate(doc, ink, boxes, action["H"], action["output_size"], action["crop_rect"])
    reward = 0.0 if safety["passed"] else None
    experience = memory.record(key, action, safety, reward, args.seed)
    args.out_report.write_text(canonical({"safety_invariants": safety, "reward": reward, "experience_log": experience}), encoding="utf-8")


if __name__ == "__main__":
    main()
