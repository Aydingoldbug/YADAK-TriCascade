"""Offline, evidence-gated document rectification prototype."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from safety_gate import ExperienceStore, check_safety_gate, original_ink, signature_key
from metric_calibration import calibrate, render_metric
from visual_rectification import text_segments, row_metrics, fit_candidates, render_full, map_segments

ROOT = Path(__file__).resolve().parent
TOOLS = Path(r"D:\yadak\pic test\OCR")
OCR_ENV = ROOT if (ROOT / "models").is_dir() else Path(r"D:\nextgo\PaddleOCR-test")
cv2.setRNGSeed(42)
cv2.setNumThreads(1)


def project(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def order(points):
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    return np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)


def normalize(image, gamma=1.0, clip=2.0):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clip, (8, 8)).apply(lab[:, :, 0])
    adjusted = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    lookup = np.uint8(np.clip(255 * (np.arange(256) / 255) ** gamma, 0, 255))
    return cv2.LUT(adjusted, lookup)


def boundary(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    median = float(np.median(gray))
    edges = cv2.Canny(gray, int(max(10, .45 * median)), int(max(30, .9 * median)))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    candidates = []
    for mask in (binary, closed):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
            for epsilon in (.01, .02, .035):
                poly = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True)
                if len(poly) != 4 or not cv2.isContourConvex(poly):
                    continue
                quad = order(poly)
                area = abs(cv2.contourArea(quad))
                if area < .2 * height * width:
                    continue
                if np.any(quad < 3) or np.any(quad[:, 0] > width - 4) or np.any(quad[:, 1] > height - 4):
                    continue
                rectangularity = area / max(1, cv2.contourArea(cv2.convexHull(quad)))
                contour_fit = min(area, abs(cv2.contourArea(contour))) / max(area, abs(cv2.contourArea(contour)))
                candidates.append((contour_fit * area, quad, area / (height * width), rectangularity, contour_fit))
    if not candidates:
        return None, {"quad_area": 0.0, "rectangularity": None, "contour_fit": None}
    _, quad, area, rectangularity, fit = max(candidates, key=lambda item: item[0])
    return quad, {"quad_area": area, "rectangularity": rectangularity, "contour_fit": fit}


def lines(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    height, width = gray.shape
    result = {}
    for kind, dimension, kernel in (("horizontal", width, (max(15, width // 20), 1)),
                                    ("vertical", height, (1, max(15, height // 20)))):
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        raw = cv2.HoughLinesP(opened, 1, np.pi / 720, 30, minLineLength=max(20, int(dimension * .25)), maxLineGap=8)
        # Keep slanted long lines too; axis-aligned opening can erase them.
        angled = cv2.HoughLinesP(mask, 1, np.pi / 720, max(40, dimension // 10),
                                minLineLength=max(20, int(dimension * .25)), maxLineGap=8)
        segments = []
        candidates = [segment for detected in (raw, angled) if detected is not None for segment in detected[:, 0]]
        for segment in candidates:
            points = segment.reshape(2, 2).astype(float)
            delta = points[1] - points[0]
            axis = 0 if kind == "horizontal" else 1
            if abs(delta[axis]) < .25 * dimension or abs(delta[axis]) <= abs(delta[1-axis]):
                continue
            samples = np.rint(np.linspace(points[0], points[1], max(2, int(np.linalg.norm(delta))))).astype(int)
            if np.mean(mask[samples[:, 1], samples[:, 0]] != 0) < .85:
                continue
            segments.append(points)
        # A thick line produces multiple Hough segments; count it once.
        independent = []
        for segment in sorted(segments, key=lambda item: -np.linalg.norm(item[1]-item[0])):
            base = segment[1]-segment[0]
            normal = np.array([-base[1], base[0]]) / np.linalg.norm(base)
            if any(np.max(np.abs((other-segment[0]) @ normal)) <= max(5, dimension * .006)
                   for other in independent):
                continue
            independent.append(segment)
        result[kind] = independent
    return result


def line_metrics(groups):
    result = {}
    for name, segments in groups.items():
        angles = []
        for segment in segments:
            dx, dy = segment[1] - segment[0]
            angle = np.degrees(np.arctan2(dy, dx)) - (90 if name == "vertical" else 0)
            angles.append(float((angle + 90) % 180 - 90))
        result[name + "_count"] = len(angles)
        result["structural_" + name + "_count"] = len(angles)
        result[name + "_angle_median"] = float(np.median(np.abs(angles))) if len(angles) >= 2 else None
        result[name + "_angle_std"] = float(np.std(angles)) if len(angles) >= 2 else None
        if len(angles) < 2:
            result[name + "_reference_status"] = "NO_" + name.upper() + "_STRUCTURAL_REFERENCE"
    horizontal = groups["horizontal"]
    slopes = [(segment[1, 1] - segment[0, 1]) / (segment[1, 0] - segment[0, 0]) for segment in horizontal if segment[1, 0] != segment[0, 0]]
    result["horizontal_spacing_difference_ratio"] = float(np.ptp(slopes)) if len(slopes) >= 2 else None
    return result


def text_line_metrics(boxes):
    angles = []
    for _, confidence, polygon in boxes:
        if confidence <= .60 or len(polygon) != 4:
            continue
        delta = polygon[1] - polygon[0]
        if np.linalg.norm(delta) > 0:
            angles.append(float((np.degrees(np.arctan2(delta[1], delta[0])) + 90) % 180 - 90))
    return {"text_line_angle_median": float(np.median(np.abs(angles))) if angles else None,
            "text_line_angle_std": float(np.std(angles)) if angles else None}


def four_line_quad(groups, shape):
    refs = []
    for name, axis in (("horizontal", 1), ("vertical", 0)):
        segments = sorted(groups[name], key=lambda segment: segment.mean(axis=0)[axis])
        if len(segments) < 2:
            return None
        first, last = segments[0], segments[-1]
        if abs(first.mean(axis=0)[axis] - last.mean(axis=0)[axis]) < .15 * shape[1 - axis]:
            return None
        refs.append([np.cross(*np.column_stack((segment, np.ones(2)))) for segment in (first, last)])
    points = []
    for horizontal in refs[0]:
        for vertical in refs[1]:
            point = np.cross(horizontal, vertical)
            if abs(point[2]) < 1e-8:
                return None
            points.append(point[:2] / point[2])
    quad = order(points)
    return quad if cv2.isContourConvex(quad) else None


def full_frame(image, quad):
    height, width = image.shape[:2]
    target_width = max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3]))
    target_height = max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
    if min(target_width, target_height) < 20:
        raise ValueError("reference length < 20 px")
    target = np.float32([[0, 0], [target_width, 0], [target_width, target_height], [0, target_height]])
    matrix = cv2.getPerspectiveTransform(quad, target)
    frame = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    denominator = np.column_stack((frame, np.ones(4))) @ matrix[2]
    if np.min(denominator) <= 0 or np.linalg.det(matrix) <= 0:
        raise ValueError("nonpositive projective denominator or determinant")
    conditions = []
    for point in frame:
        projected = project([point], matrix)[0]
        divisor = np.dot(matrix[2], [*point, 1])
        jacobian = (matrix[:2, :2] - np.outer(projected, matrix[2, :2])) / divisor
        conditions.append(float(np.linalg.cond(jacobian)))
    if max(conditions) > 10:
        raise ValueError(f"Jacobian condition {max(conditions):.3f} > 10")
    reprojection = float(np.max(np.linalg.norm(project(quad, matrix) - target, axis=1)))
    projected = project(frame, matrix)
    minimum = np.floor(projected.min(axis=0))
    size = np.ceil(projected.max(axis=0) - minimum).astype(int) + 25
    if np.prod(size.astype(float)) > 4 * width * height:
        raise ValueError(f"output area ratio {np.prod(size.astype(float))/(width*height):.3f} > 4")
    matrix = np.array([[1, 0, 12 - minimum[0]], [0, 1, 12 - minimum[1]], [0, 0, 1]]) @ matrix
    output = cv2.warpPerspective(image, matrix, tuple(size), borderValue=(255, 255, 255))
    return output, matrix, reprojection, max(conditions)


class LocalOCR:
    _shared_engine = None
    _cache = OrderedDict()
    _cache_limit = 16

    def __init__(self):
        self.engine = None
        self.error = None

    def __call__(self, image):
        try:
            self.error = None
            key = (image.shape, image.dtype.str, hashlib.sha256(np.ascontiguousarray(image)).digest())
            if key in LocalOCR._cache:
                LocalOCR._cache.move_to_end(key)
                return [(text, score, poly.copy()) for text, score, poly in LocalOCR._cache[key]]
            if self.engine is None:
                os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                from paddleocr import PaddleOCR
                models = OCR_ENV / "models"
                if LocalOCR._shared_engine is None:
                    LocalOCR._shared_engine = PaddleOCR(
                    text_detection_model_name="PP-OCRv5_mobile_det",
                    text_detection_model_dir=str(models / "PP-OCRv5_mobile_det_infer"),
                    text_recognition_model_name="arabic_PP-OCRv5_mobile_rec",
                    text_recognition_model_dir=str(models / "arabic_PP-OCRv5_mobile_rec_infer"),
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False, device="cpu", enable_mkldnn=False,
                    cpu_threads=min(4, os.cpu_count() or 1))
                self.engine = LocalOCR._shared_engine
            prediction = self.engine.predict(image)[0]
            boxes = [(str(text), float(score), np.asarray(poly, np.float32))
                     for text, score, poly in zip(prediction["rec_texts"], prediction["rec_scores"], prediction["rec_polys"])]
            LocalOCR._cache[key] = [(text, score, poly.copy()) for text, score, poly in boxes]
            if len(LocalOCR._cache) > LocalOCR._cache_limit:
                LocalOCR._cache.popitem(last=False)
            return boxes
        except Exception as error:
            self.error = str(error)
            return []


def summarize(image, boxes):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, np.uint8)
    valid = [box for box in boxes if box[1] > .60]
    for _, _, polygon in valid:
        cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
    hist = np.bincount(gray.ravel(), minlength=256) / gray.size
    nonzero = hist[hist > 0]
    return {
        "histogram_percentiles": np.percentile(gray, [10, 50, 90]).tolist(),
        "entropy": float(-np.sum(nonzero * np.log2(nonzero))),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "tenengrad": float(np.mean(cv2.Sobel(gray, cv2.CV_32F, 1, 0)**2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1)**2)),
        "valid_word_count": sum(len(text.split()) for text, _, _ in valid),
        "ocr_confidence": float(np.mean([box[1] for box in boxes])) if boxes else 0.0,
        "text_coverage": float(np.count_nonzero(mask) / mask.size),
        "aspect_ratio": float(image.shape[1] / image.shape[0]),
    }


def checks(metrics, rules):
    return [{"metric_name": name, "measured_value": metrics.get(name), "threshold": f"{operator}{threshold}",
             "reason_text": "missing evidence" if metrics.get(name) is None else "numeric threshold violated"}
            for name, operator, threshold in rules if metrics.get(name) is None or not
            ({">": lambda value: value > threshold, ">=": lambda value: value >= threshold,
              "<": lambda value: value < threshold, "<=": lambda value: value <= threshold}[operator](metrics[name]))]


def validate_text(metrics):
    structured = (metrics.get("structural_horizontal_count", 0) >= 4
                  and metrics.get("structural_vertical_count", 0) >= 2
                  and metrics["valid_word_count"] >= 10 and metrics["ocr_confidence"] >= .8)
    form = (metrics.get("structural_horizontal_count", 0) >= 4
            and metrics.get("structural_vertical_count", 0) >= 2
            and metrics["valid_word_count"] >= 10 and metrics["ocr_confidence"] >= .60)
    sparse_layout = (metrics.get("row_count", 0) >= 4 and metrics["valid_word_count"] >= 15
                     and metrics["ocr_confidence"] >= .60)
    threshold = .10 if structured or form or sparse_layout else .15
    metrics["layout_class"] = "STRUCTURED_TABLE_FORM" if structured or form else "MULTI_ROW_TEXT" if sparse_layout else "DENSE_TEXT_DEFAULT"
    metrics["text_coverage_threshold"] = threshold
    return checks(metrics, [("valid_word_count", ">=", 10), ("laplacian_variance", ">", 50),
                            ("text_coverage", ">=", threshold)])


def page_crop_candidate(original, candidate, matrix, page_quad, ink_mask, boxes):
    page = project(page_quad, matrix)
    left, top, width, height = cv2.boundingRect(np.rint(page).astype(np.int32))
    rect = (max(0, left-24), max(0, top-24), min(candidate.shape[1], left+width+24),
            min(candidate.shape[0], top+height+24))
    protected = np.zeros(original.shape[:2], np.uint8)
    cv2.fillConvexPoly(protected, np.rint(page_quad).astype(np.int32), 255)
    protected = cv2.dilate(protected, np.ones((5, 5), np.uint8))
    safety = check_safety_gate(protected, ink_mask, boxes, matrix, candidate.shape[:2][::-1], rect)
    all_ink = check_safety_gate(np.full(original.shape[:2], 255, np.uint8), ink_mask, boxes,
                                matrix, candidate.shape[:2][::-1], rect)
    outside_safe = (all_ink["ink_coverage_retained"] == 1.0 and
                    all_ink["clipped_components_count"] == 0 and all_ink["dropped_components_count"] == 0)
    safety["full_source_ink_coverage"] = all_ink["ink_coverage_retained"]
    safety["outside_page_content_preserved"] = outside_safe
    if not outside_safe:
        safety["violations"].append({"code": "OUTSIDE_PAGE_CONTENT_AT_RISK", "metric": "full_source_ink_coverage",
                                     "measured": all_ink["ink_coverage_retained"], "threshold": 1.0})
        safety["passed"] = False
    return rect, safety


def process(source, output, strict_metric=False, experience_path=None, ocr=None, seed=42):
    cv2.setRNGSeed(seed)
    np.random.seed(seed)
    with Image.open(source) as opened:
        orientation = int(opened.getexif().get(274, 1))
        original = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))[:, :, ::-1].copy()
    output.mkdir(parents=True, exist_ok=False)
    ocr = ocr or LocalOCR()
    ocr.error = None
    original_boxes = ocr(original)
    baseline = summarize(original, original_boxes)
    baseline_lines = line_metrics(lines(original)) | text_line_metrics(original_boxes)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    document_mask = np.full(original.shape[:2], 255, dtype=np.uint8)
    ink_mask = original_ink(original)
    context_key = signature_key({"source_sha256": source_hash, "features": baseline | baseline_lines})
    memory = ExperienceStore(experience_path or ROOT / "experience.sqlite")
    attempts = []
    best = None
    line_rules = [(name + "_angle_" + metric, "<", threshold)
                  for name in ("horizontal", "vertical") for metric, threshold in (("median", .5), ("std", 1.0))]
    line_rules += [("horizontal_count", ">=", 2), ("vertical_count", ">=", 2), ("horizontal_spacing_difference_ratio", "<=", .02)]
    metric, rectifier = calibrate(lines(original), original.shape)
    page_quad, page_edge = boundary(normalize(original))
    page_brightness = None
    if page_quad is not None:
        brightness_mask = np.zeros(original.shape[:2], np.uint8)
        cv2.fillConvexPoly(brightness_mask, np.rint(page_quad).astype(np.int32), 255)
        page_brightness = float(np.median(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)[brightness_mask != 0]))
    metric_selected = False
    if rectifier is not None and page_quad is not None:
        try:
            candidate, matrix, ratio = render_metric(original, page_quad, rectifier)
            action = {"method": "metric", "H": matrix.tolist(), "output_size": list(candidate.shape[:2][::-1]),
                      "crop_rect": [0, 0, candidate.shape[1], candidate.shape[0]]}
            safety = memory.negative_report(context_key, action)
            if safety is None:
                safety = check_safety_gate(document_mask, ink_mask, original_boxes, matrix, action["output_size"], action["crop_rect"])
            entry = {"method": "metric", "action": action, "safety_passed": safety["passed"], "safety_invariants": safety, "reward": None}
            if safety["passed"]:
                page = project(page_quad, matrix)
                page_mask = np.zeros(candidate.shape[:2], np.uint8)
                cv2.fillConvexPoly(page_mask, np.rint(page).astype(np.int32), 255)
                roi = candidate.copy()
                roi[page_mask == 0] = 255
                left, top, width, height = cv2.boundingRect(np.rint(page).astype(np.int32))
                roi = roi[top:top+height, left:left+width]
                boxes = ocr(roi)
                metrics = summarize(roi, boxes) | line_metrics(lines(roi)) | text_line_metrics(boxes) | page_edge
                metrics |= {"aspect_ratio": ratio, "metric_page_corners": page.tolist(), "geometry_measurement_region": "detected_page",
                            "crop_percent": safety["crop_percent"], "safety_margin_px": safety["safety_margin_px"]}
                target = np.array([[page[:,0].min(),page[:,1].min()], [page[:,0].max(),page[:,1].min()],
                                   [page[:,0].max(),page[:,1].max()], [page[:,0].min(),page[:,1].max()]])
                metrics["corner_reprojection_error"] = float(np.max(np.linalg.norm(page-target, axis=1)))
                edge_fail = checks(metrics, [("quad_area", ">=", .2), ("rectangularity", ">", .9),
                                             ("corner_reprojection_error", "<", 8), ("contour_fit", ">=", .9)])
                text_fail = validate_text(metrics)
                line_fail = checks(metrics, line_rules)
                angle = sum(metrics.get(name+"_angle_median") or 0 for name in ("horizontal","vertical"))
                reward = .4*(1-min(angle/90,1))+.2*metrics["rectangularity"]+.25*metrics["ocr_confidence"]+.15*min(metrics["laplacian_variance"]/500,1)
                entry |= {"metrics": metrics, "reward": reward, "rejection_reasons": {"engine_1": edge_fail, "engine_2": text_fail, "engine_3": line_fail}}
                if not edge_fail and not line_fail:
                    best = (reward, candidate, entry)
                    metric_selected = True
                    rect, crop_safety = page_crop_candidate(original, candidate, matrix, page_quad, ink_mask, original_boxes)
                    crop_action = action | {"method": "metric_page_crop", "crop_rect": list(rect)}
                    crop_entry = {"method": "metric_page_crop", "action": crop_action, "safety_invariants": crop_safety,
                                  "safety_passed": crop_safety["passed"], "reward": reward if crop_safety["passed"] else None}
                    crop_entry["experience_log"] = memory.record(context_key, crop_action, crop_safety, crop_entry["reward"])
                    attempts.append(crop_entry)
                    if crop_safety["passed"]:
                        x0, y0, x1, y1 = rect
                        cropped = candidate[y0:y1, x0:x1].copy()
                        cropped_metrics = metrics | {"metric_page_corners": (page - [x0, y0]).tolist(),
                                                     "crop_percent": crop_safety["crop_percent"], "safety_margin_px": crop_safety["safety_margin_px"]}
                        best = (reward, cropped, entry | crop_entry | {"metrics": cropped_metrics,
                            "rejection_reasons": entry["rejection_reasons"]})
            entry["experience_log"] = memory.record(context_key, action, safety, entry["reward"])
            attempts.append(entry)
        except ValueError as error:
            attempts.append({"method":"metric", "rejection": str(error)})
    visual_selected = False
    source_rows = text_segments(original_boxes, original.shape)
    if not metric_selected and not strict_metric:
        candidates = fit_candidates(source_rows, original.shape)
        visual_rules = [("row_count", ">=", 4), ("row_angle_median", "<", .5),
                        ("row_angle_std", "<", 1.0), ("row_consensus_fraction", ">=", .85)]
        for method, transform, validation in candidates:
            entry = {"method": method, "source": "OCR independent rows", "validation": validation,
                     "reference_boundary": "detected_page" if page_quad is not None else "source_frame_not_verified_page"}
            heldout_fail = checks(validation["after"], visual_rules)
            if validation["validation_rows"] < 4:
                heldout_fail += checks(validation, [("validation_rows", ">=", 4)])
            entry["heldout_rejections"] = heldout_fail
            attempts.append(entry)
            if heldout_fail:
                continue
            try:
                candidate, matrix = render_full(original, transform)
            except ValueError as error:
                entry["rejection"] = str(error)
                continue
            size = list(candidate.shape[:2][::-1])
            action = {"method": method, "H": matrix.tolist(), "output_size": size, "crop_rect": [0,0,*size]}
            safety = check_safety_gate(document_mask, ink_mask, original_boxes, matrix, size, action["crop_rect"])
            entry.update(action=action, safety_invariants=safety, safety_passed=safety["passed"], reward=None)
            if not safety["passed"]:
                entry["experience_log"] = memory.record(context_key, action, safety, None)
                continue
            boxes = ocr(candidate)
            groups = lines(candidate)
            metrics = summarize(candidate, boxes) | line_metrics(groups) | text_line_metrics(boxes) | row_metrics(text_segments(boxes, candidate.shape))
            metrics["ocr_word_retention_ratio"] = metrics["valid_word_count"]/max(1,baseline["valid_word_count"])
            text_fail = validate_text(metrics) + checks(metrics, [("ocr_word_retention_ratio", ">=", .8)])
            geometry_fail = checks(metrics, visual_rules)
            edge_fail = checks(page_edge, [("quad_area", ">=", .2), ("rectangularity", ">", .9)])
            entry.update(metrics=metrics, rejection_reasons={"engine_1": edge_fail, "engine_2": text_fail, "engine_3": geometry_fail})
            reward = .4*(1-min((metrics["row_angle_median"] or 0)/45,1)) + .25*metrics["ocr_confidence"] + .15*min(metrics["laplacian_variance"]/500,1)
            entry["reward"] = reward
            entry["experience_log"] = memory.record(context_key, action, safety, reward)
            if not text_fail and not geometry_fail and (best is None or reward > best[0]):
                best = (reward, candidate, entry)
                visual_selected = True
    for gamma, clip in (() if metric_selected or visual_selected or strict_metric else ((1.0, 2.0), (.65, 3.0), (1.25, 2.0))):
        work = normalize(original, gamma, clip)
        quad, edge = boundary(work)
        groups = lines(work)
        fallback = four_line_quad(groups, work.shape)
        for method, corners in (("boundary", quad), ("four_lines", fallback)):
            if corners is None:
                attempts.append({"method": method, "gamma": gamma, "clip": clip, "metrics": edge,
                                 "rejection": "no four independent reference corners",
                                 "rejection_reasons": {"engine_1": checks(edge, [("quad_area", ">=", .2), ("rectangularity", ">", .9)]),
                                                       "engine_3": checks(line_metrics(groups), line_rules)}})
                continue
            try:
                candidate, matrix, reprojection, condition = full_frame(original, corners)
            except ValueError as error:
                attempts.append({"method": method, "gamma": gamma, "clip": clip, "rejection": str(error)})
                continue
            action = {"method": method, "gamma": gamma, "clip": clip, "H": matrix.tolist(),
                      "output_size": [candidate.shape[1], candidate.shape[0]],
                      "crop_rect": [0, 0, candidate.shape[1], candidate.shape[0]]}
            safety = memory.negative_report(context_key, action)
            if safety is None:
                safety = check_safety_gate(document_mask, ink_mask, original_boxes, matrix,
                                           action["output_size"], action["crop_rect"])
            if not safety["passed"]:
                experience = memory.record(context_key, action, safety, None)
                attempts.append({"action": action, "reward": None, "safety_passed": False,
                                 "safety_invariants": safety, "experience_log": experience})
                continue
            candidate_boxes = ocr(candidate)
            geometry = line_metrics(lines(candidate)) | text_line_metrics(candidate_boxes)
            metrics = summarize(candidate, candidate_boxes) | geometry | edge | {
                "corner_reprojection_error": reprojection, "jacobian_condition": condition,
                "crop_percent": safety["crop_percent"], "safety_margin_px": safety["safety_margin_px"]}
            edge_fail = checks(metrics, [("quad_area", ">=", .2), ("rectangularity", ">", .9),
                                         ("corner_reprojection_error", "<", 8), ("contour_fit", ">=", .9)])
            text_fail = validate_text(metrics)
            line_fail = checks(metrics, line_rules)
            angle = sum(metrics.get(name + "_angle_median") if metrics.get(name + "_angle_median") is not None else 45 for name in ("horizontal", "vertical"))
            reward = .4 * (1 - min(angle / 90, 1)) + .2 * (edge.get("rectangularity") or 0) + .25 * metrics["ocr_confidence"] + .15 * min(metrics["laplacian_variance"] / 500, 1)
            entry = {"method": method, "gamma": gamma, "clip": clip, "metrics": metrics,
                     "action": action, "safety_passed": True, "safety_invariants": safety,
                     "reward": reward, "experience_log": memory.record(context_key, action, safety, reward),
                     "rejection_reasons": {"engine_1": edge_fail, "engine_2": text_fail, "engine_3": line_fail}}
            attempts.append(entry)
            if not line_fail and (best is None or reward > best[0]):
                best = (reward, candidate, entry)
    final = best[1] if best else cv2.copyMakeBorder(original, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    selected = best[2] if best else {}
    fallback_safety = check_safety_gate(document_mask, ink_mask, original_boxes,
                                       np.array([[1, 0, 12], [0, 1, 12], [0, 0, 1]], dtype=float),
                                       (final.shape[1], final.shape[0]), (0, 0, final.shape[1], final.shape[0])) if not best else None
    baseline_text_fail = validate_text(baseline | baseline_lines | row_metrics(source_rows))
    baseline_line_fail = checks(baseline_lines, line_rules)
    baseline_edge = attempts[0].get("metrics", {}) if attempts else {}
    baseline_edge_fail = checks(baseline_edge, [("quad_area", ">=", .2), ("rectangularity", ">", .9), ("corner_reprojection_error", "<", 8)])
    final_reasons = selected.get("rejection_reasons", {"engine_1": baseline_edge_fail, "engine_2": baseline_text_fail, "engine_3": baseline_line_fail})
    final_safety = selected.get("safety_invariants") or fallback_safety
    # Older negative records may precede this schema.
    margins = final_safety["safety_margin_px"]
    final_safety["min_safety_margin_px"] = min(margins.values()) if all(value is not None for value in margins.values()) else None
    final_safety["safety_margin_threshold_px"] = 12
    final_metrics = selected.get("metrics", baseline | line_metrics(lines(final)) | text_line_metrics(original_boxes) | {"corner_reprojection_error": None})
    final_metrics = final_metrics | {key: final_safety[key] for key in ("crop_percent", "safety_margin_px", "min_safety_margin_px", "safety_margin_threshold_px")}
    final_metrics["output_dimensions"] = list(final.shape[:2][::-1])
    full_pass = metric_selected and not any(final_reasons.values())
    report = {
        "source": str(source), "sha256": source_hash, "source_dimensions": list(original.shape[:2][::-1]), "exif_orientation": orientation,
        "seed": seed, "status": "METRIC_RECTIFIED" if metric_selected else "VISUAL_ROW_RECTIFIED" if visual_selected else "METRIC_UNOBSERVABLE" if strict_metric and metric["status"] != "METRIC_VALID" else "UNVERIFIED_GEOMETRY" if best else "UNPROCESSABLE",
        "engine_passed": [engine for engine, failures in selected.get("rejection_reasons", {}).items() if not failures],
        "rejection_reasons": final_reasons,
        "metric_identifiability": metric,
        "root_cause": (["LOW_LIGHT"] if page_brightness is not None and page_brightness < 90 else []) +
                      (["LOW_SHARPNESS"] if baseline["laplacian_variance"] <= 50 else []) +
                      (["INSUFFICIENT_TEXT"] if baseline["valid_word_count"] < 10 else []) + (["METRIC_UNOBSERVABLE"] if metric["status"] != "METRIC_VALID" else []),
        "failure_signature": baseline | baseline_lines | {"document_brightness_median": page_brightness}, "ocr_error": ocr.error,
        "attempted_actions": attempts, "candidate_actions": attempts,
        "experience_log": {"signature_key": context_key, "seed": seed},
        "safety_invariants_passed": bool((selected.get("safety_invariants") or fallback_safety)["passed"]),
        "geometry_candidate_selected": bool(best),
        "geometry_status": "METRIC_RECTIFIED" if metric_selected else "ROW_ALIGNMENT_VALID_VERTICAL_UNVERIFIED" if visual_selected else "PROVISIONAL_RECTIFICATION" if best else "NOT_RECTIFIED",
        "transform_applied": "metric_rectified" if metric_selected else selected.get("method", "affine_rectified") if best else "identity_diagnostic",
        "aspect_ratio_status": "recovered_metric" if metric_selected else "unobservable_not_certified",
        "output_mode": "RECTIFIED_VALID" if full_pass else "RECTIFIED_VISUAL_VALID" if visual_selected else "DIAGNOSTIC_ONLY",
        "safety_invariants": selected.get("safety_invariants") or fallback_safety,
        "reward_before": None, "reward_after": best[0] if best else None, "solution_found": full_pass or visual_selected,
        "recommended_next_action": "All configured gates passed." if full_pass else "Horizontal row alignment validated; vertical orthogonality and metric ratio remain unverified." if visual_selected else "Verify metric observability and raster content quality; output is diagnostic only.",
        "final_metrics": final_metrics,
        "license_manifest": "LICENSE-MANIFEST.json", "noncommercial_warning": None,
    }
    Image.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB)).save(output / ("rectified.png" if metric_selected or visual_selected else "diagnostic.png"))
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strict-metric", action="store_true")
    parser.add_argument("--experience-db", type=Path)
    args = parser.parse_args()
    report = process(args.source, args.output, args.strict_metric, args.experience_db)
    print(report["status"])


if __name__ == "__main__":
    main()
