"""Boundary-mesh rectification for full page views without internal structure."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from cascade import LocalOCR, summarize, checks
from partial_boundary import visible_paper
from safety_gate import original_ink
from full_frame_case import footprint_sharpness


def _contour_and_surface(image, mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("no visible boundary contour")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    poly = cv2.approxPolyDP(contour.astype(np.int32).reshape(-1, 1, 2),
                            0.015 * cv2.arcLength(contour.astype(np.int32).reshape(-1, 1, 2), True), True)
    poly = poly.reshape(-1, 2).astype(np.float64)
    if len(poly) != 4:
        raise ValueError("boundary is not a four-corner contour")
    sums = poly.sum(axis=1)
    differences = poly[:, 0] - poly[:, 1]
    quad = np.array([poly[sums.argmin()], poly[differences.argmax()],
                     poly[sums.argmax()], poly[differences.argmin()]], dtype=np.float64)

    pts = contour
    fits = []
    for start, end in ((quad[0], quad[1]), (quad[1], quad[2]),
                       (quad[2], quad[3]), (quad[3], quad[0])):
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 1:
            raise ValueError("degenerate boundary edge")
        normal = np.array([-direction[1], direction[0]]) / length
        u = ((pts - start) @ direction) / (length * length)
        distance = (pts - start) @ normal
        selected = (u > 0.05) & (u < 0.95) & (np.abs(distance) < 25)
        uu, dd = u[selected], distance[selected]
        if len(uu) < 20:
            raise ValueError("insufficient boundary edge support")
        keep = np.ones(len(uu), dtype=bool)
        for _ in range(3):
            if keep.sum() < 6:
                break
            coef = np.polyfit(uu[keep], dd[keep], 2)
            residual = np.abs(dd - np.polyval(coef, uu))
            keep = residual < max(2.0, 3.0 * np.median(residual[keep]))
        if keep.sum() < 6:
            raise ValueError("edge fit has insufficient support")
        coef = np.polyfit(uu[keep], dd[keep], 2)
        fits.append((start.copy(), end.copy(), length, normal.copy(), coef.copy()))

    def make_curve(index):
        start, end, length, normal, coef = fits[index]
        def curve(t):
            t = np.asarray(t, dtype=float)
            return start + (end - start) * t[:, None] + np.polyval(coef, t)[:, None] * normal
        return curve

    top, right_base, bottom_base, left_base = (make_curve(i) for i in range(4))
    bottom = lambda u: bottom_base(1.0 - np.asarray(u, dtype=float))
    left = lambda v: left_base(1.0 - np.asarray(v, dtype=float))

    corners = np.array([
        0.5 * (top(np.array([0.0]))[0] + left(np.array([0.0]))[0]),
        0.5 * (top(np.array([1.0]))[0] + right_base(np.array([0.0]))[0]),
        0.5 * (right_base(np.array([1.0]))[0] + bottom(np.array([1.0]))[0]),
        0.5 * (bottom(np.array([0.0]))[0] + left(np.array([1.0]))[0]),
    ], dtype=np.float64)
    c00, c10, c11, c01 = corners

    def adjust(curve, corner_start, corner_end):
        point_start = curve(np.array([0.0]))[0]
        point_end = curve(np.array([1.0]))[0]

        def adjusted(t):
            t = np.asarray(t, dtype=float)
            return (curve(t) + (1.0 - t)[:, None] * (corner_start - point_start)
                    + t[:, None] * (corner_end - point_end))

        return adjusted

    top_curve = adjust(top, c00, c10)
    bottom_curve = adjust(bottom, c01, c11)
    left_curve = adjust(left, c00, c01)
    right_curve = adjust(right_base, c10, c11)

    def surface(u, v):
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        point = ((1.0 - v)[:, None] * top_curve(u)
                 + v[:, None] * bottom_curve(u)
                 + (1.0 - u)[:, None] * left_curve(v)
                 + u[:, None] * right_curve(v))
        bilinear = ((1.0 - u) * (1.0 - v))[:, None] * c00
        bilinear = bilinear + (u * (1.0 - v))[:, None] * c10
        bilinear = bilinear + ((1.0 - u) * v)[:, None] * c01
        bilinear = bilinear + (u * v)[:, None] * c11
        return point - bilinear

    target_width = max(np.linalg.norm(c10 - c00), np.linalg.norm(c11 - c01))
    target_height = max(np.linalg.norm(c01 - c00), np.linalg.norm(c11 - c10))
    if min(target_width, target_height) < 20:
        raise ValueError("boundary target is too small")

    return surface, corners, target_width, target_height, quad


def inverse_map(surface, corners, xs, ys, output_width, output_height, padding, iterations=12):
    homography = cv2.getPerspectiveTransform(
        corners.astype(np.float32),
        np.float32([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
    points = np.column_stack((xs, ys)).astype(np.float64)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    uv = (homogeneous @ homography.T)[:, :2]
    uv = uv / (homogeneous @ homography.T)[:, 2:3]
    uv = np.clip(uv, 0.0, 1.0)
    for _ in range(iterations):
        predicted = surface(uv[:, 0], uv[:, 1])
        h = 1e-4
        derivative_u = (surface(uv[:, 0] + h, uv[:, 1]) - predicted) / h
        derivative_v = (surface(uv[:, 0], uv[:, 1] + h) - predicted) / h
        determinant = derivative_u[:, 0] * derivative_v[:, 1] - derivative_u[:, 1] * derivative_v[:, 0]
        safe = np.abs(determinant) > 1e-12
        determinant = np.where(safe, determinant, 1.0)
        delta = points - predicted
        du = (derivative_v[:, 1] * delta[:, 0] - derivative_v[:, 0] * delta[:, 1]) / determinant
        dv = (-derivative_u[:, 1] * delta[:, 0] + derivative_u[:, 0] * delta[:, 1]) / determinant
        du = np.where(safe, du, 0.0)
        dv = np.where(safe, dv, 0.0)
        uv[:, 0] = uv[:, 0] + du
        uv[:, 1] = uv[:, 1] + dv
        uv = np.clip(uv, 0.0, 1.0)
        if max(np.max(np.abs(du)), np.max(np.abs(dv))) < 1e-6:
            break
    output_x = padding + uv[:, 0] * output_width
    output_y = padding + uv[:, 1] * output_height
    return uv, output_x, output_y


def compensate_resampling(image, footprint, amount=0.45, sigma=0.8, clip=10.0):
    """Bounded unsharp compensation with stronger defaults for scan-like output."""
    source = image.astype(np.float32)
    blurred = cv2.GaussianBlur(source, (0, 0), sigma)
    correction = np.clip(amount * (source - blurred), -clip, clip)
    kernel = np.ones((3, 3), np.uint8)
    enhanced = np.clip(source + correction,
                      cv2.erode(image, kernel).astype(np.float32),
                      cv2.dilate(image, kernel).astype(np.float32))
    interior = cv2.erode(footprint, np.ones((9, 9), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    result = image.copy()
    result[interior] = np.rint(enhanced[interior]).astype(np.uint8)
    max_change = int(np.max(np.abs(result.astype(np.int16) - image.astype(np.int16)))) if result.size else 0
    return result, dict(sigma=sigma, amount=amount, clip=clip,
                        max_channel_change=max_change, local_extrema_bounded=True)


def scanify(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    luminance = lab[:, :, 0]
    background = cv2.GaussianBlur(luminance, (0, 0), max(image.shape[:2]) * 0.05)
    ink = np.clip(background - luminance, 0.0, None)
    output_luminance = np.clip(252.0 - 1.25 * ink, 0.0, 255.0).astype(np.uint8)
    blurred = cv2.GaussianBlur(output_luminance, (0, 0), 1.2)
    output_luminance = np.clip(
        output_luminance.astype(np.float32)
        + 0.20 * (output_luminance.astype(np.float32) - blurred.astype(np.float32)),
        0.0, 255.0).astype(np.uint8)
    lab[:, :, 0] = output_luminance
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def execute(source, output, seed=42):
    cv2.setRNGSeed(seed)
    np.random.seed(seed)
    source = Path(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    with Image.open(source) as opened:
        orientation = int(opened.getexif().get(274, 1))
        original = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))[:, :, ::-1].copy()

    report = dict(
        seed=seed,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_dimensions=list(original.shape[:2][::-1]),
        exif_orientation=orientation,
        metric_identifiability="METRIC_UNOBSERVABLE",
        geometry_mode="BOUNDARY_MESH",
        license_manifest="../LICENSE-MANIFEST.json",
        attempted_actions=[],
    )

    mask, boundary_report = visible_paper(original)
    if mask is None:
        report.update(status="UNPROCESSABLE", root_cause="NO_VISIBLE_DOCUMENT_REGION")
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    report["boundary"] = boundary_report

    try:
        surface, corners, target_width, target_height, quad = _contour_and_surface(original, mask)
    except ValueError as error:
        report.update(status="UNPROCESSABLE", root_cause=str(error))
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    scale = 1.0
    padding = 20
    output_width = int(round(target_width * scale))
    output_height = int(round(target_height * scale))
    if min(output_width, output_height) < 20:
        report.update(status="UNPROCESSABLE", root_cause="OUTPUT_TOO_SMALL")
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    eu = 2.0 / target_width
    ev = 2.0 / target_height
    uu, vv = np.meshgrid(
        eu + (1.0 - 2.0 * eu) * (np.arange(output_width) + 0.5) / output_width,
        ev + (1.0 - 2.0 * ev) * (np.arange(output_height) + 0.5) / output_height,
    )
    mapped = surface(uu.ravel(), vv.ravel()).reshape(output_height, output_width, 2)

    # Jacobian and positivity of the forward map.
    h = 1e-4
    uv_points = np.column_stack((uu.ravel(), vv.ravel()))
    derivative_u = (surface(uv_points[:, 0] + h, uv_points[:, 1])
                    - surface(uv_points[:, 0], uv_points[:, 1])) / h
    derivative_v = (surface(uv_points[:, 0], uv_points[:, 1] + h)
                    - surface(uv_points[:, 0], uv_points[:, 1])) / h
    determinant = derivative_u[:, 0] * derivative_v[:, 1] - derivative_u[:, 1] * derivative_v[:, 0]
    jacobian_matrices = np.stack((derivative_u, derivative_v), axis=1).reshape(-1, 2, 2)
    conditions = np.array([np.linalg.cond(matrix) for matrix in jacobian_matrices])
    if not np.all(determinant > 0) or not np.all(np.isfinite(conditions)) or np.max(conditions) > 10:
        report.update(status="UNPROCESSABLE", root_cause="NONPOSITIVE_OR_ILL_CONDITIONED_MAP")
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    canvas = np.full((output_height + 2 * padding, output_width + 2 * padding, 3), 255, np.uint8)
    page = cv2.remap(original, mapped[:, :, 0].astype(np.float32),
                     mapped[:, :, 1].astype(np.float32), cv2.INTER_LANCZOS4,
                     borderMode=cv2.BORDER_REPLICATE)
    canvas[padding:padding + output_height, padding:padding + output_width] = page
    canvas_mask = np.zeros((output_height + 2 * padding, output_width + 2 * padding), np.uint8)
    canvas_mask[padding:padding + output_height, padding:padding + output_width] = 255

    # Inverse map for ink coverage and safety margins.
    ink = original_ink(original)
    ink = np.uint8((ink != 0) & (mask != 0)) * 255
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        report.update(status="UNPROCESSABLE", root_cause="EMPTY_INK")
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    chunk_size = 262144
    all_output_x = []
    all_output_y = []
    component_count, labels = cv2.connectedComponents(ink, connectivity=8)
    total_components = np.bincount(labels[ys, xs], minlength=component_count)
    kept_components = np.zeros(component_count, dtype=np.int64)

    for start in range(0, len(xs), chunk_size):
        stop = start + chunk_size
        chunk_ys = ys[start:stop]
        chunk_xs = xs[start:stop]
        uv, output_x, output_y = inverse_map(
            surface, corners, chunk_xs, chunk_ys, output_width, output_height, padding)
        all_output_x.append(output_x)
        all_output_y.append(output_y)
        inside = ((output_x >= 0) & (output_x <= canvas.shape[1] - 1)
                  & (output_y >= 0) & (output_y <= canvas.shape[0] - 1))
        kept_components += np.bincount(
            labels[chunk_ys[inside], chunk_xs[inside]], minlength=component_count)
    output_x = np.concatenate(all_output_x)
    output_y = np.concatenate(all_output_y)
    inside = ((output_x >= 0) & (output_x <= canvas.shape[1] - 1)
              & (output_y >= 0) & (output_y <= canvas.shape[0] - 1))
    ink_coverage = float(np.mean(inside))
    clipped_components = int(np.count_nonzero((kept_components[1:] > 0)
                                            & (kept_components[1:] < total_components[1:])))
    dropped_components = int(np.count_nonzero((kept_components[1:] == 0)
                                            & (total_components[1:] > 0)))

    content_min = np.array([output_x[inside].min(), output_y[inside].min()])
    content_max = np.array([output_x[inside].max(), output_y[inside].max()])
    margins = dict(
        left=float(content_min[0]),
        top=float(content_min[1]),
        right=float(canvas.shape[1] - 1 - content_max[0]),
        bottom=float(canvas.shape[0] - 1 - content_max[1]),
    )
    min_margin = float(min(margins.values()))

    # Compensation and scan-like finishing.
    compensation_report = None
    enhanced = canvas
    raw_sharpness = footprint_sharpness(canvas, canvas_mask)
    enhanced, compensation_report = compensate_resampling(canvas, canvas_mask)
    if footprint_sharpness(enhanced, canvas_mask) > raw_sharpness:
        canvas = enhanced
    else:
        compensation_report = dict(applied=False, reason="no_sharpness_improvement")
    final = scanify(canvas)

    # OCR is optional; missing models must not break the route.
    ocr = LocalOCR()
    try:
        boxes = ocr(final)
    except Exception:
        boxes = []
    info = summarize(final, boxes) if boxes else {
        "valid_word_count": 0,
        "ocr_confidence": 0.0,
        "text_coverage": 0.0,
        "laplacian_variance": footprint_sharpness(final, canvas_mask),
    }

    source_sharpness = footprint_sharpness(original, mask)
    output_sharpness = footprint_sharpness(final, canvas_mask)
    sharpness_ratio = output_sharpness / max(source_sharpness, 1e-9)

    safety_passed = (ink_coverage >= 0.995 and clipped_components == 0
                     and dropped_components == 0 and min_margin >= 12.0
                     and np.all(determinant > 0))
    safety = dict(
        passed=bool(safety_passed),
        reference_space="pre_warp_original_ink",
        crop_percent={"x": 0.0, "y": 0.0},
        safety_margin_px=margins,
        min_safety_margin_px=min_margin,
        safety_margin_threshold_px=12,
        ink_coverage_retained=ink_coverage,
        ink_orig_count=int(len(xs)),
        ink_kept_orig_count=int(inside.sum()),
        clipped_components_count=clipped_components,
        dropped_components_count=dropped_components,
        det_H=1.0,
        jacobian_min=float(np.min(determinant)),
        jacobian_condition_max=float(np.max(conditions)),
        folding=False,
        violations=[] if safety_passed else ["SAFETY_GATE_FAILED"],
    )

    status = "RECTIFIED_VISUAL_VALID" if safety_passed else "DIAGNOSTIC_ONLY"
    cv2.imwrite(str(output / "boundary_mask.png"), mask)
    cv2.imwrite(str(output / "corrected_mask.png"), canvas_mask)
    image_name = "corrected_candidate.png" if safety_passed else "diagnostic.png"
    cv2.imwrite(str(output / image_name), final)

    report.update(
        status=status,
        output_mode=status,
        geometry_mode="BOUNDARY_MESH",
        boundary=dict(
            quad=quad.tolist(),
            target_width=float(target_width),
            target_height=float(target_height),
            corner_fit_reprojection_error=None,
        ),
        safety=safety,
        resampling_compensation=compensation_report,
        final_metrics={
            "output_dimensions": [final.shape[1], final.shape[0]],
            "aspect_ratio": float(target_width / target_height),
            "ink_coverage_retained": ink_coverage,
            "min_ink_margin_px": min_margin,
            "source_laplacian_variance": source_sharpness,
            "post_warp_laplacian_variance": output_sharpness,
            "sharpness_retention_ratio": sharpness_ratio,
            "raw_resampling_laplacian_variance": raw_sharpness,
            **info,
        },
        rejection_reasons=[] if safety_passed else safety["violations"],
    )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(status, flush=True)
    return report


# Backwards/alias names that other callers or tests may use.
process = execute
run = execute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = execute(args.source, args.output, args.seed)
    print(json.dumps({key: report.get(key) for key in ("status", "final_metrics", "safety")}, indent=2))


if __name__ == "__main__":
    main()
