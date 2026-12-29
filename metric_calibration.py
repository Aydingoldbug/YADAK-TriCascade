"""Estimate a planar metric rectification using orthogonal vanishing directions."""
from itertools import combinations
import numpy as np
import cv2


def _fit(segments, center, scale):
    data = np.asarray(segments, dtype=np.float64)
    if len(data) < 3:
        return None
    normalized = (data - center) / scale
    vectors = normalized[:, 1] - normalized[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    homogeneous = np.concatenate((normalized, np.ones((len(data), 2, 1))), axis=2)
    equations = np.cross(homogeneous[:, 0], homogeneous[:, 1]) / lengths[:, None]
    best = None
    for first, second in combinations(range(len(data)), 2):
        point = np.cross(equations[first], equations[second])
        if abs(point[2]) < 1e-8:
            continue
        point /= point[2]
        distances = np.linalg.norm(point[:2] - normalized.mean(axis=1), axis=1)
        errors = np.degrees(np.arcsin(np.clip(np.abs(equations @ point) / np.maximum(distances, 1e-9), 0, 1)))
        inliers = errors < .45
        score = (int(inliers.sum()), float(-np.sum(errors[inliers])))
        if best is None or score > best[0]:
            best = (score, inliers)
    if best is None or best[0][0] < 3 or best[0][0] / len(data) < .70:
        return None
    inliers = best[1]
    design = equations[inliers] * np.sqrt(lengths[inliers, None])
    _, singular, vectors = np.linalg.svd(design)
    point = vectors[-1]
    if abs(point[2]) < 1e-6 or singular[1] < 1e-9:
        return None
    vp = point[:2] / point[2]
    # Conditioning on the identifiable two-dimensional homogeneous subspace.
    condition = float(singular[0] / singular[1])
    return vp, condition, equations[inliers], lengths[inliers], normalized[inliers]


def _leave_one_out(equations, lengths):
    result = []
    for index in range(len(equations)):
        keep = np.arange(len(equations)) != index
        _, _, vectors = np.linalg.svd(equations[keep] * np.sqrt(lengths[keep, None]), full_matrices=True)
        point = vectors[-1]
        if abs(point[2]) > 1e-7:
            result.append(point[:2] / point[2])
    return result


def calibrate(groups, shape):
    height, width = shape[:2]
    center = np.array([width / 2, height / 2])
    scale = float(max(width, height))
    result = {"status": "METRIC_UNOBSERVABLE", "vanishing_point_condition_number": None,
              "orthogonality_residual_deg": None, "focal_uncertainty_pct": None,
              "relative_vp_distance": None, "focal_length_px": None,
              "principal_point_assumption": "image_center_square_pixels_zero_skew", "rejection_reasons": []}
    def reject(name, measured, threshold):
        result["rejection_reasons"].append({"metric_name": name, "measured_value": measured,
                                            "threshold": threshold, "reason_text": "insufficient or unstable geometric evidence"})
    fits = [_fit(groups[name], center, scale) for name in ("horizontal", "vertical")]
    if any(fit is None for fit in fits):
        for name, fit in zip(("horizontal", "vertical"), fits):
            if fit is None:
                reject("structural_" + name + "_vp_inliers", len(groups[name]), ">=3 independent consistent lines")
        return result, None
    first, second = fits
    horizontal, vertical = first[0], second[0]
    result["vanishing_point_condition_number"] = max(first[1], second[1])
    result["relative_vp_distance"] = float(np.linalg.norm(horizontal - vertical))
    result["vanishing_points_px"] = [(point * scale + center).tolist() for point in (horizontal, vertical)]
    focal_squared = -float(horizontal @ vertical)
    if focal_squared <= 0:
        reject("focal_squared_normalized", focal_squared, ">0")
        return result, None
    focal = np.sqrt(focal_squared)
    result["focal_length_px"] = float(focal * scale)
    samples = [_leave_one_out(fit[2], fit[3]) for fit in fits]
    residuals, focal_samples = [], []
    for h in samples[0]:
        for v in samples[1]:
            squared = -float(h @ v)
            if squared <= 0:
                continue
            focal_samples.append(np.sqrt(squared))
            ray_h, ray_v = np.r_[h, focal], np.r_[v, focal]
            cosine = np.dot(ray_h, ray_v) / (np.linalg.norm(ray_h)*np.linalg.norm(ray_v))
            residuals.append(abs(np.degrees(np.arcsin(np.clip(cosine, -1, 1)))))
    expected = len(first[2]) * len(second[2])
    if len(focal_samples) < expected:
        reject("valid_focal_jackknife_samples", len(focal_samples), expected)
        return result, None
    result["focal_uncertainty_pct"] = float(100 * np.max(np.abs(np.asarray(focal_samples)-focal)) / focal)
    result["orthogonality_residual_deg"] = float(np.max(residuals))
    for name, threshold, comparison in (("vanishing_point_condition_number", 10, lambda a,b:a<b),
                                       ("orthogonality_residual_deg", 1.5, lambda a,b:a<b),
                                       ("focal_uncertainty_pct", 20, lambda a,b:a<b),
                                       ("relative_vp_distance", .5, lambda a,b:a>b)):
        if not comparison(result[name], threshold):
            reject(name, result[name], (">" if name == "relative_vp_distance" else "<") + str(threshold))
    if result["rejection_reasons"]:
        return result, None
    ray_h, ray_v = np.r_[horizontal, focal], np.r_[vertical, focal]
    ray_h /= np.linalg.norm(ray_h)
    ray_v -= ray_h * (ray_h @ ray_v)
    ray_v /= np.linalg.norm(ray_v)
    # Choose screen-right and screen-down directions.
    if ray_h[0] < 0:
        ray_h *= -1
    if ray_v[1] < 0:
        ray_v *= -1
    normal = np.cross(ray_h, ray_v)
    intrinsics = np.array([[focal*scale, 0, center[0]], [0, focal*scale, center[1]], [0, 0, 1]])
    transform = np.stack((ray_h, ray_v, normal)) @ np.linalg.inv(intrinsics)
    result["status"] = "METRIC_VALID"
    return result, transform


def render_metric(image, corners, transform):
    height, width = image.shape[:2]
    def project(points, matrix):
        points = np.asarray(points, np.float64)
        mapped = np.column_stack((points, np.ones(len(points)))) @ matrix.T
        if np.any(mapped[:, 2] <= 1e-9):
            raise ValueError("projective horizon intersects source")
        return mapped[:, :2] / mapped[:, 2, None]
    corners = np.asarray(corners, np.float64)
    projected = project(corners, transform)
    horizontal = (np.linalg.norm(projected[1]-projected[0]) + np.linalg.norm(projected[2]-projected[3])) / 2
    vertical = (np.linalg.norm(projected[3]-projected[0]) + np.linalg.norm(projected[2]-projected[1])) / 2
    if min(horizontal, vertical) <= 1e-9:
        raise ValueError("degenerate document extent")
    ratio = float(horizontal/vertical)
    scale = max(np.linalg.norm(corners[1]-corners[0]), np.linalg.norm(corners[2]-corners[3])) / horizontal
    matrix = np.diag([scale, scale, 1.]) @ transform
    frame = [[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]]
    mapped = project(frame, matrix)
    minimum = np.floor(mapped.min(axis=0))
    size = np.ceil(mapped.max(axis=0)-minimum).astype(int)+25
    if np.prod(size.astype(float)) > 4 * width * height:
        raise ValueError("rectified canvas area exceeds 4x source")
    matrix = np.array([[1, 0, 12-minimum[0]], [0, 1, 12-minimum[1]], [0, 0, 1.]]) @ matrix
    output = cv2.warpPerspective(image, matrix, tuple(size), borderValue=(255,255,255))
    return output, matrix, ratio
