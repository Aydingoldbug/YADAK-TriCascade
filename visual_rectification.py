"""Evidence-based visual rectification without claiming physical aspect ratio."""
import cv2
import numpy as np


def text_segments(boxes, shape):
    height, width = shape[:2]
    rows = []
    for text, confidence, polygon in boxes:
        if confidence <= .6 or len(polygon) != 4:
            continue
        segment = np.array([(polygon[0]+polygon[3])/2, (polygon[1]+polygon[2])/2], float)
        delta = segment[1]-segment[0]
        if abs(delta[0]) < max(25, .06*width) or abs(delta[1]) > .36*abs(delta[0]):
            continue
        if delta[0] < 0:
            segment = segment[::-1]
        rows.append(segment)
    independent = []
    for segment in sorted(rows, key=lambda item: -np.linalg.norm(item[1]-item[0])):
        if any(abs(segment.mean(axis=0)[1]-other.mean(axis=0)[1]) < max(4, height*.008) for other in independent):
            continue
        independent.append(segment)
    return sorted(independent, key=lambda item: item.mean(axis=0)[1])


def angles(segments):
    delta = np.asarray(segments)[:, 1]-np.asarray(segments)[:, 0]
    return (np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))+90)%180-90


def row_metrics(segments):
    if len(segments) < 4:
        return {"row_count": len(segments), "row_angle_median": None, "row_angle_std": None, "row_consensus_fraction": 0.0}
    values = angles(segments)
    inliers = np.abs(values) < 2.0
    return {"row_count": len(values), "row_angle_median": float(np.median(np.abs(values))),
            "row_angle_std": float(np.std(values[inliers])) if inliers.any() else None,
            "row_consensus_fraction": float(inliers.mean()), "all_row_angle_std": float(np.std(values))}


def map_segments(segments, matrix):
    return cv2.perspectiveTransform(np.asarray(segments, np.float64).reshape(-1, 1, 2), matrix).reshape(-1, 2, 2)


def fit_candidates(segments, shape):
    """Fit alternating rows; reserve the other rows for geometric validation."""
    if len(segments) < 6:
        return []
    height, width = shape[:2]
    center = np.array([width/2, height/2])
    scale = float(max(width, height))
    train, validation = segments[::2], segments[1::2]
    if np.ptp(np.asarray(train).mean(axis=1)[:, 1]) < .12*height:
        return []
    normalization = np.array([[1/scale, 0, -center[0]/scale], [0, 1/scale, -center[1]/scale], [0, 0, 1.]])
    normalized = map_segments(train, normalization)
    delta = normalized[:, 1]-normalized[:, 0]
    slopes = delta[:, 1]/delta[:, 0]
    intercepts = normalized[:, 0, 1]-slopes*normalized[:, 0, 0]
    roll = float(np.median(angles(train)))
    rotation = np.vstack((cv2.getRotationMatrix2D(tuple(center), roll, 1.0), [0, 0, 1]))
    candidates = [("ocr_roll", rotation)]
    pairs = []
    for first in range(len(train)):
        for second in range(first+1, len(train)):
            diff = intercepts[second]-intercepts[first]
            if abs(diff) > .06:
                coeff = (slopes[second]-slopes[first])/diff
                pairs.append((float(slopes[first]-coeff*intercepts[first]), float(coeff)))
    if pairs:
        def score(pair):
            offset, coeff = pair
            residuals = np.abs(np.degrees(np.arctan(slopes-offset-coeff*intercepts)))
            return (int(np.sum(residuals < .5)), -float(np.median(residuals)))
        offset, coeff = max(pairs, key=score)
        if score((offset, coeff))[0] >= max(3, .7*len(train)) and abs(coeff) <= .6:
            transform = np.array([[1, 0, 0], [-offset, 1, 0], [coeff, 0, 1.]])
            candidates.append(("ocr_horizontal_projective", np.linalg.inv(normalization)@transform@normalization))
    result = []
    for method, matrix in candidates:
        before = row_metrics(validation) if len(validation)>=4 else row_metrics(segments)
        after = row_metrics(map_segments(validation, matrix)) if len(validation)>=4 else row_metrics(map_segments(segments,matrix))
        # At least four independent held-out rows are needed for certification.
        result.append((method, matrix, {"fit_rows": len(train), "validation_rows": len(validation), "before": before, "after": after}))
    return result


def render_full(image, matrix):
    height, width = image.shape[:2]
    frame = np.array([[0,0], [width-1,0], [width-1,height-1], [0,height-1]], float)
    if np.min(np.column_stack((frame,np.ones(4)))@matrix[2]) <= 1e-8:
        raise ValueError("source intersects projective horizon")
    mapped = cv2.perspectiveTransform(frame.reshape(-1,1,2), matrix).reshape(-1,2)
    minimum = np.floor(mapped.min(axis=0))
    size = np.ceil(mapped.max(axis=0)-minimum).astype(int)+29
    if np.prod(size.astype(float)) > 4*width*height:
        raise ValueError("output area ratio > 4")
    matrix = np.array([[1,0,14-minimum[0]], [0,1,14-minimum[1]], [0,0,1.]])@matrix
    return cv2.warpPerspective(image,matrix,tuple(size),borderValue=(255,255,255)), matrix
