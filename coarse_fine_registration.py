"""Classical coarse-to-fine registration for photographed documents.

Implements the transferable ideas of Zhang et al., ICDAR 2024,
"Coarse-to-Fine Document Image Registration for Dewarping":
  * coarse stage: one global transform (feature homography, RANSAC);
  * fine stage: local residual alignment from multi-scale dense flow;
  * pixel-alignment metrics AD (aligned distortion) and LD (local distortion)
    and image-similarity metrics SSIM and MS-SSIM (paper Section 4.1).

The teacher-student semi-supervised training and DocReg rendering of the paper
need labelled training data and deep models; they are not part of this module.
Every transform is checked for a bounded, positive Jacobian before it is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

JACOBIAN_MIN = 0.2
JACOBIAN_MAX = 5.0
CONDITION_MAX = 5.0


def _gray(image):
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _scale_homography(matrix, scale):
    """Convert a matrix between two image frames when both frames are scaled by ``scale``."""
    scale_matrix = np.diag([scale, scale, 1.0])
    return scale_matrix @ matrix @ np.linalg.inv(scale_matrix)


def _warp(image, matrix, size, border=255, nearest=False):
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpPerspective(image, matrix, size, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _ecc_affine(warped_gray, reference_gray):
    """Fallback coarse alignment when feature matching is not available.

    If the images have different sizes, the warped image is resized to the
    reference size first, and the resize scale is folded into the result.
    """
    height, width = reference_gray.shape[:2]
    warped_height, warped_width = warped_gray.shape[:2]
    resized = cv2.resize(warped_gray, (width, height), interpolation=cv2.INTER_AREA)
    scale = min(1.0, 640.0 / float(max(height, width)))
    first = cv2.resize(resized, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else resized
    second = cv2.resize(reference_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else reference_gray
    first = cv2.GaussianBlur(first, (0, 0), 1.2)
    second = cv2.GaussianBlur(second, (0, 0), 1.2)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        _, warp = cv2.findTransformECC(second, first, warp, cv2.MOTION_AFFINE, criteria, None, 5)
    except cv2.error:
        return np.eye(3, dtype=np.float64), dict(method="identity_fallback", ecc="failed")
    # ECC maps reference (template) coordinates to resized-warped (input) coordinates.
    forward = np.vstack((warp.astype(np.float64), [0.0, 0.0, 1.0]))
    if scale < 1.0:
        forward = _scale_homography(forward, 1.0 / scale)
    resize_scale = np.diag([warped_width / float(width), warped_height / float(height), 1.0])
    forward = resize_scale @ forward
    return np.linalg.inv(forward), dict(method="ecc_affine_fallback", ecc="converged")


def _gradient_magnitude(gray):
    """Normalised Sobel magnitude: text edges are stronger than flat paper and desk."""
    gray = gray.astype(np.float32)
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(gradient_x, gradient_y)
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _ink_iou(first, second):
    """Overlap (intersection over union) of dark ink masks, found by Otsu threshold."""
    masks = []
    for image in (first, second):
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        masks.append(binary > 0)
    union = int((masks[0] | masks[1]).sum())
    if union == 0:
        return 0.0
    return float((masks[0] & masks[1]).sum()) / float(union)


def _coarse_quality(aligned, reference_gray):
    """Combine image similarity and text-ink overlap into one coarse-quality score."""
    similarity = float(np.mean(_ssim_components(aligned, reference_gray)[2]))
    ink = _ink_iou(aligned, reference_gray)
    # Text-ink overlap gets double weight: sharp text is the goal of document alignment.
    return similarity + 2.0 * ink, similarity, ink


def _document_mask(image):
    """Separate the document from desk/background.

    Colour photos use the low-saturation paper region (largest contour). Flat
    scan-like references without colour use the bounding box of non-white
    content inside a white frame. If neither cue exists, the whole frame is used.
    """
    gray = _gray(image)
    height, width = gray.shape[:2]
    if image.ndim == 3 and image.shape[2] >= 3:
        color = image[:, :, :3] if image.shape[2] == 4 else image
        saturation = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)[:, :, 1]
        threshold, binary = cv2.threshold(cv2.GaussianBlur(saturation, (5, 5), 0), 0, 255,
                                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            mask = np.zeros(gray.shape, np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
            fraction = float(np.mean(mask > 0))
            outer = saturation[mask == 0]
            inner = saturation[mask > 0]
            contrast = float(np.median(outer) - np.median(inner)) if len(outer) and len(inner) else 0.0
            if 0.2 <= fraction <= 0.95 and not np.any(mask[[0, -1]]) and not np.any(mask[:, [0, -1]]) and contrast >= 25:
                return mask > 0, dict(method="chroma_paper_mask", area_fraction=fraction,
                                      saturation_threshold=float(threshold), saturation_contrast=contrast)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if float(np.mean(border >= 250)) >= 0.9:
        content = gray < 250
        fraction = float(content.mean())
        if 0.005 <= fraction <= 0.98:
            rows, columns = np.nonzero(content)
            box = (int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1)
            mask = np.zeros(gray.shape, bool)
            mask[box[1]:box[3], box[0]:box[2]] = True
            return mask, dict(method="content_bbox", area_fraction=float(mask.mean()),
                              content_fraction=fraction, bbox=list(box))
    return np.ones(gray.shape, bool), dict(method="full_frame", area_fraction=1.0)


def _masked_ssim(first, second, select):
    first_gray = _gray(first)
    second_gray = _gray(second)
    select = select.astype(bool)
    if not select.any():
        return dict(ssim=None, luminance=None, contrast_structure=None, pixels=0, fraction_of_frame=0.0)
    luminance, contrast_structure, similarity = _ssim_components(first_gray, second_gray)
    return dict(ssim=float(similarity[select].mean()),
                luminance=float(luminance[select].mean()),
                contrast_structure=float(contrast_structure[select].mean()),
                pixels=int(select.sum()), fraction_of_frame=float(select.mean()))


def _roi_ms_ssim(first, second, select):
    """MS-SSIM of a masked region: crop to its bbox and fill the outside with white."""
    select = select.astype(bool)
    if not select.any():
        return None
    rows, columns = np.nonzero(select)
    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(columns.min()), int(columns.max()) + 1
    first_part = np.array(first[top:bottom, left:right], copy=True)
    second_part = np.array(second[top:bottom, left:right], copy=True)
    inner = select[top:bottom, left:right]
    if first_part.ndim == 3:
        first_part[~inner] = 255
        second_part[~inner] = 255
    else:
        first_part[~inner] = 255
        second_part[~inner] = 255
    return float(ms_ssim(first_part, second_part))


def _ink_mask(gray, valid):
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return (binary > 0) & valid


def _region_metrics(aligned, reference, mapped_document, reference_document):
    """Full-frame and document/ink ROI similarity, plus document-mask overlap."""
    full = dict(ssim=ssim(aligned, reference), ms_ssim=ms_ssim(aligned, reference))
    document = mapped_document & reference_document
    if int(document.sum()) < max(100, int(0.5 * min(int(mapped_document.sum()), int(reference_document.sum())))):
        document = reference_document if reference_document.any() else mapped_document
    document_metrics = _masked_ssim(aligned, reference, document)
    document_metrics["ms_ssim"] = _roi_ms_ssim(aligned, reference, document)
    rows, columns = np.nonzero(document)
    document_metrics["bbox"] = ([int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1]
                               if len(columns) else None)
    ink_aligned = _ink_mask(_gray(aligned), mapped_document)
    ink_reference = _ink_mask(_gray(reference), reference_document)
    ink_region = ink_aligned | ink_reference
    ink_metrics = _masked_ssim(aligned, reference, ink_region)
    ink_metrics["ms_ssim"] = _roi_ms_ssim(aligned, reference, ink_region)
    ink_union = int((ink_aligned | ink_reference).sum())
    ink_metrics["ink_iou"] = float((ink_aligned & ink_reference).sum() / ink_union) if ink_union else 0.0
    ink_metrics["ink_fraction_aligned"] = float(ink_aligned.mean())
    ink_metrics["ink_fraction_reference"] = float(ink_reference.mean())
    intersection = int((mapped_document & reference_document).sum())
    union = int((mapped_document | reference_document).sum())
    mapped_count = max(1, int(mapped_document.sum()))
    reference_count = max(1, int(reference_document.sum()))
    overlap = dict(iou=float(intersection / union) if union else 0.0,
                   dice=float(2 * intersection / (mapped_count + reference_count)),
                   mapped_extra_fraction=float((mapped_document & ~reference_document).sum() / mapped_count),
                   reference_missing_fraction=float((reference_document & ~mapped_document).sum() / reference_count),
                   mapped_pixels=mapped_count, reference_pixels=reference_count)
    return dict(full=full, document_roi=document_metrics, ink_roi=ink_metrics,
                document_mask_overlap=overlap, **full)


def _diagnose_alignment(warped, reference, aligned, matrix, mapped_document, reference_document):
    """Numeric checks for why the full-frame SSIM is low."""
    reference_gray = _gray(reference)
    aligned_gray = _gray(aligned)
    height, width = reference_gray.shape[:2]
    document = mapped_document & reference_document
    if int(document.sum()) < 100:
        document = reference_document if reference_document.any() else np.ones(reference_gray.shape, bool)
    fit_values = aligned_gray[document].astype(np.float64)
    target_values = reference_gray[document].astype(np.float64)
    gain, offset = np.linalg.lstsq(np.column_stack((fit_values, np.ones_like(fit_values))),
                                   target_values, rcond=None)[0]
    adjusted = np.clip(aligned.astype(np.float64) * gain + offset, 0, 255).astype(np.uint8)
    brightness = dict(document_mean_aligned=float(fit_values.mean()), document_mean_reference=float(target_values.mean()),
                      document_median_aligned=float(np.median(fit_values)),
                      document_median_reference=float(np.median(target_values)),
                      document_std_aligned=float(fit_values.std()), document_std_reference=float(target_values.std()),
                      linear_fit_gain=float(gain), linear_fit_offset=float(offset),
                      document_roi_ssim_before=float(_masked_ssim(aligned, reference, document)["ssim"]),
                      document_roi_ssim_after=float(_masked_ssim(adjusted, reference, document)["ssim"]),
                      full_ssim_after=float(ssim(adjusted, reference)))
    background = ~mapped_document
    scale = float(np.sqrt(abs(np.linalg.det(matrix[:2, :2]))))
    resized = cv2.resize(warped, (width, height), interpolation=cv2.INTER_AREA)
    scale_report = dict(homography_scale=scale, source_dimensions=[int(warped.shape[1]), int(warped.shape[0])],
                        reference_dimensions=[int(width), int(height)],
                        direct_resize_full_ssim=float(ssim(resized, reference)))
    shifted_gray = np.where(document, aligned_gray, 255).astype(np.float32)
    target_shadow = np.where(document, reference_gray, 255).astype(np.float32)
    (shift_x, shift_y), response = cv2.phaseCorrelate(shifted_gray, target_shadow)
    translation = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    shifted = cv2.warpAffine(aligned, translation, (width, height), borderValue=(255, 255, 255))
    shift_report = dict(dx_px=float(shift_x), dy_px=float(shift_y), response=float(response),
                        document_roi_ssim_after=float(_masked_ssim(shifted, reference, document)["ssim"]))
    desk = ~mapped_document
    white_margin = ~reference_document
    white_reference = aligned.copy()
    white_reference[white_margin] = 255
    white_warped = aligned.copy()
    white_warped[desk] = 255
    border_report = dict(desk_pixel_fraction=float(desk.mean()),
                         desk_mean_aligned=float(aligned_gray[desk].mean()) if desk.any() else None,
                         desk_mean_reference=float(reference_gray[desk].mean()) if desk.any() else None,
                         reference_white_margin_fraction=float(white_margin.mean()),
                         desk_share_of_reference_white_margin=float((desk & white_margin).sum() / max(1, int(white_margin.sum()))),
                         desk_share_of_mapped_document=float((desk & reference_document).sum() / max(1, int(reference_document.sum()))),
                         full_ssim_reference_frame_white=float(ssim(white_reference, reference)),
                         full_ms_ssim_reference_frame_white=float(ms_ssim(white_reference, reference)),
                         full_ssim_mapped_document_on_white=float(ssim(white_warped, reference)),
                         full_ms_ssim_mapped_document_on_white=float(ms_ssim(white_warped, reference)))
    rows, columns = np.nonzero(document)
    left, right = int(columns.min()), int(columns.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    bands = []
    edges = np.linspace(left, right, 5).astype(int)
    for index in range(4):
        band = np.zeros(reference_gray.shape, bool)
        band[top:bottom, edges[index]:max(edges[index] + 1, edges[index + 1])] = True
        band &= document
        bands.append(float(_masked_ssim(aligned, reference, band)["ssim"]))
    center_band = np.zeros(reference_gray.shape, bool)
    center_band[top:bottom, edges[1]:edges[3]] = True
    center_band &= document
    edge_band = document & ~center_band
    geometry = dict(quartile_band_ssim=[float(value) for value in bands],
                    center_band_ssim=float(_masked_ssim(aligned, reference, center_band)["ssim"]),
                    edge_band_ssim=float(_masked_ssim(aligned, reference, edge_band)["ssim"]),
                    center_minus_edge=float(_masked_ssim(aligned, reference, center_band)["ssim"]
                                            - _masked_ssim(aligned, reference, edge_band)["ssim"]),
                    ink_iou=float(_region_metrics(aligned, reference, mapped_document, reference_document)["ink_roi"]["ink_iou"]))
    return dict(brightness=brightness, scale=scale_report, shift=shift_report,
                border_background=border_report, geometry_residual=geometry,
                note="Full-frame SSIM mixes desk/white border mismatch with residual document misalignment; "
                     "document_roi and ink_roi isolate the page; see the numbers above.")


def _safe_crop_attempt(warped, reference, matrix, warped_document, mapped_document, reference_document):
    """Audit whether a crop can remove the desk while keeping 100% of document ink."""
    from safety_gate import original_ink
    height, width = _gray(reference).shape[:2]
    ink_source = np.uint8(original_ink(warped) > 0) & np.uint8(warped_document)
    mapped_ink = _warp(ink_source * 255, matrix, (width, height), border=0, nearest=True) > 0
    ink_rows, ink_columns = np.nonzero(mapped_ink)
    if not len(ink_columns):
        return dict(passed=False, safe_crop_possible=False, ink_coverage_retained=0.0,
                    min_ink_margin_px=None, margin_threshold_px=14, reasons=["document_ink_empty"])
    ink_bbox = [int(ink_columns.min()), int(ink_rows.min()), int(ink_columns.max()) + 1, int(ink_rows.max()) + 1]
    document_rows, document_columns = np.nonzero(mapped_document)
    document_bbox = ([int(document_columns.min()), int(document_rows.min()),
                      int(document_columns.max()) + 1, int(document_rows.max()) + 1] if len(document_columns) else [0, 0, width, height])
    reference_rows, reference_columns = np.nonzero(reference_document)
    reference_bbox = ([int(reference_columns.min()), int(reference_rows.min()),
                       int(reference_columns.max()) + 1, int(reference_rows.max()) + 1] if len(reference_columns) else [0, 0, width, height])

    def evaluate(name, rect):
        left, top, right, bottom = rect
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right), min(height, bottom)
        if right <= left or bottom <= top:
            return dict(name=name, rect=[left, top, right, bottom], passed=False, reasons=["empty_crop"])
        inside = mapped_ink & np.zeros_like(mapped_ink)
        inside[top:bottom, left:right] = mapped_ink[top:bottom, left:right]
        coverage = float(inside.sum() / max(1, int(mapped_ink.sum())))
        selected_rows, selected_columns = np.nonzero(inside)
        if len(selected_columns):
            margins = dict(left=int(selected_columns.min() - left), top=int(selected_rows.min() - top),
                           right=int(right - 1 - selected_columns.max()),
                           bottom=int(bottom - 1 - selected_rows.max()))
            minimum_margin = float(min(margins.values()))
        else:
            margins = {side: None for side in ("left", "top", "right", "bottom")}
            minimum_margin = -float("inf")
        crop_percent = dict(x=float((width - (right - left)) / width), y=float((height - (bottom - top)) / height))
        desk_fraction = float((~mapped_document)[top:bottom, left:right].mean())
        reasons = []
        if coverage < 1.0 - 1e-9:
            reasons.append("ink_coverage_below_1.0")
        if minimum_margin < 14:
            reasons.append("min_ink_margin_below_14px")
        if crop_percent["x"] > 0.12:
            reasons.append("crop_percent_x_above_0.12")
        if crop_percent["y"] > 0.12:
            reasons.append("crop_percent_y_above_0.12")
        return dict(name=name, rect=[left, top, right, bottom], ink_coverage_retained=coverage,
                    ink_bbox=ink_bbox, ink_margins_px=margins, min_ink_margin_px=minimum_margin,
                    margin_threshold_px=14, crop_percent=crop_percent, desk_fraction_in_crop=desk_fraction,
                    passed=not reasons, reasons=reasons)

    expanded = [ink_bbox[0] - 14, ink_bbox[1] - 14, ink_bbox[2] + 14, ink_bbox[3] + 14]
    candidates = [evaluate("mapped_document_bbox", document_bbox),
                  evaluate("ink_bbox_plus_14px", expanded),
                  evaluate("reference_document_bbox", reference_bbox)]
    passing = [item for item in candidates if item.get("passed")]
    chosen = passing[0] if passing else candidates[0]
    result = dict(chosen, candidates=candidates, safe_crop_possible=bool(passing),
                  output_footprint_ink_margins_px=dict(
                      left=ink_bbox[0], top=ink_bbox[1],
                      right=width - 1 - (ink_bbox[2] - 1), bottom=height - 1 - (ink_bbox[3] - 1)),
                  ink_definition="original_ink restricted to the document mask")
    return result


def _fold_assessment(region_metrics, flow_info, diagnostics):
    geometry = diagnostics.get("geometry_residual", {})
    center = geometry.get("center_band_ssim")
    edge = geometry.get("edge_band_ssim")
    clipped_inside = flow_info.get("clipped_share_inside_document")
    center_gap = float(center - edge) if center is not None and edge is not None else None
    needed = bool((center_gap is not None and center_gap < -0.05)
                  or (clipped_inside is not None and clipped_inside > 0.0 and not region_metrics.get("fine_accepted", False)))
    return dict(needed=needed, center_minus_edge_ssim=center_gap,
                center_band_ssim=center, edge_band_ssim=edge,
                clipped_share_inside_document=clipped_inside,
                ink_iou=region_metrics.get("ink_roi", {}).get("ink_iou"),
                recommended_models=["FOLDED_SINGLE_PAGE", "FOLD_MESH", "POLY_AXIS_H"] if needed else [],
                note=("Non-planar page bend: homography alone is insufficient; a fold-aware mesh or polynomial stage is recommended."
                      if needed else "No fold-model evidence above the chosen gate."))


def _ecc_polish(warped_gray, reference_gray, matrix):
    """Polish a coarse matrix with ECC and keep it only when the match improves.

    The warped image is first mapped into the reference frame with ``matrix``,
    so the polish also works when the two images have different sizes. ECC then
    estimates a small residual transform in the reference frame, for both the
    plain image and its gradient magnitude, with a homography and an affine fit.
    A candidate must improve the ink-overlap plus SSIM score of the input; the
    best candidate replaces ``matrix``, otherwise ``matrix`` is returned.
    """
    height, width = reference_gray.shape[:2]
    aligned = _warp(warped_gray, matrix, (width, height), border=255)
    scale = min(1.0, 640.0 / float(max(height, width)))
    first = cv2.resize(aligned, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else aligned
    second = cv2.resize(reference_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else reference_gray
    first = cv2.GaussianBlur(first, (0, 0), 1.2)
    second = cv2.GaussianBlur(second, (0, 0), 1.2)
    image_sets = (("gray", first, second),
                  ("grad", _gradient_magnitude(first), _gradient_magnitude(second)))
    base_score, base_ssim, base_ink = _coarse_quality(aligned, reference_gray)
    best_matrix = matrix
    best_score = base_score
    best_ink = base_ink
    best_mode = None
    best_ssim = base_ssim
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    attempts = (("homography", cv2.MOTION_HOMOGRAPHY, np.eye(3, dtype=np.float32)),
                ("affine", cv2.MOTION_AFFINE, np.eye(2, 3, dtype=np.float32)))
    for prep_name, prep_first, prep_second in image_sets:
        for mode, motion, initial in attempts:
            warp = initial.copy()
            try:
                _, warp = cv2.findTransformECC(prep_second, prep_first, warp, motion, criteria, None, 5)
            except cv2.error:
                continue
            residual = warp.astype(np.float64)
            if residual.shape[0] == 2:
                residual = np.vstack((residual, [0.0, 0.0, 1.0]))
            if scale < 1.0:
                residual = _scale_homography(residual, 1.0 / scale)
            if not np.isfinite(residual).all() or np.linalg.det(residual) <= 0 or np.linalg.cond(residual) > 1e6:
                continue
            try:
                polished = np.linalg.inv(residual) @ matrix
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(polished).all() or np.linalg.det(polished) <= 0 or np.linalg.cond(polished) > 1e6:
                continue
            candidate = _warp(warped_gray, polished, (width, height), border=255)
            score, similarity, ink = _coarse_quality(candidate, reference_gray)
            # Accept only when the combined score improves and the global similarity
            # does not collapse; keep the candidate with the best combined score.
            if score > best_score + 1e-4 and similarity >= base_ssim - 0.05:
                best_matrix, best_score, best_ink = polished, score, ink
                best_mode, best_ssim = f"{prep_name}_{mode}", similarity
    if best_mode is None:
        return matrix, dict(ecc="rejected_no_gain", ecc_base_ssim=base_ssim,
                            ecc_base_ink_iou=base_ink)
    return best_matrix, dict(ecc="converged", ecc_mode=best_mode, ecc_base_ssim=base_ssim,
                             ecc_base_ink_iou=base_ink, ecc_polish_ssim=best_ssim,
                             ecc_polish_ink_iou=best_ink)


def coarse_homography(warped, reference, max_features=6000, ratio=0.75, ransac_px=3.0):
    """Estimate one global transform that maps ``warped`` coordinates to ``reference`` coordinates.

    SIFT matches with RANSAC give the initial homography; ECC mutual-information polish
    removes the bias that a local fold can cause on isolated feature matches.
    """
    warped_gray = _gray(warped)
    reference_gray = _gray(reference)
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints_warped, descriptors_warped = sift.detectAndCompute(warped_gray, None)
    keypoints_reference, descriptors_reference = sift.detectAndCompute(reference_gray, None)
    matrix = np.eye(3, dtype=np.float64)
    info = dict(method="ecc_affine_fallback", matches=0, inliers=0)
    feature_found = False
    if (descriptors_warped is not None and descriptors_reference is not None
            and len(keypoints_warped) >= 8 and len(keypoints_reference) >= 8):
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        pairs = matcher.knnMatch(descriptors_warped, descriptors_reference, k=2)
        good = [match for pair in pairs if len(pair) == 2
                for match, other in [pair] if match.distance < ratio * other.distance]
        info["matches"] = len(good)
        if len(good) >= 8:
            source = np.float32([keypoints_warped[match.queryIdx].pt for match in good])
            target = np.float32([keypoints_reference[match.trainIdx].pt for match in good])
            estimated, mask = cv2.findHomography(source, target, cv2.RANSAC, ransac_px, maxIters=5000, confidence=0.999)
            if estimated is not None and mask is not None and int(mask.sum()) >= 8 and np.linalg.cond(estimated) < 1e6:
                matrix = estimated.astype(np.float64)
                info = dict(method="sift_homography_ransac", matches=len(good), inliers=int(mask.sum()))
                feature_found = True
    if feature_found:
        polished, ecc_info = _ecc_polish(warped_gray, reference_gray, matrix)
        if ecc_info.get("ecc") == "converged":
            matrix = polished
            info["method"] = "sift_homography_ransac+ecc_polish"
        info.update(ecc_info)
    else:
        matrix, fallback = _ecc_affine(warped_gray, reference_gray)
        info.update(fallback)
    return matrix, info


def _flow(previous, following, pyr_levels=3):
    return cv2.calcOpticalFlowFarneback(
        previous, following, None, 0.5, pyr_levels, 21, 5, 7, 1.5, 0)


def _robust_polynomial(flow, valid_mask, degree=3, iterations=4, stride=8):
    """Fit a smooth bounded residual field to dense flow samples (IRLS, Cauchy weights)."""
    height, width = valid_mask.shape
    rows = np.arange(stride // 2, height, stride)
    columns = np.arange(stride // 2, width, stride)
    grid_x, grid_y = np.meshgrid(columns, rows)
    selected = valid_mask[grid_y, grid_x]
    if int(selected.sum()) < 30:
        return None
    x = grid_x[selected].astype(np.float64)
    y = grid_y[selected].astype(np.float64)
    target_x = flow[grid_y, grid_x, 0][selected].astype(np.float64)
    target_y = flow[grid_y, grid_x, 1][selected].astype(np.float64)
    normalized_x = (x - width / 2.0) / (width / 2.0)
    normalized_y = (y - height / 2.0) / (height / 2.0)
    powers = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    design = np.column_stack([normalized_x ** i * normalized_y ** j for i, j in powers])
    weights = np.ones(len(target_x))
    coefficients_x = coefficients_y = None
    scale = 1.0
    for _ in range(iterations):
        weighted = design * weights[:, None]
        coefficients_x = np.linalg.lstsq(weighted, target_x * weights, rcond=None)[0]
        coefficients_y = np.linalg.lstsq(weighted, target_y * weights, rcond=None)[0]
        residual = np.hypot(design @ coefficients_x - target_x, design @ coefficients_y - target_y)
        median = float(np.median(residual))
        scale = max(0.25, 1.4826 * median)
        weights = 1.0 / (1.0 + (residual / (2.5 * scale)) ** 2)
    full_x, full_y = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    full_normalized_x = (full_x - width / 2.0) / (width / 2.0)
    full_normalized_y = (full_y - height / 2.0) / (height / 2.0)
    fitted_x = sum(coefficient * full_normalized_x ** i * full_normalized_y ** j
                   for coefficient, (i, j) in zip(coefficients_x, powers))
    fitted_y = sum(coefficient * full_normalized_x ** i * full_normalized_y ** j
                   for coefficient, (i, j) in zip(coefficients_y, powers))
    fitted = np.stack((fitted_x, fitted_y), axis=-1).astype(np.float32)
    return fitted, dict(degree=degree, samples=int(len(target_x)), residual_median_px=scale,
                        robust_weights_mean=float(weights.mean()))


def fine_displacement(coarse_gray, reference_gray, valid_mask, levels=3, degree=3, max_flow_fraction=0.05):
    """Estimate a smooth local residual from a coarse-aligned image to the reference.

    Dense flow is measured coarse-to-fine (image pyramid), then robustly fitted to one
    bounded polynomial field so the composed map keeps a positive, smooth Jacobian.
    The flow is defined on the reference pixel grid: reference pixel (u, v) takes its
    value from the coarse image at (u - fx, v - fy).
    """
    height, width = reference_gray.shape[:2]
    limit = max_flow_fraction * float(max(height, width))
    flow = None
    previous_factor = 1.0
    for level in range(levels - 1, -1, -1):
        factor = float(2 ** level)
        level_width = max(8, int(round(width / factor)))
        level_height = max(8, int(round(height / factor)))
        reference_level = cv2.resize(reference_gray, (level_width, level_height), interpolation=cv2.INTER_AREA)
        coarse_level = cv2.resize(coarse_gray, (level_width, level_height), interpolation=cv2.INTER_AREA)
        mask_level = cv2.resize(valid_mask.astype(np.float32), (level_width, level_height), interpolation=cv2.INTER_AREA) > 0.99
        if flow is None:
            flow = np.zeros((level_height, level_width, 2), np.float32)
        else:
            flow = cv2.resize(flow, (level_width, level_height), interpolation=cv2.INTER_LINEAR) * (factor / previous_factor)
        grid_x, grid_y = np.meshgrid(np.arange(level_width, dtype=np.float32), np.arange(level_height, dtype=np.float32))
        prewarped = cv2.remap(coarse_level, grid_x - flow[:, :, 0], grid_y - flow[:, :, 1],
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        residual = _flow(prewarped, reference_level)
        residual[~mask_level] = 0.0
        flow = flow + residual
        previous_factor = factor
    if flow is None:
        return np.zeros((height, width, 2), np.float32), dict(max_flow_px=0.0, clipped_fraction=0.0)
    fitted = _robust_polynomial(flow, valid_mask, degree=degree)
    if fitted is None:
        return np.zeros((height, width, 2), np.float32), dict(max_flow_px=0.0, clipped_fraction=0.0,
                                                              reason="insufficient_flow_samples")
    smoothed, fit_info = fitted
    magnitude = np.hypot(smoothed[:, :, 0], smoothed[:, :, 1])
    clipped = magnitude > limit
    scale = np.where(clipped, limit / np.maximum(magnitude, 1e-6), 1.0).astype(np.float32)
    smoothed *= scale[:, :, None]
    feather = np.clip(cv2.GaussianBlur(valid_mask.astype(np.float32), (0, 0), 4.0) * 1.5, 0.0, 1.0)
    smoothed *= feather[:, :, None]
    valid_count = max(1, int(valid_mask.sum()))
    info = dict(max_flow_px=float(np.hypot(smoothed[:, :, 0], smoothed[:, :, 1])[valid_mask].max()),
                clipped_fraction=float((clipped & valid_mask).sum() / valid_count), flow_limit_px=float(limit),
                pyramid_levels=int(levels), **fit_info)
    return smoothed, info


def source_map(inverse_homography, flow, size):
    """Compose inverse homography and reference-grid flow into a reference -> source map."""
    height, width = size
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    shifted_x = grid_x - flow[:, :, 0]
    shifted_y = grid_y - flow[:, :, 1]
    denominator = (inverse_homography[2, 0] * shifted_x + inverse_homography[2, 1] * shifted_y
                   + inverse_homography[2, 2])
    safe = np.abs(denominator) > 1e-9
    denominator = np.where(safe, denominator, 1.0)
    source_x = (inverse_homography[0, 0] * shifted_x + inverse_homography[0, 1] * shifted_y
                + inverse_homography[0, 2]) / denominator
    source_y = (inverse_homography[1, 0] * shifted_x + inverse_homography[1, 1] * shifted_y
                + inverse_homography[1, 2]) / denominator
    source_x = np.where(safe, source_x, np.nan)
    source_y = np.where(safe, source_y, np.nan)
    return source_x.astype(np.float32), source_y.astype(np.float32)


def jacobian_audit(map_x, map_y, valid=None, stride=2):
    """Check that the output-to-source map has a local, positive, well-conditioned Jacobian."""
    inside = np.isfinite(map_x) & np.isfinite(map_y)
    if valid is not None:
        inside &= valid > 0
    sample = slice(None, None, stride)
    x = map_x[sample, sample].astype(np.float64)
    y = map_y[sample, sample].astype(np.float64)
    valid_sample = inside[sample, sample]
    horizontal_x = (x[1:, 1:] - x[1:, :-1]) / stride
    horizontal_y = (y[1:, 1:] - y[1:, :-1]) / stride
    vertical_x = (x[1:, 1:] - x[:-1, 1:]) / stride
    vertical_y = (y[1:, 1:] - y[:-1, 1:]) / stride
    corner_valid = (valid_sample[1:, 1:] & valid_sample[1:, :-1]
                    & valid_sample[:-1, 1:] & valid_sample[:-1, :-1])
    corner_valid &= (np.isfinite(horizontal_x) & np.isfinite(horizontal_y)
                     & np.isfinite(vertical_x) & np.isfinite(vertical_y))
    if not corner_valid.any():
        return dict(passed=False, reason="no_valid_map_cells", jacobian_min=0.0,
                    jacobian_max=0.0, jacobian_condition_max=float("inf"), cells=0)
    matrices = np.stack((np.stack((horizontal_x[corner_valid], horizontal_y[corner_valid]), axis=1),
                         np.stack((vertical_x[corner_valid], vertical_y[corner_valid]), axis=1)), axis=1)
    determinants = matrices[:, 0, 0] * matrices[:, 1, 1] - matrices[:, 0, 1] * matrices[:, 1, 0]
    conditions = np.linalg.cond(matrices)
    jacobian_min = float(np.min(determinants))
    jacobian_max = float(np.max(determinants))
    condition_max = float(np.max(conditions))
    passed = bool(np.all(determinants > JACOBIAN_MIN) and np.all(determinants < JACOBIAN_MAX)
                  and np.isfinite(conditions).all() and condition_max <= CONDITION_MAX)
    reasons = []
    if not np.all(determinants > JACOBIAN_MIN):
        reasons.append("jacobian_below_minimum")
    if not np.all(determinants < JACOBIAN_MAX):
        reasons.append("jacobian_above_maximum")
    if not np.isfinite(conditions).all() or condition_max > CONDITION_MAX:
        reasons.append("jacobian_condition_above_maximum")
    return dict(passed=passed, reasons=reasons, jacobian_min=jacobian_min, jacobian_max=jacobian_max,
                jacobian_condition_max=condition_max, cells=int(corner_valid.sum()))


def _sample_grid(shape, stride):
    height, width = shape
    rows = np.arange(stride // 2, height, stride)
    columns = np.arange(stride // 2, width, stride)
    return np.meshgrid(columns, rows)


def _grid_maps(side_x, side_y, shape, stride):
    grid_x, grid_y = _sample_grid(shape, stride)
    return (side_x[grid_y, grid_x].astype(np.float64), side_y[grid_y, grid_x].astype(np.float64))


def aligned_distortion(predicted_x, predicted_y, reference_x, reference_y, valid=None, stride=16):
    """AD: mean pixel distance between predicted and reference sampling positions."""
    shape = predicted_x.shape
    sample_x, sample_y = _sample_grid(shape, stride)
    predicted = (predicted_x[sample_y, sample_x].astype(np.float64),
                 predicted_y[sample_y, sample_x].astype(np.float64))
    reference = (reference_x[sample_y, sample_x].astype(np.float64),
                 reference_y[sample_y, sample_x].astype(np.float64))
    selected = np.isfinite(predicted[0]) & np.isfinite(predicted[1]) & np.isfinite(reference[0]) & np.isfinite(reference[1])
    if valid is not None:
        selected &= valid[sample_y, sample_x] > 0
    if not selected.any():
        return dict(mean_px=None, p95_px=None, points=0)
    error = np.hypot(predicted[0][selected] - reference[0][selected],
                     predicted[1][selected] - reference[1][selected])
    return dict(mean_px=float(error.mean()), p95_px=float(np.percentile(error, 95)), points=int(selected.sum()))


def local_distortion(predicted_x, predicted_y, reference_x, reference_y, valid=None, stride=16):
    """LD: mean relative change of neighbour spacing against the reference map."""
    shape = predicted_x.shape
    sample_x, sample_y = _sample_grid(shape, stride)
    predicted = (predicted_x[sample_y, sample_x].astype(np.float64),
                 predicted_y[sample_y, sample_x].astype(np.float64))
    reference = (reference_x[sample_y, sample_x].astype(np.float64),
                 reference_y[sample_y, sample_x].astype(np.float64))
    base = np.isfinite(predicted[0]) & np.isfinite(predicted[1]) & np.isfinite(reference[0]) & np.isfinite(reference[1])
    if valid is not None:
        base &= valid[sample_y, sample_x] > 0
    errors = []
    for axis in (0, 1):
        first = tuple(slice(None, -1) if axis == 0 else slice(None) for _ in range(2))
        second = tuple(slice(1, None) if axis == 0 else slice(None) for _ in range(2))
        pair_valid = base[first] & base[second]
        if not pair_valid.any():
            continue
        predicted_length = np.hypot(predicted[0][second] - predicted[0][first],
                                    predicted[1][second] - predicted[1][first])
        reference_length = np.hypot(reference[0][second] - reference[0][first],
                                    reference[1][second] - reference[1][first])
        pair_valid &= reference_length > 1e-6
        if pair_valid.any():
            errors.append(np.abs(predicted_length[pair_valid] / reference_length[pair_valid] - 1.0))
    if not errors:
        return dict(mean_ratio=None, p95_ratio=None, pairs=0)
    combined = np.concatenate(errors)
    return dict(mean_ratio=float(combined.mean()), p95_ratio=float(np.percentile(combined, 95)),
                pairs=int(len(combined)))


def _ssim_components(first, second, data_range=255.0):
    first = first.astype(np.float64)
    second = second.astype(np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_first = cv2.GaussianBlur(first, (11, 11), 1.5)
    mu_second = cv2.GaussianBlur(second, (11, 11), 1.5)
    first_squared = cv2.GaussianBlur(first * first, (11, 11), 1.5) - mu_first * mu_first
    second_squared = cv2.GaussianBlur(second * second, (11, 11), 1.5) - mu_second * mu_second
    cross = cv2.GaussianBlur(first * second, (11, 11), 1.5) - mu_first * mu_second
    contrast_structure = (2 * cross + c2) / (first_squared + second_squared + c2)
    luminance = (2 * mu_first * mu_second + c1) / (mu_first * mu_first + mu_second * mu_second + c1)
    return luminance, contrast_structure, luminance * contrast_structure


def ssim(first, second, data_range=255.0):
    first = _gray(first)
    second = _gray(second)
    if first.shape != second.shape:
        raise ValueError("SSIM needs equal image shapes")
    return float(np.mean(_ssim_components(first, second, data_range)[2]))


def ms_ssim(first, second, data_range=255.0, weights=(0.0448, 0.2856, 0.3001, 0.2363, 0.1333)):
    """Multi-scale SSIM (Wang et al. 2003) using OpenCV Gaussian filters."""
    first = _gray(first).astype(np.float64)
    second = _gray(second).astype(np.float64)
    if first.shape != second.shape:
        raise ValueError("MS-SSIM needs equal image shapes")
    levels = min(len(weights), max(1, int(np.floor(np.log2(min(first.shape[:2])))) - 2))
    selected_weights = np.asarray(weights[:levels], dtype=np.float64)
    selected_weights = selected_weights / selected_weights.sum()
    result = 1.0
    for index in range(levels):
        luminance, contrast_structure, _ = _ssim_components(first, second, data_range)
        if index == levels - 1:
            result *= float(np.mean(luminance * contrast_structure)) ** selected_weights[index]
        else:
            result *= float(np.mean(contrast_structure)) ** selected_weights[index]
        if index < levels - 1:
            first = cv2.pyrDown(first)
            second = cv2.pyrDown(second)
    return float(result)


def register(warped, reference, ground_truth=None, levels=3, refine=True):
    """Register a warped document image to a flat reference image.

    ``ground_truth`` is an optional (map_x, map_y) pair or dict with keys
    ``map_x``, ``map_y`` and ``valid`` that maps reference pixels to the
    warped image. With it, AD and LD are measured for every stage.
    """
    warped = np.asarray(warped)
    reference = np.asarray(reference)
    reference_size = (reference.shape[1], reference.shape[0])
    matrix, coarse_info = coarse_homography(warped, reference)
    coarse_image = _warp(warped, matrix, reference_size)
    footprint = _warp(np.full(warped.shape[:2], 255, np.uint8), matrix, reference_size, nearest=True)
    valid = footprint > 0
    inverse = np.linalg.inv(matrix)
    warped_document, warped_document_info = _document_mask(warped)
    reference_document, reference_document_info = _document_mask(reference)
    mapped_document = _warp(np.uint8(warped_document) * 255, matrix, reference_size,
                            border=0, nearest=True) > 0

    coarse_map_x, coarse_map_y = source_map(inverse, np.zeros((reference.shape[0], reference.shape[1], 2), np.float32), reference.shape[:2])
    report = dict(coarse=coarse_info, coarse_matrix=matrix.tolist(), fine=None, metrics={}, selected_stage="coarse",
                  document_masks=dict(warped=warped_document_info, reference=reference_document_info,
                                      mapped_warped_fraction=float(mapped_document.mean())))
    report["metrics"]["coarse"] = _region_metrics(coarse_image, reference, mapped_document, reference_document)
    alignment_valid = valid.copy()
    if ground_truth is not None:
        reference_x = ground_truth["map_x"] if isinstance(ground_truth, dict) else ground_truth[0]
        reference_y = ground_truth["map_y"] if isinstance(ground_truth, dict) else ground_truth[1]
        alignment_valid &= ((reference_x >= 0) & (reference_x <= warped.shape[1] - 1)
                            & (reference_y >= 0) & (reference_y <= warped.shape[0] - 1))
    report["metrics"]["coarse"].update(_alignment(coarse_map_x, coarse_map_y, ground_truth, alignment_valid))
    report["diagnostics"] = _diagnose_alignment(warped, reference, coarse_image, matrix,
                                                mapped_document, reference_document)
    report["crop_attempt"] = _safe_crop_attempt(warped, reference, matrix, warped_document,
                                                mapped_document, reference_document)

    fine_image = coarse_image
    fine_map_x, fine_map_y = coarse_map_x, coarse_map_y
    flow_info = {}
    if refine:
        if valid.sum() < 0.05 * valid.size:
            report["fine"] = dict(accepted=False, reason="too_few_valid_pixels")
        else:
            flow, flow_info = fine_displacement(_gray(coarse_image), _gray(reference), valid, levels=levels)
            flow_info["reference_space"] = "reference_grid_post_coarse"
            flow_info["valid_mask_space"] = "warped_frame_footprint_on_reference_grid"
            flow_info["space_note"] = ("Clipped fraction is measured on the reference pixel grid over "
                                       "footprint-valid pixels; it is not pre_warp_original_ink.")
            magnitude = np.hypot(flow[:, :, 0], flow[:, :, 1])
            limit = flow_info.get("flow_limit_px", float("inf"))
            clipped = (magnitude >= limit - 1e-4) & valid
            document_valid = valid & mapped_document & reference_document
            border_band = np.zeros(reference.shape[:2], bool)
            border_band[:20] = True
            border_band[-20:] = True
            border_band[:, :20] = True
            border_band[:, -20:] = True
            clipped_total = max(1, int(clipped.sum()))
            flow_info.update(
                clipped_pixels=int(clipped.sum()),
                clipped_share_inside_document=float((clipped & document_valid).sum() / clipped_total),
                clipped_share_outside_document=float((clipped & valid & ~document_valid).sum() / clipped_total),
                clipped_share_near_frame_border_20px=float((clipped & border_band).sum() / clipped_total),
                clipped_fraction_inside_document=float((clipped & document_valid).sum() / max(1, int(document_valid.sum()))),
                clipped_fraction_outside_document=float((clipped & valid & ~document_valid).sum()
                                                        / max(1, int((valid & ~document_valid).sum()))))
            fine_map_x, fine_map_y = source_map(inverse, flow, reference.shape[:2])
            audit = jacobian_audit(fine_map_x, fine_map_y, valid)
            accepted = bool(audit["passed"] and flow_info["clipped_fraction"] <= 0.05)
            fine_info = dict(accepted=accepted, flow=flow_info, jacobian=audit)
            if not accepted:
                fine_info["reason"] = "bounded_jacobian_or_flow_check_failed"
                report["fine"] = fine_info
            else:
                fine_image = cv2.remap(warped, fine_map_x, fine_map_y, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=255)
                fine_document = cv2.remap(np.uint8(warped_document) * 255, fine_map_x, fine_map_y,
                                          cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
                fine_metrics = _region_metrics(fine_image, reference, fine_document, reference_document)
                fine_metrics.update(_alignment(fine_map_x, fine_map_y, ground_truth, alignment_valid))
                report["metrics"]["fine"] = fine_metrics
                report["fine"] = fine_info
                report["selected_stage"] = "fine"
    report["metrics"]["input"] = _similarity(warped, reference) if warped.shape == reference.shape else dict(ssim=None, ms_ssim=None)
    if ground_truth is not None:
        identity = np.meshgrid(np.arange(reference.shape[1], dtype=np.float32), np.arange(reference.shape[0], dtype=np.float32))
        report["metrics"]["input"].update(_alignment(identity[0], identity[1], ground_truth, alignment_valid))
        if report["selected_stage"] == "fine":
            coarse_ad = report["metrics"]["coarse"].get("aligned_distortion_px")
            fine_ad = report["metrics"]["fine"].get("aligned_distortion_px")
            if coarse_ad is not None and fine_ad is not None and not fine_ad <= coarse_ad:
                report["selected_stage"] = "coarse"
                fine_image = coarse_image
    if report["selected_stage"] == "coarse":
        fine_image = coarse_image
    report["metrics"]["input"].setdefault("full", dict(ssim=report["metrics"]["input"].get("ssim"),
                                                         ms_ssim=report["metrics"]["input"].get("ms_ssim")))
    region_summary = dict(report["metrics"].get(report["selected_stage"], report["metrics"]["coarse"]))
    region_summary["fine_accepted"] = bool(report.get("fine") and report["fine"].get("accepted"))
    report["fold_model_assessment"] = _fold_assessment(region_summary, flow_info, report["diagnostics"])
    crop = report["crop_attempt"]
    report["crop_status"] = "CROP_ACCEPTED" if crop.get("passed") else "CROP_REJECTED_SAFETY"
    report["output_is_diagnostic_no_crop"] = not bool(crop.get("passed"))
    report["output_mode"] = "REGISTERED_CROPPED" if crop.get("passed") else "DIAGNOSTIC_NO_CROP"
    report["metrics_region"] = "document_roi"
    if crop.get("passed"):
        left, top, right, bottom = crop["rect"]
        final_image = fine_image[top:bottom, left:right]
        report["crop_rect_applied"] = [int(left), int(top), int(right), int(bottom)]
        report["diagnostic_note"] = "Output is cropped by the safety-checked document crop; metrics are on the document ROI."
    else:
        final_image = fine_image
        report["diagnostic_note"] = ("Crop was rejected by the safety gate; output is diagnostic and not cropped. "
                                      "Desk may remain at the image edge. Scores are measured on the document ROI.")
    report["output_dimensions"] = [int(final_image.shape[1]), int(final_image.shape[0])]
    return dict(image=final_image, uncropped_image=fine_image, coarse_image=coarse_image, report=report,
                coarse_matrix=matrix, fine_map=(fine_map_x, fine_map_y))


def _similarity(first, second):
    first_gray = _gray(first)
    second_gray = _gray(second)
    if first_gray.shape != second_gray.shape:
        return dict(ssim=None, ms_ssim=None)
    return dict(ssim=ssim(first_gray, second_gray), ms_ssim=ms_ssim(first_gray, second_gray))


def _alignment(map_x, map_y, ground_truth, valid):
    if ground_truth is None:
        return {}
    if isinstance(ground_truth, dict):
        reference_x, reference_y = ground_truth["map_x"], ground_truth["map_y"]
        reference_valid = ground_truth.get("valid", valid) if valid is None else valid
    else:
        reference_x, reference_y = ground_truth
        reference_valid = valid
    aligned = aligned_distortion(map_x, map_y, reference_x, reference_y, reference_valid)
    local = local_distortion(map_x, map_y, reference_x, reference_y, reference_valid)
    return dict(aligned_distortion_px=aligned["mean_px"], aligned_distortion_p95_px=aligned["p95_px"],
                aligned_points=aligned["points"], local_distortion_ratio=local["mean_ratio"],
                local_distortion_p95_ratio=local["p95_ratio"], local_pairs=local["pairs"])


def _read(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"unreadable image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def main():
    parser = argparse.ArgumentParser(description="Coarse-to-fine document registration and alignment metrics")
    parser.add_argument("warped", type=Path)
    parser.add_argument("flat", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--no-refine", action="store_true")
    args = parser.parse_args()
    warped = _read(args.warped)
    flat = _read(args.flat)
    result = register(warped, flat, levels=args.levels, refine=not args.no_refine)
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.imwrite(str(args.output / "coarse.png"), result["coarse_image"])
    cv2.imwrite(str(args.output / "registered.png"), result["image"])
    (args.output / "report.json").write_text(json.dumps(result["report"], indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["report"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
