"""Model selection from independently measured geometric evidence."""
from enum import Enum


class WarpModel(str, Enum):
    HOMOGRAPHY = "HOMOGRAPHY"
    POLY_AXIS_HV = "POLY_AXIS_HV"
    POLY_AXIS_H = "POLY_AXIS_H"
    FOLD_MESH = "FOLD_MESH"
    FOLD_MESH_6F = "FOLD_MESH_6F"
    BORDERLESS_RIGID_ROLL = "BORDERLESS_RIGID_ROLL"
    SCREEN_DOCUMENT_VIEW_RIGID_ROLL = "SCREEN_DOCUMENT_VIEW_RIGID_ROLL"
    REJECT = "REJECT"


def _get(evidence, *keys, default=None):
    return next((evidence[key] for key in keys if evidence.get(key) is not None), default)


def select_warp_model(evidence):
    horizontal = _get(evidence, "horizontal_count", "h_count", default=0)
    vertical = _get(evidence, "vertical_count", "v_count", default=0)
    heldout = _get(evidence, "heldout_edge_p90_px", default=float("inf"))
    loocv = _get(evidence, "loocv_median_deg", default=float("inf"))
    layout = _get(evidence, "layout_class", default="UNKNOWN")
    details = dict(horizontal_count=horizontal, vertical_count=vertical, layout_class=layout)
    if (evidence.get("physical_four_corners_verified") is True
            and _get(evidence, "quad_area", default=0) >= .2
            and _get(evidence, "rectangularity", default=0) > .9 and heldout < 4):
        return WarpModel.HOMOGRAPHY, dict(details, reason="verified_quad_and_edges")
    if horizontal >= 2 and vertical >= 2 and (heldout < 8 or loocv < 1):
        return WarpModel.POLY_AXIS_HV, dict(details, reason="both_axes_structural")
    if horizontal >= 2 and vertical < 2:
        if evidence.get("horizontal_curvature_verified") and loocv < .8:
            return WarpModel.POLY_AXIS_H, dict(details, reason="horizontal_curvature_validated")
        if loocv < .5 and evidence.get("vertical_reference_status") in ("NO_VERTICAL_STRUCTURAL_REFERENCE", "WEAK_OCR_ONLY"):
            model = WarpModel.SCREEN_DOCUMENT_VIEW_RIGID_ROLL if layout == "SCREEN_DOCUMENT_VIEW" or evidence.get("has_ui_elements") else WarpModel.BORDERLESS_RIGID_ROLL
            return model, dict(details, reason="horizontal_roll_validated")
    return WarpModel.REJECT, dict(details, reason="insufficient_independent_geometry", loocv_median_deg=None if loocv == float("inf") else loocv)
