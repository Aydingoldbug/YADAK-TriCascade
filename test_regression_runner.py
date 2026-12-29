import unittest

from warp_selector import WarpModel, select_warp_model
from regression_runner import audit, normalize


class ModelSelectionTests(unittest.TestCase):
    def test_verified_quad(self):
        model, _ = select_warp_model(dict(physical_four_corners_verified=True, quad_area=.44, rectangularity=1., heldout_edge_p90_px=1.94))
        self.assertEqual(model, WarpModel.HOMOGRAPHY)

    def test_both_axes(self):
        model, _ = select_warp_model(dict(h_count=3,v_count=2,heldout_edge_p90_px=3.8))
        self.assertEqual(model, WarpModel.POLY_AXIS_HV)

    def test_roll_distinguishes_screen(self):
        evidence = dict(horizontal_count=8,vertical_count=None,loocv_median_deg=.2,vertical_reference_status="NO_VERTICAL_STRUCTURAL_REFERENCE")
        self.assertEqual(select_warp_model(evidence)[0], WarpModel.BORDERLESS_RIGID_ROLL)
        self.assertEqual(select_warp_model(dict(evidence,layout_class="SCREEN_DOCUMENT_VIEW"))[0], WarpModel.SCREEN_DOCUMENT_VIEW_RIGID_ROLL)

    def test_horizontal_curvature_requires_evidence(self):
        evidence = dict(horizontal_count=8,vertical_count=0,loocv_median_deg=.6)
        self.assertEqual(select_warp_model(evidence)[0], WarpModel.REJECT)
        self.assertEqual(select_warp_model(dict(evidence,horizontal_curvature_verified=True))[0], WarpModel.POLY_AXIS_H)

    def test_missing_geometry(self):
        self.assertEqual(select_warp_model(dict(horizontal_count=8,vertical_count=None))[0], WarpModel.REJECT)

    def test_exact_threshold_and_fragility(self):
        report = normalize(dict(status="ROLL_ALIGNED_VISUAL_VALID",source_sha256="x",geometry_mode="BORDERLESS_RIGID_ROLL",final_metrics=dict(horizontal_angle_median=.5,horizontal_angle_std=.2),safety=dict(passed=True,min_safety_margin_px=12.1,ink_coverage_retained=1.,crop_percent=dict(x=0,y=0),clipped_components_count=0,dropped_components_count=0)))
        issues, flags, _ = audit(report,dict(expected_status=["ROLL_ALIGNED_VISUAL_VALID"]),"x")
        self.assertTrue(any("horizontal_angle_median" in issue for issue in issues))
        self.assertTrue(any(flag["direction"]=="min" for flag in flags))
        self.assertTrue(any(not flag["passing"] for flag in flags))

    def test_missing_hash_and_safety_rejected(self):
        report = normalize(dict(status="RECTIFIED_VISUAL_VALID"))
        issues, _, _ = audit(report,dict(expected_status=["RECTIFIED_VISUAL_VALID"]),"x")
        self.assertIn("missing or mismatched source hash",issues)
        self.assertIn("safety passed missing or violated",issues)


if __name__ == "__main__":
    unittest.main()
