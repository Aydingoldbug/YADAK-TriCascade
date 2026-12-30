import unittest

import cv2
import numpy as np

from coarse_fine_registration import (
    _document_mask, _ecc_polish, _gray, _warp, aligned_distortion, jacobian_audit, local_distortion,
    ms_ssim, register, ssim)


WORDS = ("document dewarping register flatten coarse fine page text line stable corner "
         "paper photo scan desk grid field matrix pixel border margin quality test "
         "coarse alignment maps the page then local flow corrects small folds "
         "registration measures aligned and local distortion with image similarity").split()


def synthetic_page(height=360, width=300):
    """Build a flat page with deterministic pseudo-word rows for feature matching."""
    rng = np.random.default_rng(7)
    page = np.full((height, width, 3), 248, np.uint8)
    for row in range(22, height - 16, 22):
        column = 14
        while column < width - 40:
            word = WORDS[int(rng.integers(0, len(WORDS)))]
            scale = float(rng.choice((0.32, 0.38, 0.44)))
            thickness = int(rng.choice((1, 1, 2)))
            (text_width, text_height), baseline = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            if column + text_width > width - 10:
                break
            cv2.putText(page, word, (column, row), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25),
                        thickness, cv2.LINE_AA)
            column += text_width + int(rng.integers(8, 16))
    return page


def deformation(shape, angle_deg=2.2, fold=9.0, bend=6.0):
    """Smooth reference -> warped map: rotation, cylindrical bend and a fold."""
    height, width = shape[:2]
    center_x, center_y = width / 2.0, height / 2.0
    radians = np.radians(angle_deg)
    cosine, sine = np.cos(radians), np.sin(radians)

    def forward(u, v):
        local_x = u - center_x
        local_y = v - center_y
        rotated_x = cosine * local_x - sine * local_y + center_x
        rotated_y = sine * local_x + cosine * local_y + center_y
        warped_x = rotated_x + bend * np.sin(np.pi * rotated_y / height)
        warped_y = (rotated_y + fold * np.exp(-((rotated_x - 0.55 * width) / (0.13 * width)) ** 2)
                    + 4.0 * np.sin(2.0 * np.pi * rotated_x / width))
        return warped_x, warped_y

    return forward


def warp_page(flat, forward):
    """Sample the flat page so that ``forward`` is the reference -> warped ground truth."""
    height, width = flat.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    u = grid_x.copy()
    v = grid_y.copy()
    step = 1e-3
    for _ in range(25):
        predicted_x, predicted_y = forward(u, v)
        delta_x = grid_x - predicted_x
        delta_y = grid_y - predicted_y
        derivative_u_x = (forward(u + step, v)[0] - predicted_x) / step
        derivative_u_y = (forward(u + step, v)[1] - predicted_y) / step
        derivative_v_x = (forward(u, v + step)[0] - predicted_x) / step
        derivative_v_y = (forward(u, v + step)[1] - predicted_y) / step
        determinant = derivative_u_x * derivative_v_y - derivative_u_y * derivative_v_x
        safe = np.abs(determinant) > 1e-12
        determinant = np.where(safe, determinant, 1.0)
        u += np.where(safe, (derivative_v_y * delta_x - derivative_v_x * delta_y) / determinant, 0.0)
        v += np.where(safe, (-derivative_u_y * delta_x + derivative_u_x * delta_y) / determinant, 0.0)
    warped = cv2.remap(flat, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(248, 248, 248))
    return warped


class CoarseFineRegistrationTests(unittest.TestCase):
    def test_metrics_are_zero_for_identical_maps_and_images(self):
        grid_x, grid_y = np.meshgrid(np.arange(96, dtype=np.float32), np.arange(96, dtype=np.float32))
        aligned = aligned_distortion(grid_x, grid_y, grid_x, grid_y)
        local = local_distortion(grid_x, grid_y, grid_x, grid_y)
        self.assertEqual(aligned["mean_px"], 0.0)
        self.assertEqual(local["mean_ratio"], 0.0)
        image = synthetic_page(120, 120)
        self.assertAlmostEqual(ssim(image, image), 1.0, places=6)
        self.assertAlmostEqual(ms_ssim(image, image), 1.0, places=6)
        inverted = 255 - image
        self.assertLess(ssim(image, inverted), 0.3)

    def test_jacobian_audit_rejects_folded_map(self):
        grid_x, grid_y = np.meshgrid(np.arange(80, dtype=np.float32), np.arange(80, dtype=np.float32))
        self.assertTrue(jacobian_audit(grid_x, grid_y)["passed"])
        folded_x = np.where(grid_x < 40, grid_x, 80.0 - grid_x).astype(np.float32)
        self.assertFalse(jacobian_audit(folded_x, grid_y)["passed"])

    def test_coarse_then_fine_reduces_aligned_distortion(self):
        flat = synthetic_page()
        forward = deformation(flat.shape)
        warped = warp_page(flat, forward)
        ground_x, ground_y = forward(*np.meshgrid(np.arange(flat.shape[1], dtype=np.float64),
                                                  np.arange(flat.shape[0], dtype=np.float64)))
        ground_truth = dict(map_x=ground_x.astype(np.float32), map_y=ground_y.astype(np.float32))
        result = register(warped, flat, ground_truth=ground_truth)
        metrics = result["report"]["metrics"]
        identity_ad = metrics["input"]["aligned_distortion_px"]
        coarse_ad = metrics["coarse"]["aligned_distortion_px"]
        self.assertIn(result["report"]["coarse"]["method"],
                      ("sift_homography_ransac+ecc_polish", "sift_homography_ransac", "ecc_affine_fallback"))
        self.assertLess(coarse_ad, 0.7 * identity_ad)
        self.assertTrue(result["report"]["fine"]["accepted"])
        fine_ad = metrics["fine"]["aligned_distortion_px"]
        self.assertLess(fine_ad, 2.0)
        self.assertLessEqual(fine_ad, coarse_ad)
        self.assertLess(metrics["fine"]["local_distortion_ratio"], metrics["coarse"]["local_distortion_ratio"])
        self.assertGreaterEqual(metrics["fine"]["ssim"], metrics["input"]["ssim"])
        self.assertEqual(result["report"]["selected_stage"], "fine")
        coarse_metrics = result["report"]["metrics"]["coarse"]
        for key in ("full", "document_roi", "ink_roi", "document_mask_overlap"):
            self.assertIn(key, coarse_metrics)
        self.assertIsNotNone(coarse_metrics["document_roi"]["ssim"])
        self.assertIsNotNone(coarse_metrics["document_roi"]["ms_ssim"])
        self.assertIsNotNone(coarse_metrics["ink_roi"]["ssim"])
        self.assertIn("diagnostics", result["report"])
        self.assertIn("border_background", result["report"]["diagnostics"])
        self.assertIn(result["report"]["output_mode"], ("REGISTERED_CROPPED", "DIAGNOSTIC_NO_CROP"))
        self.assertEqual(result["report"]["metrics_region"], "document_roi")
        self.assertIn("passed", result["report"]["crop_attempt"])
        self.assertEqual(result["report"]["fine"]["flow"]["reference_space"], "reference_grid_post_coarse")

    def test_document_mask_separates_paper_from_desk_and_white_frame(self):
        page = np.full((160, 120, 3), 248, np.uint8)
        cv2.putText(page, "page", (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        desk = np.full((240, 220, 3), (60, 110, 170), np.uint8)
        desk[40:200, 50:170] = page
        mask, info = _document_mask(desk)
        self.assertEqual(info["method"], "chroma_paper_mask")
        self.assertTrue(mask[100, 100])
        self.assertFalse(mask[5, 5])
        self.assertLess(mask.mean(), 0.6)
        scan = np.full((220, 200, 3), 255, np.uint8)
        scan[30:190, 25:175] = 200
        scan[60:160, 50:150] = page[:100, :100]
        scan_mask, scan_info = _document_mask(scan)
        self.assertEqual(scan_info["method"], "content_bbox")
        self.assertFalse(scan_mask[5, 5])
        self.assertTrue(scan_mask[100, 100])

    def test_ecc_polish_handles_different_image_sizes(self):
        reference = synthetic_page()
        warped = cv2.resize(reference, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
        self.assertNotEqual(warped.shape, reference.shape)
        initial = np.diag([reference.shape[1] / float(warped.shape[1]),
                           reference.shape[0] / float(warped.shape[0]), 1.0])
        initial[0, 2] = 2.5
        initial[1, 2] = -1.5
        size = (reference.shape[1], reference.shape[0])
        base = _warp(_gray(warped), initial, size)
        polished, info = _ecc_polish(_gray(warped), _gray(reference), initial)
        self.assertEqual(info["ecc"], "converged")
        improved = _warp(_gray(warped), polished, size)
        self.assertGreater(ssim(improved, reference), ssim(base, reference))
        self.assertGreater(ssim(improved, reference), 0.8)


if __name__ == "__main__":
    unittest.main()
