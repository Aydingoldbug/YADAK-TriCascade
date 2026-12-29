import unittest

import cv2
import numpy as np

from visual_rectification import fit_candidates, map_segments, render_full, row_metrics


class VisualRectificationTests(unittest.TestCase):
    def test_projective_rows(self):
        source = np.array([[[80, y], [720, y]] for y in range(100, 1000, 80)], float)
        image = np.full((1100, 800, 3), 255, np.uint8)
        distortion = np.array([[1,0,0], [.04,1,0], [.00015,0,1.]])
        warped = map_segments(source, distortion)
        candidates = fit_candidates(warped, image.shape)
        method, matrix, info = next(candidate for candidate in candidates if candidate[0] == "ocr_horizontal_projective")
        self.assertGreaterEqual(info["validation_rows"], 4)
        self.assertLess(info["after"]["row_angle_median"], .01)
        self.assertLess(info["after"]["row_angle_std"], .01)
        rectified, final_matrix = render_full(image, matrix)
        self.assertGreater(rectified.size, 0)
        self.assertGreater(np.linalg.det(final_matrix), 0)

    def test_sparse_rows_are_not_evidence(self):
        rows = np.array([[[20,20], [80,22]], [[20,40], [80,42]]], float)
        self.assertEqual(fit_candidates(rows, (100,100)), [])
        self.assertIsNone(row_metrics(rows)["row_angle_median"])


if __name__ == "__main__":
    unittest.main()
