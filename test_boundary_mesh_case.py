import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from boundary_mesh_case import compensate_resampling, execute


class BoundaryMeshCaseTests(unittest.TestCase):
    def test_compensation_is_bounded(self):
        image = np.random.default_rng(42).integers(0, 256, (80, 100, 3), dtype=np.uint8)
        footprint = np.zeros(image.shape[:2], np.uint8)
        footprint[10:-10, 10:-10] = 255
        result, report = compensate_resampling(image, footprint)
        self.assertTrue(np.array_equal(result[footprint == 0], image[footprint == 0]))
        self.assertLessEqual(report["max_channel_change"], 10)
        kernel = np.ones((3, 3), np.uint8)
        self.assertTrue(np.all(result >= cv2.erode(image, kernel)))
        self.assertTrue(np.all(result <= cv2.dilate(image, kernel)))

    def test_execute_when_source_is_available(self):
        root = Path(__file__).resolve().parent
        candidates = [
            root / "pic test" / "6.jpg",
            root.parents[1] / "pic test" / "6.jpg",
        ]
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            self.skipTest("source image is not available")
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "output"
            report = execute(source, output)
            self.assertIn(report["status"], ("RECTIFIED_VISUAL_VALID", "DIAGNOSTIC_ONLY"))
            self.assertTrue((output / "report.json").is_file())
            self.assertTrue((output / "boundary_mask.png").is_file())


if __name__ == "__main__":
    unittest.main()
