import json
import math
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from safety_gate import ExperienceStore, canonical, check_safety_gate, original_ink, signature_key


class SafetyGateTests(unittest.TestCase):
    def setUp(self):
        self.doc = np.zeros((200, 300), np.uint8)
        self.doc[20:180, 50:250] = 255
        self.ink = np.zeros_like(self.doc)
        self.ink[60:80, 100:150] = 255
        self.ink[100:120, 210:240] = 255

    def check(self, rect=(0, 0, 300, 200), matrix=None, size=(300, 200), boxes=()):
        return check_safety_gate(self.doc, self.ink, boxes, np.eye(3) if matrix is None else matrix, size, rect)

    def assert_rejected(self, report, code):
        self.assertFalse(report["passed"])
        self.assertIn(code, [item["code"] for item in report["violations"]])

    def test_t1_crop_13_percent(self):
        report = self.check(rect=(76, 0, 300, 200))
        self.assertAlmostEqual(report["crop_percent"]["x"], .13)
        self.assert_rejected(report, "CROP_PERCENT_EXCEEDED")

    def test_t2_margin_10_pixels(self):
        report = self.check(rect=(90, 0, 300, 200))
        self.assertEqual(report["safety_margin_px"]["left"], 10)
        self.assert_rejected(report, "SAFETY_MARGIN_VIOLATION")

    def test_t3_reflection_and_horizon(self):
        reflected = np.array([[-1, 0, 299], [0, 1, 0], [0, 0, 1]], float)
        self.assert_rejected(self.check(matrix=reflected), "HOMOGRAPHY_INVALID")
        horizon = np.array([[1, 0, 0], [0, 1, 0], [-.01, 0, 1]], float)
        self.assert_rejected(self.check(matrix=horizon), "HOMOGRAPHY_FOLDING")

    def test_t4_partial_component(self):
        report = self.check(rect=(0, 0, 225, 200))
        self.assertEqual(report["clipped_components_count"], 1)
        self.assert_rejected(report, "CONTENT_CLIPPING")

    def test_t5_valid_crop(self):
        self.ink[:, 210:240] = 0
        self.ink[100:120, 170:210] = 255
        report = self.check(rect=(60, 0, 300, 200))
        self.assertTrue(report["passed"], report)
        self.assertAlmostEqual(report["crop_percent"]["x"], .05)
        self.assertEqual(report["ink_coverage_retained"], 1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "experience.sqlite"
            experience = ExperienceStore(path)
            experience.record("context", {"name": "safe"}, report, .7)
            with closing(sqlite3.connect(path)) as db:
                self.assertTrue(math.isfinite(db.execute("SELECT reward FROM experience").fetchone()[0]))

    def test_t6_determinism_and_negative_memory(self):
        first = self.check(rect=(76, 0, 300, 200))
        second = self.check(rect=(76, 0, 300, 200))
        self.assertEqual(signature_key(first), signature_key(second))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "experience.sqlite"
            store = ExperienceStore(path)
            action = {"rect": [76, 0, 300, 200]}
            self.assertFalse(store.rejected("context", action))
            one = store.record("context", action, first, .9)
            two = store.record("context", action, second, .9)
            self.assertEqual(canonical(one), canonical(two))
            self.assertTrue(store.rejected("context", action))
            self.assertEqual(canonical(first), canonical(store.negative_report("context", action)))
            self.assertFalse(store.rejected("different", action))
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT safety_passed,reward FROM experience").fetchall(), [(0, None)])

    def test_t7_hidden_warp_truncation(self):
        report = self.check(rect=(0, 0, 225, 200), size=(225, 200))
        self.assertEqual(report["ink_orig_count"], 1600)
        self.assertEqual(report["ink_kept_orig_count"], 1300)
        self.assertAlmostEqual(report["ink_coverage_retained"], .8125)
        old = cv2.warpPerspective(self.ink, np.eye(3), (225, 200))
        self.assertEqual(cv2.countNonZero(old), 1300)
        self.assert_rejected(report, "INK_COVERAGE_LOW")

    def test_t8_complete_component_and_box_loss(self):
        box = {"confidence": .9, "polygon": [[210, 100], [239, 100], [239, 119], [210, 119]]}
        report = self.check(rect=(0, 0, 200, 200), size=(200, 200), boxes=[box])
        self.assertEqual(report["dropped_components_count"], 2)
        self.assert_rejected(report, "CONTENT_DROPPED")

    def test_t9_crop_outside_canvas(self):
        report = self.check(rect=(-1, 0, 301, 200))
        self.assertFalse(report["crop_rect_in_canvas"])
        self.assert_rejected(report, "CROP_RECT_OUT_OF_CANVAS")

    def test_t10_colored_seal_and_signature(self):
        image = np.full((200, 300, 3), 255, np.uint8)
        cv2.circle(image, (225, 100), 15, (180, 30, 160), 2)
        cv2.line(image, (90, 130), (130, 145), (180, 40, 20), 2)
        self.ink = original_ink(image)
        self.assertTrue(self.ink[100, 240])
        self.assertTrue(self.ink[130, 90])
        self.assertTrue(self.check()["passed"])
        self.assert_rejected(self.check(rect=(0, 0, 225, 200)), "CONTENT_CLIPPING")
        self.assert_rejected(self.check(rect=(140, 0, 300, 200)), "CONTENT_DROPPED")


if __name__ == "__main__":
    unittest.main()
