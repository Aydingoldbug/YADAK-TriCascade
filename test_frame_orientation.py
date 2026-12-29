import unittest

import cv2
import numpy as np

from frame_orientation import affine_axis_candidate, robust_roll, structural_segments
from visual_rectification import angles, map_segments


class FrameOrientationTests(unittest.TestCase):
    def test_padding_is_not_structural_evidence(self):
        image=np.full((400,600,3),255,np.uint8)
        footprint=np.zeros(image.shape[:2],np.uint8)
        footprint[20:-20,20:-20]=255
        image[footprint>0]=140
        self.assertEqual(structural_segments(image,[],footprint),[[],[]])

    def test_robust_roll_rejects_outlier(self):
        rows=[np.array([[0,y],[100,y+2.]]) for y in (20,40,60,80)]
        rows.append(np.array([[0,100],[100,120.]]))
        self.assertAlmostEqual(robust_roll(rows),np.degrees(np.arctan(.02)))

    def test_affine_requires_two_vertical_witnesses(self):
        rows=[np.array([[0,y],[100,y+2.]]) for y in (20,40,60,80)]
        columns=[np.array([[x,0],[x+3.,100]]) for x in (20,80)]
        self.assertIsNone(affine_axis_candidate(rows,columns[:1],(200,200)))
        matrix=affine_axis_candidate(rows,columns,(200,200))
        self.assertLess(np.max(abs(angles(map_segments(rows,matrix)))),.001)
        self.assertLess(np.max(abs(angles(map_segments(columns,matrix)[:,:,::-1]))),.001)


if __name__=='__main__':
    unittest.main()
