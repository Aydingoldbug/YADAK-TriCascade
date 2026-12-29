import unittest

import cv2
import numpy as np

from page_boundary_case import fit_edges, compensate_resampling


class PageBoundaryTests(unittest.TestCase):
    def test_edge_fit_rejects_missing_boundary(self):
        image=np.full((360,320,3),80,np.uint8)
        quad=np.float32([[30,40],[290,45],[280,310],[35,300]])
        with self.assertRaises(ValueError):
            fit_edges(image,quad)
        cv2.fillConvexPoly(image,quad.astype(np.int32),(190,190,190))
        result,_,reports=fit_edges(image,quad)
        self.assertLess(np.max(np.linalg.norm(result-quad,axis=1)),3)
        self.assertTrue(all(report['heldout_support_fraction']>=.85 for report in reports))

    def test_compensation_is_bounded(self):
        image=np.random.default_rng(42).integers(0,256,(80,100,3),dtype=np.uint8)
        footprint=np.zeros(image.shape[:2],np.uint8); footprint[10:-10,10:-10]=255
        result,report=compensate_resampling(image,footprint)
        self.assertTrue(np.array_equal(result[footprint==0],image[footprint==0]))
        self.assertLessEqual(report['max_channel_change'],3)
        kernel=np.ones((3,3),np.uint8)
        self.assertTrue(np.all(result>=cv2.erode(image,kernel)))
        self.assertTrue(np.all(result<=cv2.dilate(image,kernel)))


if __name__=='__main__':
    unittest.main()
