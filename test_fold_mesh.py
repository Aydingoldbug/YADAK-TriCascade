import unittest
import numpy as np
from fold_mesh_case import build_maps, edge_fold


class FoldMeshSafetyTests(unittest.TestCase):
    def test_complete_frame_and_inverse_consistency(self):
        grid = np.array([[[10,10],[60,12],[110,10]],[[8,60],[60,60],[112,60]],[[10,110],[60,112],[110,110]]],float)
        _,_,report = build_maps(grid,(121,121,3))
        self.assertTrue(report['passed'])
        self.assertGreaterEqual(report['min_ink_margin_px'],12)
        self.assertLess(report['roundtrip_max_error_px'],1)

    def test_folded_over_grid_rejected(self):
        grid = np.array([[[10,10],[60,12],[110,10]],[[8,60],[140,60],[112,60]],[[10,110],[60,112],[110,110]]],float)
        with self.assertRaises(ValueError):
            build_maps(grid,(121,121,3))

    def test_straight_edge_is_not_a_fold(self):
        mask=np.zeros((120,120),np.uint8)
        mask[10:111,10:111]=255
        with self.assertRaises(ValueError):
            edge_fold(mask,np.array([10,10]),np.array([110,10]),0,False)


if __name__=='__main__':
    unittest.main()
