import unittest
import numpy as np
from nonlinear_gate import check_nonlinear


class NonlinearGateTests(unittest.TestCase):
    def setUp(self):
        self.ink=np.zeros((100,140),np.uint8)
        self.ink[10:30,5:30]=255
        self.ink[70:95,110:139]=255
        self.first=np.broadcast_to(np.arange(140)[:,None]-20,(140,140)).astype(float).copy()
        self.second=np.broadcast_to(np.arange(180)[:,None]-20,(180,140)).astype(float).copy()

    def test_full_frame(self):
        result=check_nonlinear(self.ink,self.first,self.second)
        self.assertTrue(result['passed'])
        self.assertEqual(result['ink_coverage_retained'],1.)
        self.assertEqual(result['dropped_components_count'],0)

    def test_fold(self):
        self.first[50]=self.first[49]-1
        self.assertFalse(check_nonlinear(self.ink,self.first,self.second)['passed'])

    def test_missing_margin(self):
        self.second+=15
        self.assertFalse(check_nonlinear(self.ink,self.first,self.second)['passed'])

    def test_excess_shift(self):
        self.first[:,10:]+=30
        self.assertFalse(check_nonlinear(self.ink,self.first,self.second)['passed'])
