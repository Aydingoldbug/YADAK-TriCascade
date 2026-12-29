import unittest

import numpy as np

from full_frame_case import roll_sharpness_gate


class RollSharpnessTests(unittest.TestCase):
    def test_rigid_retention_and_source_floor(self):
        _,failures=roll_sharpness_gate(51.,49.,'rigid_roll',np.eye(3))
        self.assertFalse(failures)
        _,failures=roll_sharpness_gate(49.,49.,'rigid_roll',np.eye(3))
        self.assertTrue(failures)
        _,failures=roll_sharpness_gate(51.,47.,'rigid_roll',np.eye(3))
        self.assertTrue(failures)

    def test_retention_exception_does_not_cover_distortion(self):
        transform=np.array([[1.,.1,0],[0,1.,0],[0,0,1.]])
        _,failures=roll_sharpness_gate(51.,49.,'rigid_roll',transform)
        self.assertTrue(failures)


if __name__=='__main__':
    unittest.main()
