import unittest

import numpy as np

from borderless_roll import field_rows, roll_model, roll_metrics, cross_validated_models
from visual_rectification import map_segments


class BorderlessRollTests(unittest.TestCase):
    def test_group_repeated_fields_excludes_title(self):
        boxes=[]
        for y in (100,180,260,340,420,500):
            for left,right in ((100,220),(270,390)):
                polygon=np.array([[left,y+.02*left],[right,y+.02*right],[right,y+20+.02*right],[left,y+20+.02*left]])
                boxes.append(('field',.95,polygon))
        boxes.append(('title',.99,np.array([[80,10],[480,10],[480,80],[80,80]])))
        rows=field_rows(boxes,(600,600))
        self.assertEqual(len(rows),6)
        matrix,report=roll_model(rows,(600,600))
        self.assertIsNotNone(matrix)
        np.testing.assert_allclose(matrix[:2,:2].T@matrix[:2,:2],np.eye(2),atol=1e-8)
        self.assertLess(roll_metrics(map_segments(rows,matrix))['horizontal_angle_median'],.001)
        self.assertIsNone(roll_metrics(rows)['vertical_angle_median'])

    def test_uncertain_model_rejected(self):
        rows=[np.array([[0,y],[100,y+offset]],float) for y,offset in zip(range(0,600,100),(0,1,5,1,-5,1))]
        matrix,_=roll_model(rows,(600,600))
        self.assertIsNone(matrix)

    def test_leave_one_out_and_pencil_observability(self):
        rows=[np.array([[100,y],[500,y+8]],float) for y in range(100,700,100)]
        candidates,report=cross_validated_models(rows,np.ones(len(rows)),(800,600))
        self.assertEqual([item[0] for item in candidates],['rigid_roll'])
        self.assertEqual(report['models'][0]['valid_folds'],len(rows))
        self.assertLess(report['models'][0]['horizontal_angle_median'],.001)
        distortion=np.array([[1.,0,0],[.01,1,0],[.0001,0,1]])
        converging=map_segments(rows,distortion)
        candidates,_=cross_validated_models(converging,np.ones(len(rows)),(800,600))
        pencil=next(item for item in candidates if item[0]=='horizontal_pencil')
        self.assertLess(pencil[2]['horizontal_angle_median'],.001)


if __name__=='__main__':
    unittest.main()
