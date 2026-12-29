import unittest
from collections import OrderedDict
from unittest.mock import patch, Mock

import numpy as np

from cascade import LocalOCR


class OcrCacheTests(unittest.TestCase):
    def test_exact_pixels_share_result_but_not_mutable_polygon(self):
        engine = Mock()
        engine.predict.return_value = [{'rec_texts': ['sample'], 'rec_scores': [.9], 'rec_polys': [[[0, 0], [1, 0], [1, 1], [0, 1]]]}]
        image = np.zeros((8, 8, 3), np.uint8)
        with patch.object(LocalOCR, '_shared_engine', engine), patch.object(LocalOCR, '_cache', OrderedDict()):
            first = LocalOCR(); first.engine = engine
            first(image)[0][2][0, 0] = 99
            second = LocalOCR(); second.engine = engine
            self.assertEqual(second(image.copy())[0][2][0, 0], 0)
            self.assertEqual(engine.predict.call_count, 1)
            changed = image.copy(); changed[0, 0, 0] = 1
            second(changed)
            self.assertEqual(engine.predict.call_count, 2)

    def test_errors_are_not_cached(self):
        image = np.zeros((8, 8, 3), np.uint8)
        engine = Mock()
        engine.predict.side_effect = RuntimeError('failure')
        with patch.object(LocalOCR, '_cache', OrderedDict()):
            ocr = LocalOCR(); ocr.engine = engine
            self.assertEqual(ocr(image), [])
            self.assertEqual(ocr(image), [])
            self.assertEqual(engine.predict.call_count, 2)
