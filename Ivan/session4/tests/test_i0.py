import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e29 import verify_text_keys
from ivan import stable_pool_order


class ReplayTests(unittest.TestCase):
    def test_rounding_keeps_original_pool_order(self):
        candidates = np.array([[8, 2, 5, 1], [1, 5, 8, 2]])
        scores = np.array([[.23, .23000001, .8, -.2], [.1, .1, .1, .1]])
        result = stable_pool_order(candidates, scores)
        np.testing.assert_array_equal(result, [[5, 8, 2, 1], [1, 5, 8, 2]])

    def test_asof_rewrite_keys_can_be_a_subset(self):
        self.assertEqual(verify_text_keys(["a", "a", "b"], {"a": {}, "b": {}, "c": {}}, 2), 2)

    def test_rewrite_cache_requires_every_asof_key(self):
        with self.assertRaises(ValueError):
            verify_text_keys(["a", "b"], {"a": {}, "c": {}}, 2)

    def test_duplicate_texts_do_not_inflate_coverage(self):
        with self.assertRaises(ValueError):
            verify_text_keys(["a", "a"], {"a": {}}, 2)
