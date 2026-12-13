import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import i1
from i1_stats import PAIRS, paired_rows


class TransferTests(unittest.TestCase):
    def test_repeat_partition_preserves_both_orders(self):
        pool = np.array([[8, 2, 1, 4], [3, 5, 6, 8], [5, 2, 4, 1]])
        original = pool.copy()
        result = i1.repeat_first(pool, [[4, 2, 99], [99], [1, 2, 4, 5]])
        np.testing.assert_array_equal(result, [[2, 4, 8, 1], [3, 5, 6, 8], [5, 2, 4, 1]])
        np.testing.assert_array_equal(pool, original)

    def test_changes_in_order_and_membership(self):
        pool = np.tile(np.arange(12), (3, 1))
        reranked = pool.copy()
        reranked[0, :2] = [1, 0]
        reranked[1, 9:11] = [10, 9]
        reranked[2, 10:] = [11, 10]
        order, members = i1.changed_top10(reranked, pool)
        np.testing.assert_array_equal(order, [True, True, False])
        np.testing.assert_array_equal(members, [False, True, False])

    def test_band_boundaries(self):
        self.assertEqual([i1.history_band(n) for n in (1, 2, 3, 4, 5, 6, 30)],
                         ["1", "2-3", "2-3", "4-5", "4-5", "6+", "6+"])
        with self.assertRaises(ValueError):
            i1.history_band(0)

    def test_bootstrap_paired_user_differences(self):
        orig = np.array([0., .5, .25, 1.])
        ranked = np.array([0., .75, .125, 1.])
        values = dict(original=orig, repeat_first=ranked, maxsim=ranked, meansim=orig)
        rows = paired_rows("test", "all", values, resamples=97)
        self.assertEqual(len(rows), len(PAIRS))
        r = rows[0]
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (1, 1, 2))
        diffs = ranked - orig
        expected = np.random.default_rng(42).integers(4, size=(97, 4))
        np.testing.assert_allclose([r["ci_low"], r["ci_high"]],
                                   np.quantile(diffs[expected].mean(axis=1), [.025, .975]))
        self.assertEqual(r["delta"], diffs.mean())
        identical = next(r for r in rows if r["method"] == "maxsim" and r["comparator"] == "repeat_first")
        self.assertEqual((identical["ci_low"], identical["ci_high"], identical["ties"]), (0, 0, 4))

    def test_cached_only_and_singleton_score_audit(self):
        with self.assertRaises(ValueError):
            i1.fail_on_cache_miss(["uncached"])
        a = np.array([[.9, .8], [.8, .9]])
        order = np.array([[1, 0], [0, 1]])
        r = i1.singleton_check({"maxsim": a, "meansim": a + 1e-8},
                               {"maxsim": order, "meansim": order},
                               np.array([True, False]),
                               {"maxsim": np.array([.5, 0]), "meansim": np.array([.5, .5])})
        self.assertEqual((r["users"], r["same_ordered_top50"], r["unequal_rounded_scores"]), (1, 1, 0))
        self.assertGreater(r["raw_score_max_abs_diff"], 0)
