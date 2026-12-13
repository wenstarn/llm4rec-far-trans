"""Scientific checks on the June histories, comparisons and fixed candidate pools."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_fusion import last_distinct_buys
from fusion_comparisons import RANK_DISCOUNTS, array_for, compare, contrasts, matched_pairs, rounding_effect, short_history_checks
from fusion_metrics import paired, user_metrics


class FusionAnalysisTests(unittest.TestCase):
    def test_latest_buy_ties_cutoff_and_distinctness(self):
        events = [("2021-05-01", "A", "Buy"), ("2021-05-31", "C", "Buy"),
                  ("2021-05-31", "B", "Buy"), ("2021-06-01", "A", "Buy"),
                  ("2021-05-31", "A", "Sell"), ("2021-05-15", "C", "Buy")]
        self.assertEqual([item for item, _ in last_distinct_buys(events, "2021-06-01")], ["B", "C", "A"])
        self.assertEqual(last_distinct_buys([], "2021-06-01"), [])

    def test_singleton_configuration_axis_required(self):
        archive = {"configurations": np.array(["b", "a"]), "ndcg_at_10": np.array([[1], [2]])}
        np.testing.assert_array_equal(array_for(archive, "a"), [2])
        for bad in (["a", "a"], ["b", "c"]):
            with self.assertRaises(ValueError):
                array_for({**archive, "configurations": np.array(bad)}, "a")

    def test_paired_scope_bootstrap_and_relative_difference(self):
        comparator = np.array([0., .2, .4, 0.])
        method = np.array([0., .3, .5, 0.])
        nonempty = compare(method[1:3], comparator[1:3])
        self.assertEqual((nonempty["wins"], nonempty["losses"], nonempty["ties"]), (2, 0, 0))
        for field in ("delta", "ci_low", "ci_high"):
            self.assertAlmostEqual(nonempty[field], .1)
        full = compare(method, comparator)
        self.assertAlmostEqual(full["relative_pct"], 100 / 3)
        self.assertEqual(full["ties"], 2)
        self.assertGreater(nonempty["ci_low"], full["ci_low"])
        with self.assertRaises(ValueError):
            compare(method, comparator[:2])

    def test_equal_hit_counts_can_hide_replacements(self):
        labels = np.array([[3, 3, 3, 0, 0], [1, 0, 0, 0, 0]])
        top = np.array([[2, 0], [0, 3]])
        ref = np.array([[0, 1], [3, 0]])
        stats = matched_pairs(top, ref, labels, np.array([True, True]))
        novel = stats["novel"]
        self.assertEqual(tuple(novel[k] for k in ("retained", "gained", "lost", "down")), (1, 1, 1, 1))
        self.assertAlmostEqual(sum(novel[k] for k in ("gained_ndcg", "lost_ndcg", "retained_position_delta")), 0)
        self.assertAlmostEqual(stats["last5"]["retained_position_delta"], (1-RANK_DISCOUNTS[1])/2)
        active = matched_pairs(top, ref, labels, np.array([False, True]))
        self.assertEqual(active["novel"]["gained"], 0)

    def test_interaction_paired_before_bootstrap(self):
        base = np.array([.5, .5])
        diff = contrasts(np.array([.75, .5]), base, np.array([.5, .25]), base, base)
        np.testing.assert_array_equal(diff["Interaction"], [.25, .25])
        result = paired(diff["Interaction"], np.zeros(2), resamples=153)
        self.assertEqual(tuple(result[k] for k in ("wins", "losses", "ties", "ci_low", "ci_high")),
                         (2, 0, 0, .25, .25))

    def test_short_histories_checked_beyond_top10_and_across_metrics(self):
        names = [f"{s}_d{d}_a0.025" for s in ("maxsim", "recent") for d in (3, 5)]
        archive = {"configurations": np.array(names), "order": np.tile(np.arange(50), (4, 3, 1)),
                   "older_hits": np.zeros((4, 3))}
        archive["order"][1, 0, 48:] = [49, 48]
        archive["older_hits"][3, 1] = 1
        archive["older_hits"][1, 2] = 1
        checks = short_history_checks(archive, np.array([True, True, False]))
        self.assertEqual(checks["maxsim"], {"order": 1, "older_hits": 0})
        self.assertEqual(checks["recent"], {"order": 0, "older_hits": 1})

    def test_denominators_include_targets_outside_the_pool_and_empty_users(self):
        # Last5 and Novel hit at ranks 1 and 2. A third, Older target is outside the pool.
        labels = np.zeros((2, 11), dtype=int)
        labels[0, [0, 1, 10]] = [1, 3, 2]
        order = np.tile(np.arange(10), (2, 1))
        m = user_metrics(order, order, labels, np.array([[1, 1, 1], [0, 0, 0]]))
        expected = (1 + 1 / np.log2(3)) / (1 + 1 / np.log2(3) + .5)
        np.testing.assert_allclose(m["ndcg_at_10"], [expected, 0])
        np.testing.assert_allclose(m["recall_at_10"], [2 / 3, 0])
        np.testing.assert_allclose(m["repeat_recall_at_10"], [.5, 0])
        np.testing.assert_allclose(m["novel_recall_at_10"], [1., 0])
        np.testing.assert_allclose(m["last5_ndcg"] + m["older_ndcg"] + m["novel_ndcg"], m["ndcg_at_10"])

    def test_rounding_preserves_source_order_but_can_change_hit_position(self):
        # A tiny raw advantage moves the only relevant item from rank 2 to rank 1 without rounding.
        scores = np.array([[1., 1.0000001] + [0.] * 8])
        pool = np.arange(10)[None, :]
        labels = np.zeros_like(pool)
        labels[0, 1] = 3
        effect = rounding_effect(pool, scores, pool.copy(), labels, np.array([[0, 0, 1]]))
        self.assertEqual(effect["changed_top10"], 1)
        self.assertEqual(effect["changed_top10_set"], 0)
        self.assertEqual(effect["changed_user_ndcg"], 1)
        self.assertAlmostEqual(effect["delta_unrounded_minus_saved"], 1 - 1 / np.log2(3))
