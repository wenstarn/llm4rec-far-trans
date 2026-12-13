import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import analyze


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.users = ["a", "b", "c"]
        self.assets = [f"i{i:02}" for i in range(12)]
        self.history = {"a": {"i01": 5}, "b": {"i01": 1}, "c": dict.fromkeys(self.assets[:4], 1)}
        self.truth = {"a": {"i01", "i10", "ineligible"}, "c": set(self.assets)}
        self.rankings = {name: {uid: self.assets[:10] for uid in self.users}
                         for name in ("one_hot", "qwen3")}
        self.rankings["qwen3"]["a"][:2] = ["i01", "i00"]
        self.flags = {"one_hot": dict(zip(self.users, [True, False, True])), "qwen3": None}

    def evaluate(self):
        return analyze(self.users, self.assets, self.history, self.truth, self.rankings, self.flags)

    def test_denominators_repeats_and_ideal_at_10(self):
        tables, short, records, pairs = self.evaluate()
        all_one, all_qwen = tables
        self.assertEqual(len(records), 6)
        # One of two targets hit at rank 2 for a, no targets for b, and
        # rank-perfect output for c with 12 targets (IDCG clips at 10).
        score_a = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(all_one["ndcg_at_10"], (score_a + 1) / 3)
        self.assertAlmostEqual(all_one["ndcg_at_10_nonempty"], (score_a + 1) / 2)
        self.assertAlmostEqual(all_one["recall_at_10"], (1 / 2 + 10 / 12) / 3)
        self.assertAlmostEqual(all_one["recall_at_10_nonempty"], (1 / 2 + 10 / 12) / 2)
        self.assertEqual(all_one["repeat_truth_users"], 2)
        self.assertEqual(all_one["repeat_recall_at_10"], 1)
        self.assertEqual(all_one["novel_truth_users"], 2)
        self.assertEqual(all_one["novel_recall_at_10"], (0 + 6 / 8) / 2)
        self.assertEqual(all_one["catalog_coverage"], 10 / 12)
        self.assertEqual(all_one["boundary_tie_frequency"], 2 / 3)
        self.assertIsNone(all_qwen["boundary_tie_frequency"])
        self.assertEqual(short[0]["users"], 2)
        self.assertEqual(short[0]["nonempty_truth_users"], 1)
        self.assertAlmostEqual(short[0]["ndcg_at_10"], score_a / 2)
        self.assertEqual(pairs["short_history"]["wins"], 1)
        self.assertEqual(pairs["short_history"]["ties"], 1)
        self.assertEqual(pairs["short_history_nonempty"]["ties"], 0)

    def test_duplicate_ineligible_and_truncated_rankings_rejected(self):
        valid = self.assets[:10]
        for invalid in [valid[:-1], valid[:-1] + [valid[0]], valid[:-1] + ["outside"]]:
            with self.subTest(invalid=invalid):
                self.rankings["one_hot"]["a"] = invalid
                with self.assertRaises(ValueError):
                    self.evaluate()

    def test_roster_and_tie_flag_must_cover_same_users(self):
        with self.assertRaisesRegex(ValueError, "boundary-tie"):
            self.flags["one_hot"].pop("b")
            self.evaluate()
        with self.assertRaisesRegex(ValueError, "rankings"):
            self.rankings["one_hot"].pop("b")
            self.evaluate()

    def test_empty_short_cohort_and_no_targets(self):
        self.history = {uid: dict.fromkeys(self.assets[:4], 1) for uid in self.users}
        self.truth = {}
        tables, short, _, pairs = self.evaluate()
        self.assertEqual(tables[0]["ndcg_at_10"], 0)
        self.assertIsNone(tables[0]["repeat_recall_at_10"])
        self.assertIsNone(short[0]["ndcg_at_10"])
        self.assertIsNone(pairs["short_history"]["mean_paired_difference"])
