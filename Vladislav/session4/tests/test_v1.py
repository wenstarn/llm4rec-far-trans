"""Regression tests for the two-asset tie, paired statistics and frozen FKN settings."""
import csv
import io
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stability import hw2, restore_two_isin_tie
from v1_analysis import METRICS, paired_bootstrap, read_pairs, summarize
from official_v1 import configuration, HERE


class StabilityTest(unittest.TestCase):
    def test_equal_cosines_for_two_unit_vectors(self):
        for c in (-0.8, 0.0, 0.33, 1.0):
            vectors = np.array([[1., 0.], [c, math.sqrt(1 - c*c)]])
            actual = hw2.centroid_scores(vectors, [[0, 1]])[0]
            np.testing.assert_allclose(actual, [math.sqrt((1+c)/2)]*2, rtol=1e-14)
        np.testing.assert_array_equal(hw2.centroid_scores([[1., 0.], [-1., 0.]], [[0, 1]]), [[0., 0.]])

    def test_only_two_historical_tuple_classes_get_the_shared_score(self):
        hi, lo = 1., np.nextafter(np.nextafter(1., 0.), 0.)
        scores = np.array([[hi, hi, lo, lo, .8]]*4)
        tuples = np.array([3, 3, 8, 8, 9])
        corrected = restore_two_isin_tie(scores, tuples, [[1, 2], [0, 1], [1, 2, 4], [0]])
        mean = (hi+lo)/2
        np.testing.assert_array_equal(corrected[0], [mean, mean, mean, mean, .8])
        np.testing.assert_array_equal(corrected[1:], scores[1:])
        self.assertEqual(scores[0, 0], hi)
        ids = list("abcde")
        pop = dict(zip(ids, [1, 2, 3, 3, 99]))
        self.assertEqual(hw2.top10(ids, corrected[0], pop), list("cdbae"))


def mock_csv(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    path = Mock()
    path.open.return_value = stream
    return path


def rows():
    data = []
    for method in ("qwen3", "one_hot"):
        for uid, size, target in [("b", 2, 0), ("a", 1, 1)]:
            hit = int(uid == "a" and method == "qwen3")
            data.append(dict(method=method, user_id=uid, cohort_users=2, history_size=size,
                             relevant_count=target, repeat_count=target, novel_count=0,
                             hits=hit, repeat_hits=hit, novel_hits=0, ndcg_at_10=hit,
                             recall_at_10=hit, repeat_recall_at_10=hit if target else "",
                             novel_recall_at_10=""))
    return data


class PairedTests(unittest.TestCase):
    def test_alignment_denominators_and_empty_strata(self):
        data = read_pairs(mock_csv(rows()), ["a", "b"])
        np.testing.assert_array_equal(data[0][:, 0], [1, 2])
        table, paired = summarize(data, "test", "original")
        pairs = {(r["history_group"], r["truth_scope"], r["metric"]): r for r in paired}
        p = pairs["1-3", "all", "ndcg_at_10"]
        self.assertEqual((p["paired_users"], p["wins"], p["losses"], p["ties"]), (2, 1, 0, 1))
        self.assertEqual((p["delta_qwen3_minus_one_hot"], p["ci95_low"], p["ci95_high"]), (.5, 0, 1))
        self.assertEqual(pairs["1-3", "nonempty", "ndcg_at_10"]["delta_qwen3_minus_one_hot"], 1)
        self.assertEqual(pairs["all", "all", "repeat_recall_at_10"]["paired_users"], 1)
        self.assertEqual(pairs["all", "all", "novel_recall_at_10"]["paired_users"], 0)
        self.assertIsNone(pairs["3", "all", "ndcg_at_10"]["ci95_low"])
        empty_arm = next(r for r in table if r["history_group"] == "3")
        self.assertTrue(all(empty_arm[k] is None for k in METRICS))

    def test_reject_missing_duplicate_or_unmatched_history_targets(self):
        r = rows()
        for bad in (r[:-1], r+[r[0]], [dict(r[0], history_size=3), *r[1:]],
                    [dict(r[0], relevant_count=1, novel_count=1, novel_recall_at_10=0), *r[1:]]):
            with self.assertRaises(ValueError):
                read_pairs(mock_csv(bad), ["a", "b"])

    def test_bootstrap_per_user_differences(self):
        delta = np.array([-.8, -.5, .1, .25, .4, .9, .7])
        rng = np.random.default_rng(42)
        estimates = [rng.choice(delta, size=len(delta)).mean() for _ in range(1000)]
        np.testing.assert_array_equal(paired_bootstrap(delta), np.percentile(estimates, [2.5, 97.5]))


class FreezeTest(unittest.TestCase):
    def test_official_configuration_is_the_v0_pair(self):
        config = configuration(HERE / "results/V0")
        self.assertEqual(config["methods"], ["one_hot","qwen3"])
        self.assertEqual(config["variant"], "V0 original")
        self.assertEqual(config["protocol"]["users"], 433)
        self.assertEqual(config["protocol"]["eligible_assets"], 785)
        self.assertEqual(config["sensitivity"], "June development only")
        self.assertEqual(config["bootstrap"]["resamples"], 1000)
        self.assertEqual(config["encoder"]["settings"]["dtype"], "float16")
