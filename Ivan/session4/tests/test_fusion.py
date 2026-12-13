import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fusion
from fusion_metrics import aggregate, fixed_targets, paired, user_metrics


class FusionTests(unittest.TestCase):
    def test_row_minmax_and_constant(self):
        x = np.array([[8, 8, 8], [-2, 0, 6]])
        np.testing.assert_array_equal(fusion.minmax(x), [[.5, .5, .5], [0, .25, 1]])
        np.testing.assert_array_equal(fusion.minmax(2*x+3), fusion.minmax(x))
        with self.assertRaises(ValueError):
            fusion.minmax(np.array([[np.nan]]))

    def test_endpoints_and_fusion_preserve_stable_ties(self):
        pool = np.array([[3, 7, 1]])
        base = fusion.minmax(np.array([[9., 7., 7.]]))
        raw = np.array([[.4, .40000004, .8]])
        np.testing.assert_array_equal(fusion.fuse(pool, base, raw, 0), pool)
        np.testing.assert_array_equal(fusion.fuse(pool, base, raw, 1), [[1, 3, 7]])
        np.testing.assert_array_equal(fusion.fuse(pool, base, np.ones_like(raw), .5), pool)

    def test_fusion_uses_unrounded_intermediate_scores(self):
        pool = np.array([[3, 7, 1]])
        base = np.full((1, 3), .5)
        raw = np.array([[.4, .40000004, .8]])
        np.testing.assert_array_equal(fusion.fuse(pool, base, raw, .025), [[1, 7, 3]])

    def test_history_depth_and_fixed_attribution(self):
        history = [[1, 5, 0, 2, 4, 3], [3]]
        labels = fixed_targets([[5, 3, 8], []], history, 10)
        np.testing.assert_array_equal(labels[0, [5, 3, 8]], [1, 2, 3])
        pool = np.tile(np.arange(10), (2,1))
        self.assertFalse(fusion.indicator(pool, history, 5)[0,3])
        self.assertTrue(fusion.indicator(pool, history, None)[0,3])
        counts = np.column_stack([(labels==n).sum(axis=1) for n in (1,2,3)])
        m = user_metrics(pool, pool, labels, counts)
        row = aggregate(m, counts, np.ones(2, dtype=bool))
        self.assertEqual((row["last5_hits"],row["older_hits"],row["novel_hits"]), (1,1,1))
        self.assertEqual(row["recall_at_10"], .5)
        self.assertAlmostEqual(row["ndcg_at_10_nonempty"], row["ndcg_at_10"] * 2)
        self.assertAlmostEqual(row["last5_ndcg"]+row["older_ndcg"]+row["novel_ndcg"], row["ndcg_at_10"])
        self.assertEqual(row["changed_top10"], 0)

    def test_paired_resampling_reuses_user(self):
        a,b = np.array([0., .3, .4]), np.array([0., .2, .5])
        r = paired(a,b,resamples=151)
        self.assertEqual((r["wins"],r["losses"],r["ties"]), (1,1,1))
        sample = np.random.default_rng(42).integers(3,size=(151,3))
        np.testing.assert_allclose([r["ci_low"],r["ci_high"]],np.quantile((a-b)[sample].mean(axis=1),[.025,.975]))


class HistoryScoreTests(unittest.TestCase):
    def test_original_hw3_kernel_on_distinct_prefixes(self):
        sys.path.insert(0, str(fusion.REPO / "Ivan/session2"))
        import embedding_reranker as rr

        if not rr.torch.backends.mps.is_available():
            self.skipTest("MPS required for the unchanged HW3 kernel")
        # Orthogonal unit embeddings make both cosine aggregations analytically known.
        embeddings = rr.torch.eye(7, dtype=rr.torch.float32)
        pool = np.array([[1, 2, 6], [1, 2, 6]])
        histories = [[2, 0, 3, 5, 4, 1], [6]]
        for depth in (1, 3, 5, 10, None):
            scores = fusion.depth_scores(rr, embeddings, pool, histories, depth)
            for i, history in enumerate(histories):
                mask = np.isin(pool[i], history[:depth])
                np.testing.assert_array_equal(scores["maxsim"][i], mask)
                np.testing.assert_allclose(scores["meansim"][i], mask / np.sqrt(len(history[:depth])),
                                           rtol=1e-6, atol=1e-7)
