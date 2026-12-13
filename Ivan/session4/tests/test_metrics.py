import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SESSION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SESSION))
import analyze

# Shared starter is the primary-metric implementation used by analyze.py.
REPO = SESSION.parents[1]
if not (REPO / 'shared/far-trans/starter.py').is_file():
    REPO = Path.cwd()
spec = importlib.util.spec_from_file_location('i0_test_starter', REPO / 'shared/far-trans/starter.py')
starter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(starter)


class MetricsTests(unittest.TestCase):
    def test_components_and_empty_users(self):
        top = list('abcdefghij')
        pool = top + ['k']
        # r=2 repeat, r=4 novel, one covered target below 10, one absent target.
        row = analyze.per_user(top, pool, {'b', 'd', 'k', 'z'}, {'b', 'k', 'x'}, starter)
        empty = analyze.per_user(top, pool, set(), {'a'}, starter)
        summary = analyze.summarize([row, empty], starter)
        idcg = sum(1 / math.log2(rank + 1) for rank in [1, 2, 3, 4])
        self.assertAlmostEqual(summary['repeat_ndcg_contribution'], 1 / math.log2(3) / idcg / 2)
        self.assertAlmostEqual(summary['novel_ndcg_contribution'], 1 / math.log2(5) / idcg / 2)
        self.assertAlmostEqual(summary['ndcg_at_10_nonempty'], starter.ndcg10(top, {'b', 'd', 'k', 'z'}))
        self.assertEqual(summary['candidate_recall_at_50'], .375)
        self.assertEqual(summary['recall_at_10'], .25)
        self.assertEqual(summary['repeat_recall_at_10_nonempty'], .5)
        self.assertEqual(summary['novel_recall_at_10'], .25)
        self.assertAlmostEqual(summary['oracle_ndcg_at_10_nonempty'], (1 + 1/math.log2(3) + .5)/idcg)
        self.assertEqual(summary['empty_truth_users'], 1)
        self.assertEqual(summary['repeat_candidate_recall_at_50_micro'], 1)
        self.assertEqual(summary['novel_candidate_recall_at_50_micro'], .5)
        self.assertEqual(summary['users_with_novel_targets'], 1)
        self.assertEqual(summary['candidate_recall_at_50_micro'], .75)

    def test_class_nonempty_denominator_and_no_hits(self):
        top = list('abcdefghij')
        novel_only = analyze.per_user(top, top, {'a'}, {}, starter)
        repeat_miss = analyze.per_user(top, top, {'z'}, {'z'}, starter)
        summary = analyze.summarize([novel_only, repeat_miss], starter)
        self.assertEqual(summary['novel_recall_at_10_nonempty'], 1)
        self.assertEqual(summary['novel_recall_at_10'], .5)
        self.assertEqual(summary['repeat_recall_at_10_nonempty'], 0)
        self.assertEqual(repeat_miss['oracle_ndcg_at_10'], 0)
        self.assertIsNone(analyze.summarize([novel_only], starter)['repeat_recall_at_10_nonempty'])

    def test_candidate_order_and_membership(self):
        cbf = np.arange(50).reshape(1, -1)
        reranked = cbf[:, ::-1]
        analyze.audit_reranker(reranked, cbf.copy(), cbf)
        with self.assertRaisesRegex(ValueError, 'input order'):
            analyze.audit_reranker(reranked, reranked.copy(), cbf)
        with self.assertRaisesRegex(ValueError, 'permutation'):
            analyze.audit_reranker(cbf + 1, cbf.copy(), cbf)
        for bad in [cbf[:, :-1], cbf - 1, cbf.astype(float), cbf + 2, np.zeros_like(cbf)]:
            with self.subTest(bad=bad.shape), self.assertRaises(ValueError):
                analyze.audit_order(bad, 1, 51)

    def test_archived_pool_differences(self):
        original = list(range(50))
        changed = original.copy()
        changed[-1] = 50
        result = analyze.compare_pools([original, original[::-1], changed], [original] * 3)
        self.assertEqual(result['identical_order_users'], 1)
        self.assertEqual(result['identical_set_users'], 2)
        self.assertEqual(result['different_positions_total'], 51)
        self.assertEqual(result['symmetric_difference_total'], 2)

    def test_align_axes_and_reject_wrong_users(self):
        users, items = ['u1', 'u2'], [f'asset_{k:02}' for k in range(50)]
        order = np.stack([np.roll(np.arange(50), 3), np.arange(49, -1, -1)])
        expected = 49 - order[[1, 0]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'method.npz'
            np.savez(path, users=users[::-1], items=items[::-1], order=order,
                     candidate_order=order, seconds=3.)
            aligned, pool, seconds = analyze.read_method(path, users, items, True)
            self.assertEqual(seconds, 3.)
            self.assertTrue(np.array_equal(aligned, expected))
            self.assertTrue(np.array_equal(pool, expected))
            with self.assertRaisesRegex(ValueError, 'split'):
                analyze.read_method(path, ['u1', 'u3'], items)
