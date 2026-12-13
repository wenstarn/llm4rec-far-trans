"""Synthetic checks of the June V2 catalog, full-IDCG oracle and within-tuple permutation."""
import io
import itertools
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2 import expected_ndcg, failure_case, starter, upper_bound, within_tuple_positions
from v2_catalog import catalog_tables, extended_rows, hw2


class CatalogTests(unittest.TestCase):
    def test_strict_snapshot_and_missing_extra_fields(self):
        path = Mock()
        path.open.return_value = io.StringIO(
            "ISIN,assetCategory,assetSubCategory,sector,industry,assetName,marketID,timestamp\n"
            "A,Stock,,, , Not_Available ,X,2021-05-01\n"
            "A,Stock,,, ,future name,Y,2021-06-01\n")
        meta = {"asset_ids": ["A"], "tuples": [["Stock"]+[hw2.MISSING]*3], "asset_tuple_indices": [0]}
        rows = extended_rows(path, meta, "2021-06-01")
        self.assertEqual(rows[0], ("Stock", hw2.MISSING, hw2.MISSING, hw2.MISSING, hw2.MISSING, "X"))

    def test_equal_fields_refinement_and_missing_denominators(self):
        common = ("Stock", hw2.MISSING, "E", "I")
        other = ("Bond", "A", "B", "C")
        rows = [common+("a","x"), common+("a","y"), common+("b","x"), other+("a","x")]
        tables = catalog_tables(rows)
        self.assertEqual([r["distinct_tuples"] for r in tables["catalog_summary"]], [2,3,4])
        self.assertEqual([r["nonunique_assets"] for r in tables["catalog_summary"]], [3,2,0])
        base = tables["catalog_summary"][0]
        self.assertEqual(base["mean_group_size"], 2)
        self.assertEqual(base["mean_group_size_per_asset"], 2.5)
        missing = next(r for r in tables["missingness"] if r["stratum"] == "incomplete")
        self.assertEqual((missing["assets"], missing["distinct_tuples"], missing["nonunique_asset_share"]), (3,1,1))
        self.assertEqual(tables["field_coverage"][1]["coverage"], 0.25)


class TargetTests(unittest.TestCase):
    def test_group_cutoff_and_precedence_of_failure_categories(self):
        ids = [f"A{i:02}" for i in range(12)] + ["B", "C"]
        groups = {i:i[0] for i in ids}
        popularity = dict.fromkeys(ids, 1)
        popularity["A11"] = 2
        positions, _ = within_tuple_positions(ids[::-1], groups, popularity)
        self.assertEqual([positions[i] for i in ("A11","A00","A08","A09")], [1,2,10,11])
        picks = {"A11","B"}
        cases = [failure_case(i, picks, {"A","B"}, groups, positions) for i in ("A11","A09","A08","C")]
        self.assertEqual(cases, ["hit","structurally_unreachable","tuple_present_other_isin","tuple_absent"])

    def test_optimistic_bound_keeps_all_targets_in_idcg(self):
        self.assertAlmostEqual(upper_bound(2, 3), 0.7653606369886217)
        self.assertEqual(upper_bound(0, 0), 0)
        self.assertEqual(upper_bound(0, 2), 0)
        self.assertEqual(upper_bound(10, 12), 1)
        self.assertLess(upper_bound(9, 12), 1)

    def test_uniform_expectation_with_interleaved_and_truncated_tuples(self):
        groups = {i:g for g, items in {"A":"abc", "B":"de", "F":"f"}.items() for i in items}
        sizes = {"A":3, "B":2, "F":1}
        truth = {"c","d","f"}
        layouts = [[a[0], b[0], a[1]] for a in itertools.permutations("abc") for b in itertools.permutations("de")]
        average = sum(starter.ndcg10(layout, truth) for layout in layouts)/len(layouts)
        self.assertAlmostEqual(expected_ndcg(["a","e","b"], truth, groups, sizes), average)
        self.assertEqual(expected_ndcg(["a","e","b"], set(), groups, sizes), 0)

    def test_uniform_rule_can_recommend_a_fixed_order_blocked_target(self):
        ids = [f"A{i:02}" for i in range(11)]
        self.assertAlmostEqual(expected_ndcg(ids[:10], {ids[-1]}, dict.fromkeys(ids, 0), {0:11}),
                               sum(1/math.log2(j+2) for j in range(10))/11)
        self.assertEqual(upper_bound(0,1), 0)

    def test_multiple_targets_in_partially_visible_tuple(self):
        groups = dict(a="A", b="A", c="A", d="B", e="B", f="F")
        sizes = dict(A=3, B=2, F=1)
        truth = {"b","c","e","f"}
        layouts = [[a[0], b[0], a[1]] for a in itertools.permutations("abc")
                   for b in itertools.permutations("de")]
        exact = sum(starter.ndcg10(layout, truth) for layout in layouts) / len(layouts)
        self.assertAlmostEqual(expected_ndcg(["a","d","b"], truth, groups, sizes), exact)
