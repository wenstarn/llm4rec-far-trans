from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import metadata_inputs, rankings_for, recency_scores, starter


class ScoresTest(unittest.TestCase):
    def setUp(self):
        self.ids = [f"i{k:02}" for k in range(12)]
        self.pop = dict(zip(self.ids, range(12)))

    def test_exact_boundary_and_method_specific_tie_break(self):
        tied = np.array([3.0] * 9 + [1.0, 1.0, 0.0])
        near = tied.copy()
        near[9] = np.nextafter(1.0, 2.0)
        ranks, flags = rankings_for("qwen3", np.stack([tied, near]), self.ids,
                                   ["tie", "near"], self.pop)
        # Higher popularity wins only at exactly equal score.
        self.assertEqual(ranks["tie"], self.ids[8::-1] + [self.ids[10]])
        self.assertEqual(ranks["near"], self.ids[8::-1] + [self.ids[9]])
        self.assertEqual(flags, {"tie": True, "near": False})
        ranks, flags = rankings_for("cbf", tied, self.ids, ["tie"], self.pop)
        self.assertEqual(ranks["tie"], self.ids[:10])
        self.assertEqual(flags, {"tie": True})

    def test_latest_date_per_asset_prefix_and_popularity_fill(self):
        events = [("2021-05-01", "i02", "Sell"), ("2021-04-04", "i00", "Buy"),
                  ("2021-03-01", "i01", "Buy"), ("2021-04-04", "i01", "Buy"),
                  ("2021-03-01", "i00", "Buy")]
        index = {isin: i for i, isin in enumerate(self.ids)}
        counts = np.array([self.pop[isin] for isin in self.ids])
        fill = counts - (counts.max() + 1)
        buy, either = recency_scores(events, index, fill)
        expected = starter.recency_rankings({"u": {"eligible_asset_ids": self.ids}},
                                           self.pop, {"u": events})["u"]
        for method, scores in [("latest_buy", buy), ("latest_buy_or_sell", either)]:
            ranking, _ = rankings_for(method, scores, self.ids, ["u"], self.pop)
            self.assertEqual(ranking["u"], expected[method])
        self.assertEqual(expected["latest_buy"][:4], ["i00", "i01", "i11", "i10"])
        self.assertEqual(expected["latest_buy_or_sell"][:4], ["i02", "i00", "i01", "i11"])
        self.assertTrue(np.all(fill < 0))

    def test_metadata_tuple_index_and_one_vote_per_distinct_historical_isin(self):
        # Metadata dictionary and historical counts deliberately use non-ISIN order.
        assets = {"c": {"assetCategory": "Equity", "sector": " nAn "},
                  "b": {"assetCategory": "Bond"},
                  "a": {"assetCategory": " Equity ", "sector": "Not_Available"}}
        history = {"u": {"c": 2, "a": 5, "b": 1}}
        tuples, rows, historical_rows = metadata_inputs(["a", "b", "c"], assets, ["u"], history)
        self.assertEqual(tuples, [("Equity", "[MISSING]", "[MISSING]", "[MISSING]"),
                                  ("Bond", "[MISSING]", "[MISSING]", "[MISSING]")])
        self.assertEqual(rows, [0, 1, 0])
        self.assertEqual(historical_rows, [[0, 1, 0]])
