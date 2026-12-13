"""Temporal and representation regression checks on the teaching starter's tiny fixture."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "session3"))
from run_experiments import hw2, starter
from test_starter import write_fixture


def append_csv(root, name, rows):
    with (root / name).open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)


def buy(asset, transaction_id, day):
    return ["U1", asset, str(transaction_id), "Buy", day, "100", "1", "Branch", "XATH"]


def encode_tuple_indicators(texts):
    return np.eye(len(texts)), {}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        write_fixture(self.root)

    def load(self):
        return starter.load_data(self.root, hw2.CUTOFF, hw2.HORIZON_DAYS)

    def test_strict_asof_snapshot_positive_price_and_warm_roster(self):
        append_csv(self.root, "asset_information.csv", [
            ["A", "A", "A", "Future", "", "", "", "", hw2.CUTOFF],
        ])
        append_csv(self.root, "close_prices.csv", [
            ["N", "2021-05-30", "0"], ["N", hw2.CUTOFF, "1"],
        ])
        assets, profiles, history, _, _, _ = self.load()
        self.assertEqual(set(assets), set("ABCDEFGHIJKL"))
        self.assertEqual(assets["A"]["timestamp"], "2021-05-20")
        self.assertEqual(profiles["U1"]["timestamp"], "2021-05-25")
        self.assertNotIn("U4", profiles)
        self.assertIn("U3", profiles)
        users = starter.select_users(profiles, history, "warm", 2, None)
        self.assertEqual(set(users), {"U1", "U2"})
        self.assertEqual(starter.select_users(profiles, history, "warm", 1, None), users[:1])

    def test_half_open_truth_exclusions_and_repeats(self):
        append_csv(self.root, "transactions.csv", [
            buy("A", 30, "2021-05-31"), buy("F", 31, hw2.CUTOFF),
            buy("G", 32, "2021-06-30"), buy("H", 33, "2021-07-01"),
            buy("I", -34, hw2.CUTOFF), buy("N", 35, hw2.CUTOFF),
        ])
        assets, _, history, truth, end, excluded = self.load()
        self.assertEqual(end, "2021-07-01")
        self.assertEqual(excluded["exact_duplicate_rows"], 1)
        self.assertEqual(excluded["reconstructed_initial_position_rows"], 2)
        self.assertEqual(history["U1"], {"A": 2, "B": 1, "C": 1})
        self.assertEqual(truth["U1"], {"A", "E", "F", "G"})
        self.assertEqual(set(history["U1"]) & truth["U1"], {"A"})
        self.assertEqual(starter.popularity_scores(history, assets)["A"], 2)
        events = starter.scan_recent_events(self.root, hw2.CUTOFF, assets)
        self.assertTrue(all(day < hw2.CUTOFF for seq in events.values() for day, _, _ in seq))
        self.assertNotIn("B", history["U2"])
        self.assertIn(("2021-05-05", "B", "Sell"), events["U2"])

    def test_future_changes_leave_every_ranking_unchanged(self):
        def rank():
            assets, profiles, history, truth, _, _ = self.load()
            users = starter.select_users(profiles, history, "warm", 2, None)
            popularity = starter.popularity_scores(history, assets)
            features = {isin: starter.tokens(row) for isin, row in assets.items()}
            contexts, rankings = starter.contexts_for(
                users, assets, profiles, history, features, popularity, hw2.CUTOFF, 50, False
            )
            events = starter.scan_recent_events(self.root, hw2.CUTOFF, assets)
            recency = starter.recency_rankings(contexts, popularity, events)
            representations, _ = hw2.predict(
                starter, users, assets, history, popularity, encode_tuple_indicators
            )
            for uid in users:
                rankings[uid].update(recency[uid], **representations[uid])
            return truth, rankings

        before_truth, before_rankings = rank()
        write_fixture(self.root, future_variant="mutated")
        append_csv(self.root, "asset_information.csv", [
            ["A", "A", "A", "Future", "New", "", "Unknown", "", hw2.CUTOFF],
        ])
        after_truth, after_rankings = rank()
        self.assertNotEqual(before_truth, after_truth)
        self.assertEqual(before_rankings, after_rankings)
        self.assertEqual(set(before_rankings["U1"]), set(hw2.BASELINES + hw2.METHODS))

    def test_distinct_isins_with_identical_metadata_each_cast_a_vote(self):
        assets, _, history, _, _, _ = self.load()
        self.assertEqual(hw2.feature_values(assets["A"]), hw2.feature_values(assets["C"]))
        popularity = starter.popularity_scores(history, assets)
        def rank():
            result, _ = hw2.predict(
                starter, ["U1"], assets, history, popularity, encode_tuple_indicators
            )
            return result["U1"]
        first = rank()
        # A and C share a tuple. Two votes beat the single vote for B, and
        # popularity breaks the A/C tie. Collapsing historical tuples would put B second.
        self.assertEqual(first["qwen3"][:3], ["A", "C", "B"])
        history["U1"]["B"] = 20
        self.assertEqual(first, rank())
