import math

import numpy as np
import pandas as pd
import pytest
from test_stage0 import ASSETS, CUTOFF, event, write_table

from src.stage0_data import AsOfTables, load_split, starter
from src.stage1_features import Features, normalize


@pytest.fixture
def events():
    return {
        "u": [
            ("2021-05-22", "A00", "Buy"),
            ("2021-05-02", "A00", "Buy"),
            ("2021-05-25", "A01", "Buy"),
            ("2021-05-24", "A02", "Buy"),
            ("2021-05-12", "A00", "Sell"),
            ("2021-05-31", "A00", "Sell"),
            ("2021-05-20", "A04", "Sell"),
            ("2021-05-25", "A01", "Sell"),
        ],
        "market": [("2021-05-22", "A01", "Buy"), ("2021-05-24", "A01", "Buy")],
    }


@pytest.fixture
def features(events):
    return Features(["u", "cold"], ASSETS, events, CUTOFF)


def test_counts_decay_and_pair_missing(features):
    f = features
    assert f.buy_count[0, :3].tolist() == [2, 1, 1]
    assert f.sell_count[0, [0, 1, 4]].tolist() == [2, 1, 1]
    assert f.count("buy", 7)[0, :3].tolist() == [0, 1, 0]
    assert f.count("buy", 30)[0, 0] == 2
    assert f.count("sell", 7)[0, :2].tolist() == [1, 1]
    assert f.last_buy[0, 0] == 10
    score, _, _ = f.score({"id": "E04b", "tau": 30})
    np.testing.assert_allclose(score[0, 0], math.exp(-10 / 30) + math.exp(-1))
    assert score[0, 0] == pytest.approx(1.084411, abs=1e-6)
    assert f.last_decay(f.last_buy, 30)[0, 0] == pytest.approx(math.exp(-10 / 30))
    assert f.global_pop[1] == 2
    assert f.popularity(30, "events")[1] == 3
    table = f.pair_features(["u", "u", "cold"], ["A00", "A01", "A02"])
    a, b, empty = (table.iloc[j] for j in range(3))
    assert a.days_since_first_buy == 30
    assert a.number_of_repeated_buys == 1
    assert a.mean_buy_interval == a.median_buy_interval == a.last_buy_interval == 20
    assert a.has_sell_between_buys and a.last_interaction_is_sell
    assert not b.last_interaction_is_sell
    assert np.isnan(b.mean_buy_interval)
    assert np.isnan(empty.days_since_last_buy) and not empty.has_historical_buy
    assert np.isnan(empty.days_since_last_interaction)
    assert not empty.has_historical_sell and empty.count_buy_all == 0


@pytest.mark.parametrize("kind", ["E05a", "E05b"])
def test_sell_control_and_negative(features, kind):
    f = features
    config = {"id": kind, "tau": 30, "alpha": -1}
    score, components, ties = f.score(config)
    assert components["sell"][0, 4] == pytest.approx(math.exp(-12 / 30))
    assert score[0, 4] < 0
    assert f.rank(config, score, ties)[0, -1] == 4
    np.testing.assert_array_equal(
        f.score(dict(config, alpha=0))[0], f.score({"id": "E04b", "tau": 30})[0]
    )


@pytest.mark.parametrize("method", ["minmax", "rank"])
def test_normalization_and_fusion_endpoints(features, method):
    f = features
    np.testing.assert_array_equal(normalize(np.array([[0, 0, 0], [1, 1, 1]]), method), 0)
    a = normalize(np.array([1.0, 0, 0, 2]), method)
    assert a[1] == a[2] == 0 and a[3] == 1
    personal = {"id": "E03c"}
    fusion = {
        "id": "E06b",
        "window": 30,
        "measure": "buyers",
        "personal": personal,
        "normalization": method,
    }

    def ordering(config):
        score, _, ties = f.score(config)
        assert np.isfinite(score).all()
        return f.rank(config, score, ties)

    np.testing.assert_array_equal(ordering(dict(fusion, beta=0)), ordering(personal))
    pop = f.popularity(30)
    expected = f.default_order[np.argsort(-pop[f.default_order], kind="stable")]
    assert ordering(dict(fusion, beta=1))[0].tolist() == expected.tolist()


@pytest.mark.parametrize(
    "config",
    [
        {"id": "E01"},
        {"id": "E02"},
        {"id": "E03a"},
        {"id": "E03c"},
        {"id": "E04a"},
        {"id": "E04c"},
        {"id": "E05a", "alpha": 0.25},
        {"id": "E06a", "personal": {"id": "E03c"}, "window": 7, "measure": "events"},
        {"id": "E06b", "personal": {"id": "E04b"}, "window": 30, "measure": "buyers", "beta": 0.2},
    ],
)
def test_future_mutation_and_full_ranking(events, config):
    new = {uid: history[:] for uid, history in events.items()}
    new["u"] += [(CUTOFF, "A02", "Buy"), ("2021-06-02", "A04", "Sell")]
    new["future"] = [("2021-06-02", "A05", "Buy")]
    old_f, new_f = (Features(["u", "cold"], ASSETS, e, CUTOFF) for e in (events, new))
    expected, _, expected_ties = old_f.score(config)
    expected_rank = old_f.rank(config, expected, expected_ties)
    for f in (old_f, new_f):
        scores, _, ties = f.score(config)
        assert scores.shape == (2, 12) and np.isfinite(scores).all()
        ranks = f.rank(config, scores, ties)
        assert all(len(set(row[:10])) == 10 and set(row) == set(range(12)) for row in ranks)
        np.testing.assert_array_equal(scores, expected)
        np.testing.assert_array_equal(ranks, expected_rank)
    pd.testing.assert_frame_equal(
        old_f.pair_features(["u"], ["A02"]), new_f.pair_features(["u"], ["A02"])
    )


def test_baseline_ties_and_cold(features):
    f = features
    original = starter.recency_rankings(
        {key: {"eligible_asset_ids": ASSETS} for key in f.users},
        dict(zip(ASSETS, f.global_pop)),
        f._legacy_events,
        k=12,
    )
    for id_, key in (("E01", "latest_buy"), ("E02", "latest_buy_or_sell")):
        scores, _, ties = f.score({"id": id_})
        ordered = np.asarray(ASSETS)[f.rank({"id": id_}, scores, ties)]
        assert ordered[0].tolist() == original["u"][key]
        assert ordered[1].tolist() == np.asarray(ASSETS)[f.default_order].tolist()
    config = {"id": "E03a"}
    score, _, ties = f.score(config)
    assert f.rank(config, score, ties)[0, :3].tolist() == [0, 1, 2]


def test_completely_empty_history():
    f = Features(["u"], ASSETS, {}, CUTOFF)
    config = {"id": "E05a", "alpha": -1}
    score, _, ties = f.score(config)
    np.testing.assert_array_equal(score, 0)
    assert f.rank(config, score, ties)[0].tolist() == list(range(len(ASSETS)))
    row = f.pair_features(["u"], ["A00"]).iloc[0]
    assert np.isnan(row.days_since_first_buy) and np.isnan(row.last_buy_interval)


def test_loader_preserves_distinct_rows_with_same_transaction_id(tmp_path):
    write_table(
        tmp_path, "asset_information", [{"ISIN": i, "timestamp": "2021-01-01"} for i in ASSETS]
    )
    write_table(
        tmp_path,
        "close_prices",
        [{"ISIN": i, "timestamp": "2021-01-01", "closePrice": 1} for i in ASSETS],
    )
    write_table(tmp_path, "customer_information", [{"customerID": "u", "timestamp": "2021-01-01"}])
    buy = event("u", "A00", "2021-05-22", 1)
    records = [buy, buy, event("u", "A00", "2021-05-02", 1), event("u", "A00", "2021-05-31", -1)]
    write_table(tmp_path, "transactions", records)
    assets, _, _, truth, _, _, past = load_split(tmp_path, CUTOFF, 30, with_events=True)
    write_table(tmp_path, "transactions", records + [event("u", "A01", CUTOFF, 2)])
    _, _, _, changed_truth, _, _, unchanged_past = load_split(
        tmp_path, CUTOFF, 30, with_events=True
    )
    assert truth != changed_truth
    assert AsOfTables(tmp_path).split(CUTOFF, 30, with_events=True) == load_split(
        tmp_path, CUTOFF, 30, with_events=True
    )
    a, b = (Features(["u"], assets, rows, CUTOFF) for rows in (past, unchanged_past))
    np.testing.assert_array_equal(a.buy_count, b.buy_count)
    assert a.buy_count[0, 0] == 2
    config = {"id": "E04b", "tau": 30}
    sa, _, ta = a.score(config)
    sb, _, tb = b.score(config)
    np.testing.assert_array_equal(sa, sb)
    np.testing.assert_array_equal(a.rank(config, sa, ta), b.rank(config, sb, tb))
