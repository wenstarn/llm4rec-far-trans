"""Synthetic Stage 4 contract tests."""

import logging

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRanker

from src.stage0_data import ROOT, read_json
from src.stage2_models import fit
from src.stage4 import columns_for
from src.stage4_features import GROUPS, SnapshotFeatures, prices_asof
from src.stage4_ranker import OBJECTIVES, fit_run, pool_for, score_model
from src.stage4_store import (
    Slice,
    atomic,
    checked,
    commit,
    stage_features,
    temporal_plan,
    training_mask,
)

CUTOFF = "2021-01-01"
ITEMS = [f"A{i:02}" for i in range(12)]
CONFIG = read_json(ROOT / "configs/stage4.json")


@pytest.fixture
def snapshot():
    assets = {
        i: {
            "timestamp": "2020-12-01",
            "assetName": f"issuer {i}",
            "assetShortName": i,
            "assetCategory": "stock",
            "sector": "tech",
            "industry": "hardware",
        }
        for i in ITEMS
    }
    prices = pd.DataFrame(
        [
            (i, date, close)
            for i in ITEMS
            for date, close in (
                ("2020-12-02", 10),
                ("2020-12-24", 13),
                ("2020-12-30", 15),
                ("2020-12-31", 16),
            )
        ],
        columns=["ISIN", "timestamp", "closePrice"],
    )
    events = {
        "repeat": [
            ("2020-12-04", ITEMS[0], "Buy"),
            ("2020-12-04", ITEMS[0], "Buy"),
            ("2020-12-09", ITEMS[0], "Sell"),
            ("2020-12-12", ITEMS[0], "Buy"),
            ("2020-12-26", ITEMS[1], "Sell"),
        ],
        "new": [("2020-12-20", ITEMS[1], "Buy"), ("2020-12-20", ITEMS[2], "Buy")],
        "inactive": [("2020-12-20", ITEMS[2], "Buy"), ("2020-12-20", ITEMS[0], "Buy")],
    }
    truth = {"repeat": {ITEMS[0]}, "new": {ITEMS[3], ITEMS[4]}}
    protocol = {"cutoff": CUTOFF, "end_exclusive": "2021-01-31", "protocol_hash": "synthetic"}
    data = Slice(protocol, list(events), ITEMS, {"repeat": {ITEMS[0]: 3}}, truth, assets, events)
    return data, prices


def fitted_features(data, prices):
    provider = SnapshotFeatures(data.events, data.assets, prices, data.cutoff)
    provider.models = {name: fit(provider.cf, config) for name, config in CONFIG["cf"].items()}
    return provider, provider.batch(data.users)


def test_features_point_in_time(snapshot):
    data, prices = snapshot
    before, features = fitted_features(data, prices)
    data.events["new"].append((CUTOFF, ITEMS[-1], "Buy"))
    data.truth["new"].add(ITEMS[-1])
    prices.loc[len(prices)] = [ITEMS[0], CUTOFF, 1_000_000]
    after, changed = fitted_features(data, prices)
    np.testing.assert_array_equal(before.cf.co, after.cf.co)
    assert before.items == after.items
    assert features.keys() == changed.keys()
    for name in features:
        np.testing.assert_allclose(features[name], changed[name], equal_nan=True)
    assert features["behavior__days_since_last_buy"][0, 0] == 20
    assert features["behavior__count_buy_all"][0, 0] == 3
    assert features["behavior__interval_median"][0, 0] == 8
    assert features["behavior__interval_count"][0, 0] == 1
    assert np.isnan(features["behavior__interval_median"][1, 1])
    assert features["behavior__historical_unique_buyers"][0, 0] == 2
    assert features["context__user_unique_buy"][1, 0] == 2
    assert features["content__assetCategory_latest"][1, 0] == 1
    assert columns_for(list(features), GROUPS[:1])
    assert {col.split("__")[0] for col in columns_for(list(features), GROUPS[:3])} == set(
        GROUPS[:3]
    )


def test_prices_stale_and_irregular(snapshot):
    _, prices = snapshot
    values = prices_asof(prices, ITEMS + ["missing"], CUTOFF)
    assert values.loc[ITEMS[0], "price"] == 16
    assert values.loc[ITEMS[0], "return_7"] == pytest.approx(16 / 13 - 1)
    assert values.loc[ITEMS[0], "vol_n_30"] == 1
    assert np.isnan(values.loc[ITEMS[0], "vol_30"])
    assert values.loc["missing", "missing"] == 1
    stale = prices_asof(prices, ITEMS, "2021-01-15")
    assert stale.loc[ITEMS[0], "stale"] == 1
    assert np.isnan(stale.loc[ITEMS[0], "return_7"])


def test_negative_sampling_and_query_order(snapshot):
    data, prices = snapshot
    _, features = fitted_features(data, prices)
    labels = data.labels(data.users)
    first = training_mask(labels, features, np.random.default_rng(42), 4, 3)
    second = training_mask(labels, features, np.random.default_rng(42), 4, 3)
    assert first[labels == 1].all()
    np.testing.assert_array_equal(first, second)
    assert first.sum() == labels.sum() + 21
    assert first[0, 1] or features["behavior__count_buy_all"][0, 1] == 0
    assert data.active == ["repeat", "new"]
    assert np.all(labels[-1] == 0)


def test_temporal_plan_and_checkpoints(tmp_path):
    spec = read_json(ROOT / "configs/stage0.json")
    assert temporal_plan(spec)[1] == "2021-04-30"
    spec["future_slices"]["train"][-1]["end_exclusive"] = "2021-05-01"
    with pytest.raises(ValueError, match="Overlapping"):
        temporal_plan(spec)

    file = tmp_path / "artifact"

    def interrupted(path):
        path.write_text("partial")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        atomic(file, interrupted)
    assert not file.exists()
    assert checked(tmp_path, "one", ["artifact"]) is None
    atomic(file, lambda p: p.write_text("finished"))
    commit(tmp_path, "one", ["artifact"])
    assert checked(tmp_path, "one", ["artifact"])
    with pytest.raises(RuntimeError, match="Incompatible"):
        checked(tmp_path, "different-cutoff", ["artifact"])
    file.write_text("damaged")
    assert checked(tmp_path, "one", ["artifact"]) is None


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_cpu_fit_score_load_and_resume(tmp_path, snapshot, objective):
    data, prices = snapshot
    config = {**CONFIG, "batch_users": 2, "threads": 2, "early_stopping_rounds": 2}
    logger = logging.getLogger("test-stage4")
    train_path, val_path = tmp_path / "train", tmp_path / "validation"
    train = stage_features(train_path, data, prices, config, "v1", "train", "full", logger)
    val = stage_features(val_path, data, prices, config, "v1", "evaluation", "full", logger)
    columns = columns_for(train["columns"], ["behavior"])
    pool = pool_for([(train_path, train), (train_path, train)], columns)
    assert pool.num_row() == 48
    model = {
        "objective": objective,
        "iterations": 8,
        "groups": ["behavior"],
        "seed": 42,
        "depth": 3,
        "learning_rate": 0.1,
        "l2_leaf_reg": 3,
    }
    path = tmp_path / "run"
    args = (
        path,
        "key",
        config,
        [(train_path, train)],
        (val_path, val),
        model,
        columns,
        "CPU",
        data,
        np.zeros(len(ITEMS)),
        {"dataset_version": "v1"},
    )
    record = fit_run(*args)
    assert 0 < record["trees"] <= 8
    assert "ndcg_at_10" in record["validation"]
    assert record["dataset_version"] == "v1"
    loaded = CatBoostRanker().load_model(path / "model.cbm")
    before, ranks = score_model(loaded, val_path, val, np.zeros(len(ITEMS)), 2)
    assert before.shape == (3, 12)
    assert np.isfinite(before).all()
    assert np.all(np.sort(ranks, axis=1) == np.arange(len(ITEMS)))
    data.truth["repeat"] = {ITEMS[-1]}
    after, changed = score_model(loaded, val_path, val, np.zeros(len(ITEMS)), 2)
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(ranks, changed)
    assert fit_run(*args) == record
    (path / "validation_metrics.parquet").write_text("interrupted write")
    regenerated = fit_run(*args)
    assert regenerated["files"] == record["files"]
    assert regenerated["validation"]["ndcg_at_10"] != record["validation"]["ndcg_at_10"]


def test_bounded_search_freezes_refit_recipe():
    from src.stage4 import Search

    class DrySearch(Search):
        def __init__(self):
            self.config = CONFIG
            self.records = {}
            self.failures = {}
            self.probes = {"PairLogit": {"GPU": {"supported": True}}}
            self.request = "auto"
            self.rows = 100

        def fit(self, name, model, *, required=False, refit=False):
            assert name not in self.records
            self.records[name] = {
                "model": model,
                "trees": 37,
                "validation": {"ndcg_at_10": int(name[1:3]) if name != "E23-local" else 100},
                "refit": refit,
            }

    search = DrySearch()
    selection = search.search()
    assert len(search.records) <= CONFIG["max_training_runs"]
    assert selection["selected"] == "E23-local"
    assert selection["primary"] == "E23-local-refit"
    assert set(selection["controls"]) == {"E22", "E23", "E24"}
    assert search.records["E23-local-refit"]["model"]["iterations"] == 37
    assert search.records["E23-local-refit"]["refit"]
    assert search.records[selection["controls"]["E24"] + "-refit"]["refit"]
    assert search.records["E24-without-recency"]["model"]["exclude_recency"]
    cols = ["behavior__days_since_last_buy", "behavior__count_buy_all", "behavior__pop_rank"]
    assert columns_for(cols, ["behavior"], exclude_recency=True) == cols[1:]


def test_optional_failure_can_resume_without_repeating(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.stage4 import Search, WorkerFailed

    data = SimpleNamespace(users=["u"], items=ITEMS, history={}, truth={})
    manifest = {
        "key": "train",
        "cutoff": CUTOFF,
        "rows": 12,
        "users": ["u"],
        "positives": 1,
        "columns": ["behavior__count_buy_all"],
        "strategy": "full",
    }
    source = (tmp_path, manifest)
    search = Search(
        tmp_path,
        CONFIG,
        [source],
        source,
        data,
        np.zeros(len(ITEMS)),
        {"PairLogit": {"CPU": {"supported": True}}},
        "cpu",
        {},
        logging.getLogger("test-search"),
    )
    calls = []

    def fail(*args):
        calls.append(args[0])
        raise WorkerFailed("synthetic training failure")

    monkeypatch.setattr(search, "run_fit", fail)
    model = {"groups": ["behavior"], "objective": "PairLogit"}
    try:
        assert search.fit("optional", model) is None
        assert search.fit("optional", model) is None
        assert len(calls) == 1
        assert search.failures["optional"] == "synthetic training failure"
        with pytest.raises(WorkerFailed):
            search.fit("required", model, required=True)
    finally:
        search.progress.close()


def test_feature_worker_retries_transient_error(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.stage2 import atomic_json
    from src.stage4_feature_worker import RETRYABLE_TYPE_ERROR, build_in_worker

    attempts = []

    def run(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            return SimpleNamespace(returncode=RETRYABLE_TYPE_ERROR)
        (tmp_path / "batch.parquet").write_bytes(b"committed feature artifact")
        commit(tmp_path, "key", ["batch.parquet"], cutoff=CUTOFF, rows=12)
        atomic_json(
            tmp_path / "feature_worker_result.json",
            {
                "key": "key",
                "batches": ["batch.parquet"],
                "cache_hit": False,
                "memory": {"rss_mib": 25, "gpu_mib": None},
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("src.stage4_feature_worker.subprocess.run", run)
    manifest, memory = build_in_worker(
        tmp_path,
        tmp_path / "slice.json",
        tmp_path,
        {},
        "v",
        "train",
        "full",
        logging.getLogger("test-worker"),
    )
    assert len(attempts) == 2
    assert manifest["rows"] == 12
    assert memory["rss_mib"] == 25
