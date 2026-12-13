from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.stage1_features import Features
from src.stage2 import atomic_json, checkpoint
from src.stage2_models import Interactions, fit, rank
from src.stage3_analysis import coverage_metrics
from src.stage3_features import hybrid_pair_features
from src.stage3_fusion import Fusion, Signal, adaptive_weights, candidate_pool, normalize, weighted
from src.stage3_grid import config, pair_configs

CUTOFF = "2021-06-01"
ITEMS = list("abcdefghijkl")
USERS = ["z", "a"]
EVENTS = {
    "z": [("2021-05-01", "a", "Buy"), ("2021-05-31", "c", "Buy")],
    "a": [("2021-04-30", "b", "Buy"), ("2021-05-30", "a", "Buy")],
}
RECENCY = {"id": "E06a", "personal": {"id": "E04b", "tau": 60}, "measure": "events", "window": 30}


def build(events):
    f = Features(USERS, ITEMS, events, CUTOFF)
    data = Interactions(events, ITEMS, CUTOFF)
    rec, parts, ties = f.score(RECENCY)
    signals = {"E06a": Signal(rec, rec > 0, f.rank(RECENCY, rec, ties))}
    for conf in (
        {"id": "E13", "kind": "log", "regularization": 50},
        {"id": "E12", "kind": "binary", "profile": "decay"},
        {
            "id": "E07",
            "kind": "binary",
            "factors": 2,
            "iterations": 2,
            "regularization": 1,
            "alpha": 10,
        },
    ):
        raw, support = fit(data, conf).score(data, USERS)
        signals[conf["id"]] = Signal(raw, support, rank(raw, support, data.pop, len(ITEMS)))
    return Fusion(signals, f, parts["popularity"], f.global_pop), data


@pytest.mark.parametrize("method", ["minmax", "rank"])
def test_normalization(method):
    raw = np.array(
        [
            [-4.0, -1, -1, 200, np.nan, np.inf],
            [1, 1, 1, 9, 8, 7],
            [0, 0, 0, 0, 0, 0],
            [1, 2, 3, 4, 5, 6],
        ]
    )
    support = np.array(
        [[1, 1, 1, 0, 1, 1], [1, 1, 1, 0, 0, 0], [0] * 6, [1, 0, 0, 0, 0, 0]], dtype=bool
    )
    scores, active, ranks = normalize(raw, support, method)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(active[0], [1, 1, 1, 0, 0, 0])
    np.testing.assert_allclose(
        scores[0], [0, 0.75 if method == "rank" else 1, 0.75 if method == "rank" else 1, 0, 0, 0]
    )
    assert not scores[1:].any() and not active[1:].any()
    if ranks is not None:
        np.testing.assert_allclose(ranks[0], [3, 1.5, 1.5, np.nan, np.nan, np.nan])


def test_support_weighted():
    first = np.array([[1, 0.2, 99]])
    second = np.array([[0.4, 99, 99]])
    masks = [np.array([[True, True, False]]), np.array([[True, False, False]])]
    args = [first, second], masks, [0.75, 0.25]
    scores, support = weighted(*args, "fixed")
    np.testing.assert_allclose(scores, [[0.85, 0.15, 0]])
    np.testing.assert_array_equal(support, [[True, True, False]])
    scores, _ = weighted(*args, "renormalized")
    np.testing.assert_allclose(scores, [[0.85, 0.2, 0]])
    for weights in ([-0.1, 1.1], [0.2, 0.2], [np.nan, 1]):
        with pytest.raises(ValueError):
            weighted([first, second], masks, weights, "fixed")


def test_endpoints_and_rrf():
    f, _ = build(EVENTS)
    for mode in ("full", "fixed"):
        c = config("E16", {"E06a": 1, "E13": 0}, "rank", mode)
        np.testing.assert_array_equal(f.score(c)[1], f.signals["E06a"].order)
    c = config("E16", {"E06a": 0, "E13": 1}, "rank", "full")
    np.testing.assert_array_equal(f.score(c)[1], f.signals["E13"].order)
    c = config("E19", {"E06a": 0.7, "E13": 0.3}, "rrf", "fixed", k=5)
    scores, order = f.score(c)
    manual = np.zeros_like(scores)
    for name, weight in c["weights"].items():
        signal = f.signals[name]
        _, useful, ranks = normalize(signal.raw, signal.support, "rank")
        manual += np.divide(weight, 5 + ranks, out=np.zeros_like(scores), where=useful)
    np.testing.assert_allclose(scores, manual)
    np.testing.assert_array_equal(order, f.score(c)[1])
    full, _, positions = f.component("E06a", "rrf", True, 5)
    assert positions[0, f.signals["E06a"].order[0, 0]] == 1
    assert full[0].max() == pytest.approx(1 / 6)


def test_fallback_groups_and_single_prior():
    f, _ = build(EVENTS)
    signal = f.signals["E13"]
    signal.raw[0, 3:5] = [0.1, -0.1]
    signal.support[0, 3:5] = True
    c = config("fallback", {"E13": 1}, method="personalized", soft=None)
    _, order = f.score(c)
    assert order[0, :2].tolist() == f.signals["E06a"].order[0, :2].tolist()
    assert order[0].tolist().index(3) < order[0].tolist().index(4)
    assert order[0].tolist().index(4) < order[0].tolist().index(5)
    assert len(set(order[0])) == len(ITEMS)
    soft = dict(c, soft=0.2)
    scores, _ = f.score(soft)
    assert scores[0, 5] == f.recent[5] / max(1, f.recent.max())
    f.signals["copy"] = signal
    one = config("E18", {"E06a": 0.8, "E13": 0.2})
    duplicate = config("E18", {"E06a": 0.8, "E13": 0.1, "copy": 0.1})
    np.testing.assert_allclose(f.score(one)[0], f.score(duplicate)[0])
    np.testing.assert_array_equal(f.score(one)[1], f.score(duplicate)[1])


def test_adaptive_groups():
    feature = SimpleNamespace(
        buy_count=np.arange(12)[None, :] < np.array([[1], [4], [11]]),
        last_buy=np.array([[1, np.nan], [60, np.nan], [160, np.nan]]),
    )
    for rule in ("length", "age"):
        np.testing.assert_array_equal(
            adaptive_weights(feature, rule, [0.1, 0.2, 0.3]).ravel(), [0.1, 0.2, 0.3]
        )
    np.testing.assert_array_equal(
        adaptive_weights(feature, "seen", [0.1, 0.2]) == 0.1, feature.buy_count
    )


def test_coverage_refill_and_oracle():
    base = np.array([np.arange(12)])
    other = np.array([[0, 1, 4, 6, 8, 3, 5, 2, 7, 9, 10, 11]])
    pool = candidate_pool(base, other, 4, 0.5)
    assert pool.tolist() == [[0, 1, 2, 4]]
    assert sorted(candidate_pool(base, other, 100, 0.9)[0]) == list(range(12))
    truth = np.zeros((1, 12), dtype=bool)
    truth[:, [1, 4, 11]] = True
    new = truth.copy()
    new[:, 1] = False
    result = coverage_metrics(pool, base[:, :4], (truth, new, truth & ~new))
    assert result["candidate_recall"] == pytest.approx(2 / 3)
    assert result["new_candidate_recall"] == 0.5
    assert result["additional_relevant"] == 1 and result["lost_relevant"] == 0
    assert result["oracle_ndcg_at_10"] == pytest.approx(
        (1 + 1 / np.log2(3)) / (1 + 1 / np.log2(3) + 0.5)
    )


def test_future_mutation_is_inert():
    mutated = deepcopy(EVENTS)
    mutated["a"].append((CUTOFF, "d", "Buy"))
    mutated["future_user"] = [("2021-06-07", "b", "Buy")]
    a, left = build(EVENTS)
    b, right = build(mutated)
    assert left.mapping_sha256 == right.mapping_sha256 and left.cutoff == right.cutoff
    for name in a.signals:
        for field in ("raw", "support", "order"):
            np.testing.assert_array_equal(
                getattr(a.signals[name], field), getattr(b.signals[name], field)
            )
        for mode in ("rank", "minmax"):
            np.testing.assert_array_equal(a.component(name, mode)[0], b.component(name, mode)[0])
    c = config("E18_history", {"E06a": 0.0, "E13": 1.0}, adaptive=["seen", [0.1, 0.2]])
    for rule, values in (
        ("seen", [0.1, 0.2]),
        ("length", [0.1, 0.2, 0.3]),
        ("age", [0.1, 0.2, 0.3]),
    ):
        np.testing.assert_array_equal(
            adaptive_weights(a.features, rule, values), adaptive_weights(b.features, rule, values)
        )
    for aa, bb in zip(a.score(c), b.score(c), strict=True):
        np.testing.assert_array_equal(aa, bb)
    np.testing.assert_array_equal(
        candidate_pool(a.signals["E06a"].order, a.score(c)[1], 10, 0.7),
        candidate_pool(b.signals["E06a"].order, b.score(c)[1], 10, 0.7),
    )


def test_pair_features_cutoff_and_weight_origin():
    f, _ = build(EVENTS)
    pairs = [("z", "a"), ("a", "d"), ("z", "a")]
    frame = hybrid_pair_features(f, pairs, cutoff=CUTOFF)
    assert list(zip(frame.user_id, frame.ISIN, strict=True)) == pairs
    assert frame.seen_item.tolist() == [True, False, True]
    assert np.isfinite(frame["weighted_score"]).all()
    assert hybrid_pair_features(f, [], cutoff=CUTOFF).empty
    with pytest.raises(ValueError, match="cutoff"):
        hybrid_pair_features(f, pairs, cutoff="2021-01-01")
    with pytest.raises(ValueError, match="cannot generate"):
        hybrid_pair_features(
            f,
            pairs,
            cutoff=CUTOFF,
            weight_origin="development",
            weighted_config=config("E16", {"E06a": 0.9, "E13": 0.1}),
        )


def test_checkpoint_and_frozen_recipes(tmp_path):
    p = tmp_path / "run.json"
    frozen = next(pair_configs())
    expected = {"config": frozen, "protocol_hash": "frozen", "mapping": "abc"}
    assert checkpoint(tmp_path, expected) is None
    atomic_json(p, dict(expected, metrics={"ndcg_at_10": 0.3}))
    with pytest.raises(ValueError, match="incomplete"):
        checkpoint(tmp_path, expected)
    for name in ("ranks.npy", "predictions.parquet", "per_user_metrics.parquet"):
        (tmp_path / name).touch()
    assert checkpoint(tmp_path, expected)["config"] == frozen
    with pytest.raises(ValueError, match="provenance"):
        checkpoint(tmp_path, dict(expected, mapping="different"))
