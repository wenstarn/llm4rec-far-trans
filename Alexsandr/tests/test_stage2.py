import numpy as np
import pandas as pd
import pytest
from implicit.cpu.als import _als

from src.stage2 import Runner, checkpoint, load_model
from src.stage2_analysis import candidate_diagnostics
from src.stage2_features import model_pair_features
from src.stage2_models import (
    Interactions,
    associations,
    confidence,
    cosine,
    ease,
    fit,
    rank,
    transition_probabilities,
    transitions,
)

CUTOFF = "2021-06-01"
ITEMS = list("abcdefghijkl")
EVENTS = {
    "z": [
        ("2021-05-01", "a", "Buy"),
        ("2021-05-01", "b", "Buy"),
        ("2021-05-31", "a", "Buy"),
        ("2021-05-31", "c", "Buy"),
        ("2021-05-31", "excluded", "Buy"),
    ],
    "a": [("2021-05-30", "a", "Buy"), ("2021-05-30", "b", "Buy")],
    "other": [("2021-05-31", "c", "Sell")],
}
ALS = {
    "id": "E07",
    "kind": "binary",
    "factors": 3,
    "regularization": 0.1,
    "alpha": 20,
    "iterations": 4,
}


@pytest.fixture
def data():
    return Interactions(EVENTS, ITEMS, CUTOFF)


def test_matrix(data):
    assert data.users == ["a", "z"]
    assert data.items == ITEMS
    assert data.matrix("binary")[1, 0] == 1
    assert data.matrix("count")[1, 0] == 2
    assert data.matrix("log")[1, 0] == np.log1p(2)
    assert data.matrix("time", 30)[1, 0] == pytest.approx(np.exp(-31 / 30) + np.exp(-1 / 30))
    assert data.matrix("binary").nnz == 5
    assert data.pop.tolist()[:4] == [2, 2, 1, 0]
    assert data.rows_for(["z", "other"]).tolist() == [1, 2]


def test_empty_history():
    data = Interactions({}, ITEMS, CUTOFF)
    assert data.matrix("count").shape == (0, len(ITEMS))
    assert not data.co.any()


def test_implicit_confidence_and_model(data, tmp_path):
    matrix = data.matrix("count")
    c = confidence(matrix, 20)
    assert c[1, 0] == 41 and c[0, 2] == 0
    y = np.arange(24, dtype=np.float32).reshape(12, 2) / 10
    x = np.zeros((2, 2), dtype=np.float32)
    _als._least_squares(y.T @ y, c.indptr, c.indices, c.data, x, y, 0.1, num_threads=1)
    for row in range(2):
        dense = c.toarray()[row]
        pref = dense > 0
        weights = np.where(pref, dense, 1.0)
        assert np.allclose(
            x[row],
            np.linalg.solve(y.T @ (weights[:, None] * y) + 0.1 * np.eye(2), y.T @ (weights * pref)),
            atol=1e-4,
        )
    cfg = dict(ALS)
    runner = run_fixture(data, tmp_path)
    model, _ = runner.model(cfg)
    assert model.arrays["user_factors"].shape == (2, 3)
    assert model.arrays["item_factors"].shape == (12, 3)
    model2 = load_model(
        tmp_path / "models" / next((tmp_path / "models").iterdir()).name, data, "test-version"
    )
    actual, support = model2.score(data, ["z", "absent"])
    assert np.isfinite(actual).all()
    assert support[0, 0] and not support[:, 3:].any() and not support[1].any()
    assert 0 in rank(actual, support, data.pop, 10)[0]
    np.testing.assert_array_equal(actual, model.score(data, ["z", "absent"])[0])


def test_item_models(data):
    x = data.matrix("binary")
    sim = cosine(x, data.co)
    assert sim[0, 1] == pytest.approx(1)
    assert sim[2, 0] == pytest.approx(1 / np.sqrt(2))
    assert not sim[3:].any() and not np.diag(sim).any()
    assert cosine(x, data.co, 5)[0, 1] == pytest.approx(2 / 7)
    assert not cosine(x, data.co, neighbors=1)[0, 2]
    assert cosine(x, data.co, min_support=2)[0, 2] == 0
    model = fit(data, {"id": "E09", "kind": "binary"})
    raw, _ = model.score(data, ["z"])
    np.testing.assert_allclose(raw[0], sim[:3].sum(axis=0))


def test_associations(data):
    co = data.co
    assert associations(co, 2, "support")[0, 2] == 0.5
    assert associations(co, 2, "confidence")[0, 2] == 0.5
    assert associations(co, 2, "confidence")[2, 0] == 1.0
    assert associations(co, 2, "lift")[0, 2] == 1.0
    assert associations(co, 2, "smoothed", m=2)[2, 0] == 1.0
    assert associations(co, 2, "smoothed", m=2)[3, 0] == 0.0
    assert associations(co, 2, "shrunk_lift", m=2)[0, 2] == pytest.approx(1 / 3)
    assert associations(co, 2, "confidence", min_support=2)[0, 2] == 0.0


def test_transitions(data):
    count = transitions(data)
    assert count.sum() == 1
    assert count[0, 0] == count[1, 2] == 0.25
    assert count[0, 1] == count[2, 0] == 0
    assert not transitions(data, gap=7).any()
    assert not np.diag(transitions(data, self_links=False)).any()
    assert transitions(data, tau=30).sum() == pytest.approx(np.exp(-1 / 30))
    for m in (0, 20):
        np.testing.assert_allclose(transition_probabilities(count, m).sum(axis=1)[:4], [1, 1, 0, 0])


def test_ease(data):
    x = data.matrix("count")
    inverse = np.linalg.inv((x.T @ x).toarray() + np.eye(len(ITEMS)))
    expected = -inverse / np.diag(inverse)
    np.fill_diagonal(expected, 0)
    weights = ease(x, 1)
    np.testing.assert_allclose(weights, expected, atol=1e-15)
    assert not weights[:, 3:].any()
    assert (weights < 0).any()


@pytest.mark.parametrize(
    "config",
    [
        ALS,
        dict(ALS, id="E08", kind="time", tau=14),
        {"id": "E09", "kind": "binary"},
        {"id": "E10c", "kind": "time"},
        {"id": "E11", "kind": "binary", "rule": "confidence"},
        {"id": "E12", "kind": "binary"},
        {"id": "E13", "kind": "log", "regularization": 10},
    ],
)
def test_future_mutation(data, config):
    modified = dict(
        EVENTS,
        z=EVENTS["z"] + [(CUTOFF, "d", "Buy"), ("2021-09-01", "c", "Buy")],
        future_only=[("2021-06-05", "a", "Buy")],
    )
    other = Interactions(modified, reversed(ITEMS), CUTOFF)
    for kind in ("binary", "count", "log", "time"):
        assert not (data.matrix(kind) != other.matrix(kind)).nnz
    original, changed = fit(data, config), fit(other, config)
    for key in original.arrays:
        np.testing.assert_allclose(original.arrays[key], changed.arrays[key], atol=1e-7)
    raw, support = original.score(data, ["z", "cold"])
    new_raw, new_support = changed.score(other, ["z", "cold"])
    np.testing.assert_allclose(raw, new_raw, atol=1e-7)
    np.testing.assert_array_equal(
        rank(raw, support, data.pop), rank(new_raw, new_support, other.pop)
    )


def test_ranking_and_union():
    raw = np.array([[0, -2, 0, 0]], dtype=float)
    support = np.array([[True, True, False, False]])
    cf = rank(raw, support, [0, 0, 2, 3])
    assert cf.tolist() == [[0, 1, 3, 2]]
    _, metrics = candidate_diagnostics(
        cf, np.array([[1, 2, 3, 0]]), ["u"], list("abcd"), {"u": {"a": 1}}, {"u": {"a", "b"}}
    )
    assert metrics.loc[10, "union_all"] == metrics.loc[10, "oracle_ndcg"] == 1
    assert metrics.loc[10, "pool_size"] == 4


def run_fixture(data, tmp_path):
    protocol = {"protocol_id": "test", "users": ["z", "absent"], "protocol_hash": "protocol"}
    assets = dict.fromkeys(ITEMS)
    history = {"z": {"a": 2, "b": 1, "c": 1}, "a": {"a": 1, "b": 1}}
    split = (assets, None, history, {"z": {"a", "d"}}, None, None, EVENTS)
    return Runner(
        tmp_path / "eval",
        protocol,
        split,
        data,
        {"dataset_version": "test-version"},
        tmp_path / "models",
    )


def test_resume_and_features(data, tmp_path, monkeypatch):
    cfg = {"id": "E09", "kind": "binary"}
    run = run_fixture(data, tmp_path)
    row = run(cfg)
    target = run.out / row["artifact"]
    assert checkpoint(target, {"protocol_hash": "protocol"}) == row
    frame = pd.read_parquet(target / "predictions.parquet")
    assert frame.groupby("user_id").ISIN.nunique().to_dict() == {"z": 10, "absent": 10}
    assert set(frame.ISIN) <= set(ITEMS)
    resumed = run_fixture(data, tmp_path)
    monkeypatch.setattr(resumed, "model", lambda _: pytest.fail("Checkpoint retrained"))
    assert resumed(cfg) == row
    models = {cfg["id"]: fit(data, cfg), "E07": fit(data, ALS)}
    pairs = [("z", "a"), ("absent", "a"), ("z", "d")]
    features = model_pair_features(data, models, pairs, cutoff=CUTOFF)
    assert features.E07_supported.tolist() == [True, False, False]
    assert features.E09_positive_neighbors.tolist() == [2, 0, 0]
    with pytest.raises(ValueError, match="cutoff"):
        model_pair_features(data, models, pairs, cutoff="2021-04-30")
