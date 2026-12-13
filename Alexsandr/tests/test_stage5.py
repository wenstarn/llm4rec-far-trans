import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.stage0_data import ROOT, AsOfTables, digest, read_json
from src.stage4_store import commit, parquet_batches
from src.stage5 import EXPERIMENTS, Experiment
from src.stage5_features import FEATURES, GROUPS, SemanticFeatures, attach, ranking, unit_vectors
from src.stage5_models import (
    PROMPT,
    cache_status,
    cached_batches,
    descriptions,
    valid_description,
    vector_ok,
)
from src.stage5_text import asset_texts, local_smoke

ITEMS = ["A", "B", "C", "D"]
VECTORS = np.asarray([[1, 0], [0, 1], [0.6, 0.8], [0, 0]], dtype=np.float32)


def semantic(events=None):
    if events is None:
        events = {
            "u": [
                ("2021-01-30", "A", "Buy"),
                ("2021-01-30", "B", "Buy"),
                ("2021-01-28", "A", "Buy"),
                ("2021-01-31", "C", "Sell"),
            ],
            "v": [("2021-01-30", "A", "Buy")],
        }
    return SemanticFeatures(
        ITEMS, events, "2021-02-01", VECTORS, VECTORS, np.ones(4), [False, True, False, False]
    )


def test_aggregate_and_self_exclusion():
    provider = semantic()
    u = pd.DataFrame(provider.user("u"), index=ITEMS, columns=FEATURES)
    v = pd.DataFrame(provider.user("v"), index=ITEMS, columns=FEATURES)
    assert u.loc["C", "llm__mean"] == pytest.approx(0.7)
    assert u.loc["C", "llm__frequency"] == pytest.approx((0.6 * 2 + 0.8) / 3)
    assert u.loc["C", "llm__profile"] == pytest.approx(2 / np.sqrt(5))
    assert u.loc["C", "llm__latest"] == u.loc["C", "llm__mean"]
    assert u.loc["C", "llm__max"] == pytest.approx(0.8)
    assert u.loc["A", "llm__max"] == pytest.approx(1)
    assert u.loc["A", "llm__max_ex"] == pytest.approx(0)
    assert u.loc["C", "llm__sell_mean"] == pytest.approx(1)
    assert u.loc["C", "llm__decay14"] == pytest.approx(
        (0.6 * (np.exp(-2 / 14) + np.exp(-4 / 14)) + 0.8 * np.exp(-2 / 14))
        / (2 * np.exp(-2 / 14) + np.exp(-4 / 14))
    )
    assert np.isnan(v.loc["A", "llm__mean_ex"])
    assert v.loc["A", "llm__ex_missing"] == 1
    assert u.loc["B", "llm__rec_fallback"] == 1
    assert u.loc["D", "llm__mean_missing"] == 1
    assert np.isnan(u.loc["D", "llm__max"])
    assert np.isnan(provider.user("empty")[0, FEATURES.index("llm__mean")])
    assert ranking(np.array([0.5, 0.5, np.nan]), np.array([1, 2, 10])).tolist() == [1, 0, 2]


def test_future_events_and_metadata_do_not_change_features():
    old = semantic()
    events = {"u": [*old.events["u"], ("2021-02-01", "C", "Buy"), ("2021-06-01", "A", "Sell")]}
    np.testing.assert_array_equal(old.user("u"), semantic(events).user("u"))
    frame = pd.DataFrame(
        [
            {"ISIN": "A", "timestamp": "2021-01-03", "assetName": "As of A"},
            {"ISIN": "A", "timestamp": "2021-02-01", "assetName": "Future A"},
            {"ISIN": "Z", "timestamp": "2021-03-04", "assetName": "Future Z"},
        ]
    )
    view = AsOfTables.latest(frame, "ISIN", "2021-02-01")
    frame.loc[1:, "assetName"] = "Changed"
    assert AsOfTables.latest(frame, "ISIN", "2021-02-01") == view
    teacher = SimpleNamespace(source_text=lambda a: a["assetName"])
    data = SimpleNamespace(items=["A"], assets=view, cutoff="2021-02-01")
    assert asset_texts(data, teacher) == ["As of A"]
    data.assets["A"]["timestamp"] = "2021-02-01"
    with pytest.raises(ValueError, match="at or after cutoff"):
        asset_texts(data, teacher)


def test_commit_cache_and_resume(tmp_path):
    vectors = unit_vectors([[3, 4], [1, 0]])
    assert vector_ok(vectors, 2, 2)
    assert not vector_ok(vectors * np.nan, 2, 2)
    settings = {"batch_size": 1, "dimension": 2, "revision": "a", "pooling": "last"}
    seen = []

    def interrupted(batch):
        seen.extend(batch)
        if batch == ["second"]:
            raise KeyboardInterrupt
        return vectors[:1]

    with pytest.raises(KeyboardInterrupt):
        cached_batches(tmp_path, ["first", "second"], settings, interrupted, "embeddings")

    def encoder(batch):
        seen.extend(batch)
        return vectors[1:]

    result, info = cached_batches(
        tmp_path,
        ["first", "second", "first"],
        settings,
        encoder,
        "embeddings",
    )
    assert seen == ["first", "second", "second"]
    np.testing.assert_allclose(result, vectors[[0, 1, 0]])
    assert info["hits"] == 1 and info["inferred"] == 1
    for changed in (dict(settings, revision="b"), dict(settings, pooling="mean")):
        _, new = cached_batches(tmp_path, ["first"], changed, encoder, "embeddings")
        assert new["hits"] == 0
    _, changed = cached_batches(tmp_path, ["changed text"], settings, encoder, "embeddings")
    assert changed["hits"] == 0
    cache = tmp_path / "embeddings" / digest(settings)
    vector_path = cache / digest([settings, "first"]) / "value.npy"
    vector_path.write_bytes(b"partial")
    _, repaired = cached_batches(tmp_path, ["first"], settings, encoder, "embeddings")
    assert repaired["hits"] == 0


def test_descriptions_retry_fallback_and_cache(tmp_path):
    source = json.dumps({"name": "Acme", "sector": "unknown"})
    assert valid_description(source, "The asset name is Acme.", True)
    assert not valid_description(source, "Acme will return 40 percent.", True)
    assert not valid_description(source, "The asset name is Acme.", False)
    calls = []

    def generate(prompts, max_tokens):
        calls.extend(prompts)
        assert max_tokens == 12
        return [("unsupported claim 123", True) for _ in prompts]

    settings = {"batch_size": 2, "max_new_tokens": 12}
    model = SimpleNamespace(spec=settings, settings=settings, generate=generate)
    results, _ = descriptions(tmp_path, model, [source], PROMPT, lambda: None)
    assert results[0]["fallback"] and results[0]["description"] == source
    assert len(results[0]["attempts"]) == len(calls) == 2
    checkpoint, info = descriptions(tmp_path, model, [source], PROMPT, lambda: None)
    assert checkpoint == results and info["hits"] == 1 and len(calls) == 2
    descriptions(tmp_path, model, [source], PROMPT + " ", lambda: None)
    assert len(calls) == 4


def test_real_smoke_checkpoint_creates_parents_and_resumes(tmp_path, monkeypatch):
    calls = []

    class Model:
        def __init__(self, spec, device, generator, offline):
            self.settings = spec
            self.stats = {}
            calls.append(generator)

        def encode(self, texts):
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

        def generate(self, prompts, max_tokens):
            return [("Asset name is Acme.", True)]

        def close(self):
            pass

    monkeypatch.setattr("src.stage5_text.Qwen", Model)
    target = tmp_path / "text" / "model_smoke"
    specs = {"embedding": {"dimension": 2}, "generator": {"max_new_tokens": 64}}
    example = '{"name": "Acme"}'
    local_smoke(target, specs, "cpu", False, example)
    assert read_json(target / "embedding" / "inference.json")["shape"] == [2, 2]
    assert read_json(target / "generator" / "inference.json")["output"] == "Asset name is Acme."
    local_smoke(target, specs, "cpu", False, example)
    assert calls == [False, True]


def test_cache_status_checks_pinned_revision_and_all_weight_shards(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    spec = {"repo": "Qwen/test", "revision": "a" * 40}
    snap = tmp_path / "models--Qwen--test" / "snapshots" / spec["revision"]
    snap.mkdir(parents=True)
    (snap / "config.json").touch()
    (snap / "tokenizer.json").touch()
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}),
        encoding="utf-8",
    )
    (snap / "one.safetensors").touch()
    assert not cache_status(spec)
    (snap / "two.safetensors").touch()
    assert cache_status(spec)
    assert not cache_status(dict(spec, revision="b" * 40))


def test_join_uses_frozen_group_and_item_indices(tmp_path):
    base = tmp_path / "stage4"
    base.mkdir()
    raw = pd.DataFrame(
        {
            "group": [0, 0, 1],
            "item": [1, 3, 0],
            "target": [0, 1, 1],
            "behavior__seen": np.array([1, 0, 1], dtype=np.float32),
        }
    )
    name = "batch-0000.parquet"
    raw.to_parquet(base / name)
    users = ["v", "u"]
    src = commit(
        base,
        "stable",
        [name],
        batches=[name],
        columns=["behavior__seen"],
        items=ITEMS,
        users=users,
        mode="train",
        protocol="snapshot",
    )
    data = SimpleNamespace(
        users=users,
        active=users,
        items=ITEMS,
        cutoff="2021-02-01",
        protocol={"protocol_hash": "snapshot"},
        truth={"u": {"A"}},
    )
    merged = attach(tmp_path / "stage5", (base, src), data, semantic(), ["test"])
    (observed,) = parquet_batches(*merged, [*raw, "llm__mean"])
    pd.testing.assert_frame_equal(observed[list(raw)], raw)
    np.testing.assert_equal(observed["llm__mean"].to_numpy(), [0.0, np.nan, 0.5])
    data.truth = {"u": {"B"}}
    cached = attach(tmp_path / "stage5", (base, src), data, semantic(), ["test"])
    assert cached == merged
    data.active = users[::-1]
    with pytest.raises(ValueError, match="frozen user mapping"):
        attach(tmp_path / "another", (base, src), data, semantic(), ["test"])


def test_ablation_groups():
    assert EXPERIMENTS["E25"] == ()
    assert EXPERIMENTS["E26"] == ("mean",)
    assert EXPERIMENTS["E27"] == ("max",)
    assert EXPERIMENTS["E28"] == ("temporal", "sell")
    assert EXPERIMENTS["E29"] == ("rec",)
    assert EXPERIMENTS["E30"] == tuple(GROUPS)
    assert len(FEATURES) == len(set(FEATURES))


def test_reference_schedule_uses_matched_fixed_and_refit_parameters():
    runs = {}
    config = read_json(ROOT / "configs/stage5.json")
    base = {
        "objective": "PairLogit",
        "depth": 4,
        "learning_rate": 0.1,
        "l2_leaf_reg": 3,
        "seed": 42,
        "iterations": 400,
    }

    def fit(name, model, base_groups=None, groups=(), **options):
        assert name not in runs
        runs[name] = {
            "model": model,
            "trees": 44 if name == "E25" else 45,
            "groups": groups,
            "options": options,
            "validation": {"ndcg_at_10": 0.0963},
            "base_groups": base_groups,
        }
        return runs[name]

    pipeline = SimpleNamespace(config=config, fit=fit, fit_records=runs)
    chosen = Experiment.run(
        pipeline,
        SimpleNamespace(smoke_test=False, experiment="all"),
        {"model": base, "validation": {"ndcg_at_10": 0.0963}},
    )
    assert len(runs) == 34
    assert chosen["primary"] == ["E25", "E30"]
    assert all(runs[name]["model"] == base for name in EXPERIMENTS)
    assert runs["E25-refit"]["model"] == dict(base, iterations=44)
    assert runs["E30-refit"]["model"] == dict(base, iterations=45)
    assert runs["E25-refit"]["options"] == runs["E30-refit"]["options"] == {"refit": True}
