import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.stage2 import atomic_json
from src.stage4_store import commit
from src.stage5_features import SemanticFeatures
from src.stage51 import __main__ as cli
from src.stage51 import text
from src.stage51.audit import legacy_reasons
from src.stage51.features import build
from src.stage51.ranker import fit_arm, overlay_batches

SOURCE = json.dumps(
    {
        "name": "Anek Lines S.A.",
        "category": "Stock",
        "subcategory": "unknown",
        "sector": "Industrials",
        "industry": "unknown",
        "market": "XATH",
    }
)
VALID = "ANEK Lines S.A. is an equity in the Industrials sector. Its market is XATH."


@pytest.mark.parametrize(
    "output",
    [
        VALID,
        "anek lines s a is a stock. The sector is Industrials, and the market is XATH.",
        "Anek Lines S.A. is a Stock. Its recorded market is XATH, and its sector is Industrials.",
    ],
)
def test_controlled_rewrites_accept_normalization_and_paraphrase(output):
    assert not text.validate(SOURCE, output, True)[1]
    assert "industry" not in text.template(SOURCE)
    assert "subcategory" not in text.template(SOURCE)


@pytest.mark.parametrize(
    ("output", "complete", "reason"),
    [
        ("", True, "empty"),
        (VALID, False, "truncated"),
        (VALID.rstrip("."), True, "truncated"),
        ("<think>reason</think>" + VALID, True, "reasoning"),
        (SOURCE, True, "format_or_echo"),
        ("Input: " + VALID, True, "format_or_echo"),
        (VALID.replace("ANEK", "Other"), True, "missing_name"),
        (VALID + " Its return is 12%.", True, "unsupported_number"),
        (VALID + " Its sector is Healthcare.", True, "contradictory_sector"),
        (
            VALID.replace("Industrials sector", "Industrials subcategory")
            + " Its sector is Industrials.",
            True,
            "unverified_subcategory_binding",
        ),
        (VALID + " Investors should buy.", True, "investment_advice"),
        (VALID + " It manufactures ships.", True, "unverified_claim"),
        (
            (
                "Anek Lines S.A. is a Bond. The subcategory is Stock. "
                "The sector is Industrials. The market is XATH."
            ),
            True,
            "contradictory_category",
        ),
    ],
)
def test_invalid_claims_and_bad_completion(output, complete, reason):
    assert reason in text.validate(SOURCE, output, complete)[1]


def test_legacy_rejects_complete_json_echo():
    assert "forbidden_delimiter" in legacy_reasons(SOURCE, {"raw": SOURCE, "complete": True})


def test_decode_stops_at_first_eos_and_preserves_audit_trace():
    class Tokenizer:
        def decode(self, ids, skip_special_tokens):
            return "".join(
                {1: "" if skip_special_tokens else "<think>", 2: " answer", 3: " unrelated"}[i]
                for i in ids
            )

    decoded = text.decode_completion(Tokenizer(), [1, 2, 9, 3, 10], [9, 10])
    assert decoded == {
        "raw": "<think> answer",
        "text": "answer",
        "complete": True,
        "output_tokens": 2,
    }
    assert not text.decode_completion(Tokenizer(), [2], 9)["complete"]


def test_retry_batch_alignment_and_versioned_resume(tmp_path, monkeypatch):
    second = SOURCE.replace("Anek", "Beta")
    third = SOURCE.replace("Anek", "Gamma")

    class Generator:
        def __init__(self):
            self.settings = {
                "repo": "qwen",
                "revision": "pinned",
                "batch_size": 8,
                "do_sample": False,
            }
            self.calls = []

        def generate(self, prompts, max_tokens):
            self.calls.append(prompts)
            output = []
            for prompt in prompts:
                if "Name: Anek" in prompt:
                    value = VALID
                elif prompt.startswith(text.RETRY) and "Name: Beta" in prompt:
                    value = VALID.replace("ANEK", "Beta")
                else:
                    value = "Unsupported"
                output.append({"raw": value, "text": value, "complete": True})
            return output

    mock = Generator()
    inputs = [SOURCE, second, third, SOURCE]
    original_cache = tmp_path / "stage5" / "embeddings"
    original_cache.mkdir(parents=True)
    sentinel = original_cache / "original.npy"
    sentinel.write_bytes(b"old")
    stage51 = tmp_path / "stage51"
    rows, initial = text.descriptions(stage51, mock, inputs, lambda: None)
    assert [r["fallback"] for r in rows] == [False, False, True, False]
    assert rows[2]["description"] == third and "Beta" in rows[1]["description"]
    assert ["Beta" in p for p in mock.calls[1]] == [True, False]
    assert rows == text.descriptions(stage51, mock, inputs, lambda: None)[0]
    assert len(mock.calls) == 2
    _, retuned = text.descriptions(stage51, mock, inputs, lambda: None, prompt=text.PROMPT + " ")
    assert retuned["inferred"] == 3 and retuned["namespace"] != initial["namespace"]
    monkeypatch.setattr(text, "VALIDATOR_VERSION", 900)
    _, revalidated = text.descriptions(stage51, mock, inputs, lambda: None)
    assert revalidated["inferred"] == 3 and revalidated["namespace"] != initial["namespace"]
    value = next(Path(revalidated["namespace"]).glob("*/value.json"))
    value.write_text("corrupted")
    _, recovered = text.descriptions(stage51, mock, inputs, lambda: None)
    assert recovered["hits"] == 2 and recovered["inferred"] == 1
    assert sentinel.read_bytes() == b"old"


def test_overlay_preserves_row_ids_targets_groups_and_unmodified_values(tmp_path):
    old, overlay = (tmp_path / directory for directory in ("old", "overlay"))
    old.mkdir()
    overlay.mkdir()
    name = "batch.parquet"
    keys = ["group", "item", "target"]
    base = pd.DataFrame(
        {
            "group": [0, 0, 1],
            "item": [0, 1, 1],
            "target": [0, 1, 0],
            "cf": [1.0, 2.0, 3.0],
            "llm__mean": [2.0, 1.0, 3.0],
            "llm__rec_mean": [0.0, 0.0, 0.0],
        }
    )
    base.to_parquet(old / name)
    derived = base[keys].assign(llm__rec_mean=[0.1, 0.2, 0.3])
    derived.to_parquet(overlay / name)
    record = {"batches": [name], "overlay": {"base": str(old), "columns": ["llm__rec_mean"]}}
    (actual,) = overlay_batches(overlay, record, list(base.columns))
    pd.testing.assert_frame_equal(actual, base.assign(llm__rec_mean=[0.1, 0.2, 0.3]))
    derived.assign(target=[1, 0, 0]).to_parquet(overlay / name)
    with pytest.raises(ValueError, match="row identities"):
        list(overlay_batches(overlay, record, list(base.columns)))


def test_cutoff_scopes_description_similarity_to_past_events_only():
    matrix = np.eye(2, dtype=np.float32)
    items = ["a", "b"]
    events = {"u": [("2021-01-01", "a", "Buy"), ("2021-02-01", "b", "Buy")]}
    kwargs = (matrix, matrix, np.zeros(2), [False, False])
    old = SemanticFeatures(items, events, "2021-02-01", *kwargs)
    amended = SemanticFeatures(items, {"u": events["u"][:1]}, "2021-02-01", *kwargs)
    later = SemanticFeatures(items, events, "2021-03-01", *kwargs)
    np.testing.assert_equal(old.user("u"), amended.user("u"))
    assert later.history("u", "buy") != old.history("u", "buy")


def test_overlay_uses_frozen_catalog_and_ignores_evaluation_truth(tmp_path):
    base, archive = tmp_path / "base", tmp_path / "archive"
    base.mkdir()
    archive.mkdir()
    name = "batch.parquet"
    rows = pd.DataFrame({"group": [0, 0], "item": [0, 1], "target": [1, 0]})
    rows.to_parquet(base / name)
    rows.assign(llm__mean=[0.3, 0.7]).to_parquet(archive / name)
    commit(archive, "semantic", [name], base_key="frozen")
    cutoff = "2021-06-01"
    record = {
        "key": "frozen",
        "batches": [name],
        "mode": "evaluation",
        "users": ["u"],
        "items": ["a", "b"],
        "columns": [],
        "cutoff": cutoff,
    }
    data = {
        "protocol": {"cutoff": cutoff},
        "users": ["u"],
        "items": ["a", "b"],
        "history": {"u": {"a": 1}},
        "events": {"u": [["2021-05-01", "a", "Buy"]]},
        "assets": {"a": {}, "b": {}},
        "truth": {"u": ["a"]},
    }
    slice_path, vectors = tmp_path / "slice.json", tmp_path / "vectors.npz"
    np.savez(vectors, items=["a", "b"], generated=np.eye(2), fallback=[False, True])
    for iteration, truth in enumerate((["a"], ["b"])):
        atomic_json(slice_path, data | {"truth": {"u": truth}})
        build(
            tmp_path / str(iteration),
            (base, record),
            archive,
            slice_path,
            vectors,
            "generated",
            "fixture",
        )
    first, second = (pd.read_parquet(tmp_path / str(i) / name) for i in range(2))
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first[list(rows.columns)], rows)
    np.testing.assert_allclose(first.llm__rec_mean, [1, 0])
    np.testing.assert_allclose(first.llm__rec_fallback, [0, 1])
    np.savez(vectors, items=["b", "a"], generated=np.eye(2), fallback=[True, False])
    with pytest.raises(ValueError, match="ISIN order"):
        build(
            tmp_path / "bad", (base, record), archive, slice_path, vectors, "generated", "fixture"
        )


def test_fit_request_keeps_inference_and_catboost_devices_separate(tmp_path):
    class WorkerReached(Exception):
        pass

    def worker(_module, request):
        payload = json.loads(request.read_text(encoding="utf-8"))
        assert payload["device"] == "GPU"
        assert payload["metadata"] == {"run_key": "existing", "inference_device": "cuda"}
        raise WorkerReached

    source = {
        "key": "overlay",
        "rows": 2,
        "positives": 1,
        "users": ["u"],
        "items": ["a", "b"],
        "batches": ["batch.parquet"],
        "catalog_size": 2,
        "active": 1,
        "overlay": {},
    }
    val = SimpleNamespace(users=["u"], items=["a", "b"], truth={"u": {"a"}}, history={})
    batch = (tmp_path, source)
    with pytest.raises(WorkerReached):
        fit_arm(
            tmp_path / "model",
            {},
            [batch],
            batch,
            val,
            {},
            ["feature"],
            "GPU",
            {"run_key": "existing", "device": "cuda"},
            worker,
        )


@pytest.mark.skipif(os.name != "nt", reason="Windows subprocess recovery")
def test_worker_retries_current_scipy_import_failure_only(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setenv("PYTHONMALLOC", "malloc")
    calls = []

    def fake_run(_command, *, env, stdout, **kwargs):
        calls.append(env.get("PYTHONMALLOC"))
        if len(calls) == 1:
            stdout.write(
                b"scipy\\_lib\\_docscrape.py\n"
                b"AttributeError: 'function' object has no attribute 'seek_next_non_empty_line'\n"
            )
            return SimpleNamespace(returncode=1)
        if len(calls) == 2:
            return SimpleNamespace(returncode=0)
        stdout.write(b"ValueError: frozen row mapping differs\n")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    logger = logging.getLogger(__name__)
    cli.run_worker(tmp_path, logger, lambda: 10, "src.stage51.features", tmp_path / "request.json")
    assert calls == ["malloc", None]
    with pytest.raises(RuntimeError, match="exited 1"):
        cli.run_worker(
            tmp_path, logger, lambda: 10, "src.stage51.features", tmp_path / "request.json"
        )
    assert calls == ["malloc", None, "malloc"]
