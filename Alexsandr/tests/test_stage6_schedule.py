"""Exercise orchestration and reporting with a synthetic inference backend."""

import json
from contextlib import contextmanager
from logging import getLogger
from types import SimpleNamespace

import numpy as np

from src import stage6, stage6_tracking
from src.stage4_store import Slice
from src.stage6_core import Pool
from src.stage6_data import freeze, saved_pool


def test_synthetic_schedule_and_report(tmp_path, monkeypatch):
    items = [f"ISIN{i:03}" for i in range(100)]
    users = ["one", "two"]

    def snapshot(cutoff, event_day):
        return Slice(
            protocol={"cutoff": cutoff},
            items=items,
            users=users,
            assets={i: {"assetName": f"Asset {i[-3:]}"} for i in items},
            events={"one": [(event_day, items[0], "Buy")], "two": [(event_day, items[1], "Buy")]},
            history={"one": {items[0]: 1}, "two": {items[1]: 1}},
            truth={"one": {items[0], items[11]}},
        )

    val, dev = snapshot("2021-04-30", "2021-04-29"), snapshot("2021-06-01", "2021-05-30")
    pools = {uid: Pool(items, range(100, 0, -1)) for uid in users}

    class Backend:
        device = "cpu"
        torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=MemoryError))

        def __init__(self, spec):
            self.identity = spec
            self.timing = {}

        def point(self, instruction, pairs):
            return [{"score": 0.5, "seconds": 0.01, "input_tokens": 40} for _ in pairs]

        def generate(self, prompt, limit):
            rows = json.loads(prompt.split("\nCANDIDATES:\n")[-1])
            count = 20 if len(rows) == 20 else 10
            return {
                "text": json.dumps({"ranking": [r["id"] for r in rows[:count]]}),
                "truncated": False,
                "seconds": 0.1,
                "input_tokens": 150,
                "output_tokens": 90,
            }

    @contextmanager
    def model(spec, args, settings, log):
        yield Backend(spec)

    monkeypatch.setattr(stage6, "model", model)
    monkeypatch.setattr(stage6, "replicate", lambda *args: {"status": "synthetic"})
    monkeypatch.setattr(stage6_tracking, "update", lambda _: None)
    val_sources, dev_sources = {"S2": pools}, {"S2": pools, "S6": pools}
    data = (
        val,
        dev,
        val_sources,
        dev_sources,
        {"dev_vladislav_2000": users},
        np.tile(np.arange(100, 0, -1), (2, 1)),
        {},
    )
    spec = {name: {"name": name} for name in ("E31", "E32", "E33", "replication")}
    settings = {
        "pilot_users": 2,
        "diagnostic_users": 2,
        "max_retries": 1,
        "pointwise_batch": 4,
        "max_total_hours": 6,
        "seed": 42,
    }
    manifest = {"validation": freeze(tmp_path / "candidates", val, val_sources)}
    assert freeze(tmp_path / "candidates", val, val_sources) == manifest["validation"]
    reused = saved_pool(tmp_path / "candidates", val, "S2")
    assert reused == pools
    assert reused["one"].scores == pools["one"].scores
    args = SimpleNamespace(smoke_test=False, experiment="all")
    stage6.schedule(tmp_path, args, settings, spec, getLogger(), lambda: None, data, manifest)
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "complete"
    result = json.loads((tmp_path / "development/E34.json").read_text())
    assert result["metrics"]["users"] == 2
    assert (tmp_path / "stage6_report.md").is_file()
    assert (tmp_path / "plots/stage6_ndcg.png").is_file()
    before = (tmp_path / "selection_provenance.json").read_bytes()

    def unexpected_validation(*_args):
        raise AssertionError("Resume must reuse the saved April selection")

    monkeypatch.setattr(stage6, "quality", unexpected_validation)
    stage6.schedule(tmp_path, args, settings, spec, getLogger(), lambda: None, data, manifest)
    assert (tmp_path / "selection_provenance.json").read_bytes() == before
