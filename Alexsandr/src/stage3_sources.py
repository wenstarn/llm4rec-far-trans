"""Verify Stage 1/2 artifacts and load reusable, as-of fusion inputs."""

from time import perf_counter

import numpy as np
import pandas as pd

from .stage0_data import ROOT, digest, read_json
from .stage0_eval import from_rank_rows
from .stage1 import MAIN, top_dict
from .stage1_features import Features
from .stage2 import SELECTED, atomic_json, load_model, model_metadata
from .stage2_analysis import evaluate_cf
from .stage2_models import Interactions, fit, rank
from .stage3_fusion import Fusion, Signal

REFERENCE = ROOT / "experiments/stage2/stage2-reference"
BEHAVIOR = ROOT / "experiments/stage1/stage1-selected-check"


def source_configs():
    stage2 = read_json(REFERENCE / "best_configs.json")
    return {
        "E06a": read_json(SELECTED),
        **{k: v for k, v in stage2["configs"].items() if k != "E10b"},
        "E10c_new": stage2["picks"]["new_truth"],
        "E11_coverage": stage2["picks"]["additional_coverage"],
    }


class Sources:
    def __init__(self, protocol, split, version, out, names=None, june=None):
        started = perf_counter()
        self.protocol = protocol
        self.users, self.items = protocol["users"], sorted(split[0])
        self.history, self.truth = split[2:4]
        pid, cutoff = protocol["protocol_id"], protocol["cutoff"]
        self.data = june.data if june else Interactions(split[6], self.items, cutoff)
        if self.data.items != self.items or self.data.cutoff != cutoff:
            raise ValueError("Incompatible score snapshot")
        self.target = out / pid
        self.target.mkdir(parents=True, exist_ok=True)
        reference_protocol = read_json(REFERENCE / pid / "protocol.json")
        if reference_protocol != protocol:
            raise ValueError(f"{pid}: Stage 2 frozen protocol differs")
        frozen = read_json(REFERENCE / "best_configs.json")
        if version != frozen["dataset_version"]:
            raise ValueError("Stage 2 dataset version differs")
        model_dir = REFERENCE / "models" / cutoff
        mapping = read_json(model_dir / "mapping.json")
        if mapping != {
            "cutoff": cutoff,
            "users": self.data.users,
            "items": self.items,
            "mapping_sha256": self.data.mapping_sha256,
        }:
            raise ValueError(f"{pid}: Stage 2 training mapping differs")

        self.features = Features(self.users, self.items, split[6], cutoff)
        self.signals, self.provenance, self.controls = {}, {}, {}
        configs = source_configs()
        recency = configs["E06a"]
        raw, components, ties = self.features.score(recency)
        self.recent = components["popularity"]
        e06 = self.features.rank(recency, raw, ties)
        self.signals["E06a"] = Signal(raw, raw > 0, e06)
        self.provenance["E06a"] = {
            "config": recency,
            "config_hash": digest(recency),
            "source": str(SELECTED.relative_to(ROOT)),
            "fallback": "recent30 then historical buyers",
        }
        saved_controls = read_json(REFERENCE / pid / "controls.json")
        e01_raw, _, e01_ties = self.features.score({"id": "E01"})
        e01 = self.features.rank({"id": "E01"}, e01_raw, e01_ties)
        for name, order in (("E01", e01), ("E06a", e06)):
            self.controls[name] = self.evaluate(order)
            if self.controls[name][1] != saved_controls[name]:
                raise ValueError(f"{pid}: {name} Stage 2 metrics differ")
        if pid == MAIN:
            stage1 = next((BEHAVIOR / pid).glob("E06*/*/run.json"))
            saved = read_json(stage1)
            if saved["protocol_hash"] != protocol["protocol_hash"] or saved["config"] != recency:
                raise ValueError("E06a Stage 1 provenance differs")
            self.check_predictions(stage1.parent, e06)
            for key, value in saved["metrics"].items():
                if self.controls["E06a"][1][key] != value:
                    raise ValueError(f"E06a Stage 1 metric differs: {key}")
            self.provenance["E06a"]["standalone"] = str(stage1.parent.relative_to(ROOT))

        for name, conf in configs.items():
            if name == "E06a" or names is not None and name not in names:
                continue
            signature = digest(conf)
            source = model_dir / signature[:16]
            fallback = "buyers"
            artifact = REFERENCE / pid / f"{conf['id']}-{digest([conf, fallback])[:16]}"
            origin = "stage2_model"
            if june is not None:
                rows = [june.features.user_index[user] for user in self.users]
                original = june.signals[name]
                signal = Signal(original.raw[rows], original.support[rows], original.order[rows])
            else:
                if not (source / "model.json").exists():
                    if pid in (MAIN, "dev_starter_100", "dev_ivan_500"):
                        raise ValueError(f"Missing June source {name}")
                    source = out / "models" / cutoff / signature[:16]
                    origin = "stage3_historical_fit"
                    if not (source / "model.json").exists():
                        model = fit(self.data, conf)
                        source.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(source / "model.npz", **model.arrays)
                        atomic_json(source / "model.json", model_metadata(conf, self.data, version))
                model = load_model(source, self.data, version)
                if model.config != conf:
                    raise ValueError(f"{name}: source model configuration differs")
                values, support = model.score(self.data, self.users)
                order = rank(values, support, self.data.pop, len(self.items))
                scores_file = artifact / "scores.npz"
                if scores_file.exists():
                    with np.load(scores_file, allow_pickle=False) as saved_scores:
                        if not np.array_equal(support, saved_scores["support"]):
                            raise ValueError(f"{name}: support differs from Stage 2")
                        np.testing.assert_allclose(
                            values, saved_scores["raw"], rtol=2e-6, atol=1e-8
                        )
                        values = saved_scores["raw"]
                        order = rank(values, support, self.data.pop, len(self.items))
                signal = Signal(values, support, order)
            self.signals[name] = signal
            self.provenance[name] = {
                "config": conf,
                "config_hash": signature,
                "source": str(source.relative_to(ROOT)),
                "origin": origin,
                "support_checked": (artifact / "scores.npz").exists(),
                "fallback": fallback,
            }
            if (artifact / "run.json").exists():
                saved = read_json(artifact / "run.json")
                expected = {
                    "config": conf,
                    "fallback": fallback,
                    "protocol_hash": protocol["protocol_hash"],
                    "dataset_version": version,
                }
                if any(saved[key] != value for key, value in expected.items()):
                    raise ValueError(f"{name}: Stage 2 evaluation provenance differs")
                previous = np.load(artifact / "ranks.npy", allow_pickle=False)
                np.testing.assert_array_equal(signal.order[:, : previous.shape[1]], previous)
                self.check_predictions(artifact, signal.order)
                self.provenance[name]["standalone"] = str(artifact.relative_to(ROOT))
                self.controls[name] = self.evaluate(signal.order)
                if self.controls[name][1] != saved["metrics"]:
                    raise ValueError(f"{pid}: {name} Stage 2 metrics differ")
            elif name == "E12" or pid == MAIN:
                raise ValueError(f"{pid}: missing Stage 2 evaluation for {name}")

        self.fusion = Fusion(self.signals, self.features, self.recent, self.features.global_pop)
        self.metadata = {
            "protocol_id": pid,
            "protocol_hash": protocol["protocol_hash"],
            "cutoff": cutoff,
            "dataset_version": version,
            "shape": [len(self.users), len(self.items)],
            "mapping_hash": digest([self.users, self.items]),
            "training_mapping_hash": self.data.mapping_sha256,
            "sources": self.provenance,
        }
        for name, payload in (
            ("protocol", protocol),
            ("sources", self.metadata),
            ("mapping", {"users": self.users, "items": self.items}),
            ("controls", {name: pair[1] for name, pair in self.controls.items()}),
        ):
            path = self.target / f"{name}.json"
            if path.exists() and read_json(path) != payload:
                raise ValueError(f"{path}: existing provenance or control differs")
            atomic_json(path, payload)
        self.seconds = perf_counter() - started

    def check_predictions(self, artifact, order):
        expected = from_rank_rows(pd.read_parquet(artifact / "predictions.parquet"))
        if expected != top_dict(self.users, self.items, order[:, :10]):
            raise ValueError(f"{artifact}: Top-10 differs")

    def evaluate(self, ranks):
        return evaluate_cf(ranks[:, :100], self.users, self.items, self.history, self.truth)
