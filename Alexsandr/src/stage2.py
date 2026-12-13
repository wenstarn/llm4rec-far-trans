"""Fit, checkpoint, and evaluate collaborative filters on frozen FAR-Trans splits."""

import argparse
import os
import subprocess
import sys
import traceback
import warnings
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
from tqdm import tqdm

from .stage0_data import ROOT, AsOfTables, dataset_dir, digest, read_json, source_hashes, starter
from .stage1 import CONFIG, MAIN, git_output, protocol_data, rank_rows
from .stage1_features import Features
from .stage2_analysis import (
    candidate_diagnostics,
    cases,
    cohort_diagnostics,
    composition,
    evaluate_cf,
    intervals,
)
from .stage2_grid import FAMILIES, TAUS, dependencies, search
from .stage2_models import Interactions, Model, fit, rank

tqdm.monitor_interval = 0

EXPERIMENTS = ROOT / "experiments/stage2"
SELECTED = ROOT / "configs/stage1_selected.json"
OUTPUTS = ("predictions.parquet", "per_user_metrics.parquet", "ranks.npy")


def atomic_json(path, payload):
    tmp = path.with_suffix(".tmp")
    starter.json_file(tmp, payload)
    tmp.replace(path)


def checkpoint(target, expected):
    marker = target / "run.json"
    if not marker.exists():
        return None
    record = read_json(marker)
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError(f"{target}: checkpoint provenance differs")
    if not all((target / f).is_file() for f in OUTPUTS):
        raise ValueError(f"{target}: incomplete committed checkpoint")
    return record


def load_model(target, data, dataset_version):
    meta = read_json(target / "model.json")
    expected = model_metadata(meta["config"], data, dataset_version)
    if meta != expected:
        raise ValueError(f"{target}: model provenance differs")
    with np.load(target / "model.npz", allow_pickle=False) as archive:
        return Model(meta["config"], dict(archive), meta["cutoff"], meta["mapping_sha256"])


def model_metadata(config, data, dataset_version):
    return {
        "config": config,
        "dataset_version": dataset_version,
        "cutoff": data.cutoff,
        "mapping_sha256": data.mapping_sha256,
        "implicit_version": version("implicit"),
    }


class Runner:
    def __init__(self, out, protocol, split, data, meta, training_dir):
        self.out, self.protocol, self.data, self.meta = out, protocol, data, meta
        self.training_dir = training_dir
        self.users, self.items = protocol["users"], data.items
        self.history, self.truth = split[2:4]
        self.features = Features(self.users, self.items, split[6], data.cutoff)
        self.controls = {}
        self.records = {}
        out.mkdir(parents=True, exist_ok=True)
        path = out / "protocol.json"
        if path.exists() and read_json(path) != protocol:
            raise ValueError(f"{out}: protocol changed")
        atomic_json(path, protocol)
        for config in ({"id": "E01"}, read_json(SELECTED)):
            scores, _, ties = self.features.score(config)
            ranks = self.features.rank(config, scores, ties)[:, :100].copy()
            frame, metrics = evaluate_cf(ranks, self.users, self.items, self.history, self.truth)
            self.controls[config["id"]] = (ranks, frame, metrics)
        atomic_json(out / "controls.json", {key: value[2] for key, value in self.controls.items()})

    def model(self, config):
        target = self.training_dir / digest(config)[:16]
        start = perf_counter()
        if (target / "model.json").exists():
            model = load_model(target, self.data, self.meta["dataset_version"])
            return model, read_json(target / "training.json")
        target.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model = fit(self.data, config)
        elapsed = perf_counter() - start
        np.savez_compressed(target / "model.npz", **model.arrays)
        training = {
            "training_seconds": elapsed,
            "warnings": [str(w.message) for w in captured],
            "model_bytes": sum(v.nbytes for v in model.arrays.values()),
        }
        atomic_json(target / "training.json", training)
        atomic_json(
            target / "model.json", model_metadata(config, self.data, self.meta["dataset_version"])
        )
        return model, training

    def __call__(self, config, fallback="buyers"):
        sig = digest([config, fallback])[:16]
        if sig in self.records:
            return self.records[sig]
        name = f"{config['id']}-{sig}"
        target = self.out / name
        expected = {
            "config": config,
            "fallback": fallback,
            "protocol_hash": self.protocol["protocol_hash"],
            "dataset_version": self.meta["dataset_version"],
        }
        cached = checkpoint(target, expected)
        if cached is not None:
            self.records[sig] = cached
            return cached
        model, training = self.model(config)
        start = perf_counter()
        raw, support = model.score(self.data, self.users)
        scoring = perf_counter() - start
        start = perf_counter()
        pop = self.data.pop if fallback == "buyers" else self.data.recent_pop
        ranks = rank(raw, support, pop)
        ranking = perf_counter() - start
        start = perf_counter()
        frame, metrics = evaluate_cf(ranks, self.users, self.items, self.history, self.truth)
        e06 = self.controls["E06a"][0]
        ids = np.asarray(self.items)
        extra = 0
        for u, cf_top, base_top in zip(
            self.users, ids[ranks[:, :50]], ids[e06[:, :50]], strict=True
        ):
            extra += len(set(self.truth.get(u, ())).intersection(cf_top).difference(base_top))
        evaluation = perf_counter() - start
        target.mkdir(parents=True, exist_ok=True)
        rank_rows(self.users, self.items, ranks[:, :10]).to_parquet(
            target / "predictions.parquet",
            index=False,
        )
        frame.to_parquet(target / "per_user_metrics.parquet", index=False)
        np.save(
            target / "ranks.npy", ranks.astype(np.uint32 if len(self.items) > 65536 else np.uint16)
        )
        gains = {}
        for key, (_, _, control) in self.controls.items():
            ref = control["ndcg_at_10"]
            delta = metrics["ndcg_at_10"] - ref
            gains[key] = {"absolute": delta, "relative": delta / ref if ref else None}
        row = dict(
            self.meta,
            **expected,
            **training,
            metrics=metrics,
            ndcg_gains=gains,
            protocol_id=self.protocol["protocol_id"],
            errors=[],
            artifact=name,
            scoring_seconds=scoring,
            ranking_seconds=ranking,
            evaluation_seconds=evaluation,
            additional_relevant_at_50=extra,
            composition=composition(ranks, self.data, self.history, self.users),
        )
        atomic_json(target / "run.json", row)
        self.records[sig] = row
        tqdm.write(
            f"{self.protocol['protocol_id']} {config['id']} "
            f"{metrics['ndcg_at_10']:.6f} {config} ({fallback})"
        )
        return row

    def diagnostics(self, row, comparisons=()):
        target = self.out / row["artifact"]
        model, _ = self.model(row["config"])
        ranks = np.load(target / "ranks.npy")
        frame = pd.read_parquet(target / "per_user_metrics.parquet")
        base, base_frame, _ = self.controls["E06a"]
        raw, support = model.score(self.data, self.users)
        rank_rows(self.users, self.items, ranks).to_parquet(target / "top100.parquet", index=False)
        np.savez_compressed(target / "scores.npz", raw=raw, support=support)
        detail, aggregate = candidate_diagnostics(
            ranks,
            base,
            self.users,
            self.items,
            self.history,
            self.truth,
        )
        detail.to_parquet(target / "candidate_per_user.parquet", index=False)
        aggregate.to_csv(target / "candidate_summary.csv")
        cohort_diagnostics(self.features, frame, ranks, self.data, self.truth).to_csv(
            target / "subgroups.csv",
            index=False,
        )
        diagnostics = {
            "model": str(
                (self.training_dir / digest(row["config"])[:16]).relative_to(self.out.parent)
            ),
            "user_support": int(support.any(axis=1).sum()),
            "unsupported_items": int((self.data.pop == 0).sum()),
            "distributions": {},
            "intervals": intervals(frame, {key: value[1] for key, value in self.controls.items()}),
        }
        values = {"raw_supported": raw[support]}
        for key, array in model.arrays.items():
            if key.endswith("_factors"):
                values[key + "_norm"] = np.linalg.norm(array, axis=1)
            elif key == "weights":
                values[key] = array.ravel()
        for key, array in values.items():
            diagnostics["distributions"][key] = {
                "quantiles": np.quantile(array, [0, 0.05, 0.5, 0.95, 1]).tolist()
                if array.size
                else [],
                "negative": int((array < 0).sum()),
                "positive": int((array > 0).sum()),
            }
        atomic_json(target / "diagnostics.json", diagnostics)
        if self.protocol["protocol_id"] == MAIN:
            atomic_json(
                target / "cases.json",
                cases(
                    self.features,
                    self.data,
                    self.truth,
                    (ranks, raw, support, frame),
                    (base, None, None, base_frame),
                    comparisons,
                ),
            )

    def save(self):
        atomic_json(self.out / "runs.json", list(self.records.values()))


def track(out):
    rows = []
    for path in sorted(out.glob("*/E*/run.json")):
        row = read_json(path)
        fields = {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
        rows.append(
            dict(
                fields,
                **row["metrics"],
                **row["composition"],
                experiment=row["config"]["id"],
                params=str(row["config"]),
                run_id=out.name,
                stage="stage2",
                protocol=row["protocol_id"],
                artifact_dir=str(path.parent.relative_to(ROOT)),
                delta_e01=row["ndcg_gains"]["E01"]["absolute"],
                delta_e06a=row["ndcg_gains"]["E06a"]["absolute"],
                relative_e01=row["ndcg_gains"]["E01"]["relative"],
                relative_e06a=row["ndcg_gains"]["E06a"]["relative"],
            )
        )
    return pd.DataFrame(rows)


def publish(out):
    frame = track(out)
    if frame.empty:
        return
    frame.to_csv(out / "stage2_results.csv", index=False)
    if read_json(out / "request.json")["experiment"] != "all":
        return
    frame.to_csv(ROOT / "results/stage2_results.csv", index=False)
    shared = ROOT / "results/experiment_results.csv"
    prior = pd.read_csv(shared, dtype=str, keep_default_na=False)
    prior = prior.loc[~(prior.stage.eq("stage2") & prior.run_id.eq(out.name))]
    tmp = shared.with_suffix(".tmp")
    pd.concat([prior, frame], ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(shared)


def matrix_files(target, data):
    from scipy.sparse import save_npz

    for kind in ("binary", "count", "log"):
        data.matrix(kind)
    for tau in TAUS:
        data.matrix("time", tau)
    atomic_json(target / "matrices.json", data.stats)
    atomic_json(
        target / "mapping.json",
        {
            "users": data.users,
            "items": data.items,
            "cutoff": data.cutoff,
            "mapping_sha256": data.mapping_sha256,
        },
    )
    if target.name == "matrix-only":
        for key, matrix in data.cache.items():
            save_npz(target / f"{key}.npz", matrix)


def select(runner, family):
    return max(
        (row for row in runner.records.values() if row["config"]["id"] == family),
        key=lambda row: row["metrics"]["ndcg_at_10"],
    )


def run_experiments(args, out, spec, meta, tables, hashes):
    historical = [
        s["cutoff"] for s in [*spec["future_slices"]["train"], spec["future_slices"]["validation"]]
    ]
    cohorts = [pid for pid in spec["protocols"] if pid != MAIN]
    protocol_ids = [
        args.protocol,
        *(cohorts if args.cohorts else []),
        *(historical if args.historical else []),
    ]
    protocol_ids = list(dict.fromkeys(protocol_ids))
    selected = (
        list(FAMILIES)
        if args.experiment == "all"
        else [k for k in FAMILIES if k.startswith(args.experiment)]
    )
    snapshots = {}
    configs = None
    fixed_picks = {}
    if args.best_configs:
        frozen = read_json(args.best_configs)
        if frozen["dataset_version"] != meta["dataset_version"]:
            raise ValueError("Selected configurations use a different dataset version")
        configs = {k: v for k, v in frozen["configs"].items() if k in selected}
        if not configs:
            raise ValueError("The fixed configuration file has no matching experiments")
        fixed_picks = {k: v for k, v in frozen["picks"].items() if v["id"] in selected}
        atomic_json(out / "best_configs.json", dict(frozen, configs=configs, picks=fixed_picks))
    with tqdm(protocol_ids, desc="Stage 2 protocols", unit="protocol") as progress:
        for pid in progress:
            progress.set_postfix_str(pid)
            protocol, split = protocol_data(pid, tables, hashes, spec)
            cutoff = protocol["cutoff"]
            train = out / "models" / cutoff
            train.mkdir(parents=True, exist_ok=True)
            data = snapshots.get(cutoff)
            if data is None:
                data = Interactions(split[6], split[0], cutoff)
                if pid in spec["protocols"]:
                    snapshots[cutoff] = data
            matrix_files(train, data)
            if args.matrices or args.checks:
                if args.matrices:
                    target = train / "matrix-only"
                    target.mkdir(exist_ok=True)
                    matrix_files(target, data)
                if args.checks:
                    check_inputs(data, split)
                tqdm.write(f"{pid}: {data.stats}")
                continue
            check_inputs(data, split)
            runner = Runner(out / pid, protocol, split, data, meta, train)
            if args.reevaluate:
                target = args.reevaluate
                saved = read_json(target / "run.json")
                expected = {
                    "protocol_hash": protocol["protocol_hash"],
                    "dataset_version": meta["dataset_version"],
                }
                checkpoint(target, expected)
                from .stage0_eval import from_rank_rows
                from .stage1 import top_dict

                ranks = np.load(target / "ranks.npy")
                stored = from_rank_rows(pd.read_parquet(target / "predictions.parquet"))
                if stored != top_dict(runner.users, runner.items, ranks[:, :10]):
                    raise ValueError("Top-10 predictions differ from ranking checkpoint")
                _, metrics = evaluate_cf(
                    ranks, runner.users, runner.items, runner.history, runner.truth
                )
                if metrics != saved["metrics"]:
                    raise ValueError("Replayed metrics differ")
                print(metrics)
                continue
            if configs is None:
                if args.config:
                    requested = read_json(args.config)
                    row = runner(requested)
                    configs = {requested["id"]: row["config"]}
                else:
                    configs = {}
                    for family in dependencies(selected):
                        progress.set_postfix_str(f"{pid} {family}")
                        search(runner, family, configs)
                        configs[family] = select(runner, family)["config"]
                    configs = {k: v for k, v in configs.items() if k in selected}
                rows = list(runner.records.values())
                picks = {
                    name: max(rows, key=key)["config"]
                    for name, key in (
                        ("standalone", lambda r: r["metrics"]["ndcg_at_10"]),
                        ("new_truth", lambda r: r["metrics"]["new_recall_at_10"]),
                        ("additional_coverage", lambda r: r["additional_relevant_at_50"]),
                    )
                }
                atomic_json(
                    out / "best_configs.json",
                    {
                        "configs": configs,
                        "picks": picks,
                        "protocol_hash": protocol["protocol_hash"],
                        "dataset_version": meta["dataset_version"],
                    },
                )
            else:
                picks = fixed_picks if pid == MAIN else {}
            finalists = {digest(c): c for c in [*configs.values(), *picks.values()]}
            best_rows = [runner(c) for c in finalists.values()]
            comparisons = (
                {
                    key: np.load(runner.out / runner(conf)["artifact"] / "ranks.npy")
                    for key, conf in configs.items()
                }
                if pid == MAIN
                else {}
            )
            for row in best_rows:
                if pid != MAIN:
                    continue
                key = row["config"]["id"]
                peers = (
                    [comparisons["E09"]]
                    if key.startswith("E07") and "E09" in comparisons
                    else [v for k, v in comparisons.items() if k != key]
                    if key == "E13"
                    else []
                )
                runner.diagnostics(row, peers)
                runner(row["config"], "recent30")
            runner.save()
            del runner


def check_inputs(data, split):
    by_user = split[2]
    matrix = data.matrix("count")
    assert set(by_user) == set(data.users)
    assert matrix.nnz == sum(map(len, by_user.values()))
    item_index = {i: k for k, i in enumerate(data.items)}
    for user, counts in by_user.items():
        row = matrix.getrow(data.user_index[user])
        assert dict(zip(row.indices, row.data, strict=True)) == {
            item_index[item]: count for item, count in counts.items()
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default=MAIN)
    parser.add_argument("--experiment", default="all")
    parser.add_argument("--run-id")
    parser.add_argument("--data-dir")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--best-configs", type=Path)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--cohorts", action="store_true")
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--matrices", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reevaluate", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        from .stage2_report import report

        report(args.report)
        return
    if args.run_id and (Path(args.run_id).name != args.run_id or args.run_id in (".", "..")):
        parser.error("Use a single run-id path component")
    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id")
    out = EXPERIMENTS / (args.run_id or uuid4().hex[:12])
    options = (
        "protocol",
        "experiment",
        "data_dir",
        "config",
        "best_configs",
        "historical",
        "cohorts",
        "checks",
        "matrices",
        "reevaluate",
    )
    if args.resume:
        request = read_json(out / "request.json")
        for key in options:
            value = request[key]
            setattr(
                args,
                key,
                Path(value) if value and key in ("config", "best_configs", "reevaluate") else value,
            )
    else:
        request = vars(args)
        request = {
            key: str(request[key]) if isinstance(request[key], Path) else request[key]
            for key in options
        }
    spec = read_json(CONFIG)
    if (
        args.protocol not in spec["protocols"]
        and not args.best_configs
        and not any((args.checks, args.matrices, args.reevaluate))
    ):
        parser.error("Historical evaluation requires frozen --best-configs")
    if (args.historical or args.cohorts) and args.protocol != MAIN:
        parser.error("Use the main development cohort with --historical or --cohorts")
    if args.experiment != "all" and not any(k.startswith(args.experiment) for k in FAMILIES):
        parser.error("Unknown experiment")
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(out / "request.json", request)
    path = dataset_dir(args.data_dir)
    started = perf_counter()
    hashes = source_hashes(path)
    meta = {
        "dataset_version": digest(hashes),
        "source_sha256": hashes,
        "seed": 42,
        "implicit_version": version("implicit"),
        "git_commit": git_output("rev-parse", "HEAD"),
        "command": subprocess.list2cmdline(
            ["uv", "run", "python", "-X", "faulthandler", "-m", "src.stage2", *sys.argv[1:]]
        ),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    try:
        run_experiments(args, out, spec, meta, AsOfTables(path), hashes)
        publish(out)
        atomic_json(out / "timing.json", {"seconds": perf_counter() - started})
    except BaseException:
        (out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
