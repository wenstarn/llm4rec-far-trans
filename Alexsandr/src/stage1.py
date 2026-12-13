"""Run and replay the recency/frequency experiments on frozen Stage 0 protocols."""

import argparse
import os
import subprocess
import sys
import traceback
import warnings
from datetime import date
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd

from .stage0 import CONFIG, SPLITS, git_output, original_protocol
from .stage0_data import (
    ROOT,
    AsOfTables,
    dataset_dir,
    digest,
    load_frozen,
    read_json,
    source_hashes,
    starter,
)
from .stage0_eval import evaluate, from_rank_rows
from .stage1_features import WINDOWS, Features

MAIN = "dev_vladislav_2000"
SEED = 42
RESULTS = ROOT / "results"
EXPERIMENTS = ROOT / "experiments/stage1"
BEST = RESULTS / "stage1_best_configs.json"
HISTORICAL_HASHES = ROOT / "configs/stage1_historical_hashes.json"
REFERENCE = ROOT / "experiments/stage0/stage0-reference-1"
FAMILIES = dict(
    zip(
        ("E01", "E02", "E03", "E04", "E05", "E06"),
        (
            "latest_buy",
            "latest_buy_or_sell",
            "frequency",
            "time_decay",
            "sell_signal",
            "recent_popularity",
        ),
        strict=True,
    )
)
ALPHAS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
BETAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def protocol_data(pid, tables, hashes, spec):
    if pid in spec["protocols"]:
        data = tables.split(spec["cutoff"], spec["horizon_days"], with_events=True)
        return load_frozen(SPLITS / pid, data, hashes), data
    windows = {
        s["cutoff"]: s["end_exclusive"]
        for s in [*spec["future_slices"]["train"], spec["future_slices"]["validation"]]
    }
    if pid not in windows:
        raise ValueError(f"Unknown Stage 1 protocol {pid}")
    expected_hashes = read_json(SPLITS / MAIN / "protocol.json")["source_sha256"]
    if hashes != expected_hashes:
        raise ValueError("Historical slice source version differs from frozen Stage 0")
    end = windows[pid]
    days = (date.fromisoformat(end) - date.fromisoformat(pid)).days
    data = tables.split(pid, days, with_events=True)
    assets, profiles, history, truth, _, _, _ = data
    users = starter.select_users(profiles, history, "warm", 0, None)
    coverage = pd.read_csv(ROOT / "artifacts/eda/future_slices.csv").set_index("cutoff").loc[pid]
    if (len(users), len(assets), end, sum(sum(history[u].values()) for u in users)) != (
        coverage.selected_users,
        coverage.eligible_assets,
        coverage.end_exclusive,
        coverage.historical_buy_events,
    ):
        raise ValueError(f"{pid}: historical coverage differs from Stage 0")
    protocol = dict(
        original_protocol(pid, end, users, assets, hashes),
        protocol_id=pid,
        horizon_days=days,
        ground_truth_sha256=digest({u: sorted(truth.get(u, ())) for u in users}),
    )
    protocol_hash = digest(protocol)
    if HISTORICAL_HASHES.exists() and protocol_hash != read_json(HISTORICAL_HASHES)[pid]:
        raise ValueError(f"{pid}: historical protocol hash changed")
    return dict(protocol, protocol_hash=protocol_hash), data


def choose(records, prefix):
    return max(
        (row for row in records if row["config"]["id"].startswith(prefix)),
        key=lambda row: row["metrics"]["ndcg_at_10"],
    )["config"]


def run_grid(run):
    for family in ("E01", "E02"):
        run({"id": family})
    for key in ("E03a", "E03c"):
        run({"id": key})
    for window in WINDOWS:
        run({"id": "E03b", "window": window})
    run({"id": "E04a", "tau": 30})
    for key in ("E04b", "E04c"):
        for tau in WINDOWS:
            run({"id": key, "tau": tau})
    tau = choose(run.records, "E04b")["tau"]
    for key in ("E05a", "E05b"):
        for alpha in ALPHAS:
            run({"id": key, "tau": tau, "alpha": alpha})
    candidates = [choose(run.records, key) for key in ("E03", "E04", "E05")]
    personal = max(candidates, key=lambda cfg: run.lookup[digest(cfg)]["metrics"]["ndcg_at_10"])
    for measure in ("buyers", "events"):
        for window in (None, *WINDOWS):
            run({"id": "E06a", "personal": personal, "measure": measure, "window": window})
    fallback = choose(run.records, "E06a")
    # Include the full-history unique-buyer control at every beta.
    popularity = dict.fromkeys([(fallback["measure"], fallback["window"]), ("buyers", None)])
    for measure, window in popularity:
        for beta in BETAS:
            run(
                {
                    "id": "E06b",
                    "personal": personal,
                    "window": window,
                    "measure": measure,
                    "beta": beta,
                }
            )


def rank_rows(users, items, ranks):
    return pd.DataFrame(
        {
            "user_id": np.repeat(users, ranks.shape[1]),
            "rank": np.tile(np.arange(1, ranks.shape[1] + 1), len(users)),
            "ISIN": np.asarray(items)[ranks.ravel()],
        }
    )


def top_dict(users, items, ranks):
    return dict(zip(users, np.asarray(items)[ranks].tolist(), strict=True))


class Runner:
    def __init__(self, out, protocol, data, shared_meta):
        self.out, self.protocol, self.meta = out, protocol, shared_meta.copy()
        assets, _, self.history, self.truth, _, _, events = data
        start = perf_counter()
        self.features = Features(protocol["users"], assets, events, protocol["cutoff"])
        original = starter.popularity_scores(self.history, assets)
        if list(self.features.global_pop) != [original[item] for item in self.features.items]:
            raise ValueError("Historical Buy popularity differs from Stage 0")
        self.meta["feature_seconds"] = perf_counter() - start
        self.records, self.lookup = [], {}
        out.mkdir(parents=True, exist_ok=False)
        starter.json_file(out / "protocol.json", protocol)

    def __call__(self, config):
        if digest(config) in self.lookup:
            return
        f = self.features
        key = config["id"]
        family = key[:3]
        name = f"{family}_{FAMILIES[family]}/{key}-{digest(config)[:12]}"
        target = self.out / name
        target.mkdir(parents=True)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            start = perf_counter()
            scores, _, ties = f.score(config)
            score_time = perf_counter() - start
            start = perf_counter()
            ranks = f.rank(config, scores, ties)
            rank_time = perf_counter() - start
            start = perf_counter()
            predictions = top_dict(f.users, f.items, ranks[:, :10])
            candidates = top_dict(f.users, f.items, ranks[:, :100])
            per_user, metrics = evaluate(
                predictions, f.users, f.items, self.history, self.truth, candidates
            )
            eval_time = perf_counter() - start
            if key in ("E01", "E02") and self.protocol["protocol_id"].startswith("dev_"):
                baseline = "B03_latest_buy" if key == "E01" else "B04_latest_buy_or_sell"
                ref = REFERENCE / baseline / self.protocol["protocol_id"]
                if (
                    self.protocol["protocol_hash"]
                    != read_json(ref / "protocol.json")["protocol_hash"]
                ):
                    raise ValueError(f"{key}: reference protocol differs")
                if predictions != from_rank_rows(pd.read_parquet(ref / "predictions.parquet")):
                    raise ValueError(f"{key}: Stage 0 Top-10 differs")
                if metrics != read_json(ref / "metrics.json"):
                    raise ValueError(f"{key}: Stage 0 metrics differ")
            rank_rows(f.users, f.items, ranks[:, :10]).to_parquet(
                target / "predictions.parquet", index=False
            )
            pd.DataFrame(
                {"user_id": list(f.users), "ISIN": np.asarray(f.items)[ranks[:, :100]].tolist()}
            ).to_parquet(target / "candidates.parquet", index=False)
            per_user.to_parquet(target / "per_user_metrics.parquet", index=False)
        row = dict(
            self.meta,
            config=config,
            family=family,
            method=FAMILIES[family],
            protocol_id=self.protocol["protocol_id"],
            protocol_hash=self.protocol["protocol_hash"],
            metrics=metrics,
            artifact=name,
            scoring_seconds=score_time,
            ranking_seconds=rank_time,
            evaluation_seconds=eval_time,
            runtime=score_time + rank_time + eval_time,
            warnings=[str(item.message) for item in captured],
            errors=[],
            baseline_verification=(
                "fresh_run_matched_stage0"
                if key in ("E01", "E02") and self.protocol["protocol_id"].startswith("dev_")
                else None
            ),
        )
        starter.json_file(target / "run.json", row)
        self.records.append(row)
        self.lookup[digest(config)] = row
        print(self.protocol["protocol_id"], key, f"{metrics['ndcg_at_10']:.6f}", config, flush=True)

    def save(self):
        baseline = self.lookup.get(digest({"id": "E01"}))
        for row in self.records:
            reference = baseline["metrics"] if baseline else {}
            row["gains"] = {
                k: {
                    "absolute": v - reference[k],
                    "relative": (v - reference[k]) / reference[k] if reference[k] else None,
                }
                for k, v in row["metrics"].items()
                if "_at_" in k and v is not None and reference.get(k) is not None
            }
            starter.json_file(self.out / row["artifact"] / "run.json", row)
        starter.json_file(self.out / "runs.json", self.records)


def flatten(rows):
    return pd.DataFrame(
        [
            {
                **{
                    k: row[k]
                    for k in (
                        "family",
                        "method",
                        "protocol_id",
                        "protocol_hash",
                        "artifact",
                        "runtime",
                        "scoring_seconds",
                        "ranking_seconds",
                        "evaluation_seconds",
                        "load_seconds",
                        "shared_load_seconds",
                        "feature_seconds",
                        "git_commit",
                        "git_dirty",
                        "seed",
                        "command",
                    )
                },
                "experiment_id": row["config"]["id"],
                "hyperparameters": str(row["config"]),
                "dataset_version": row["dataset_version"],
                "warnings": str(row["warnings"]),
                "errors": str(row["errors"]),
                **row["metrics"],
                **{
                    f"{metric}_{gain}_gain": value
                    for metric, gains in row["gains"].items()
                    for gain, value in gains.items()
                },
            }
            for row in rows
        ]
    )


def replay(target, runner):
    predictions = from_rank_rows(pd.read_parquet(target / "predictions.parquet"))
    candidates = pd.read_parquet(target / "candidates.parquet")
    if read_json(target / "run.json")["protocol_hash"] != runner.protocol["protocol_hash"]:
        raise ValueError("Saved predictions use a different protocol")
    _, metrics = evaluate(
        predictions,
        runner.features.users,
        runner.features.items,
        runner.history,
        runner.truth,
        dict(zip(candidates.user_id, map(list, candidates.ISIN), strict=True)),
    )
    if metrics != read_json(target / "run.json")["metrics"]:
        raise ValueError("Replayed metrics differ")
    print(metrics)


def merge_tracking(table, run_id):
    target = RESULTS / "experiment_results.csv"
    prior = pd.read_csv(target, dtype=str, keep_default_na=False)
    if "stage" in prior:
        prior = prior.loc[prior.stage.ne("stage1")]
    shared = table.assign(
        stage="stage1",
        run_id=run_id,
        experiment=table.experiment_id,
        protocol=table.protocol_id,
        runtime_seconds=table.runtime,
        status="fresh_run",
        artifact_dir="experiments/stage1/"
        + run_id
        + "/"
        + table.protocol_id
        + "/"
        + table.artifact,
    )
    pd.concat([prior, shared], ignore_index=True).to_csv(target, index=False)


def refresh_analysis(out, explicit_data):
    from .stage1_analysis import analyze

    path = dataset_dir(explicit_data)
    protocol, data = protocol_data(MAIN, AsOfTables(path), source_hashes(path), read_json(CONFIG))
    main_out = out / MAIN
    if protocol != read_json(main_out / "protocol.json"):
        raise ValueError("Saved run uses a different analysis protocol")
    records = read_json(main_out / "runs.json")
    features = Features(protocol["users"], data[0], data[6], protocol["cutoff"])
    run = SimpleNamespace(
        out=main_out,
        features=features,
        history=data[2],
        truth=data[3],
        records=records,
        lookup={digest(row["config"]): row for row in records},
    )
    analyze(run, read_json(out / "best_configs.json")["configs"])


def saved_runs(out, pid, hashes):
    protocol = read_json(out / pid / "protocol.json")
    sig = protocol.pop("protocol_hash")
    if protocol["source_sha256"] != hashes or digest(protocol) != sig:
        raise ValueError(f"{pid}: stored protocol or dataset hash differs")
    if pid in read_json(CONFIG)["protocols"]:
        if sig != read_json(SPLITS / pid / "protocol.json")["protocol_hash"]:
            raise ValueError(f"{pid}: stored protocol differs from Stage 0")
    elif HISTORICAL_HASHES.exists() and sig != read_json(HISTORICAL_HASHES)[pid]:
        raise ValueError(f"{pid}: stored historical protocol differs")
    rows = read_json(out / pid / "runs.json")
    for row in rows:
        target = out / pid / row["artifact"]
        outputs = ("predictions.parquet", "candidates.parquet", "per_user_metrics.parquet")
        if row["protocol_hash"] != sig or not all((target / f).is_file() for f in outputs):
            raise ValueError(f"{target}: missing rankings or mismatched protocol")
    return rows


def finish_run(out, best, spec, hashes, make_runner, started, checks, prior_seconds=0):
    from .stage1_analysis import report

    combined = saved_runs(out, MAIN, hashes)
    if checks:
        historical = [
            s["cutoff"]
            for s in [*spec["future_slices"]["train"], spec["future_slices"]["validation"]]
        ]
        cohort_ids = [pid for pid in spec["protocols"] if pid != MAIN]
        for pid in [*cohort_ids, *historical]:
            if (out / pid / "runs.json").is_file():
                combined.extend(saved_runs(out, pid, hashes))
                continue
            check = make_runner(pid)
            for config in best["configs"].values():
                check(config)
            if pid in historical:
                for kind in ("E04b", "E04c"):
                    for tau in WINDOWS:
                        check({"id": kind, "tau": tau})
                e05 = best["configs"]["E05"]
                check(dict(e05, alpha=0.0))
                e06 = next(c for c in best["grid"].values() if c["id"] == "E06b" and c["beta"] == 0)
                check(e06)
            check.save()
            combined.extend(check.records)
            del check
    table = flatten(combined)
    table.to_csv(out / "stage1_results.csv", index=False)
    table.to_csv(RESULTS / "stage1_results.csv", index=False)
    merge_tracking(table, out.name)
    starter.json_file(BEST, best)
    starter.json_file(
        out / "timing.json",
        {
            "seconds": prior_seconds + perf_counter() - started,
            "prior_checkpoint_seconds": prior_seconds,
            "configurations": len(combined),
        },
    )
    report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default=MAIN)
    parser.add_argument("--experiment", default="all")
    parser.add_argument("--run-id", default=uuid4().hex[:12])
    parser.add_argument("--data-dir")
    parser.add_argument("--best-configs", action="store_true")
    parser.add_argument(
        "--checks", action="store_true", help="Run best models on all other windows"
    )
    parser.add_argument("--config", type=Path, help="Run an explicit JSON experiment configuration")
    parser.add_argument("--reevaluate", type=Path)
    parser.add_argument("--report", type=Path, help="Rebuild Markdown and PNGs from a complete run")
    parser.add_argument("--refresh-analysis", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue at a missing protocol")
    args = parser.parse_args()
    if args.report:
        from .stage1_analysis import report

        if args.refresh_analysis:
            refresh_analysis(args.report, args.data_dir)
        report(args.report)
        return
    if args.refresh_analysis:
        parser.error("--refresh-analysis requires --report")
    if args.resume and not args.checks:
        parser.error("--resume requires --checks and the original --run-id")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("Use a single run-id path component")
    if args.checks and (
        args.protocol != MAIN
        or args.experiment != "all"
        or args.best_configs
        or args.config
        or args.reevaluate
    ):
        parser.error("--checks requires a full main run")
    spec = read_json(CONFIG)
    path = dataset_dir(args.data_dir)
    started = perf_counter()
    hashes = source_hashes(path)
    tables = AsOfTables(path)
    shared_load_seconds = perf_counter() - started
    meta = {
        "dataset_version": digest(hashes),
        "source_sha256": hashes,
        "seed": SEED,
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_output("status", "--porcelain")),
        "command": subprocess.list2cmdline(
            ["uv", "run", "python", "-m", "src.stage1", *sys.argv[1:]]
        ),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    out = EXPERIMENTS / args.run_id
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    try:

        def make_runner(pid):
            start = perf_counter()
            protocol, data = protocol_data(pid, tables, hashes, spec)
            return Runner(
                out / pid,
                protocol,
                data,
                dict(
                    meta,
                    load_seconds=perf_counter() - start,
                    shared_load_seconds=shared_load_seconds,
                    reference_path=str(REFERENCE.relative_to(ROOT)),
                ),
            )

        if args.resume:
            previous = max(f.stat().st_mtime for f in out.glob("*/runs.json"))
            prior_seconds = max(0, previous - out.stat().st_ctime)
            finish_run(
                out,
                read_json(out / "best_configs.json"),
                spec,
                hashes,
                make_runner,
                started,
                True,
                prior_seconds,
            )
            return

        if args.reevaluate:
            replay(args.reevaluate, make_runner(args.protocol))
            return
        if args.config:
            configs = [{"id": "E01"}, read_json(args.config)]
        elif args.experiment in ("E01", "E02"):
            configs = [{"id": args.experiment}]
        elif args.best_configs:
            configs = list(read_json(BEST)["configs"].values())
        elif args.experiment != "all" or args.protocol != MAIN:
            configs = list(read_json(BEST)["grid"].values())
        else:
            configs = None

        run = make_runner(args.protocol)
        if configs is None:
            run_grid(run)
        else:
            if args.experiment != "all":
                selection = [c for c in configs if c["id"].startswith(args.experiment)]
                if not selection:
                    parser.error("No configurations match --experiment")
                configs = [{"id": "E01"}, *selection]
            for config in configs:
                run(config)
        run.save()
        if configs is not None:
            flatten(run.records).to_csv(out / "stage1_results.csv", index=False)
            return

        winners = {family: choose(run.records, family) for family in FAMILIES}
        grid = {digest(row["config"]): row["config"] for row in run.records}
        from .stage1_analysis import analyze

        analyze(run, winners)
        winner_rows = {key: run.lookup[digest(config)] for key, config in winners.items()}
        selected = max(winners, key=lambda k: winner_rows[k]["metrics"]["ndcg_at_10"])
        best = {
            "configs": winners,
            "grid": grid,
            "selected": selected,
            "run_id": args.run_id,
            "protocol_hash": run.protocol["protocol_hash"],
            "winner_rows": winner_rows,
        }
        starter.json_file(out / "best_configs.json", best)
        del run
        finish_run(out, best, spec, hashes, make_runner, started, args.checks)
    except BaseException:
        (out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
