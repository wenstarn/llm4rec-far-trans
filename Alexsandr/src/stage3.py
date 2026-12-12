"""Run, resume, and replay FAR-Trans Stage 3 on frozen development protocols."""

import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path
from time import perf_counter
from uuid import uuid4

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
from tqdm import tqdm

from .stage0_data import ROOT, AsOfTables, dataset_dir, digest, read_json, source_hashes
from .stage1 import CONFIG, MAIN, RESULTS, git_output, protocol_data, rank_rows
from .stage2 import atomic_json, checkpoint
from .stage3_grid import PAIR, config, pair_configs, search, winners
from .stage3_sources import Sources

EXPERIMENTS = ROOT / "experiments/stage3"
FORMAT = 1
tqdm.monitor_interval = 0


class Runner:
    def __init__(self, sources, meta, progress):
        self.sources, self.meta, self.progress = sources, meta, progress
        self.records, self.done = [], {}

    def __call__(self, conf):
        source = self.sources
        signature = digest(conf)[:16]
        if signature in self.done:
            return self.done[signature]
        path = source.target / conf["experiment"].split("_")[0] / signature
        expected = {
            "config": conf,
            "format_version": FORMAT,
            "protocol_hash": source.protocol["protocol_hash"],
            "dataset_version": source.metadata["dataset_version"],
            "sources_hash": digest(source.metadata),
        }
        cached = checkpoint(path, expected)
        if cached is None:
            start = perf_counter()
            for name in conf["weights"]:
                source.fusion.component(
                    name, conf["normalization"], conf["support"] == "full", conf.get("k")
                )
            normalization = perf_counter() - start
            start = perf_counter()
            _, ranks = source.fusion.score(conf)
            ranking = source.fusion.ranking_seconds
            fusion = perf_counter() - start - ranking
            start = perf_counter()
            frame, metrics = source.evaluate(ranks)
            evaluation = perf_counter() - start
            base_frame, _base = source.controls["E06a"]
            delta = frame.ndcg_at_10.to_numpy() - base_frame.ndcg_at_10.to_numpy()
            baseline = source.signals["E06a"].order[:, :10]
            gains = {}
            for name in ("E01", "E06a"):
                ref = source.controls[name][1]["ndcg_at_10"]
                diff = metrics["ndcg_at_10"] - ref
                gains[name] = {"absolute": diff, "relative": diff / ref if ref else None}
            path.mkdir(parents=True, exist_ok=True)
            rank_rows(source.users, source.items, ranks[:, :10]).to_parquet(
                path / "predictions.parquet",
                index=False,
            )
            frame.to_parquet(path / "per_user_metrics.parquet", index=False)
            np.save(path / "ranks.npy", ranks[:, :100].astype(np.uint16))
            cached = dict(
                self.meta,
                **expected,
                metrics=metrics,
                ndcg_gains=gains,
                protocol_id=source.protocol["protocol_id"],
                cutoff=source.protocol["cutoff"],
                mapping_hash=source.metadata["mapping_hash"],
                source_config_hashes={
                    k: source.provenance[k]["config_hash"] for k in conf["weights"]
                },
                artifact=str(path.relative_to(ROOT)),
                scoring_seconds=source.seconds,
                normalization_seconds=normalization,
                fusion_seconds=fusion,
                ranking_seconds=ranking,
                evaluation_seconds=evaluation,
                changed_positions=int((ranks[:, :10] != baseline).sum()),
                improved_users=int((delta > 0).sum()),
                worsened_users=int((delta < 0).sum()),
                unchanged_users=int((delta == 0).sum()),
                warnings=[],
                errors=[],
            )
            atomic_json(path / "run.json", cached)
        self.done[signature] = cached
        self.records.append(cached)
        self.progress.set_postfix_str(
            f"{source.protocol['protocol_id']} {conf['experiment']}",
            refresh=False,
        )
        self.progress.update()
        return cached


def tracking(out, *, publish=False, primary=True):
    rows = []
    for path in sorted(out.glob("*/*/*/run.json")):
        row = read_json(path)
        fields = {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
        rows.append(
            dict(
                fields,
                **row["metrics"],
                stage="stage3",
                run_id=out.name,
                experiment=row["config"]["experiment"],
                protocol=row["protocol_id"],
                params=str(row["config"]),
                artifact_dir=row["artifact"],
                delta_e01=row["ndcg_gains"]["E01"]["absolute"],
                delta_e06a=row["ndcg_gains"]["E06a"]["absolute"],
                relative_e01=row["ndcg_gains"]["E01"]["relative"],
                relative_e06a=row["ndcg_gains"]["E06a"]["relative"],
            )
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    frame.to_csv(out / "stage3_results.csv", index=False)
    if publish:
        if primary:
            frame.to_csv(RESULTS / "stage3_results.csv", index=False)
        shared = RESULTS / "experiment_results.csv"
        prior = pd.read_csv(shared, dtype=str, keep_default_na=False)
        prior = prior.loc[~(prior.stage.eq("stage3") & prior.run_id.eq(out.name))]
        tmp = shared.with_suffix(".tmp")
        pd.concat([prior, frame], ignore_index=True).to_csv(tmp, index=False)
        tmp.replace(shared)


def diagnostics(run, picks, args):
    from .stage3_analysis import ablations, candidates, finalists

    if args.experiment in ("all", "coverage") and "multi" in picks:
        candidates(run.sources, picks, args)
    if (args.experiment in ("all", "ablation")) and "multi" in picks:
        ablations(run, picks["multi"])
    finalists(run.sources, picks)


def execute(args, out, meta, progress):
    path = dataset_dir(args.data_dir)
    hashes = source_hashes(path)
    version = digest(hashes)
    spec = read_json(CONFIG)
    tables = AsOfTables(path)
    fixed = read_json(Path(args.best_configs)) if args.best_configs else None
    if fixed and fixed["dataset_version"] != version:
        raise ValueError("Frozen weights use a different dataset version")
    if (args.historical or args.cohorts or args.protocol != MAIN) and not fixed and not args.checks:
        raise ValueError("Other cutoffs and cohorts require frozen --best-configs")
    ids = [args.protocol]
    if args.cohorts:
        ids.extend(pid for pid in spec["protocols"] if pid != MAIN)
    if args.historical:
        ids.extend(
            s["cutoff"]
            for s in [
                *spec["future_slices"]["train"],
                spec["future_slices"]["validation"],
            ]
        )
    june = None
    for pid in dict.fromkeys(ids):
        protocol, split = protocol_data(pid, tables, hashes, spec)
        if fixed and pid == MAIN and fixed["protocol_hash"] != protocol["protocol_hash"]:
            raise ValueError("Frozen weights use a different development protocol")
        need = None
        replay = fixed["picks"] if fixed else {}
        if fixed and pid not in spec["protocols"]:
            replay = {
                k: v
                for k, v in replay.items()
                if k in ("weighted", "multi", "rrf", "fallback", "history")
            }
        if fixed and pid != MAIN:
            need = {"E12", *(k for row in replay.values() for k in row["config"]["weights"])}
        same_cutoff = june if june is not None and protocol["cutoff"] == june.data.cutoff else None
        sources = Sources(protocol, split, version, out, names=need, june=same_cutoff)
        if pid == MAIN and args.cohorts:
            june = sources
        if args.checks:
            from .stage3_analysis import normalization_checks

            normalization_checks(sources)
            print(f"{pid}: {len(sources.signals)} sources verified, {sources.seconds:.2f} s")
            continue
        run = Runner(sources, meta, progress)
        if args.benchmark:
            samples = [
                config("E14a", {"E06a": 0.9, "E07": 0.1}),
                config("E15d", {"E06a": 0.9, "E10c_new": 0.1}, "rank"),
                config("E17", {"E06a": 0.9, "E12": 0.1}, "rank", "full"),
                config("E18_H6", {"E06a": 0.8, "E07": 0.1, "E12": 0.1}),
                config("E19", {"E06a": 0.8, "E07": 0.1, "E12": 0.1}, "rrf", k=60),
            ]
            durations = []
            for trial in samples:
                started = perf_counter()
                run(trial)
                durations.append(perf_counter() - started)
            atomic_json(
                out / "benchmark.json",
                {
                    "source_seconds": sources.seconds,
                    "samples": durations,
                    "mean_seconds": float(np.mean(durations)),
                    "pair_configurations": sum(1 for _ in pair_configs()),
                },
            )
            continue
        if fixed:
            picks = {name: run(row["config"]) for name, row in replay.items()}
        elif args.config:
            recipe = read_json(Path(args.config))
            result = run(recipe.get("config", recipe))
            picks = winners([result]) or {"fixed": result}
        else:
            exp = args.experiment
            all_pairs = exp in ("all", "E18", "E19", "history")
            pairs = [
                run(conf)
                for conf in pair_configs()
                if all_pairs or conf["experiment"].startswith(exp)
            ]
            search(run, exp, pairs)
            picks = winners(run.records)
        atomic_json(
            sources.target / "best_configs.json",
            {
                "dataset_version": version,
                "protocol_hash": protocol["protocol_hash"],
                "picks": picks,
            },
        )
        if pid == MAIN:
            atomic_json(out / "best_configs.json", read_json(sources.target / "best_configs.json"))
            if not fixed or not (args.historical or args.cohorts):
                diagnostics(run, picks, args)
            if args.experiment == "all" and not fixed and not args.config:
                atomic_json(
                    RESULTS / "stage3_best_configs.json", read_json(out / "best_configs.json")
                )
        sources.fusion.cache.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        default="all",
        choices=(
            "all",
            *dict.fromkeys(k[:3] for k in PAIR),
            "E18",
            "E19",
            "fallback",
            "history",
            "coverage",
            "ablation",
        ),
    )
    parser.add_argument("--protocol", default=MAIN)
    parser.add_argument("--run-id")
    parser.add_argument("--data-dir")
    parser.add_argument("--config")
    parser.add_argument("--best-configs")
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--cohorts", action="store_true")
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        from .stage3_analysis import report

        report(args.report)
        return
    if args.run_id and (Path(args.run_id).name != args.run_id or args.run_id in (".", "..")):
        parser.error("Use a single run-id path component")
    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id")
    out = EXPERIMENTS / (args.run_id or uuid4().hex[:12])
    options = vars(args).keys() - {"run_id", "resume", "report"}
    if args.resume:
        for key, value in read_json(out / "request.json").items():
            setattr(args, key, value)
    else:
        if args.experiment in ("coverage", "ablation") and not args.best_configs:
            parser.error("--best-configs is required for coverage and ablation")
        if args.config and args.best_configs:
            parser.error("Use either --config or --best-configs")
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(out / "request.json", {key: getattr(args, key) for key in sorted(options)})
    meta = {
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_output("status", "--porcelain")),
        "seed": 42,
        "command": subprocess.list2cmdline(
            ["uv", "run", "python", "-X", "faulthandler", "-m", "src.stage3", *sys.argv[1:]]
        ),
    }
    started = perf_counter()
    timing = out / "timing.json"
    previous = read_json(timing)["seconds"] if timing.exists() else 0
    try:
        with tqdm(desc="Stage 3", unit="config", mininterval=2) as progress:
            execute(args, out, meta, progress)
        tracking(
            out,
            publish=(
                args.experiment == "all" and not any((args.benchmark, args.checks, args.config))
            ),
            primary=args.best_configs is None,
        )
        if args.experiment == "all" and not any(
            (args.benchmark, args.checks, args.config, args.best_configs)
        ):
            from .stage3_analysis import report

            report(out)
        (out / "error.log").unlink(missing_ok=True)
    except BaseException:
        (out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        atomic_json(timing, {"seconds": previous + perf_counter() - started})


if __name__ == "__main__":
    main()
