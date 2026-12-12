"""Run Stage 4 in one process with durable checkpoints between configurations."""

import argparse
import logging
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version
from time import perf_counter

# BLAS-backed feature reductions run in a single pipeline alongside CatBoost.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import psutil
from catboost import CatBoostRanker
from tqdm import tqdm

from .stage0 import CONFIG, git_output
from .stage0_data import (
    ROOT,
    dataset_dir,
    digest,
    file_hash,
    read_json,
    source_hashes,
)
from .stage1 import MAIN
from .stage2 import atomic_json
from .stage2_analysis import evaluate_cf
from .stage4_feature_worker import build_in_worker
from .stage4_features import GROUPS
from .stage4_ranker import (
    choose_device,
    configure_log,
    prediction_frame,
    safe_id,
    score_model,
)
from .stage4_store import atomic, checked, commit, load_cached_slice, temporal_plan

tqdm.monitor_interval = 0

DEFAULT = ROOT / "configs/stage4.json"
EXPERIMENTS = dict(
    zip((f"E{i}" for i in range(20, 25)), (GROUPS[:i] for i in range(1, 6)), strict=True)
)


@contextmanager
def run_lock(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class BudgetExhausted(Exception):
    pass


class WorkerFailed(Exception):
    pass


def columns_for(schema, groups, exclude_recency=False):
    recency = (
        "days_since_",
        "last_buy_rank",
        "last_interaction_rank",
        "buy_decay_",
        "sell_decay_",
        "latest_buy_score",
        "interval_overdue",
        "sells_after_buy",
        "buy_sell_days",
        "last_interaction_is_sell",
    )
    excluded = tuple(f"behavior__{name}" for name in recency) if exclude_recency else ()
    return [
        col for col in schema if col.split("__", 1)[0] in groups and not col.startswith(excluded)
    ]


class Search:
    def __init__(self, out, config, train, val, validation, pop, probes, request, meta, logger):
        self.out, self.config, self.train, self.val = out, config, train, val
        self.validation, self.pop = validation, pop
        self.probes, self.request, self.meta = probes, request, meta
        self.logger = logger
        self.rows = sum(source["rows"] for _, source in train)
        self.records, self.failures, self.skipped = {}, {}, []
        self.started = perf_counter()
        self.progress = tqdm(total=config["max_training_runs"], desc="Stage 4, fits", unit="fit")
        self.worker_validation = {
            "users": validation.users,
            "items": validation.items,
            "history": {u: validation.history.get(u, {}) for u in validation.users},
            "truth": {u: sorted(validation.truth.get(u, ())) for u in validation.users},
        }

    def run_fit(self, path, key, train, model, columns, device, metadata, refit):
        names = ("model.cbm", "training.json")
        val_names = ("validation_predictions.parquet", "validation_metrics.parquet")
        fit = checked(path, key, names, marker="fit.json")
        val = None if refit else checked(path, key, val_names, marker="validation.json")
        if fit and (refit or val):
            return (
                fit
                if refit
                else dict(fit, validation=val["metrics"], validation_seconds=val["seconds"])
            )
        path.mkdir(parents=True, exist_ok=True)
        request = path / "request.json"
        worker_fields = ("users", "items", "rows", "active", "catalog_size", "batches", "positives")

        def input_manifest(source):
            return {k: source[k] for k in worker_fields}

        atomic_json(
            request,
            {
                "key": key,
                "config": self.config,
                "train": [(str(p), input_manifest(s)) for p, s in train],
                "val": (str(self.val[0]), input_manifest(self.val[1])),
                "model": model,
                "columns": columns,
                "device": device,
                "validation": self.worker_validation,
                "pop": self.pop.tolist(),
                "metadata": metadata,
                "refit": refit,
            },
        )
        command = [
            sys.executable,
            "-X",
            "faulthandler",
            "-m",
            "src.stage4_worker",
            "fit",
            str(request),
        ]
        for attempt in range(2):
            remaining = self.config["max_runtime_hours"] * 3600 - (perf_counter() - self.started)
            if remaining <= 0:
                raise BudgetExhausted("Достигнут лимит времени обучения")
            try:
                with (path / "worker.log").open("a", encoding="utf-8") as log:
                    result = subprocess.run(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=remaining,
                        check=False,
                    )
            except subprocess.TimeoutExpired as exc:
                raise BudgetExhausted("Истёк лимит времени во время обучения") from exc
            fit = checked(path, key, names, marker="fit.json")
            val = None if refit else checked(path, key, val_names, marker="validation.json")
            if fit and (refit or val):
                return (
                    fit
                    if refit
                    else dict(fit, validation=val["metrics"], validation_seconds=val["seconds"])
                )
            self.logger.error(
                "%s worker attempt %s exited %s: %s",
                path.name,
                attempt + 1,
                result.returncode,
                path / "worker.log",
            )
            # Retry a native process crash once. Deterministic Python/data errors propagate.
            if result.returncode in (2, 3):
                break
        if result.returncode == 3:
            raise ValueError(f"{path.name}: data or protocol check failed. See worker.log")
        raise WorkerFailed(
            f"{path.name}: worker failed ({result.returncode}). See {path / 'worker.log'}"
        )

    def fit(self, name, model, *, required=False, refit=False):
        config = self.config
        path = self.out / "models" / name
        columns = columns_for(
            self.val[1]["columns"], model["groups"], model.get("exclude_recency", False)
        )
        train = [*self.train, self.meta["refit_cache"]] if refit else self.train
        failure_file = path / "failed.json"
        failure_key = digest([model, config, [s["key"] for _, s in train], self.request])
        if failure_file.exists() and not required:
            previous = read_json(failure_file)
            if previous["key"] != failure_key:
                raise ValueError(f"{name}: incompatible failure checkpoint")
            self.failures[name] = previous["error"]
            self.progress.update()
            return None
        rows = sum(source["rows"] for _, source in train)
        metadata = {k: v for k, v in self.meta.items() if k != "refit_cache"}
        metadata.update(
            {
                "rows": rows,
                "train_cutoffs": [s["cutoff"] for _, s in train],
                "groups_count": sum(len(s["users"]) for _, s in train),
                "positive_rows": sum(s["positives"] for _, s in train),
                "train_keys": [s["key"] for _, s in train],
                "schema_hash": digest(columns),
                "sampled": train[0][1]["strategy"],
            }
        )
        try:
            try:
                device = choose_device(
                    model["objective"],
                    self.probes,
                    self.request,
                    rows,
                    config["cpu_train_row_limit"],
                )
            except RuntimeError as exc:
                raise WorkerFailed(str(exc)) from exc
            key = digest([metadata, model, config, device, self.val[1]["key"], refit])
            cached = checked(path, key, ("model.cbm", "training.json"), marker="fit.json")
            if len(self.records) + len(self.failures) >= config["max_training_runs"]:
                raise BudgetExhausted("Достигнут лимит обучений")
            if not cached and perf_counter() - self.started >= config["max_runtime_hours"] * 3600:
                raise BudgetExhausted("Достигнут лимит времени между обучениями")
            self.logger.info("%s %s %s (%s rows)", name, device, model, rows)
            record = self.run_fit(path, key, train, model, columns, device, metadata, refit)
            self.records[name] = record
            if cached:
                self.skipped.append(name)
                self.logger.info("Fit cache hit %s", name)
        except WorkerFailed as exc:
            self.failures[name] = str(exc)
            self.logger.error("%s failed: %s", name, exc)
            if required:
                raise
            path.mkdir(parents=True, exist_ok=True)
            atomic_json(failure_file, {"key": failure_key, "error": str(exc)})
            record = None
        self.progress.update()
        self.progress.set_postfix_str(name)
        return record

    def choice(self, names):
        return max(
            (name for name in names if name in self.records),
            key=lambda name: (self.records[name]["validation"]["ndcg_at_10"], name),
        )

    def search(self, smoke=False):
        base = {k: self.config[k] for k in ("depth", "learning_rate", "l2_leaf_reg", "seed")}
        base.update(objective="PairLogit", iterations=self.config["max_iterations"])
        if not self.probes["PairLogit"].get("GPU", {}).get("supported") and (
            self.rows > self.config["cpu_train_row_limit"] and self.request == "auto"
        ):
            base["objective"] = "YetiRank"
        for name, groups in EXPERIMENTS.items():
            self.fit(name, dict(base, groups=list(groups)), required=True)
        leaders = sorted(
            EXPERIMENTS, key=lambda n: (-self.records[n]["validation"]["ndcg_at_10"], n)
        )
        shortlist = list(dict.fromkeys([*leaders[:2], "E24"]))
        tried = {name: [name] for name in EXPERIMENTS}
        alt = "YetiRank" if base["objective"] == "PairLogit" else "PairLogit"
        for family in shortlist if not smoke else ["E24"]:
            name = family + "-objective"
            self.fit(name, dict(self.records[family]["model"], objective=alt))
            tried[family].append(name)
        if not smoke:
            for family in shortlist:
                best = self.records[self.choice(tried[family])]["model"]
                for index, (depth, lr, l2) in enumerate(((4, 0.10, 3), (8, 0.03, 10))):
                    name = f"{family}-coarse-{index}"
                    self.fit(name, dict(best, depth=depth, learning_rate=lr, l2_leaf_reg=l2))
                    tried[family].append(name)
            for family in shortlist[:2]:
                best = self.records[self.choice(tried[family])]["model"]
                name = family + "-local"
                self.fit(name, dict(best, l2_leaf_reg=20, learning_rate=0.05))
                tried[family].append(name)
        tuned = {family: self.choice(names) for family, names in tried.items()}
        selected = self.choice(tuned.values())
        if not smoke:
            for name in dict.fromkeys((selected, tuned["E24"])):
                for seed in (123, 2026):
                    self.fit(f"{name}-seed-{seed}", dict(self.records[name]["model"], seed=seed))
            complete = self.records[tuned["E24"]]["model"]
            for group in GROUPS[1:]:
                self.fit(
                    f"E24-without-{group}", dict(complete, groups=[g for g in GROUPS if g != group])
                )
            self.fit("E24-without-recency", dict(complete, exclude_recency=True))
        for name in dict.fromkeys((selected, tuned["E24"])):
            record = self.records[name]
            self.fit(
                name + "-refit",
                dict(record["model"], iterations=record["trees"]),
                required=True,
                refit=True,
            )
        return {
            "selected": selected,
            "primary": selected + "-refit",
            "tuned": tuned,
            "controls": {family: tuned[family] for family in ("E22", "E23", "E24")},
        }


def development(out, data, source, cohorts, runs, pop, config, logger):
    metrics = {}
    users = {u: i for i, u in enumerate(data.users)}
    for name, record in runs.items():
        path = out / "models" / name
        key = digest([record["files"]["model.cbm"], source[1]["key"], cohorts])
        names = ("scores.npy", "top100.npy", "predictions.parquet", "per_user_metrics.parquet")
        existing = checked(path, key, names, marker="development.json")
        if not existing:
            started = perf_counter()
            model = CatBoostRanker().load_model(path / "model.cbm")
            scores, ranks = score_model(model, *source, pop, config["threads"])
            atomic(path / names[0], lambda p, scores=scores: np.save(p, scores))
            atomic(path / names[1], lambda p, ranks=ranks: np.save(p, ranks.astype(np.int16)))
            atomic(
                path / names[2],
                lambda p, ranks=ranks: prediction_frame(data, ranks[:, :10]).to_parquet(p),
            )
            frame, main = evaluate_cf(ranks, data.users, data.items, data.history, data.truth)
            atomic(path / names[3], frame.to_parquet)
            result = {MAIN: main}
            for pid, chosen in cohorts.items():
                _, result[pid] = evaluate_cf(
                    ranks[[users[u] for u in chosen]], chosen, data.items, data.history, data.truth
                )
            existing = commit(
                path,
                key,
                names,
                marker="development.json",
                metrics=result,
                inference_seconds=perf_counter() - started,
            )
        metrics[name] = existing
        logger.info("Development %s nDCG@10 %.8f", name, existing["metrics"][MAIN]["ndcg_at_10"])
    return metrics


def cache_code_version(out, hashes, spec, limit):
    fingerprints = {p.name: file_hash(p) for p in (ROOT / "src").glob("stage4*.py")}
    current = digest(fingerprints)
    binding = out / "cache_code_version.json"
    if binding.exists():
        existing = read_json(binding)
        if existing["current"] != current:
            raise ValueError("Stage 4 code changed; use a new run-id")
        return existing["cache"]
    # The worker migration changes orchestration only. Verify the untouched code and
    # the original frozen December input before adopting an existing run's cache keys.
    prior = dict(fingerprints)
    prior.pop("stage4_feature_worker.py")
    prior["stage4.py"] = "bacd2324e03a711bab26487f8aa0b99b0bf58b783446c2461ca934e39c3c90b3"
    legacy = digest(prior)
    first = out / "input_slices/2020-12-01"
    old_key = digest(["2020-12-01", hashes, spec, limit, legacy])
    cache = current
    if (
        legacy == "0e4997b22540135404942bbe9aac15bea0cb7b32316c3002964f15a9378b6914"
        and (first / "complete.json").exists()
        and read_json(first / "complete.json")["key"] == old_key
    ):
        if not checked(first, old_key, ("slice.json",)):
            raise ValueError("Cannot migrate a damaged frozen December input")
        cache = legacy
    atomic_json(binding, {"current": current, "cache": cache})
    return cache


def execute(args, out, config, logger):
    from .stage4_analysis import analyze, render

    started = perf_counter()
    path = dataset_dir(args.data)
    spec = read_json(CONFIG)
    cutoffs, validation_cutoff = temporal_plan(spec)
    hashes = source_hashes(path)
    source_version = digest(hashes)
    limit = 12 if args.smoke_test else None
    code_version = cache_code_version(out, hashes, spec, limit)
    data_version = digest([source_version, code_version])
    available = psutil.virtual_memory().available
    free_disk = shutil.disk_usage(out).free
    if available < 3 * 2**30 or free_disk < 3 * 2**30:
        raise RuntimeError("Stage 4 requires at least 3 GiB available RAM and free disk")
    probe_request = out / "probe_request.json"
    atomic_json(probe_request, {"config": config, "device": args.device})
    with (out / "logs/device.log").open("a", encoding="utf-8") as log:
        subprocess.run(
            [
                sys.executable,
                "-X",
                "faulthandler",
                "-m",
                "src.stage4_worker",
                "probe",
                str(probe_request),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=120,
        )
    probes = read_json(out / "device_checks.json")
    logger.info(
        "CatBoost %s, RAM free %.2f GiB, disk free %.2f GiB, probes %s",
        version("catboost"),
        available / 2**30,
        free_disk / 2**30,
        probes,
    )
    if args.checks:
        return

    def get_slice(pid):
        return load_cached_slice(out, pid, path, hashes, spec, limit, code_version, logger)

    train_slices = [get_slice(c) for c in cutoffs]
    validation = get_slice(validation_cutoff)
    estimated_rows = sum(len(data.active) * len(data.items) for data in train_slices)
    # Reserve room for the original tables, active validation pool and CatBoost copies.
    row_limit = min(config["full_train_row_limit"], int(max(available - 2.5 * 2**30, 0) / 1700))
    gpu_ok = any(v.get("GPU", {}).get("supported") for v in probes.values())
    if not gpu_ok:
        row_limit = min(row_limit, config["cpu_train_row_limit"] // 2)
    strategy_file = out / "training_strategy.json"
    if strategy_file.exists():
        strategy = read_json(strategy_file)["strategy"]
    else:
        strategy = "full" if estimated_rows <= row_limit else "sample"
        atomic_json(
            strategy_file,
            {
                "strategy": strategy,
                "estimated_rows": estimated_rows,
                "limit": row_limit,
                "preflight_ram": available,
            },
        )
    logger.info(
        "Training strategy %s (full estimate %s; row limit %s)", strategy, estimated_rows, row_limit
    )

    feature_memory = {"rss_mib": 0.0, "gpu_mib": None}

    def store(data, mode, strategy="full"):
        directory = out / "features" / data.cutoff / mode
        pid = data.protocol["protocol_id"]
        manifest, memory = build_in_worker(
            directory,
            out / "input_slices" / pid / "slice.json",
            path,
            config,
            data_version,
            mode,
            strategy,
            logger,
        )
        feature_memory["rss_mib"] = max(feature_memory["rss_mib"], memory["rss_mib"])
        return directory, manifest

    train = [store(data, "train", strategy) for data in train_slices]
    val = store(validation, "evaluation")
    refit_cache = store(validation, "train", strategy)
    schema = val[1]["columns"]
    if any(entry["columns"] != schema for _, entry in [*train, refit_cache]):
        raise ValueError("Train and validation schemas differ")
    atomic_json(out / "feature_schema.json", {name: columns_for(schema, [name]) for name in GROUPS})
    metadata = {
        "dataset_version": source_version,
        "data_code_version": data_version,
        "validation_cutoff": validation_cutoff,
        "evaluation_cutoff": spec["cutoff"],
        "validation_protocol": validation.protocol["protocol_hash"],
        "catboost_version": version("catboost"),
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_output("status", "--short")),
        "refit_cache": refit_cache,
        "run_command": "uv run python " + " ".join(sys.orig_argv[1:]),
    }
    # Request metadata may include volatile values such as the resume command. Freeze it once.
    frozen_path = out / "provenance.json"
    stable = {k: v for k, v in metadata.items() if k != "refit_cache"}
    if frozen_path.exists():
        persisted = read_json(frozen_path)
        for k in ("data_code_version", "validation_protocol", "catboost_version"):
            if stable[k] != persisted[k]:
                raise ValueError(f"Run provenance changed: {k}; use a new run-id")
        stable = persisted
    else:
        atomic_json(frozen_path, stable)
    if args.prepare_features:
        return
    pop = np.zeros(len(validation.items), dtype=int)
    item_pos = {i: j for j, i in enumerate(validation.items)}
    for purchases in validation.history.values():
        for item in purchases:
            pop[item_pos[item]] += 1
    search = Search(
        out,
        config,
        train,
        val,
        validation,
        pop,
        probes,
        args.device,
        dict(stable, refit_cache=refit_cache),
        logger,
    )
    try:
        frozen = search.search(args.smoke_test)
    except BudgetExhausted as exc:
        atomic_json(
            out / "partial.json",
            {
                "reason": str(exc),
                "completed": list(search.records),
                "failed": search.failures,
                "skipped": search.skipped,
            },
        )
        render(out, partial=True)
        return 2
    finally:
        search.progress.close()
    # Selection is durable before the June split and labels are accessed.
    atomic_json(
        out / "selection.json",
        dict(
            **frozen,
            validation={k: r["validation"] for k, r in search.records.items() if "validation" in r},
            device_checks=probes,
            failed=search.failures,
        ),
    )
    june = get_slice(MAIN)
    dev = store(june, "evaluation")
    if dev[1]["columns"] != schema:
        raise ValueError("June feature schema differs")
    cohorts = (
        {}
        if args.smoke_test
        else {pid: get_slice(pid).users for pid in spec["protocols"] if pid != MAIN}
    )
    if any(not set(users) <= set(june.users) for users in cohorts.values()):
        raise ValueError("June evaluation cohorts no longer nested")
    pop = np.zeros(len(june.items), dtype=int)
    item_pos = {i: j for j, i in enumerate(june.items)}
    for purchases in june.history.values():
        for item in purchases:
            pop[item_pos[item]] += 1
    metrics = development(out, june, dev, cohorts, search.records, pop, config, logger)
    statistics = {
        "elapsed": perf_counter() - started,
        "feature_memory": feature_memory,
        "smoke": bool(limit),
        "skipped": search.skipped,
        "failed": search.failures,
        "slices": [s for _, s in [*train, val, refit_cache, dev]],
        "config": config,
    }
    analysis_key = digest([frozen, {name: result["files"] for name, result in metrics.items()}])
    analysis_files = (
        "analysis.json",
        "stage4_results.csv",
        "subgroups.csv",
        "candidates.csv",
        "bootstrap.csv",
        "failure_analysis.json",
        "importance.json",
    )
    if not checked(out, analysis_key, analysis_files, marker="analysis_complete.json"):
        analyze(out, june, dev, search.records, metrics, frozen, statistics, logger)
        commit(out, analysis_key, analysis_files, marker="analysis_complete.json")
    else:
        logger.info("Analysis cache hit")
    render(out)
    logger.info("Report: %s", out / "stage4_catboost_ranker.md")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all",), default="all")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--run-id")
    parser.add_argument("--data")
    parser.add_argument("--config", type=str, default=str(DEFAULT))
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    for flag in ("checks", "smoke-test", "prepare-features", "report-only"):
        modes.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    default_id = (
        "stage4-smoke"
        if args.smoke_test
        else ("stage4-checks" if args.checks else "stage4-reference")
    )
    out = ROOT / "experiments" / "stage4" / safe_id(args.run_id or default_id)
    out.mkdir(parents=True, exist_ok=True)
    logger = configure_log(out / "logs")
    with run_lock(out / "run.lock"):
        if args.report_only:
            from .stage4_analysis import render

            render(out, partial=not (out / "analysis.json").exists())
            return 0
        from pathlib import Path

        config = read_json(Path(args.config))
        if args.smoke_test:
            config.update(max_iterations=20, early_stopping_rounds=5, max_training_runs=9)
        request = {"config": config, "device": args.device, "smoke": args.smoke_test}
        marker = out / "request.json"
        if marker.exists():
            if not args.resume or read_json(marker) != request:
                parser.error("Use --resume with the same configuration or choose a new run ID")
        else:
            atomic_json(marker, request)
        try:
            return execute(args, out, config, logger)
        except Exception:
            logging.getLogger("stage4").exception("Stage 4 stopped")
            return 1


def supervise_windows():
    if os.name != "nt" or os.environ.get("FAR_TRANS_STAGE4_CHILD") == "1":
        return main()
    environment = {**os.environ, "FAR_TRANS_STAGE4_CHILD": "1"}
    environment.setdefault("PYTHONMALLOC", "malloc")
    command = [sys.executable, "-X", "faulthandler", "-m", "src.stage4", *sys.argv[1:]]
    for attempt in range(3):
        result = subprocess.run(command, env=environment, check=False)
        if (result.returncode & 0xFFFFFFFF) not in (0xC0000005, 0xC0000374) or attempt == 2:
            return result.returncode
        print("Stage 4: native Windows exception; restarting from checkpoints.", file=sys.stderr)
        if "--resume" not in command:
            command.append("--resume")
    return 1


if __name__ == "__main__":
    sys.exit(supervise_windows())
