"""CatBoost pools, objective probes, and model checkpoints."""

import logging
import re
import subprocess
import sys
from contextlib import contextmanager
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
import psutil
from catboost import CatBoostError, CatBoostRanker, Pool

from .stage1 import top_dict
from .stage2_analysis import evaluate_cf
from .stage4_store import atomic, checked, commit, parquet_batches

OBJECTIVES = ("PairLogit", "YetiRank")
METRIC = "NDCG:top=10;type=Base;denominator=LogPosition"


@contextmanager
def memory_peaks(gpu=False):
    """Use the Windows process high-water mark and an external GPU sampler."""
    process = psutil.Process()
    peaks = {"rss_mib": None, "gpu_mib": None}
    monitor = None
    with TemporaryFile() as logs:
        if gpu:
            try:
                monitor = subprocess.Popen(
                    [sys.executable, "-m", "src.stage4_memory", str(process.pid)],
                    stdout=logs,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError:
                pass
        try:
            yield peaks
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait(timeout=3)
                logs.seek(0)
                samples = [int(line) for line in logs.read().splitlines() if line.strip().isdigit()]
                peaks["gpu_mib"] = max(samples, default=None)
            memory = process.memory_info()
            peaks["rss_mib"] = getattr(memory, "peak_wset", memory.rss) / 2**20


def params(config, device, model):
    return dict(
        loss_function=model["objective"],
        task_type=device,
        iterations=model["iterations"],
        depth=model["depth"],
        learning_rate=model["learning_rate"],
        l2_leaf_reg=model["l2_leaf_reg"],
        random_seed=model["seed"],
        eval_metric=METRIC,
        thread_count=config["threads"],
        border_count=64,
        **({"devices": "0", "gpu_ram_part": 0.85} if device == "GPU" else {}),
    )


def probe(path, config, requested):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(192, 8)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.uint8)
    pool = Pool(x[:144], label=y[:144], group_id=np.arange(144) // 12)
    val = Pool(x[144:], label=y[144:], group_id=np.arange(48) // 12)
    path.mkdir(parents=True, exist_ok=True)
    output = {}
    for objective in OBJECTIVES:
        output[objective] = {}
        for device in ("GPU", "CPU") if requested != "cpu" else ("CPU",):
            run = dict(config, objective=objective, iterations=10)
            snapshot = path / f"{objective}-{device}.snapshot"
            snapshot.unlink(missing_ok=True)
            t = perf_counter()
            try:
                model = CatBoostRanker(
                    **params(config, device, run), train_dir=str(path), verbose=False
                )
                with memory_peaks(gpu=device == "GPU") as memory:
                    model.fit(
                        pool,
                        eval_set=val,
                        early_stopping_rounds=4,
                        save_snapshot=True,
                        snapshot_file=str(snapshot),
                        snapshot_interval=1,
                    )
                output[objective][device] = {
                    "seconds": perf_counter() - t,
                    "trees": model.tree_count_,
                    "snapshots": snapshot.exists(),
                    "memory": memory,
                    "supported": True,
                    "metric": list(model.get_evals_result()["validation"]),
                }
            except CatBoostError as exc:
                output[objective][device] = {"supported": False, "error": str(exc)}
    return output


def choose_device(objective, probes, request, rows, cpu_limit):
    info = probes[objective]
    if request != "cpu" and info["GPU"]["supported"]:
        return "GPU"
    if request != "gpu" and rows <= cpu_limit and info["CPU"]["supported"]:
        return "CPU"
    raise RuntimeError(f"{objective}: no supported device within CPU limit ({rows:,} rows)")


def pool_for(sources, columns, only_active=False):
    """Preallocate a single float32 matrix and keep each cutoff/user contiguous."""
    fields = ["group", "item", "target", *columns]
    count = sum(
        (source["active"] * source["catalog_size"] if only_active else source["rows"])
        for _, source in sources
    )
    values = np.empty((count, len(columns)), dtype=np.float32)
    labels = np.empty(count, dtype=np.uint8)
    groups = np.empty(count, dtype=np.int64)
    start, group_offset = 0, 0
    for path, source in sources:
        prev_group = -1
        positives, sizes = 0, 0
        for frame in parquet_batches(path, source, fields):
            group = frame.group.to_numpy()
            item = frame.item.to_numpy()
            target = frame.target.to_numpy()
            if (
                not len(group)
                or group[0] <= prev_group
                or (np.diff(group) < 0).any()
                or ((np.diff(group) == 0) & (np.diff(item) <= 0)).any()
                or not np.isin(target, (0, 1)).all()
                or (item < 0).any()
                or (item >= source["catalog_size"]).any()
                or group[-1] >= len(source["users"])
            ):
                raise ValueError(f"{path}: invalid query groups, item order, or target")
            prev_group = group[-1]
            sizes += len(frame)
            positives += int(target.sum())
            if only_active:
                mask = np.isin(group, np.unique(group[target == 1]))
                frame = frame.loc[mask]
                target, group = target[mask], group[mask]
            end = start + len(frame)
            values[start:end] = frame[columns].to_numpy(dtype=np.float32)
            labels[start:end] = target
            groups[start:end] = group + group_offset
            start = end
        if sizes != source["rows"] or positives != source["positives"]:
            raise ValueError(f"{path}: cache row counts differ")
        group_offset += len(source["users"])
    if start != count or len(np.unique(labels)) != 2:
        raise ValueError(f"Pool size or binary labels invalid: {start}, expected {count}")
    return Pool(values, label=labels, group_id=groups, feature_names=columns)


def score_model(model, path, source, pop, threads):
    columns = model.feature_names_
    scores = np.empty((len(source["users"]), len(source["items"])), dtype=np.float64)
    n = scores.shape[1]
    offset = 0
    for batch in parquet_batches(path, source, ["group", "item", *columns]):
        ids = np.unique(batch.group)
        if (
            len(batch) != len(ids) * n
            or not np.array_equal(ids, np.arange(offset, offset + len(ids)))
            or not np.array_equal(batch.group.to_numpy(), np.repeat(ids, n))
            or not np.array_equal(batch.item.to_numpy(), np.tile(np.arange(n), len(ids)))
        ):
            raise ValueError(f"{path}: inference is not full-catalog in mapping order")
        values = model.predict(batch[columns], thread_count=threads).reshape(-1, n)
        scores[ids] = values
        offset += len(ids)
    if offset != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid inference scores")
    ranks = np.lexsort((-np.broadcast_to(pop, scores.shape), -scores), axis=1)
    return scores, ranks[:, :100]


def fit_run(
    path, key, config, train, val, model, columns, device, validation, pop, metadata, *, refit=False
):
    path.mkdir(parents=True, exist_ok=True)
    files = ("model.cbm", "training.json")
    record = checked(path, key, files, marker="fit.json")
    model_path = path / "model.cbm"
    if not record:
        started = perf_counter()
        snapshot = path / "training.snapshot"
        marker = path / "snapshot-key.txt"
        if not marker.exists() or marker.read_text() != key:
            snapshot.unlink(missing_ok=True)
            atomic(marker, lambda p: p.write_text(key))
        t = perf_counter()
        with memory_peaks(gpu=device == "GPU") as memory:
            train_pool = pool_for(train, columns)
            val_pool = None if refit else pool_for([val], columns, only_active=True)
            pool_seconds = perf_counter() - t
            ranker = CatBoostRanker(
                **params(config, device, model), train_dir=str(path), logging_level="Silent"
            )
            kwargs = (
                {}
                if refit
                else {
                    "eval_set": val_pool,
                    "early_stopping_rounds": config["early_stopping_rounds"],
                }
            )
            attempts = 0
            with (path / "catboost.log").open("a", encoding="utf-8") as log:
                for attempt in range(2):
                    attempts += 1
                    try:
                        ranker.fit(
                            train_pool,
                            **kwargs,
                            save_snapshot=True,
                            snapshot_file=str(snapshot),
                            snapshot_interval=60,
                            log_cout=log,
                            log_cerr=log,
                        )
                        break
                    except CatBoostError as exc:
                        log.write(f"Attempt {attempt + 1}: {exc}\n")
                        if attempt or not snapshot.exists():
                            raise
                        snapshot.unlink()
            atomic(model_path, ranker.save_model)
        del train_pool, val_pool
        training = dict(
            model=model,
            device=device,
            trees=ranker.tree_count_,
            columns=columns,
            seconds=perf_counter() - started,
            pool_seconds=pool_seconds,
            memory=memory,
            learning=ranker.get_evals_result(),
            attempts=attempts,
            **metadata,
        )
        from .stage2 import atomic_json

        atomic_json(path / "training.json", training)
        record = commit(path, key, files, marker="fit.json", **training)
    if refit:
        return record
    outputs = ("validation_predictions.parquet", "validation_metrics.parquet")
    finished = checked(path, key, outputs, marker="validation.json")
    if not finished:
        ranker = CatBoostRanker().load_model(model_path)
        t = perf_counter()
        _, ranks = score_model(ranker, *val, pop, config["threads"])
        frame, metrics = evaluate_cf(
            ranks, validation.users, validation.items, validation.history, validation.truth
        )
        atomic(
            path / outputs[0], lambda p: prediction_frame(validation, ranks[:, :10]).to_parquet(p)
        )
        atomic(path / outputs[1], frame.to_parquet)
        finished = commit(
            path,
            key,
            outputs,
            marker="validation.json",
            metrics=metrics,
            seconds=perf_counter() - t,
        )
    return dict(record, validation=finished["metrics"], validation_seconds=finished["seconds"])


def prediction_frame(data, ranks):
    import pandas as pd

    top = top_dict(data.users, data.items, ranks)
    return pd.DataFrame(
        [(u, n, item) for u, order in top.items() for n, item in enumerate(order, 1)],
        columns=["user_id", "rank", "ISIN"],
    )


def safe_id(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", value):
        raise ValueError("Invalid run ID")
    return value


def configure_log(path):
    path.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stage4")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    for handler in (
        logging.FileHandler(path / "progress.log", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger
