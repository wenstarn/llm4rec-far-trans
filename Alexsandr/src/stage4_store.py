"""Protocol adapter, atomic artifacts, and reusable feature batches."""

import itertools
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .stage0_data import digest, file_hash, read_json
from .stage1 import MAIN, protocol_data
from .stage2 import atomic_json, load_model, model_metadata
from .stage2_models import fit
from .stage4_features import SnapshotFeatures


def atomic(path, save):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    save(tmp)
    tmp.replace(path)


def inventory(path, names):
    return {name: file_hash(path / name) for name in names}


def checked(path, expected, names, marker="complete.json"):
    try:
        record = read_json(path / marker)
        if record["key"] != expected:
            raise RuntimeError(f"Incompatible checkpoint: {path}")
        return record if record["files"] == inventory(path, names) else None
    except (OSError, ValueError, KeyError):
        return None


def commit(path, key, names, marker="complete.json", **metadata):
    record = dict(key=key, files=inventory(path, names), **metadata)
    atomic_json(path / marker, record)
    return record


def temporal_plan(spec):
    windows = spec["future_slices"]
    train = windows["train"]
    validation = windows["validation"]
    sequence = [*train, validation, {"cutoff": spec["cutoff"]}]
    if (
        [w["cutoff"] for w in train] != ["2020-12-01", "2021-01-01", "2021-02-01", "2021-03-05"]
        or validation["cutoff"] != "2021-04-30"
        or spec["cutoff"] != "2021-06-01"
        or spec["main_protocol"] != MAIN
    ):
        raise ValueError("Unexpected Stage 0 cutoffs")
    for left, right in itertools.pairwise(sequence):
        if (
            not date.fromisoformat(left["cutoff"])
            < date.fromisoformat(left["end_exclusive"])
            <= (date.fromisoformat(right["cutoff"]))
        ):
            raise ValueError("Overlapping historical label windows")
    return [w["cutoff"] for w in train], validation["cutoff"]


@dataclass
class Slice:
    protocol: dict
    users: list
    items: list
    history: dict
    truth: dict
    assets: dict
    events: dict
    available_users: int | None = None
    available_active: int | None = None

    @property
    def cutoff(self):
        return self.protocol["cutoff"]

    @property
    def active(self):
        return [u for u in self.users if 0 < len(self.truth.get(u, ())) < len(self.items)]

    def labels(self, users):
        labels = np.zeros((len(users), len(self.items)), dtype=np.uint8)
        indices = {item: i for i, item in enumerate(self.items)}
        for j, user in enumerate(users):
            for item in self.truth.get(user, ()):
                labels[j, indices[item]] = 1
        return labels


def load_slice(pid, tables, hashes, spec, limit=None):
    protocol, split = protocol_data(pid, tables, hashes, spec)
    assets, _, history, truth, end, _, events = split
    items = sorted(assets)
    eligible = set(items)
    users = list(protocol["users"])
    if (
        len(items) < 10
        or len(users) != len(set(users))
        or end != protocol["end_exclusive"]
        or any(
            day >= protocol["cutoff"] or item not in assets
            for records in events.values()
            for day, item, _ in records
        )
        or any(not eligible.issuperset(truth.get(u, ())) for u in users)
    ):
        raise ValueError(f"{pid}: invalid frozen data")
    available_users = len(users)
    available_active = sum(bool(truth.get(u)) for u in users)
    if limit is not None:
        # Keep a small deterministic sample of both kinds for diagnostic runs.
        active = [u for u in users if truth.get(u)]
        inactive = [u for u in users if not truth.get(u)]
        users = active[:limit] + inactive[:limit]
    return Slice(
        protocol, users, items, history, truth, assets, events, available_users, available_active
    )


def load_cached_slice(out, pid, source, hashes, spec, limit, code_version, logger):
    """Keep immutable input slices across Windows restarts."""
    directory = out / "input_slices" / pid
    directory.mkdir(parents=True, exist_ok=True)
    key = digest([pid, hashes, spec, limit, code_version])
    files = ("slice.json",)
    if not checked(directory, key, files):
        request = directory / "request.json"
        atomic_json(
            request,
            {
                "pid": pid,
                "source": str(source),
                "hashes": hashes,
                "spec": spec,
                "limit": limit,
                "key": key,
            },
        )
        command = [
            sys.executable,
            "-X",
            "faulthandler",
            "-m",
            "src.stage4_worker",
            "slice",
            str(request),
        ]
        for attempt in range(3):
            with (directory / "worker.log").open("a", encoding="utf-8") as log:
                status = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, timeout=300, check=False
                ).returncode
            if checked(directory, key, files):
                break
            if (status & 0xFFFFFFFF) not in (0xC0000005, 0xC0000374):
                raise ValueError(
                    f"{pid}: input validation failed ({status}). See {directory / 'worker.log'}"
                )
            logger.warning("%s: Windows input worker exception, attempt %s", pid, attempt + 1)
        else:
            raise RuntimeError(
                f"{pid}: input worker could not finish. See {directory / 'worker.log'}"
            )
    else:
        logger.info("Input cache hit %s", pid)
    payload = read_json(directory / "slice.json")
    payload["truth"] = {u: set(items) for u, items in payload["truth"].items() if items}
    return Slice(**payload)


def training_mask(labels, features, rng, hard, random):
    mask = labels.astype(bool)
    population = features["behavior__historical_unique_buyers"]
    evidence = features["behavior__count_buy_all"] > 0
    best = features["cf__rank_min"]
    for row in range(len(labels)):
        negative = np.flatnonzero(~mask[row])
        ordered = negative[
            np.lexsort((-population[row, negative], best[row, negative], ~evidence[row, negative]))
        ]
        # Include popular items directly, even when CF support is low.
        popular = negative[np.argsort(-population[row, negative], kind="stable")[: hard // 5]]
        chosen = np.unique(
            np.r_[ordered[~np.isin(ordered, popular)][: hard - len(popular)], popular]
        )
        rest = np.setdiff1d(negative, chosen, assume_unique=True)
        sampled = rng.choice(rest, size=min(random, len(rest)), replace=False)
        mask[row, np.r_[chosen, sampled]] = True
    return mask


def stage_features(path, data, prices, config, version, mode, strategy, logger):
    key = digest(
        [
            version,
            data.protocol["protocol_hash"],
            data.users,
            config["cf"],
            mode,
            strategy,
            config["batch_users"],
            config["seed"],
            config["hard_negatives"],
            config["random_negatives"],
        ]
    )
    started = perf_counter()
    path.mkdir(parents=True, exist_ok=True)
    users = data.active if mode == "train" else data.users
    names = [f"batch-{j:04}.parquet" for j in range(0, len(users), config["batch_users"])]
    if not names:
        raise ValueError(f"{data.cutoff}: no usable groups")
    initial = checked(path, key, names)
    if initial:
        logger.info("Feature cache hit %s (%s)", data.cutoff, mode)
        return initial

    provider = None
    size = len(data.items)
    rows = 0
    positives = 0
    schema = None
    missing = None
    minima, maxima = None, None
    totals = None
    samples = []
    group_seconds = {}
    for start, fname in zip(range(0, len(users), config["batch_users"]), names, strict=True):
        cohort = users[start : start + config["batch_users"]]
        batch_key = digest([key, cohort])
        old = checked(path, batch_key, [fname], marker=f"{fname}.json")
        if not old:
            if provider is None:
                provider = SnapshotFeatures(data.events, data.assets, prices, data.cutoff)
                for name, spec in config["cf"].items():
                    target = path.parent / "cf" / name
                    target.mkdir(parents=True, exist_ok=True)
                    meta = model_metadata(spec, provider.cf, version)
                    model_key = digest(meta)
                    model_files = ("model.npz", "model.json")
                    if not checked(target, model_key, model_files):
                        model = fit(provider.cf, spec)
                        atomic(
                            target / "model.npz",
                            lambda tmp, model=model: np.savez_compressed(tmp, **model.arrays),
                        )
                        atomic_json(target / "model.json", meta)
                        commit(target, model_key, model_files)
                    provider.models[name] = load_model(target, provider.cf, version)
            measured = {}
            features = provider.batch(cohort, measured)
            labels = data.labels(cohort)
            mask = np.ones_like(labels, dtype=bool)
            if mode == "train" and strategy == "sample":
                rng = np.random.default_rng([config["seed"], start])
                mask = training_mask(
                    labels, features, rng, config["hard_negatives"], config["random_negatives"]
                )
            if labels[~mask].any():
                raise ValueError("Lost positive training rows")
            values = np.column_stack([a[mask] for a in features.values()])
            if np.isinf(values).any():
                raise ValueError(f"{data.cutoff}: infinite feature")
            u, i = np.nonzero(mask)
            values_frame = pd.DataFrame(values, columns=list(features))
            values_frame.insert(0, "target", labels[mask])
            values_frame.insert(0, "item", i.astype(np.int16))
            values_frame.insert(0, "group", (start + u).astype(np.int32))
            atomic(path / fname, values_frame.to_parquet)
            lo = np.where(np.isnan(values), np.inf, values).min(axis=0)
            hi = np.where(np.isnan(values), -np.inf, values).max(axis=0)
            old = commit(
                path,
                batch_key,
                [fname],
                marker=f"{fname}.json",
                columns=list(features),
                rows=len(u),
                positives=int(labels[mask].sum()),
                minimum=[float(v) if np.isfinite(v) else None for v in lo],
                maximum=[float(v) if np.isfinite(v) else None for v in hi],
                missing=np.isnan(values).sum(axis=0).tolist(),
                totals=np.nansum(values, axis=0, dtype=np.float64).tolist(),
                sample=[
                    [float(v) if np.isfinite(v) else None for v in row]
                    for row in values[
                        np.linspace(0, len(values) - 1, num=min(24, len(values)), dtype=int)
                    ]
                ],
                group_seconds=measured,
            )
        if schema is not None and schema != old["columns"]:
            raise ValueError("Feature schema drift across batches")
        schema = old["columns"]
        rows += old["rows"]
        positives += old["positives"]
        batch_missing = np.asarray(old["missing"])
        missing = batch_missing if missing is None else missing + batch_missing
        batch_totals = np.asarray(old["totals"])
        totals = batch_totals if totals is None else totals + batch_totals
        samples.extend(old["sample"])
        lo = np.asarray([np.inf if v is None else v for v in old["minimum"]])
        hi = np.asarray([-np.inf if v is None else v for v in old["maximum"]])
        minima = lo if minima is None else np.minimum(minima, lo)
        maxima = hi if maxima is None else np.maximum(maxima, hi)
        for group, seconds in old["group_seconds"].items():
            group_seconds[group] = group_seconds.get(group, 0) + seconds
    labels_total = sum(len(data.truth.get(u, ())) for u in data.users)
    sample = np.asarray(samples, dtype=float)
    quality = {}
    for j, name in enumerate(schema):
        finite = sample[np.isfinite(sample[:, j]), j]
        quality[name] = {
            "mean": float(totals[j] / (rows - missing[j])) if missing[j] < rows else None,
            "quantiles_05_50_95_sample": np.quantile(finite, [0.05, 0.5, 0.95]).tolist()
            if len(finite)
            else None,
            "distinct_sample": len(np.unique(finite)),
            "constant_nonmissing": bool(minima[j] == maxima[j]),
        }
    logger.info(
        "Features %s %s: %s rows in %.1fs", data.cutoff, mode, rows, perf_counter() - started
    )
    return commit(
        path,
        key,
        names,
        cutoff=data.cutoff,
        end=data.protocol["end_exclusive"],
        protocol=data.protocol["protocol_hash"],
        dataset_version=version,
        mode=mode,
        strategy=strategy,
        columns=schema,
        schema_hash=digest(schema),
        dtype="float32",
        cf_config=config["cf"],
        users=users,
        items=data.items,
        catalog_size=size,
        population=len(data.users),
        available_population=data.available_users,
        available_active=data.available_active,
        active=sum(bool(data.truth.get(u)) for u in data.users),
        inactive=sum(not data.truth.get(u) for u in data.users),
        positives_available=labels_total,
        positives=positives,
        negatives=rows - positives,
        rows=rows,
        batches=names,
        group_seconds=group_seconds,
        quality=quality,
        elapsed=perf_counter() - started,
        missing_rate=dict(zip(schema, missing / rows)),
        minimum=dict(zip(schema, [float(v) if np.isfinite(v) else None for v in minima])),
        maximum=dict(zip(schema, [float(v) if np.isfinite(v) else None for v in maxima])),
    )


def parquet_batches(path, record, columns):
    for name in record["batches"]:
        yield pd.read_parquet(Path(path) / name, columns=columns)
