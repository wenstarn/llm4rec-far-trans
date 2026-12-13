"""Reproduce the two June HW3 cohorts, storing scores separately from labels."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "session3"))
from run_experiments import Evaluation, hw2, starter, protocol_for, sha256_file

from analyze import analyze
from comparison import compare

# HW3 report, p. 4. Each digest includes input SHA-256, ordered users and assets.
PROTOCOL_HASHES = {
    100: "50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417",
    2000: "3340b8ae5c87987afba9adaa93902159d7c7106734ed1ac9dd78e32995a4470c",
}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recency_scores(events, assets, fill):
    # Observed dates outrank every fill score. On unobserved assets preserve
    # popularity and then ISIN, as in starter.recency_rankings.
    buy, any_event = fill.copy(), fill.copy()
    for day, isin, kind in events:
        idx = assets[isin]
        ordinal = date.fromisoformat(day).toordinal()
        any_event[idx] = max(any_event[idx], ordinal)
        if kind == "Buy":
            buy[idx] = max(buy[idx], ordinal)
    return buy, any_event


def classical_scores(users, assets, history, popularity, events, ids, timings):
    pop = np.asarray([popularity[i] for i in ids], dtype=np.int32)
    result = {"popularity": pop}
    started = perf_counter()
    features = {i: starter.tokens(asset) for i, asset in assets.items()}
    cbf = np.empty((len(users), len(ids)), dtype=np.float64)
    for j, uid in enumerate(users):
        row = starter.content_scores(history[uid], features)
        if not any(row.values()):
            row = popularity
        cbf[j] = [row[i] for i in ids]
    result["cbf"] = cbf
    timings["cbf_score_seconds"] = perf_counter() - started

    started = perf_counter()
    fill = pop - (pop.max() + 1)
    index = {isin: i for i, isin in enumerate(ids)}
    buy = np.empty(cbf.shape, dtype=np.int32)
    any_event = np.empty_like(buy)
    for j, uid in enumerate(users):
        buy[j], any_event[j] = recency_scores(events[uid], index, fill)
    result.update(latest_buy=buy, latest_buy_or_sell=any_event)
    timings["both_recency_scores_seconds"] = perf_counter() - started
    return result


def metadata_inputs(ids, assets, users, history):
    rows = [hw2.feature_values(assets[i]) for i in ids]
    unique = list(dict.fromkeys(rows))
    positions = {row: i for i, row in enumerate(unique)}
    asset_rows = [positions[row] for row in rows]
    mapping = dict(zip(ids, asset_rows, strict=True))
    histories = [[mapping[isin] for isin in sorted(history[uid])] for uid in users]
    return unique, asset_rows, histories


def rankings_for(method, matrix, ids, users, popularity):
    # ids is ascending, so a stable sort gives the starter's ISIN tie break.
    rankings, ties = {}, {}
    for j, uid in enumerate(users):
        row = matrix if matrix.ndim == 1 else matrix[j]
        if method in hw2.METHODS:
            ranks = hw2.top10(ids, row, popularity)
        else:
            ranks = [ids[k] for k in np.argsort(-row, kind="stable")[:10]]
        threshold = np.partition(row, -11)[-11:]
        boundary = threshold.min()
        ties[uid] = bool(np.count_nonzero(threshold == boundary) > 1)
        rankings[uid] = ranks
    return rankings, ties


def confirm_inputs(data, events, ids):
    if any(not item["timestamp"][:10] or item["timestamp"][:10] >= hw2.CUTOFF
           for item in [*data.assets.values(), *data.profiles.values()]):
        raise ValueError("Invalid as-of metadata timestamp")
    eligible = set(ids)
    for uid in data.users:
        observed = events[uid]
        if any(day >= hw2.CUTOFF or isin not in eligible for day, isin, _ in observed):
            raise ValueError("Nonhistorical event or ineligible asset in history")
        if Counter(isin for _, isin, kind in observed if kind == "Buy") != data.history[uid]:
            raise ValueError("Historical events and distinct Buy counts disagree")


def starter_protocol(args, data, ids, events, predictions):
    users = data.users[:100]
    contexts = {u: {"eligible_asset_ids": ids, "cutoff": hw2.CUTOFF} for u in data.users}
    reference = starter.recency_rankings(contexts, data.popularity, events)
    if any(reference[u][m] != predictions[m][u] for u in data.users for m in reference[u]):
        raise ValueError("Recency score ordering differs from original HW3")
    baselines = {u: {m: predictions[m][u] for m in hw2.BASELINES} for u in users}
    manifest = dict(users=users, end_exclusive=data.end, data_sha256=data.data_hashes,
                    repeat_allowed=True)
    bundle = (starter, data.assets, data.history, data.truth, contexts, baselines, events,
              data.popularity, manifest)
    official, metrics = hw2.verify_official(args, bundle)  # June starter CLI, 100 users.
    hw2.verify_ivan(metrics, hw2.IVAN / "results/table_results.csv")
    hw2.verify_ivan(metrics, HERE.parent / "session2/table_results.csv")
    return official


def check_replay(output, previous):
    # Hash .npy files (header & contiguous array) and ordered CSV/JSON, not ZIP
    # containers, timings or model cache serialization.
    names = sorted([p.relative_to(output).as_posix() for p in output.rglob("*")
                    if p.is_file() and p.suffix in {".npy", ".json", ".csv"}
                    and "cache" not in p.relative_to(output).parts
                    and p.name != "diagnostics.json" and "aggregates" not in p.relative_to(output).parts])
    hashes = {name: sha256_file(output / name) for name in names}
    if previous:
        for name, digest in hashes.items():
            if sha256_file(previous / name) != digest:
                raise ValueError(f"Independent replay differs in {name}")
    return {"compared_to_independent_run": bool(previous), "sha256": hashes}


def run(args):
    started = perf_counter()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty --output-dir: {out}")
    os.environ.update(HF_HOME=str(out / "hf_home"), HF_HUB_CACHE=str(args.hf_cache.resolve()),
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import psutil
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("The HW3 reproduction requires Apple MPS")
    data = Evaluation.load(args.data_dir)
    timings = {"load_hashes_roster_popularity_seconds": data.preparation_seconds}
    ids = sorted(data.assets)
    users = data.users
    events = starter.scan_recent_events(args.data_dir, hw2.CUTOFF, data.assets)
    confirm_inputs(data, events, ids)
    primary = classical_scores(users, data.assets, data.history, data.popularity, events, ids, timings)
    rankings, baseline_ties = {}, {}
    for method, matrix in primary.items():
        rankings[method], baseline_ties[method] = rankings_for(method, matrix, ids, users, data.popularity)
        np.save(out / f"{method}.npy", matrix)

    official100 = starter_protocol(args, data, ids, events, rankings)
    protocols = {n: protocol_for(official100, data, users[:n]) for n in PROTOCOL_HASHES}
    if any(p["protocol_hash"] != PROTOCOL_HASHES[n] for n, p in protocols.items()):
        raise ValueError("Roster, input data or evaluation protocol differs from published HW3 hashes")
    unique, asset_rows, histories = metadata_inputs(ids, data.assets, users, data.history)
    if (len(ids), len(unique)) != (767, 143):
        raise ValueError("Unexpected four-field catalog")
    texts = [hw2.description(row) for row in unique]
    hw2.write_json(out / "metadata.json", dict(fields=list(hw2.FIELDS), tuples=unique,
                   texts=texts, asset_tuple_indices=asset_rows, asset_ids=ids))
    hw2.write_json(out / "evaluation_inputs.json",
                   {u: {"past_buy_counts": dict(sorted(data.history[u].items())),
                        "future_eligible_buys": sorted(data.truth.get(u, set()))} for u in users})

    before = perf_counter()
    vectors, runtime = hw2.encode_qwen(texts, args.cache_dir or out / "cache")
    timings["qwen_cache_and_inference_seconds"] = perf_counter() - before
    # Preserve version and namespace without recording machine-specific paths.
    runtime["cache_file"] = Path(runtime["cache_file"]).name
    if "snapshot" in runtime["encoder"]:
        runtime["encoder"]["snapshot"] = Path(runtime["encoder"]["snapshot"]).name
        if runtime["encoder"]["snapshot"] != runtime["encoder"]["revision"]:
            raise ValueError("Loaded snapshot differs from the pinned revision")
    if vectors.shape != (143, 1024) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Unexpected Qwen vectors")
    representations = {"one_hot": hw2.one_hot_matrix(unique), "qwen3": vectors}
    for name, matrix in representations.items():
        np.save(out / f"{name}_vectors.npy", matrix)
    tables, short, pairs = [], [], {}
    counts = {}
    for n, protocol in protocols.items():
        cohort = users[:n]
        destination = out / str(n)
        destination.mkdir()
        hw2.write_json(destination / "protocol.json", protocol)
        predictions = {m: {u: rankings[m][u] for u in cohort} for m in hw2.BASELINES}
        ties = {m: {u: baseline_ties[m][u] for u in cohort} for m in hw2.BASELINES}
        for name, matrix in representations.items():
            before = perf_counter()
            scores = hw2.centroid_scores(matrix, histories[:n])[:, asset_rows]
            np.save(destination / f"{name}_scores.npy", scores)
            predictions[name], ties[name] = rankings_for(name, scores, ids, cohort, data.popularity)
            timings[f"{n}_{name}_score_rank_export_seconds"] = perf_counter() - before
        rows, subrows, per_user, pairs[n] = analyze(cohort, ids, data.history, data.truth, predictions, ties)
        tables.extend(rows)
        short.extend(subrows)
        counts[n] = dict(sorted(Counter(len(data.history[u]) for u in cohort if len(data.history[u]) <= 3).items()))
        if (rows[0]["nonempty_truth_users"], subrows[0]["users"], subrows[0]["nonempty_truth_users"]) != {
                100: (11, 63, 1), 2000: (234, 1378, 55)}[n]:
            raise ValueError("Cohort counts differ from the homework reports")
        write_csv(destination / "per_user.csv", per_user)
        with (destination / "rankings.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("method", "user_id", "rank", "ISIN"))
            for method, by_user in predictions.items():
                for uid in cohort:
                    writer.writerows((method, uid, rank, isin) for rank, isin in enumerate(by_user[uid], 1))
    replay = check_replay(out, args.verify_against)
    results = args.results_dir
    results.mkdir(parents=True, exist_ok=True)
    write_csv(results / "table_results.csv", tables)
    write_csv(results / "short_history_results.csv", short)
    write_csv(results / "reproduction_comparison.csv", compare(ROOT, tables, short, pairs))
    coverage = {f: sum(unique[i][j] != hw2.MISSING for i in asset_rows) for j, f in enumerate(hw2.FIELDS)}
    diagnostics = {
        "cohorts": {n: {"protocol_sha256": p["protocol_hash"], "short_history_sizes": counts[n],
                        "rankings_checked": n * (len(hw2.BASELINES) + len(hw2.METHODS))} for n, p in protocols.items()},
        "source_sha256": data.data_hashes, "cutoff": hw2.CUTOFF, "end_exclusive": data.end,
        "eligible_assets": len(ids), "unique_metadata_tuples": len(unique),
        "metadata_nonmissing_asset_counts": coverage, "metadata_fields": list(hw2.FIELDS),
        "text_template": hw2.TEMPLATE, "missing_value": hw2.MISSING, "score_dtype": "float64 (four-field arms)",
        "excluded_transactions": data.excluded, "past_only_checks": {
            "latest_asset_metadata": max(a["timestamp"][:10] for a in data.assets.values()),
            "latest_profile": max(a["timestamp"][:10] for a in data.profiles.values()),
            "latest_retained_event": max(day for u in users for day, _, _ in events[u]),
            "event_buy_counts_match_loader": True, "repeat_allowed": True},
        "paired_qwen3_minus_one_hot": pairs, "encoder": runtime,
        "environment": {"python": platform.python_version(), "arch": platform.machine(),
                        "macos": platform.mac_ver()[0], "numpy": np.__version__, "torch": torch.__version__,
                        "memory_gib": round(psutil.virtual_memory().total / 1024**3),
                        "pythonhashseed": os.environ.get("PYTHONHASHSEED")},
        "determinism": replay, "timings_seconds": dict(timings, pipeline_wall=perf_counter() - started),
    }
    hw2.write_json(results / "diagnostics.json", diagnostics)
    print(f"Finished in {diagnostics['timings_seconds']['pipeline_wall']:.2f} s, {results}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True, help="Local HF hub directory containing models--Qwen--...")
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs/V0/main")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results/V0")
    parser.add_argument("--cache-dir", type=Path, help="Optional compatible private vector cache")
    parser.add_argument("--verify-against", type=Path, help="Independent completed V0 output directory")
    arguments = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Use PYTHONHASHSEED=0 for reproducible starter CBF")
    run(arguments)
