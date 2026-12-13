"""Freeze and evaluate the unchanged HW3 representations on FKN 433_v2."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np

from run import HERE, ROOT, analyze, hw2, metadata_inputs, rankings_for, sha256_file, write_csv

PACKAGE = ROOT / "shared/FAR_Trans_GSB_FKN_Final_433_v2"
sys.path.insert(0, str(PACKAGE))
from far_trans_starter import starter as fkn

METHODS = ("one_hot", "qwen3")


def configuration(v0_results):
    protocol = hw2.read_json(PACKAGE / "protocol.json")
    v0 = hw2.read_json(v0_results / "diagnostics.json")
    files = [Path(__file__), HERE / "run.py", HERE / "analyze.py",
             HERE.parent / "session2/run_embeddings.py", ROOT / "Ivan/session2/embedding_reranker.py",
             ROOT / "Ivan/session2/experiments/benchmark_embeddings.py", PACKAGE / "fkn_final_evaluate.py",
             PACKAGE / "far_trans_starter/starter.py", PACKAGE / "protocol.json", PACKAGE / "users.txt"]
    return {
        "methods": list(METHODS), "variant": "V0 original", "protocol": protocol,
        "features": list(hw2.FIELDS), "missing": hw2.MISSING, "template": hw2.TEMPLATE,
        "encoder": v0["encoder"]["cache_metadata"], "cache_file": v0["encoder"]["cache_file"],
        "v0_input_sha256": {k: v0["determinism"]["sha256"][k]
                            for k in ("metadata.json", "qwen3_vectors.npy")},
        "snapshot_sha256": hw2.read_json(v0_results / "hw3_check.json")["pinned_snapshot_file_sha256"],
        "code_and_package_sha256": {str(p.resolve().relative_to(ROOT)): sha256_file(p) for p in files},
        "history": "all distinct eligible Buy ISINs strictly before cutoff; one vote per ISIN",
        "catalog": "full, repeats allowed", "ordering": "FP64 cosine desc, global past buyers desc, ISIN asc",
        "cache_policy": "copy private June four-field cache; reuse exact text; encode only missing texts",
        "primary": "paired mean nDCG@10 difference qwen3 minus one_hot for 1-3 distinct historical Buy ISINs",
        "subgroups": ["all", "1-3", "1", "2", "3"], "truth_filters": ["all", "nonempty"],
        "metrics": ["nDCG@10", "Recall@10", "Repeat Recall@10 | repeat target", "Novel Recall@10 | novel target"],
        "bootstrap": {"paired_unit": "user", "resamples": 1000, "seed": 42, "interval": "95% percentile",
                      "order": "fixed protocol roster, filtered to group and metric denominator"},
        "sensitivity": "June development only",
    }


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def freeze(args):
    args.results_dir.mkdir(parents=True, exist_ok=True)
    path = args.results_dir / "frozen_config.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump({"frozen_at_utc": utc_now(), "configuration": configuration(args.v0_results)}, file, indent=2)
        file.write("\n")


def score(users, assets, history, ids, v0_dir, out, cfg):
    tuples, asset_rows, histories = metadata_inputs(ids, assets, users, history)
    texts = [hw2.description(row) for row in tuples]
    cache = out / "cache"
    cache.mkdir()
    shutil.copyfile(v0_dir / "cache" / cfg["cache_file"], cache / cfg["cache_file"])
    qwen, runtime = hw2.encode_qwen(texts, cache)
    old = hw2.read_json(v0_dir / "metadata.json")
    previous = dict(zip(old["texts"], np.load(v0_dir / "qwen3_vectors.npy"), strict=True))
    shared = [i for i, text in enumerate(texts) if text in previous]
    if not np.array_equal(qwen[shared], np.stack([previous[texts[i]] for i in shared])):
        raise ValueError("Shared Qwen tuple vectors differ from V0")
    if json.loads(json.dumps(runtime["cache_metadata"])) != cfg["encoder"]:
        raise ValueError("Embedding cache settings differ from frozen V0")
    if runtime["cache"]["cache_hits"] != len(shared) or runtime["cache"]["cache_misses"] != len(texts)-len(shared):
        raise ValueError("Unexpected reuse of embeddings")
    if qwen.shape != (len(texts), 1024) or not np.allclose(np.linalg.norm(qwen, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Invalid Qwen vectors")
    popularity = fkn.popularity_scores(history, assets)
    hw2.write_json(out / "metadata.json", dict(asset_ids=ids, tuples=tuples, texts=texts, asset_tuple_indices=asset_rows))
    np.save(out / "popularity.npy", [popularity[i] for i in ids])
    rankings, ties = {}, {}
    for method, matrix in zip(METHODS, (hw2.one_hot_matrix(tuples), qwen), strict=True):
        np.save(out / f"{method}_vectors.npy", matrix)
        scores = hw2.centroid_scores(matrix, histories)[:, asset_rows]
        np.save(out / f"{method}_scores.npy", scores)
        rankings[method], ties[method] = rankings_for(method, scores, ids, users, popularity)
        with (out / f"{method}.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["method", "user_id", "rank", "ISIN"])
            for u in users:
                ranking = fkn.validate_ranking(rankings[method][u], ids)
                writer.writerows((method, u, i, asset) for i, asset in enumerate(ranking, 1))
    return rankings, ties, dict(unique_tuples=len(texts), cache=runtime["cache"],
                                metadata_nonmissing={key: sum(tuples[i][j] != hw2.MISSING for i in asset_rows)
                                                     for j, key in enumerate(hw2.FIELDS)},
                                verified_shared_vectors=len(shared))


def run(args):
    started = perf_counter()
    freeze_path = args.results_dir / "frozen_config.json"
    cfg = hw2.read_json(freeze_path)["configuration"]
    if configuration(args.v0_results) != cfg:
        raise ValueError("Frozen configuration or source hashes differ")
    protocol = cfg["protocol"]
    for name, digest in protocol["source_sha256"].items():
        if sha256_file(args.data_dir / name) != digest:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    for name, digest in cfg["v0_input_sha256"].items():
        if sha256_file(args.v0_dir / name) != digest:
            raise ValueError(f"V0 checksum mismatch: {name}")
    snapshot = args.hf_cache / "models--Qwen--Qwen3-Embedding-0.6B/snapshots" / cfg["encoder"]["revision"]
    if any(sha256_file(snapshot / k) != v for k, v in cfg["snapshot_sha256"].items()):
        raise ValueError("Snapshot differs from V0")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    os.environ.update(HF_HOME=str(out / "hf_home"), HF_HUB_CACHE=str(args.hf_cache.resolve()),
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    cutoff = protocol["cutoff"]
    assets = fkn.latest_before(args.data_dir / "asset_information.csv", "ISIN", cutoff)
    priced = {r["ISIN"] for r in fkn.rows(args.data_dir / "close_prices.csv")
              if r["timestamp"][:10] < cutoff and float(r["closePrice"]) > 0}
    assets = {i: row for i, row in assets.items() if i in priced}
    profiles = fkn.latest_before(args.data_dir / "customer_information.csv", "customerID", cutoff)
    events = fkn.scan_recent_events(args.data_dir, cutoff, assets)
    history = {u: Counter(i for _, i, kind in seq if kind == "Buy") for u, seq in events.items()}
    history = {u: counts for u, counts in history.items() if counts}
    ids = sorted(assets)
    users = fkn.select_users(profiles, history, "warm", None, PACKAGE / protocol["users_file"])
    if (len(users), len(ids)) != (433, 785) or not all(history[u] for u in users):
        raise ValueError("FKN protocol mismatch")
    if sha256_file(PACKAGE / protocol["users_file"]) != protocol["users_sha256"]:
        raise ValueError("Incorrect roster")
    if any(not a["timestamp"][:10] or a["timestamp"][:10] >= protocol["cutoff"] for a in assets.values()):
        raise ValueError("Invalid as-of metadata")
    hw2.write_json(out / "protocol.json", dict(protocol, users=users, eligible_assets=ids))
    ranks, ties, details = score(users, assets, history, ids, args.v0_dir, out, cfg)
    manifest = {"sealed_at_utc": utc_now(), "config_sha256": sha256_file(freeze_path),
                "predictions_sha256": {m: sha256_file(out / f"{m}.csv") for m in METHODS}}
    hw2.write_json(args.results_dir / "prediction_manifest.json", manifest)
    elapsed_score = perf_counter() - started
    receipts = {}
    for m in METHODS:
        proc = subprocess.run([sys.executable, "-B", str(PACKAGE / "fkn_final_evaluate.py"),
                               "--data-dir", str(args.data_dir), "--predictions", str(out / f"{m}.csv")],
                              check=True, capture_output=True, text=True)
        receipts[m] = json.loads(proc.stdout)
        if (receipts[m]["predictions_sha256"] != manifest["predictions_sha256"][m] or receipts[m]["method"] != m
                or receipts[m]["protocol_sha256"] != sha256_file(PACKAGE / "protocol.json")):
            raise ValueError("Evaluator received different predictions")
        hw2.write_json(args.results_dir / f"evaluator_{m}.json", receipts[m])
    catalog, _, historical_buys, truth, end, excluded = fkn.load_data(args.data_dir, cutoff, protocol["horizon_days"])
    if catalog != assets or historical_buys != history or end != protocol["end_exclusive"]:
        raise ValueError("Historical inputs disagree with the official evaluator")
    tables, _, per_user, _ = analyze(users, ids, history, truth, ranks, ties)
    for row in tables:
        metrics = receipts[row["method"]]["metrics"]
        if any(row[key] != value for key, value in metrics.items()):
            raise ValueError("Local nDCG and official evaluator disagree")
    write_csv(out / "per_user.csv", per_user)
    hw2.write_json(out / "evaluation_inputs.json", {
        u: {"past_buy_counts": dict(sorted(history[u].items())), "future_eligible_buys": sorted(truth[u])}
        for u in users})
    hw2.write_json(args.results_dir / "fkn_diagnostics.json",
                   dict(details, users=len(users), eligible_assets=len(ids), excluded_rows=excluded,
                        local_matches_evaluator=True, freeze_sha256=manifest["config_sha256"],
                        seconds_until_seal=elapsed_score, elapsed_seconds=perf_counter() - started))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "run"))
    p.add_argument("--v0-results", type=Path, default=HERE / "results/V0")
    p.add_argument("--v0-dir", type=Path, default=HERE / "outputs/V0/main")
    p.add_argument("--output-dir", type=Path, default=HERE / "outputs/V1/fkn")
    p.add_argument("--results-dir", type=Path, default=HERE / "results/V1")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--hf-cache", type=Path)
    args = p.parse_args()
    if args.stage == "freeze":
        freeze(args)
    else:
        if not args.data_dir or not args.hf_cache:
            p.error("run requires --data-dir and --hf-cache")
        run(args)
