"""Replay the two frozen E29 models on the June development cohort."""

from __future__ import annotations

import argparse
import logging
import platform
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np


def verify_text_keys(keys, cache_rows, expected_unique):
    unique = set(keys)
    missing = unique - cache_rows.keys()
    if missing or len(unique) != expected_unique:
        raise ValueError(
            f"Frozen descriptions: {len(missing)} missing, {len(unique)} distinct, "
            f"expected {expected_unique}"
        )
    return len(unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    session = Path(__file__).resolve().parent
    parser.add_argument("--repo-root", type=Path, default=session.parents[1])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=session / "outputs")
    parser.add_argument("--results-dir", type=Path, default=session / "results/I0")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.path.insert(0, str(args.repo_root.resolve() / "Alexsandr"))
    from src import official_final as e29
    from src.stage0_data import starter, source_hashes, read_json, file_hash, digest
    from src.stage0 import original_protocol
    from src.stage2 import atomic_json
    from src.stage4_store import Slice, atomic
    from src.stage5_features import ranking

    start = perf_counter()
    data_dir = args.data_dir
    output = args.output_dir / "dev_vladislav_2000"
    work = output / "e29_features"
    if work.exists() or any(
        (output / name).exists() for name in ("e29_original.npz", "e29_generated.npz")
    ):
        parser.error("Choose a fresh --output-dir for E29 to preserve earlier features and scores.")
    selection = read_json(e29.BUNDLE / "run_config.json")
    config = read_json(e29.ROOT / "configs/stage4.json")
    split = read_json(e29.ROOT / "configs/stage0.json")
    cutoff, end = "2021-06-01", "2021-07-01"
    hashes = source_hashes(data_dir)
    if hashes != selection["protocol"]["source_sha256"] or selection["cf_config"] != config["cf"]:
        raise ValueError("Frozen sources or CF settings differ")
    cache = e29.bundle_json(selection, "descriptions.json")
    settings = selection["qwen"]
    if (
        cache["namespace"] != digest(settings)
        or settings["prompt_hash"] != digest([e29.PROMPT, e29.RETRY])
        or settings["parser_version"] != e29.PARSER_VERSION
        or settings["validator_version"] != e29.VALIDATOR_VERSION
        or settings["max_new_tokens"] != e29.MAX_TOKENS
    ):
        raise ValueError("Frozen description namespace or settings differ")
    teacher, _ = e29.source_modules()
    prices = e29.prepare_prices(e29.load_table(data_dir, "close_prices"))
    coverage = {}
    for date, expected in ((cutoff, 703), ("2021-08-01", 714)):
        past = prices.loc[prices.day.lt(date)]
        priced = set(past.loc[past.price.gt(0), "ISIN"])
        metadata = starter.latest_before(data_dir / "asset_information.csv", "ISIN", date)
        catalog = {item: row for item, row in metadata.items() if item in priced}
        if any(row["timestamp"][:10] >= date for row in catalog.values()):
            raise ValueError("Metadata crosses cutoff")
        keys = [digest(teacher.source_text(catalog[item])) for item in sorted(catalog)]
        unique_count = verify_text_keys(keys, cache["rows"], expected)
        coverage[date] = {
            "eligible_items": len(catalog),
            "unique_texts": unique_count,
            "missing": 0,
            "ordered_source_keys_sha256": digest(keys),
            "settings_sha256": cache["namespace"],
        }
        if date == cutoff:
            assets, june_prices, june_keys = catalog, past.copy(), keys
    profiles = starter.latest_before(data_dir / "customer_information.csv", "customerID", cutoff)
    events = starter.scan_recent_events(data_dir, cutoff, assets)
    history = {u: Counter(i for _, i, k in rows if k == "Buy") for u, rows in events.items()}
    if any(day >= cutoff for rows in events.values() for day, _, _ in rows):
        raise ValueError("Future history")
    users = starter.select_users(profiles, history, "warm", 2000, None)
    protocol = original_protocol(cutoff, end, users, assets, hashes)
    if digest(protocol) != split["protocols"]["dev_vladislav_2000"]["starter_protocol_hash"]:
        raise ValueError("June cohort, catalog, or data differ")
    data = Slice(protocol, users, sorted(assets), history, {}, assets, events)
    rankers, provenance, windows = e29.load_rankers(selection, protocol, bundle=True)
    provider = e29.SnapshotFeatures(data.events, data.assets, june_prices, data.cutoff)
    timings = {"snapshot_and_bundle_checks": perf_counter() - start}
    cf_times = {}
    for name, cfg in config["cf"].items():
        tick = perf_counter()
        provider.models[name] = e29.fit(provider.cf, cfg)
        cf_times[name] = perf_counter() - tick
    tick = perf_counter()
    pop = e29.popularity(data)
    texts = e29.asset_texts(data, teacher)
    source_rows = [cache["rows"][key] for key in june_keys]
    semantics = {}
    for arm, docs, fallback in (
        (
            selection["method"],
            [r["description"] for r in source_rows],
            [r["fallback"] for r in source_rows],
        ),
        (selection["matched_control"], texts, np.zeros(len(texts), dtype=bool)),
    ):
        matrix = e29.tfidf_matrix(teacher, data.items, docs).astype(np.float32)
        semantics[arm] = e29.SemanticFeatures(
            data.items, data.events, cutoff, matrix, matrix, pop, fallback
        )
        atomic(
            work / arm / "tfidf.npz",
            lambda path: np.savez_compressed(path, matrix=matrix, items=data.items),
        )
    timings["tfidf_and_semantic_preparation"] = perf_counter() - tick
    tick = perf_counter()
    record = e29.build_batches(work, data, provider, semantics, rankers, config["batch_users"])
    atomic_json(work / "mapping.json", record)
    timings["features_both_models"] = perf_counter() - tick
    saved = {}
    for arm, model in rankers.items():
        name = "e29_generated" if arm == selection["method"] else "e29_original"
        tick = perf_counter()
        scores, top100 = e29.score_model(model, work / arm, record, pop, config["threads"])
        order = ranking(scores, pop).astype(np.int32)
        if not np.array_equal(order[:, :100], top100):
            raise ValueError("Full order does not match E29 Top-100")
        seconds = perf_counter() - tick
        timings[name + "_inference"] = seconds
        path = output / (name + ".npz")
        atomic(
            path,
            lambda p: np.savez_compressed(
                p,
                users=users,
                items=data.items,
                scores=scores,
                order=order,
                top20=order[:, :20],
                top50=order[:, :50],
                top100=top100,
                seconds=seconds,
            ),
        )
        saved[name] = file_hash(path)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.results_dir / "e29_replay.json",
        {
            "seed": 42,
            "starter_protocol_sha256": digest(protocol),
            "cutoff": cutoff,
            "source_sha256": hashes,
            "asof_descriptions": coverage,
            "model_versions": {
                n: version(n)
                for n in (
                    "catboost",
                    "implicit",
                    "pandas",
                    "numpy",
                    "pyarrow",
                    "scipy",
                    "scikit-learn",
                )
            },
            "python": platform.python_version(),
            "arch": platform.machine(),
            "models": provenance,
            "windows": windows,
            "cf_config": config["cf"],
            "cf_fit_seconds": cf_times,
            "timings_seconds": timings,
            "seconds_total": perf_counter() - start,
            "frozen_descriptions_sha256": file_hash(e29.BUNDLE / "descriptions.json"),
            "new_descriptions": 0,
            "catboost_fits": 0,
            "score_npz_sha256": saved,
            "feature_columns": len(model.feature_names_),
        },
    )


if __name__ == "__main__":
    main()
