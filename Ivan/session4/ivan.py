"""Recompute the original four starter baselines and both HW3 embedding rankers."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np


def stable_pool_order(candidates, scores):
    """Match the HW3 Python round() and preserve CBF order for six-decimal ties."""
    permutation = [
        sorted(range(len(row)), key=lambda j: -round(float(row[j]), 6)) for row in scores
    ]
    return np.take_along_axis(candidates, np.asarray(permutation), axis=1)


def ensure_catalog_cache(cache, texts, encode):
    """Ensure imported cache hits are also available on disk for I1."""
    stats = cache.ensure(texts, encode)
    if stats['cache_misses'] == 0:
        # A full hit skips the HW3 writer. Fill any disk-only gaps from memory.
        saved = type(cache)(cache.path.parent, metadata=cache.metadata)
        saved.ensure(cache.vectors, cache.get)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    session = Path(__file__).resolve().parent
    parser.add_argument("--repo-root", type=Path, default=session.parents[1])
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=session / "outputs")
    parser.add_argument("--results-dir", type=Path, default=session / "results/I0")
    args = parser.parse_args()
    base = args.repo_root.resolve()
    out, local = args.output_dir.resolve(), args.cache_root.resolve()
    os.environ["HF_HOME"] = str(local / "Ivan/session2/outputs/hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Use PYTHONHASHSEED=0 for deterministic starter CBF scores.")
    sys.path[:0] = [str(base / "Ivan/session2"), str(base / "Alexsandr")]
    from src.stage0_data import starter, source_hashes, file_hash, digest
    import embedding_reranker as rr

    start = perf_counter()
    rr.require_mps()
    cohorts = (("hw3_500", 500), ("dev_vladislav_2000", 2000))
    if any((out / cohort / "cbf.npz").exists() for cohort, _ in cohorts):
        parser.error("Select a fresh output directory to preserve previous results.")
    cutoff = "2021-06-01"
    metadata = starter.latest_before(args.data_dir / "asset_information.csv", "ISIN", cutoff)
    profiles = starter.latest_before(
        args.data_dir / "customer_information.csv", "customerID", cutoff
    )
    priced = {
        row["ISIN"]
        for row in starter.rows(args.data_dir / "close_prices.csv")
        if row["timestamp"][:10] < cutoff and float(row["closePrice"]) > 0
    }
    assets = {item: row for item, row in metadata.items() if item in priced}
    events = starter.scan_recent_events(args.data_dir, cutoff, assets)
    history = {
        uid: Counter(item for _, item, kind in rows if kind == "Buy")
        for uid, rows in events.items()
    }
    if any(
        row["timestamp"][:10] >= cutoff for row in [*assets.values(), *profiles.values()]
    ) or any(day >= cutoff for rows in events.values() for day, _, _ in rows):
        raise ValueError("Future records in scoring inputs")
    items = sorted(assets)
    item_index = {item: i for i, item in enumerate(items)}
    features = {i: starter.tokens(asset) for i, asset in assets.items()}
    texts = [
        rr.pilot.asset_text(rr.teacher_ranker.asset_record(item, assets, cutoff)) for item in items
    ]
    hashes = source_hashes(args.data_dir)
    if (
        hashes
        != json.loads((base / "final/run_config.json").read_text())["protocol"]["source_sha256"]
    ):
        raise ValueError("Unexpected source data")
    prep = perf_counter() - start
    tick = perf_counter()
    cache = rr.EmbeddingCache(out / "ivan_embeddings")
    source_caches = {}
    for folder in (
        session / "outputs/ivan_embeddings",
        local / "Ivan/session3/results/final_results/embedding_cache",
        local / "Ivan/session2/outputs/embedding_cache",
    ):
        old = rr.EmbeddingCache(folder)
        if old.path.exists():
            source_caches[
                str(folder.relative_to(local))
                if folder.is_relative_to(local)
                else "session4/outputs/ivan_embeddings"
            ] = {"sha256": file_hash(old.path), "vectors": len(old.vectors)}
        for text, vector in old.vectors.items():
            cache.vectors.setdefault(text, vector)
    encoder = rr.QwenEmbedder()
    stats = ensure_catalog_cache(cache, texts, encoder.encode)
    if any(text not in cache.vectors for text in texts):
        raise ValueError("Incomplete catalog embeddings")
    embeddings = cache.get(texts).numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "ivan_catalog_embeddings.npz", items=items, texts=texts, embeddings=embeddings
    )
    cache_time = perf_counter() - tick
    protocol = {
        "cutoff": cutoff,
        "horizon_days": 30,
        "seed": 42,
        "python_hash_seed": 0,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "source_sha256": hashes,
        "embedding": cache.metadata,
        "cache_sources": source_caches,
        "catalog_cache": stats,
        "catalog_embeddings_sha256": file_hash(out / "ivan_catalog_embeddings.npz"),
        "common_data_prep_seconds": prep,
        "common_embedding_seconds": cache_time,
        "cohorts": {},
    }
    for cohort, size in cohorts:
        begin = perf_counter()
        users = starter.select_users(profiles, history, "warm", size, None)
        target = out / cohort
        target.mkdir(parents=True, exist_ok=True)
        methods = {}

        def save(name, order, scores, seconds, **extra):
            k = order.shape[1]
            top = {f"top{n}": order[:, :n] for n in (20, 50, 100) if n <= k}
            np.savez_compressed(
                target / (name + ".npz"),
                users=users,
                items=items,
                order=order,
                seconds=seconds,
                scores=scores,
                **top,
                **extra,
            )
            methods[name] = {"ranking_seconds": seconds, "columns": k}

        tick = perf_counter()
        pop = starter.popularity_scores(history, items)
        pop_ids = starter.order(pop)
        order = np.broadcast_to(
            np.array([item_index[i] for i in pop_ids], np.int32), (size, len(items))
        )
        pop_scores = np.broadcast_to([pop[i] for i in items], order.shape)
        save("popularity", order, pop_scores, perf_counter() - tick)
        tick = perf_counter()
        scores = np.empty((size, len(items)), dtype=np.float64)
        cbf = np.empty(scores.shape, dtype=np.int32)
        for p, uid in enumerate(users):
            values = starter.content_scores(history[uid], features)
            if not any(values.values()):
                values = pop
            scores[p] = [values[i] for i in items]
            cbf[p] = [item_index[i] for i in starter.order(values)]
        save("cbf", cbf, scores, perf_counter() - tick)
        tick = perf_counter()
        contexts = {u: {"eligible_asset_ids": items} for u in users}
        latest = starter.recency_rankings(contexts, pop, events, len(items))
        recency_seconds = perf_counter() - tick
        for name in ("latest_buy", "latest_buy_or_sell"):
            order = np.asarray(
                [[item_index[i] for i in latest[u][name]] for u in users], dtype=np.int32
            )
            scores = len(items) - np.argsort(order, axis=1)
            save(name, order, scores, recency_seconds)
        tick = perf_counter()
        cases = []
        for u, row in zip(users, cbf[:, :50], strict=True):
            ctx = {
                "eligible_asset_ids": items,
                "cutoff": cutoff,
                "candidate_assets": [{"id": items[i]} for i in row],
            }
            cases.append(rr.prepare_case(ctx, assets, events[u]))
        case_time = perf_counter() - tick
        tick = perf_counter()
        records, _ = rr.rerank_cases(cases, cache, encoder)
        joint = perf_counter() - tick
        for label in rr.METHODS:
            scores = np.array([r["scores"][label] for r in records], dtype=np.float32)
            order = stable_pool_order(cbf[:, :50], scores)
            if any(
                [items[i] for i in row[:10]] != r["rankings"][label]
                for row, r in zip(order, records, strict=True)
            ):
                raise ValueError("Semantic full order disagrees with HW3 Top-10")
            save(label.lower(), order, scores, joint, candidate_order=cbf[:, :50])
        protocol["cohorts"][cohort] = {
            "size": size,
            "methods": methods,
            "ordered_users_sha256": digest(users),
            "case_prep_seconds": case_time,
            "semantic_joint_seconds": joint,
            "wall_seconds": perf_counter() - begin,
        }
    protocol["total_seconds"] = perf_counter() - start
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "ivan_replay.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
