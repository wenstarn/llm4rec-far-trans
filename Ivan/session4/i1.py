"""Transfer the frozen Ivan HW3 rerankers to the three saved June I0 Top-50 pools."""
from __future__ import annotations

import argparse
import gzip
import json
import platform
import re
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from analyze import atomic_write, audit_order, csv_bytes, per_user, summarize
from i1_stats import paired_rows
from ivan import stable_pool_order

SESSION = Path(__file__).resolve().parent
REPO = SESSION.parents[1]
COHORT = "dev_vladislav_2000"
CUTOFF = "2021-06-01"
POOLS = ("cbf", "e29_original", "e29_generated")
METHODS = ("original", "repeat_first", "maxsim", "meansim")
BANDS = ("1", "2-3", "4-5", "6+")


def history_band(n):
    if n < 1:
        raise ValueError("A warm user must have a historical Buy")
    if n == 1:
        return "1"
    if n <= 3:
        return "2-3"
    return "4-5" if n <= 5 else "6+"


def repeat_first(candidates, recent):
    order = np.empty_like(candidates)
    for i, (row, recent_items) in enumerate(zip(candidates, recent, strict=True)):
        mask = np.isin(row, recent_items)
        order[i] = np.concatenate((row[mask], row[~mask]))
    return order


def changed_top10(order, original):
    current, baseline = order[:, :10], original[:, :10]
    return (np.any(current != baseline, axis=1),
            np.any(np.sort(current, axis=1) != np.sort(baseline, axis=1), axis=1))


def fail_on_cache_miss(_):
    raise ValueError("I1 requires the complete I0 frozen embedding cache")


def load_embeddings(rr, manifest, file_hash, assets, items):
    path = SESSION / "outputs/ivan_catalog_embeddings.npz"
    if file_hash(path) != manifest["catalog_embeddings_sha256"]:
        raise ValueError("I0 catalog embedding checksum mismatch")
    cache = rr.EmbeddingCache(SESSION / "outputs/ivan_embeddings")
    if json.loads(json.dumps(cache.metadata)) != manifest["embedding"]:
        raise ValueError("HW3 model, library versions, serialization or encoder settings differ")
    texts = [rr.pilot.asset_text(rr.teacher_ranker.asset_record(item, assets, CUTOFF))
             for item in items]
    with np.load(path, allow_pickle=False) as data:
        if data["items"].tolist() != items or data["texts"].tolist() != texts:
            raise ValueError("I0 embedding axis or as-of input text mismatch")
        if not np.array_equal(data["embeddings"], cache.get(texts).numpy()):
            raise ValueError("I0 catalog and the cache used by the HW3 scorer differ")
    return cache


def load_i0_order(name, users, items, reference, file_hash, *, semantic=False):
    path = SESSION / "outputs" / COHORT / (name + ".npz")
    if file_hash(path) != reference["methods"][name]["npz_sha256"]:
        raise ValueError(f"{name}: I0 prediction artifact checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        if data["users"].tolist() != users or data["items"].tolist() != items:
            raise ValueError(f"{name}: unexpected order of users or assets")
        pool = data["top50"]
        audit_order(pool, len(users), len(items))
        if pool.shape[1] != 50 or not np.array_equal(pool, data["order"][:, :50]):
            raise ValueError(f"{name}: stored Top-50 differs from original order")
        if semantic:
            return pool, data["candidate_order"], data["scores"]
        return pool


def score_pool(pool, recent, users, items, assets, events, rr, cache):
    # All four arms receive this one read-only array. HW3 cases are checked independently.
    tick = perf_counter()
    orders = {"original": pool.copy()}
    seconds = {"original": perf_counter() - tick}
    tick = perf_counter()
    orders["repeat_first"] = repeat_first(pool, recent)
    seconds["repeat_first"] = perf_counter() - tick

    tick = perf_counter()
    cases = []
    for u, row, last in zip(users, pool, recent, strict=True):
        ids = [items[j] for j in row]
        ctx = dict(eligible_asset_ids=items, cutoff=CUTOFF, candidate_assets=[{"id": j} for j in ids])
        case = rr.prepare_case(ctx, assets, events[u])
        if ([a["ISIN"] for a in case["candidates"]] != ids or
                [a["ISIN"] for a in case["history"]] != [items[j] for j in last]):
            raise ValueError("HW3 received a different candidate order or Buy history")
        cases.append(case)
    prep = perf_counter() - tick
    tick = perf_counter()
    records, timing = rr.rerank_cases(cases, cache, SimpleNamespace(encode=fail_on_cache_miss))
    shared = perf_counter() - tick
    if timing["cache"]["cache_misses"]:
        raise ValueError("New embeddings in I1")
    scores, sorting = {}, {}
    for label in rr.METHODS:
        name = label.lower()
        tick = perf_counter()
        values = np.asarray([r["scores"][label] for r in records], dtype=np.float32)
        order = stable_pool_order(pool, values)
        if any([items[j] for j in row[:10]] != r["rankings"][label]
               for row, r in zip(order, records, strict=True)):
            raise ValueError("Top-10 differs from the original HW3 routine")
        sorting[name] = perf_counter() - tick
        scores[name], orders[name] = values, order
        seconds[name] = prep + shared + sorting[name]
    return orders, scores, seconds, dict(semantic_case_prep_seconds=prep,
                                         hw3_joint_seconds=shared, full_order_seconds=sorting,
                                         cache=timing["cache"])


def singleton_check(scores, orders, single, ndcg):
    a, b = scores["maxsim"][single], scores["meansim"][single]
    x, y = orders["maxsim"][single], orders["meansim"][single]
    rounded_differences = sum(round(float(u), 6) != round(float(v), 6)
                              for u, v in zip(a.flat, b.flat, strict=True))
    return dict(users=int(single.sum()), raw_score_max_abs_diff=float(np.abs(a-b).max()),
                unequal_raw_scores=int(np.count_nonzero(a != b)), unequal_rounded_scores=rounded_differences,
                same_ordered_top10=int(np.all(x[:, :10] == y[:, :10], axis=1).sum()),
                same_ordered_top50=int(np.all(x == y, axis=1).sum()),
                same_user_ndcg=int(np.count_nonzero(ndcg["maxsim"][single] == ndcg["meansim"][single])))


def run(data_dir, output, results):
    start = perf_counter()
    sys.path[:0] = [str(REPO / "Ivan/session2"), str(REPO / "Alexsandr")]
    import embedding_reranker as rr
    from src.stage0_data import digest, file_hash, load_split, source_hashes, starter

    i0 = SESSION / "results/I0"
    diagnostics = json.loads((i0 / "diagnostics.json").read_text())
    reference = diagnostics["cohorts"][COHORT]
    manifest = json.loads((i0 / "ivan_replay.json").read_text())
    hashes = source_hashes(data_dir)
    if hashes != diagnostics["source_sha256"]:
        raise ValueError("FAR-Trans sources differ from the accepted I0 run")
    assets, profiles, history, truth, end, _, events = load_split(data_dir, CUTOFF, 30, with_events=True)
    users = starter.select_users(profiles, history, "warm", 2000, None)
    items = sorted(assets)
    targets = [set(truth.get(u, ())) for u in users]
    active = np.array([bool(t) for t in targets])
    axes = dict(users_sha256=digest(users), eligible_items_sha256=digest(items),
                ground_truth_sha256=digest({u: sorted(t) for u, t in zip(users, targets, strict=True)}))
    if (any(reference[key] != value for key, value in axes.items()) or end != "2021-07-01"
            or (len(users), len(items), active.sum()) != (2000, 767, 234)):
        raise ValueError("I1 differs from the accepted June protocol")
    rr.require_mps()
    cache = load_embeddings(rr, manifest, file_hash, assets, items)
    idx = {item: j for j, item in enumerate(items)}
    lengths = [len(history[u]) for u in users]
    recent = [[idx[item] for item, _ in rr.pilot.base.last_distinct_buys(events[u], CUTOFF, 5)]
              for u in users]
    if any(len(last) != min(5, n) for last, n in zip(recent, lengths, strict=True)):
        raise ValueError("Recent distinct history does not agree with the starter history")
    bands = np.array([history_band(n) for n in lengths])
    baselines = {r["method"]: r for r in diagnostics["metrics"] if r["cohort"] == COHORT}
    item_axis = np.asarray(items)
    summaries, groups, pairs, all_users = [], [], [], []
    audits = {}
    prep = perf_counter() - start
    for name in POOLS:
        pool = load_i0_order(name, users, items, reference, file_hash)
        pool.setflags(write=False)
        pool_ids = item_axis[pool].tolist()
        sha = digest(list(zip(users, pool_ids, strict=True)))
        if sha != reference["methods"][name]["top50_input_order_sha256"]:
            raise ValueError(f"{name}: original pool SHA differs from I0")
        orders, scores, seconds, timing = score_pool(pool, recent, users, items, assets, events, rr, cache)
        ndcg, crosschecks = {}, {}
        sorted_pool = np.sort(pool, axis=1)
        for method in METHODS:
            order = orders[method]
            if not np.array_equal(np.sort(order, axis=1), sorted_pool):
                raise ValueError(f"{name}/{method}: output is not a permutation of the frozen input")
            if name == "cbf" and method in scores:
                old_order, old_pool, old_scores = load_i0_order(method, users, items, reference, file_hash, semantic=True)
                if not (np.array_equal(pool, old_pool) and np.array_equal(order, old_order)
                        and np.array_equal(scores[method], old_scores)):
                    raise ValueError(f"{method}: CBF inputs, scores or full Top-50 differ from I0")
            changed, changed_set = changed_top10(order, pool)
            top = item_axis[order[:, :10]].tolist()
            rows = [dict(user_id=u, distinct_prior_buys=n, history_band=str(band),
                         top10_order_changed=bool(change), top10_set_changed=bool(set_change),
                         **per_user(ranking, candidates, t, history[u], starter))
                    for u, n, band, change, set_change, ranking, candidates, t in
                    zip(users, lengths, bands, changed, changed_set, top, pool_ids, targets, strict=True)]
            all_users.extend(dict(pool=name, method=method, **r) for r in rows)
            ndcg[method] = np.array([row["ndcg_at_10"] for row in rows])
            summary = summarize(rows, starter)
            baseline = name if method == "original" else method if name == "cbf" and method in scores else None
            if baseline:
                diffs = [abs(float(v)-float(baselines[baseline][k])) for k, v in summary.items()
                         if v is not None]
                if max(diffs) > 1e-12 or digest(list(zip(users, top, strict=True))) != reference["methods"][baseline]["top10_sha256"]:
                    raise ValueError(f"{baseline}: I0 metrics or Top-10 checksum mismatch")
                crosschecks[method] = dict(i0_method=baseline, top10_matches=len(users),
                                           max_aggregate_abs_diff=max(diffs))
            summaries.append(dict(pool=name, method=method, **summary,
                                  changed_top10=int(changed.sum()), changed_top10_set=int(changed_set.sum()),
                                  ranking_seconds=seconds[method]))
            for band in BANDS:
                subset = [r for r in rows if r["history_band"] == band]
                groups.append(dict(pool=name, method=method, history_band=band, **summarize(subset, starter),
                                   changed_top10=sum(r["top10_order_changed"] for r in subset),
                                   changed_top10_set=sum(r["top10_set_changed"] for r in subset)))
        pairs.extend(paired_rows(name, "all", ndcg))
        pairs.extend(paired_rows(name, "nonempty", {k: v[active] for k, v in ndcg.items()}))
        path = output / (name + ".npz")
        np.savez_compressed(path, users=users, items=items, candidate_order=pool, **orders,
                            maxsim_scores=scores["maxsim"], meansim_scores=scores["meansim"])
        audits[name] = dict(input_i0_sha256=reference["methods"][name]["npz_sha256"],
                            ordered_input_sha256=sha, permutations_per_arm=len(users),
                            unchanged_input_per_arm=len(users), i0_reproductions=crosschecks,
                            single_history=singleton_check(scores, orders, bands == "1", ndcg),
                            timing=timing, local_rankings_sha256=file_hash(path))
    private = output / "per_user_metrics.csv.gz"
    atomic_write(private, gzip.compress(csv_bytes(all_users), mtime=0))
    for label, rows in (("metrics", summaries), ("history", groups), ("paired", pairs)):
        atomic_write(results / (label + ".csv"), csv_bytes(rows))
    run_files = [__file__, SESSION / "i1_stats.py", SESSION / "analyze.py", SESSION / "ivan.py",
                 rr.__file__, rr.pilot.__file__, rr.pilot.base.__file__, starter.__file__]
    report = dict(cohort=COHORT, cutoff=CUTOFF, end_exclusive=end, users=len(users),
                  nonempty=int(active.sum()), items=len(items), seed=42, source_sha256=hashes, **axes,
                  model=manifest["embedding"], embedding_catalog_sha256=manifest["catalog_embeddings_sha256"],
                  embedding_cache_sha256=file_hash(cache.path), embedding_device="mps", new_embeddings=0,
                  versions=dict(python=platform.python_version(), numpy=np.__version__, torch=rr.torch.__version__),
                  code_sha256={str(Path(f).relative_to(REPO)):file_hash(Path(f)) for f in run_files},
                  i0_diagnostics_sha256=file_hash(i0 / "diagnostics.json"), pools=audits,
                  bootstrap=dict(unit="user", primary="all", secondary="nonempty", draws=10000,
                                 seed=42, method="paired percentile 95%, linear", tie_tolerance=1e-12),
                  metric_definitions=diagnostics["definitions"],
                  rank_timing="cached Original copy; stable partition for Repeat-first; semantic case prep + shared HW3 scoring + individual full ordering",
                  preparation_seconds=prep, total_seconds=perf_counter()-start,
                  local_per_user_sha256=file_hash(private))
    report["metric_definitions"]["pool"] = "One frozen ordered I0 Top-50 input per generator for all four arms"
    atomic_write(results / "diagnostics.json", (json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    for r in summaries:
        print(f"{r['pool']:16} {r['method']:12} {r['ndcg_at_10']:.10f} {r['changed_top10']:4}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-id", help="Optional fresh subdirectory beneath outputs/I1 and results/I1")
    args = parser.parse_args()
    output, results = SESSION / "outputs/I1", SESSION / "results/I1"
    if args.run_id:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
            parser.error("Use a single alphanumeric run name with optional - or _")
        output, results = output / args.run_id, results / args.run_id
    if results.exists() or output.exists():
        parser.error("Choose a fresh --run-id to preserve previous results")
    output.mkdir(parents=True, exist_ok=False)
    run(args.data_dir.resolve(), output, results)


if __name__ == "__main__":
    main()
