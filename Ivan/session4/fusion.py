"""Evaluate June I2 score fusion or I3 history ablations on the frozen E29 pools."""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze import atomic_write, csv_bytes
from fusion_metrics import aggregate, fixed_targets, paired, user_metrics
from i1 import COHORT, CUTOFF, REPO, SESSION, load_embeddings, load_i0_order
from ivan import stable_pool_order

ALPHAS = (0., .01, .025, .05, .10, .20, .50, 1.)
POOLS = ("e29_original", "e29_generated")
SIGNALS = ("maxsim", "meansim", "recent")
I1_NAMES = {"maxsim": "maxsim", "meansim": "meansim", "recent": "repeat_first"}


def minmax(scores):
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite per-user score rows")
    lo = x.min(axis=1, keepdims=True)
    span = x.max(axis=1, keepdims=True) - lo
    return np.divide(x - lo, span, out=np.full_like(x, .5), where=span != 0)


def fuse(pool, base, extra, alpha):
    """base is already min-max normalized; HW3 endpoint uses the raw six-decimal key."""
    if alpha == 1:
        return stable_pool_order(pool, extra)
    final = (1-alpha) * base + alpha * minmax(extra)
    indices = np.argsort(-final, axis=1, kind="stable")
    return np.take_along_axis(pool, indices, axis=1)


def indicator(pool, histories, depth):
    return np.array([np.isin(row, h[:depth]) for row, h in zip(pool, histories, strict=True)])


def key(signal, depth, alpha):
    return f"{signal}_d{depth}_a{alpha:g}"


def read_json(path):
    return json.loads(path.read_text())


def context(data_dir):
    sys.path[:0] = [str(REPO / "Ivan/session2"), str(REPO / "Alexsandr")]
    import embedding_reranker as rr
    from src.stage0_data import digest, file_hash, load_split, source_hashes, starter

    d0 = read_json(SESSION / "results/I0/diagnostics.json")
    d1 = read_json(SESSION / "results/I1/diagnostics.json")
    if (source_hashes(data_dir) != d1["source_sha256"]
            or file_hash(SESSION / "results/I0/diagnostics.json") != d1["i0_diagnostics_sha256"]):
        raise ValueError("Input data or the accepted I0 diagnostics changed")
    assets, profiles, history, truth, end, _, events = load_split(data_dir, CUTOFF, 30, with_events=True)
    users = starter.select_users(profiles, history, "warm", 2000, None)
    items = sorted(assets)
    item_index = {item: j for j, item in enumerate(items)}
    raw_truth = {u: sorted(truth.get(u, ())) for u in users}
    if (end != "2021-07-01" or digest(raw_truth) != d1["ground_truth_sha256"] or
            digest(users) != d1["users_sha256"] or digest(items) != d1["eligible_items_sha256"]):
        raise ValueError("June cohort, catalog, or labels changed")
    histories = []
    for u in users:
        past = rr.pilot.base.last_distinct_buys(events[u], CUTOFF, limit=len(items))
        h = [item_index[item] for item, _ in past]
        if len(h) != len(set(h)) or {s for s, _ in past} != set(history[u]) or not h:
            raise ValueError("Invalid as-of distinct history")
        histories.append(h)
    targets = [[item_index[i] for i in raw_truth[u]] for u in users]
    labels = fixed_targets(targets, histories, len(items))
    counts = np.column_stack([(labels == code).sum(axis=1) for code in (1, 2, 3)])
    if (len(users), len(items), np.any(counts, axis=1).sum()) != (2000, 767, 234):
        raise ValueError("Unexpected June split")
    return users, items, assets, histories, labels, counts, d0, d1, rr, file_hash


def pool_inputs(name, users, items, d0, d1, file_hash):
    pool = load_i0_order(name, users, items, d0["cohorts"][COHORT], file_hash)
    with np.load(SESSION / "outputs" / COHORT / (name + ".npz"), allow_pickle=False) as data:
        raw = data["scores"]
        if raw.shape != (len(users), len(items)):
            raise ValueError("Unexpected E29 catalog score axes")
        base = np.take_along_axis(raw, pool, axis=1)
    if np.any(np.diff(base, axis=1) > 0):
        raise ValueError("Source Top-50 is not in descending E29 score order")
    path = SESSION / "outputs/I1" / (name + ".npz")
    if file_hash(path) != d1["pools"][name]["local_rankings_sha256"]:
        raise ValueError("I1 artifact checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        if (data["users"].tolist() != users or data["items"].tolist() != items or
                not np.array_equal(data["candidate_order"], pool) or
                not np.array_equal(data["original"], pool)):
            raise ValueError("I1 user, catalog or candidate score axis differs from I0")
        references = {signal: data[label] for signal, label in I1_NAMES.items()}
        scores = {signal: data[signal + "_scores"] for signal in ("maxsim", "meansim")}
    if any(v.shape != pool.shape for v in scores.values()) or not np.isfinite(base).all():
        raise ValueError("Invalid pool score matrix")
    return pool, base, references, scores


def depth_scores(rr, embeddings, pool, histories, depth):
    """Only the distinct-history prefix varies; use the two original FP32 HW3 score kernels."""
    torch = rr.torch
    maximum = np.empty(pool.shape, dtype=np.float32)
    mean = np.empty_like(maximum)
    with torch.inference_mode():
        for i, (row, hist) in enumerate(zip(pool, histories, strict=True)):
            h = embeddings[hist[:depth]].to("mps")
            candidates = embeddings[row.astype(np.int64)].to("mps")
            _, mx, av = rr.pilot.similarity_scores(h, candidates)
            maximum[i], mean[i] = mx.cpu().numpy(), av.cpu().numpy()
    if not np.isfinite(maximum).all() or not np.isfinite(mean).all():
        raise ValueError("Nonfinite HW3 scores")
    return {"maxsim": maximum, "meansim": mean}


def compare_rows(stage, pool, scope, selected, ndcgs):
    """Fixed comparisons. No selection by the observed outcome."""
    comparisons = []
    if stage == "I2":
        if pool == "e29_generated":
            model = key("maxsim", 5, .025)
            comparisons = [(model, "e29"), (model, key("recent", 5, .025))]
    else:
        for depth in (1, 3, 5, 10, "all"):
            for signal in ("maxsim", "meansim"):
                model = key(signal, depth, .025)
                comparisons.extend([(model, "e29"), (model, key("recent", depth, .025))])
                if depth != 5:
                    comparisons.append((model, key(signal, 5, .025)))
    return [dict(pool=pool, scope=scope, method=model, comparator=ref,
                 **paired(ndcgs[model][selected], ndcgs[ref][selected]))
            for model, ref in comparisons]


def run(stage, data_dir, output, results, i2_root):
    started = perf_counter()
    users, items, assets, histories, labels, counts, d0, d1, rr, file_hash = context(data_dir)
    lengths = np.array([len(h) for h in histories])
    active = counts.sum(axis=1) > 0
    full = np.ones(len(users), dtype=bool)
    scopes = {"all": full}
    grid = ALPHAS
    depths = (5,)
    embeddings = None
    if stage == "I3":
        depths, grid = (1, 3, 5, 10, "all"), (.025, .10, 1.)
        scopes["history_6plus"] = lengths >= 6
        if (scopes["history_6plus"].sum(), (scopes["history_6plus"] & active).sum()) != (357, 135):
            raise ValueError("6+ stratum differs from accepted I1")
        rr.require_mps()
        manifest = read_json(SESSION / "results/I0/ivan_replay.json")
        load_embeddings(rr, manifest, file_hash, assets, items)
        with np.load(SESSION / "outputs/ivan_catalog_embeddings.npz", allow_pickle=False) as data:
            embeddings = rr.torch.from_numpy(data["embeddings"])
        i2_report = read_json(i2_root[1] / "diagnostics.json")
    summaries, comparisons, checks = [], [], {}
    for name in POOLS:
        pool, raw_e29, references, five_scores = pool_inputs(name, users, items, d0, d1, file_hash)
        e29 = minmax(raw_e29)
        baseline = user_metrics(pool, pool, labels, counts)["ndcg_at_10"]
        if not np.isclose(baseline.mean(), next(r["ndcg_at_10"] for r in d0["metrics"]
                if r["cohort"] == COHORT and r["method"] == name), rtol=0, atol=1e-14):
            raise ValueError("Evaluation differs from I0")
        scores_by_key = {"e29": baseline}
        rankings, private, signals_to_save = {}, {}, {}
        audit = dict(i0_npz_sha256=d0["cohorts"][COHORT]["methods"][name]["npz_sha256"],
                     i1_npz_sha256=d1["pools"][name]["local_rankings_sha256"],
                     input_order_sha256=d1["pools"][name]["ordered_input_sha256"],
                     constant_e29_users=int((np.ptp(raw_e29, axis=1) == 0).sum()),
                     i0_endpoint_arms=0, i1_endpoint_arms=0, depth5_i2_exact_arms=0)
        if stage == "I3":
            path = i2_root[0] / (name + ".npz")
            if file_hash(path) != i2_report["pools"][name]["output_sha256"]:
                raise ValueError("I2 replay reference checksum mismatch")
            with np.load(path, allow_pickle=False) as prev:
                if prev["users"].tolist() != users or not np.array_equal(prev["candidate_order"], pool) or prev["items"].tolist() != items:
                    raise ValueError("I2 replay reference axes mismatch")
                expected = dict(zip(prev["configurations"].tolist(), prev["order"], strict=True))
        tick = perf_counter()
        sorted_pool = np.sort(pool, axis=1)
        for depth in depths:
            limit = None if depth == "all" else depth
            extra = dict(five_scores) if stage == "I2" else depth_scores(rr, embeddings, pool, histories, limit)
            if depth == 5 and not all(np.array_equal(extra[k], five_scores[k]) for k in five_scores):
                raise ValueError("Depth-5 semantic scores differ from accepted I1")
            extra["recent"] = indicator(pool, histories, limit)
            if stage == "I3":
                for sig, v in extra.items():
                    signals_to_save[f"{sig}_scores_d{depth}"] = v
            for signal in SIGNALS:
                for alpha in grid:
                    config = key(signal, depth, alpha)
                    order = fuse(pool, e29, extra[signal], alpha)
                    if not np.array_equal(np.sort(order, axis=1), sorted_pool):
                        raise ValueError("Candidate membership changed")
                    if alpha == 0:
                        if not np.array_equal(order, pool):
                            raise ValueError("Alpha=0 misses I0")
                        audit["i0_endpoint_arms"] += 1
                    if alpha == 1 and depth == 5:
                        if not np.array_equal(order, references[signal]):
                            raise ValueError("Alpha=1 depth 5 misses I1")
                        audit["i1_endpoint_arms"] += 1
                    if stage == "I3" and depth == 5:
                        if not np.array_equal(order, expected[config]):
                            raise ValueError("Depth 5 misses I2")
                        audit["depth5_i2_exact_arms"] += 1
                    rankings[config] = order.astype(np.int16)
                    values = user_metrics(order, pool, labels, counts)
                    scores_by_key[config] = values["ndcg_at_10"]
                    for metric, per_user_values in values.items():
                        private.setdefault(metric, []).append(per_user_values)
                    for scope, selected in scopes.items():
                        primary = stage == "I2" and name == "e29_generated" and signal == "maxsim" and alpha == .025
                        summaries.append(dict(pool=name, scope=scope, signal=signal, depth=depth, alpha=alpha,
                                              configuration=config, role="prespecified_primary" if primary else "exploratory",
                                              **aggregate(values, counts, selected)))
        for row in summaries:
            if row["pool"] != name:
                continue
            selected = scopes[row["scope"]]
            comp = key("recent", row["depth"], row["alpha"])
            measured = scores_by_key[row["configuration"]][selected]
            row["delta_vs_e29"] = float((measured-baseline[selected]).mean())
            row["delta_vs_recent"] = float((measured-scores_by_key[comp][selected]).mean())
        if stage == "I3":
            # Users who exhausted their history have identical inputs at all larger limits.
            for lo, hi in zip(depths[:-1], depths[1:], strict=True):
                subset = lengths <= lo
                for signal in SIGNALS:
                    for alpha in grid:
                        if not np.array_equal(rankings[key(signal, lo, alpha)][subset],
                                              rankings[key(signal, hi, alpha)][subset]):
                            raise ValueError("Ranks changed for an identical history prefix")
        tests = dict(scopes)
        if stage == "I2":
            tests["nonempty"] = active
        for scope, selected in tests.items():
            comparisons += compare_rows(stage, name, scope, selected, scores_by_key)
        path = output / (name + ".npz")
        np.savez_compressed(path, users=users, items=items, candidate_order=pool, history_length=lengths,
                            target_counts=counts, configurations=list(rankings), order=np.stack(list(rankings.values())),
                            **{k: np.stack(v) for k,v in private.items()}, **signals_to_save)
        audit.update(output_sha256=file_hash(path), seconds=perf_counter()-tick)
        checks[name] = audit
    atomic_write(results / "metrics.csv", csv_bytes(summaries))
    atomic_write(results / "paired.csv", csv_bytes(comparisons))
    best = []
    for scope in scopes:
        for name in POOLS:
            for signal in SIGNALS:
                arm = [r for r in summaries if (r["scope"], r["pool"], r["signal"]) == (scope, name, signal)]
                high = max(r["ndcg_at_10"] for r in arm)
                for row in arm:
                    if row["ndcg_at_10"] == high:
                        best.append(dict(selection="exploratory_june_maximum", **row))
    atomic_write(results / "best.csv", csv_bytes(best))
    sources = [Path(__file__), SESSION / "fusion_metrics.py", SESSION / "i1.py", SESSION / "ivan.py",
               Path(rr.pilot.__file__), Path(rr.pilot.base.__file__), SESSION / "analyze.py"]
    report = dict(stage=stage, cutoff=CUTOFF, end_exclusive="2021-07-01", users=len(users),
                  nonempty=int(active.sum()), catalog=len(items), seed=42, alphas=grid, depths=depths,
                  primary="e29_generated / maxsim_d5_a0.025" if stage=="I2" else None,
                  pools=checks, source_sha256=d1["source_sha256"], users_sha256=d1["users_sha256"],
                  truth_sha256=d1["ground_truth_sha256"], catalog_sha256=d1["eligible_items_sha256"],
                  embedding_sha256=d1["embedding_catalog_sha256"], model=d1["model"],
                  inputs={s:file_hash(SESSION / f"results/{s}/diagnostics.json") for s in ("I0","I1")},
                  code_sha256={str(p.relative_to(REPO)):file_hash(p) for p in sources},
                  versions=dict(python=platform.python_version(), numpy=np.__version__, torch=rr.torch.__version__),
                  scoring="raw FP64 within-user Top-50 minmax; constant=0.5; stable E29 tie order; at alpha=1 Python round(raw,6)",
                  target_groups=["last5", "older", "novel"], new_embeddings=0, catboost_fits=0,
                  bootstrap="paired user nDCG delta, 10000 percentile resamples, seed 42, ties at 1e-12",
                  runtime_seconds=perf_counter()-started)
    if stage == "I3":
        report["inputs"]["I2"] = file_hash(i2_root[1] / "diagnostics.json")
    atomic_write(results / "diagnostics.json", (json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    print(f"{stage}: {len(summaries)} metric rows, {len(comparisons)} paired comparisons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("I2","I3"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-id", help="Fresh subfolder, for a repeat of this stage")
    parser.add_argument("--i2-run-id", help="I2 subfolder for the I3 depth-5 check (default: original I2)")
    args = parser.parse_args()
    for name in (args.run_id, args.i2_run_id):
        if name is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            parser.error("Use a single alphanumeric run name with optional - or _")
    output = SESSION / "outputs" / args.stage / (args.run_id or "")
    results = SESSION / "results" / args.stage / (args.run_id or "")
    i2_root = [SESSION / prefix / "I2" / (args.i2_run_id or "") for prefix in ("outputs","results")]
    if results.exists() or output.exists():
        parser.error("Choose a fresh --run-id to preserve previous results")
    if args.stage == "I3" and not (i2_root[1] / "diagnostics.json").is_file():
        parser.error("I3 requires completed I2 results")
    output.mkdir(parents=True, exist_ok=False)
    run(args.stage, args.data_dir.resolve(), output, results, i2_root)


if __name__ == "__main__":
    main()
