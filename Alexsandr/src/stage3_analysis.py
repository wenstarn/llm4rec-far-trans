"""Stage 3 candidate, stability, and user-level diagnostics."""

import numpy as np
import pandas as pd
from tqdm import tqdm

from .stage0_data import ROOT, digest, read_json
from .stage0_eval import KS
from .stage1 import rank_rows
from .stage1_analysis import bootstrap
from .stage2 import atomic_json
from .stage2_analysis import DISCOUNT, cohort_diagnostics, composition
from .stage3_fusion import adaptive_weights, candidate_pool, inverse


def normalization_checks(source):
    checks = {}
    for name, signal in source.signals.items():
        raw, mask = signal.raw, signal.support
        full = source.fusion.component(name, "rank", True)[0]
        if not np.all(np.diff(np.take_along_axis(full, signal.order, axis=1), axis=1) <= 0):
            raise ValueError(f"{name}: standalone rank normalization reverses order")
        checks[name] = {
            "negative_supported": int((mask & (raw < 0)).sum()),
            "unsupported_share": float((~mask).mean()),
            "standalone_fallback_share_top10": float(
                (~np.take_along_axis(mask, signal.order[:, :10], axis=1)).mean()
            ),
        }
        for method in ("minmax", "rank"):
            norm, active, _ = source.fusion.component(name, method)
            if not np.isfinite(norm).all() or np.any(norm[~active] != 0):
                raise ValueError(f"{name}: invalid normalized score")
            ordered = np.argsort(raw, axis=1, kind="stable")
            values = np.take_along_axis(norm, ordered, axis=1)
            support = np.take_along_axis(active, ordered, axis=1)
            if np.any((np.diff(values, axis=1) < 0) & support[:, 1:] & support[:, :-1]):
                raise ValueError(f"{name}: {method} reverses raw order")
            checks[name][method] = {
                "zero_share": float((norm == 0).mean()),
                "empty_support_users": int((~mask.any(axis=1)).sum()),
                "constant_supported_users": int((mask.any(axis=1) & ~active.any(axis=1)).sum()),
                "supported_quantiles": np.quantile(norm[active], [0, 0.05, 0.5, 0.95, 1]).tolist()
                if active.any()
                else [],
            }
    atomic_json(source.target / "normalization.json", checks)


def relevant_masks(source):
    index = source.features.item_index
    truth = np.zeros((len(source.users), len(source.items)), dtype=bool)
    for row, user in enumerate(source.users):
        truth[row, [index[item] for item in source.truth.get(user, ())]] = True
    repeat = truth & (source.features.buy_count > 0)
    return truth, truth & ~repeat, repeat


def coverage_metrics(pools, base, masks):
    def found(pool, mask):
        return np.take_along_axis(mask, pool, axis=1).sum(axis=1)

    output = {"pool_size": pools.shape[1]}
    for label, mask in zip(("", "new_", "repeat_"), masks, strict=True):
        hits = found(pools, mask)
        count = mask.sum(axis=1)
        recall = np.divide(hits, count, out=np.zeros(len(count)), where=count > 0)
        output[label + "candidate_recall"] = float(recall.mean())
    truth = masks[0]
    hits, total = found(pools, truth), truth.sum(axis=1)
    oracle = np.divide(
        DISCOUNT[np.minimum(hits, 10)],
        DISCOUNT[np.minimum(total, 10)],
        out=np.zeros(len(total)),
        where=total > 0,
    )
    output["oracle_ndcg_at_10"] = float(oracle.mean())
    selected = np.zeros_like(truth)
    reference = np.zeros_like(truth)
    np.put_along_axis(selected, pools, True, axis=1)
    np.put_along_axis(reference, base, True, axis=1)
    output["additional_relevant"] = int((selected & ~reference & truth).sum())
    output["additional_new"] = int((selected & ~reference & masks[1]).sum())
    output["lost_relevant"] = int((reference & ~selected & truth).sum())
    output["lost_repeat"] = int((reference & ~selected & masks[2]).sum())
    return output


def candidates(source, picks, args):
    source_dir = source.target / "candidate_coverage"
    source_dir.mkdir(exist_ok=True)
    truth = relevant_masks(source)
    base = source.signals["E06a"].order
    peers = {k: source.signals[k].order for k in ("E08", "E10c", "E11_coverage", "E12")}
    peers["multi"] = source.fusion.score(picks["multi"]["config"])[1]
    records, winning_pool, winning_row = [], None, None
    for k in tqdm(KS, desc="Candidate coverage", unit="budget"):
        reference = base[:, :k]
        records.append(
            dict(source="E06a", k=k, ratio=1, **coverage_metrics(reference, reference, truth))
        )
        if k == 50:
            winning_pool, winning_row = reference, records[-1]
        for name, ranking in peers.items():
            direct = ranking[:, :k]
            records.append(
                dict(source=name, k=k, ratio=0, **coverage_metrics(direct, reference, truth))
            )
            for ratio in (0.9, 0.8, 0.7, 0.5):
                pool = candidate_pool(base, ranking, k, ratio)
                if (np.diff(np.sort(pool, axis=1), axis=1) == 0).any():
                    raise ValueError("Duplicate candidate after refill")
                row = dict(
                    source=name, k=k, ratio=ratio, **coverage_metrics(pool, reference, truth)
                )
                records.append(row)
                if k == 50 and row["candidate_recall"] > winning_row["candidate_recall"]:
                    winning_pool, winning_row = pool, row
            if k == 50 and records[-5]["candidate_recall"] > winning_row["candidate_recall"]:
                winning_pool, winning_row = direct, records[-5]
    pd.DataFrame(records).to_csv(source_dir / "candidate_summary.csv", index=False)
    rank_rows(source.users, source.items, winning_pool).to_parquet(
        source_dir / "best_at_50.parquet",
        index=False,
    )
    atomic_json(
        source_dir / "best_at_50.json",
        dict(
            **winning_row,
            protocol_hash=source.protocol["protocol_hash"],
            policy="independent quotas then unique alternating refill starting from E06a",
            artifact=str((source_dir / "best_at_50.parquet").relative_to(ROOT)),
        ),
    )


def ablations(run, best):
    conf = best["config"]
    trials = [dict(comparison="full", **best["metrics"])]
    weights = {k: w for k, w in conf["weights"].items() if w > 0}
    variants = []
    for key, weight in weights.items():
        removed = {k: w / (1 - weight) for k, w in weights.items() if k != key}
        variants.append((f"without_{key}", dict(conf, weights=removed)))
    variants.extend(
        [
            ("without_popularity", dict(conf, fallback="none")),
            (
                "alternative_normalization",
                dict(
                    conf, normalization=("rank" if conf["normalization"] == "minmax" else "minmax")
                ),
            ),
            ("full_standalone", dict(conf, normalization="rank", support="full")),
            (
                "alternate_support_weights",
                dict(
                    conf,
                    support="fixed" if conf["support"] == "renormalized" else "renormalized",
                ),
            ),
        ]
    )
    for label, trial in variants:
        row = run(dict(trial, experiment="ablation"))
        trials.append(dict(comparison=label, artifact=row["artifact"], **row["metrics"]))
    frame = pd.DataFrame(trials)
    for key in ("ndcg_at_10", "new_recall_at_10", "repeat_recall_at_10", "candidate_recall_at_50"):
        frame["delta_" + key] = frame[key] - frame[key].iloc[0]
    frame.to_csv(run.sources.target / "ablation.csv", index=False)


def as_frame(row):
    return pd.read_parquet(ROOT / row["artifact"] / "per_user_metrics.parquet")


def case_examples(source, picks):
    truth, new, repeat = relevant_masks(source)
    base = source.signals["E06a"].order
    base_rank = inverse(base)
    base_ndcg = source.controls["E06a"][0].ndcg_at_10.to_numpy()
    definitions = [
        ("new_relevant", "overall", "new"),
        ("repeat_moved_up", "overall", "repeat"),
        ("repeat_lost", "overall", "lost"),
        ("als", "E14", "gain"),
        ("item2item_new", "E15", "new"),
        ("sequential_fallback", "E17_fallback", "gain"),
        ("association", "association", "gain"),
        ("rrf_vs_weighted", "rrf", "gain"),
        ("high_cf_weight", "high_cf", "drop"),
        ("history_helps", "history", "gain"),
        ("history_hurts", "history", "drop"),
    ]
    examples = {}
    for label, key, mode in definitions:
        row = picks.get(key)
        if row is None:
            examples[label] = None
            continue
        conf = row["config"]
        scores, order = source.fusion.score(conf)
        pos = inverse(order)
        delta = as_frame(row).ndcg_at_10.to_numpy() - base_ndcg
        comparison = base
        if key == "rrf" and "weighted" in picks:
            delta = as_frame(row).ndcg_at_10.to_numpy() - as_frame(picks["weighted"]).ndcg_at_10
            comparison = source.fusion.score(picks["weighted"]["config"])[1]
        mask = {
            "new": (new & (pos <= 10) & (base_rank > 10)).any(axis=1),
            "repeat": (repeat & (pos <= 10) & (pos < base_rank)).any(axis=1),
            "lost": (repeat & (pos > 10) & (base_rank <= 10)).any(axis=1),
            "gain": delta > 0,
            "drop": delta < 0,
        }[mode]
        eligible = np.flatnonzero(mask)
        if not len(eligible):
            examples[label] = None
            continue
        u = int(
            eligible[
                np.argmin(np.asarray(delta)[eligible])
                if mode in ("drop", "lost")
                else np.argmax(np.asarray(delta)[eligible])
            ]
        )
        cols = np.unique(
            np.r_[comparison[u, :10], base[u, :10], order[u, :10], np.flatnonzero(truth[u])]
        )
        relevant = np.flatnonzero(truth[u])
        names = np.asarray(source.items)
        weights = conf["weights"]
        applied = weights
        if "adaptive" in conf:
            rule, levels = conf["adaptive"]
            cf_weights = adaptive_weights(source.features, rule, levels)
            cf = np.broadcast_to(cf_weights, scores.shape)[u, cols]
            applied = {
                name: (1 - cf if name == "E06a" else cf * w).tolist() for name, w in weights.items()
            }
        component_scores = {}
        for name in dict.fromkeys(["E06a", *weights]):
            signal = source.signals[name]
            normalized = source.fusion.component(
                name,
                conf["normalization"],
                conf["support"] == "full",
                conf.get("k"),
            )[0]
            component_scores[name] = [
                {
                    "ISIN": source.items[i],
                    "raw": float(signal.raw[u, i]) if signal.support[u, i] else None,
                    "normalized": float(normalized[u, i]),
                    "support": bool(signal.support[u, i]),
                }
                for i in cols
            ]
        examples[label] = {
            "user": digest(["stage3-case", source.users[u]])[:16],
            "history": source.history.get(source.users[u], {}),
            "truth": names[relevant].tolist(),
            "e06a_top10": names[base[u, :10]].tolist(),
            "hybrid_top10": names[order[u, :10]].tolist(),
            "comparison_top10": names[comparison[u, :10]].tolist(),
            "config": conf,
            "delta_ndcg": float(np.asarray(delta)[u]),
            "delta_vs_e06a": float(as_frame(row).ndcg_at_10.iloc[u] - base_ndcg[u]),
            "relevant_ranks": [
                {"ISIN": source.items[i], "E06a": int(base_rank[u, i]), "hybrid": int(pos[u, i])}
                for i in relevant
            ],
            "components": component_scores,
            "applied_weights": applied,
            "item_order_for_component_details": names[cols].tolist(),
            "recent_popularity": {source.items[i]: float(source.recent[i]) for i in cols},
            "fusion_scores": {source.items[i]: float(scores[u, i]) for i in cols},
        }
    atomic_json(source.target / "failure_analysis.json", examples)


def finalists(source, picks):
    if not picks:
        return
    normalization_checks(source)
    truth, new, repeat = relevant_masks(source)
    base = source.signals["E06a"].order[:, :10]
    previous = np.zeros_like(truth)
    np.put_along_axis(previous, base, True, axis=1)
    summaries, groups, intervals = {}, [], []
    diagnostics_cache = {}
    for name, row in picks.items():
        signature = row["artifact"]
        if signature not in diagnostics_cache:
            artifact = ROOT / signature
            ranks = np.load(artifact / "ranks.npy", allow_pickle=False)
            frame = as_frame(row)
            rank_rows(source.users, source.items, ranks).to_parquet(
                artifact / "top100.parquet", index=False
            )
            current = np.zeros_like(truth)
            np.put_along_axis(current, ranks[:, :10], True, axis=1)
            summary = dict(
                **composition(ranks, source.data, source.history, source.users),
                additional_new=int((current & ~previous & new).sum()),
                lost_repeat=int((previous & ~current & repeat).sum()),
                changed_positions=row["changed_positions"],
                improved_users=row["improved_users"],
                worsened_users=row["worsened_users"],
                unchanged_users=row["unchanged_users"],
            )
            group = cohort_diagnostics(source.features, frame, ranks, source.data, source.truth)
            comparisons = []
            for control in ("E01", "E06a", "E12"):
                if control not in source.controls:
                    continue
                actual = source.controls[control][0]
                for col in ("ndcg_at_10", "new_recall_at_10", "repeat_recall_at_10"):
                    diff = frame[col].to_numpy() - actual[col].to_numpy()
                    comparisons.append(dict(control=control, metric=col, **bootstrap(diff)))
            diagnostics_cache[signature] = summary, group, comparisons
        summary, group, comparisons = diagnostics_cache[signature]
        summaries[name] = summary
        groups.append(group.assign(selection=name))
        intervals.extend(dict(selection=name, **entry) for entry in comparisons)
    pd.DataFrame(intervals).to_csv(source.target / "bootstrap.csv", index=False)
    pd.concat(groups, ignore_index=True).to_csv(source.target / "subgroups.csv", index=False)
    atomic_json(source.target / "composition.json", summaries)

    evaluated = [read_json(p) for p in source.target.glob("*/*/run.json")]
    examples = dict(picks)
    for label, keep in (
        ("E17_fallback", lambda c: c["experiment"] == "E17_fallback"),
        (
            "association",
            lambda c: any(k.startswith("E11") and w > 0 for k, w in c["weights"].items()),
        ),
        (
            "high_cf",
            lambda c: (
                c["experiment"].startswith(("E14", "E15", "E16", "E17"))
                and c.get("method") is None
                and c["weights"].get("E06a") == 0.25
            ),
        ),
    ):
        subset = [row for row in evaluated if keep(row["config"])]
        if subset:
            selector = min if label == "high_cf" else max
            examples[label] = selector(subset, key=lambda row: row["metrics"]["ndcg_at_10"])
    case_examples(source, examples)


def report(out):
    from .stage3_report import report as render

    render(out)
