"""Candidate-pool diagnostics and paired comparisons for fixed rankings."""

import numpy as np
import pandas as pd

from .stage0_data import digest
from .stage0_eval import KS, evaluate
from .stage1_analysis import bootstrap, user_groups

DISCOUNT = np.r_[0.0, np.cumsum(1 / np.log2(np.arange(2, 12)))]


def candidate_diagnostics(cf, baseline, users, items, history, truth):
    rows = []
    items = np.asarray(items)
    for position, user in enumerate(users):
        relevant = set(truth.get(user, ()))
        repeat = relevant & history.get(user, {}).keys()
        new = relevant - repeat
        for k, budget in [*((k, 2 * k) for k in KS), (25, 50)]:
            found = set(items[cf[position, :k]])
            old = set(items[baseline[position, :k]])
            reference = set(items[baseline[position, :50]]) if k == 25 else old
            union = old | found
            extra = (union - reference) & relevant
            row = {
                "user_id": user,
                "source_k": k,
                "budget": budget,
                "pool_size": len(union),
                "intersection": len(old & found),
                "jaccard": len(old & found) / max(1, len(union)),
                "cf_only": len(found - old),
                "additional_relevant": len(extra),
                "additional_new": len(extra & new),
                "additional_user": bool(extra),
            }
            for name, labels in (("all", relevant), ("repeat", repeat), ("new", new)):
                for source, pool in (("cf", found), ("baseline", reference), ("union", union)):
                    row[f"{source}_{name}"] = len(pool & labels) / len(labels) if labels else 0.0
                row[f"gain_{name}"] = row[f"union_{name}"] - row[f"baseline_{name}"]
            row["oracle_ndcg"] = (
                DISCOUNT[min(10, len(union & relevant))] / DISCOUNT[min(10, len(relevant))]
                if relevant
                else 0.0
            )
            rows.append(row)
    frame = pd.DataFrame(rows)
    aggregates = frame.groupby("source_k").mean(numeric_only=True)
    for name in ("additional_relevant", "additional_new", "additional_user"):
        aggregates[name + "_total"] = frame.groupby("source_k")[name].sum()
    return frame, aggregates


def evaluate_cf(ranks, users, items, history, truth):
    item_ids = np.asarray(items)[ranks].tolist()
    candidates = dict(zip(users, item_ids, strict=True))
    preds = {u: pool[:10] for u, pool in candidates.items()}
    frame, metrics = evaluate(preds, users, items, history, truth, candidates)
    pairs = [set(truth.get(u, ())) & history.get(u, {}).keys() for u in users]
    for label, relevant in (
        ("repeat", pairs),
        ("new", [set(truth.get(u, ())) - p for u, p in zip(users, pairs)]),
    ):
        for k in KS:
            col = f"{label}_{'recall' if k == 10 else 'candidate_recall'}_at_{k}"
            frame[col] = [
                len(labels.intersection(pool[:k])) / len(labels) if labels else 0
                for labels, pool in zip(relevant, item_ids, strict=True)
            ]
            metrics[col] = float(frame[col].mean())
            selected = frame.loc[
                frame[f"{'repeated' if label == 'repeat' else label}_relevant"] > 0, col
            ]
            metrics[col + "_nonempty"] = float(selected.mean()) if len(selected) else None
    return frame, metrics


def cohort_diagnostics(features, per_user, ranks, data, truth):
    groups = []
    for axis, values in user_groups(features).items():
        for label, mask in values.items():
            group = per_user.loc[mask]
            groups.append(
                dict(
                    axis=axis,
                    group=label,
                    users=len(group),
                    **group.mean(numeric_only=True).to_dict(),
                )
            )
    item_index = features.item_index
    support = np.array([data.pop[item_index[i]] for i in data.items])
    for label, mask in (
        ("0", support == 0),
        ("1–5", (support >= 1) & (support <= 5)),
        ("6–20", (support >= 6) & (support <= 20)),
        (">20", support > 20),
    ):
        catalog = {item for item, keep in zip(data.items, mask, strict=True) if keep}
        top = np.asarray(data.items)[ranks[:, :10]]
        relevant = [set(truth.get(u, ())) & catalog for u in features.users]
        hits = [len(labels.intersection(pool)) for labels, pool in zip(relevant, top, strict=True)]
        groups.append(
            {
                "axis": "item_buyers",
                "group": label,
                "catalog": len(catalog),
                "truth_pairs": sum(map(len, relevant)),
                "hits": sum(hits),
                "recall_at_10": float(
                    np.mean([h / len(r) if r else 0 for h, r in zip(hits, relevant)])
                ),
            }
        )
    return pd.DataFrame(groups)


def composition(ranks, data, history, users):
    top = ranks[:, :10]
    previous = np.mean(
        [
            [data.items[i] in history.get(u, {}) for i in row]
            for u, row in zip(users, top, strict=True)
        ]
    )
    return {
        "catalog_coverage": len(np.unique(top)) / len(data.items),
        "historical_share": float(previous),
        "new_share": float(1 - previous),
        "average_buyers": float(data.pop[top].mean()),
        "low_support_share": float((data.pop[top] <= 5).mean()),
    }


def intervals(per_user, controls):
    output = {}
    for key, frame in controls.items():
        aligned = frame.set_index("user_id").loc[per_user.user_id]
        columns = ["ndcg_at_10", "new_recall_at_10"] if key == "E06a" else ["ndcg_at_10"]
        output[key] = {
            col: bootstrap(per_user[col].to_numpy() - aligned[col].to_numpy()) for col in columns
        }
    return output


def cases(features, data, context, cf, base, extra_comparisons=()):
    ranks, raw, support, per_user = cf
    branks, _, _, baseline_frame = base
    lookup = np.asarray(data.items)
    result = {}
    predicates = (
        "new_outside_top10",
        "new_outside_top50",
        "lost_repeat",
        "short_improvement",
        "long_improvement",
        "unsupported_truth",
        "different_relevant",
        "unique_relevant",
    )
    for pos, user in enumerate(features.users):
        truth = set(context.get(user, ()))
        if not truth:
            continue
        bought = set(features.buys.loc[features.buys.uid.eq(user), "item"])
        history = set(lookup[list(bought)])
        top, old = lookup[ranks[pos, :10]], lookup[branks[pos, :10]]
        new = (truth - history) & set(top)
        delta = float(per_user.iloc[pos].ndcg_at_10 - baseline_frame.iloc[pos].ndcg_at_10)
        other = [set(lookup[alternative[pos, :10]]) & truth for alternative in extra_comparisons]
        hits = set(top) & truth
        flags = (
            new - set(old),
            new - set(lookup[branks[pos, :50]]),
            (truth & history & set(old)) - set(top),
            0 < len(history) <= 3 and delta > 0,
            len(history) > 10 and delta > 0,
            any(not data.pop[features.item_index[i]] and i not in top for i in truth),
            other and hits - other[0] and other[0] - hits,
            other and hits - set.union(*other),
        )
        for label, keep in zip(predicates, flags, strict=True):
            if keep and label not in result:
                event_rows = features.buys.loc[features.buys.uid.eq(user)]
                result[label] = {
                    "user": digest(["stage2", user])[:12],
                    "truth": sorted(truth),
                    "purchases": [
                        (row.day, data.items[row.item]) for row in event_rows.itertuples()
                    ],
                    "e06a_top10": old.tolist(),
                    "cf_top10": top.tolist(),
                    "ndcg_delta": delta,
                    "relevant_positions": {
                        i: {
                            "cf": next(
                                (k for k, x in enumerate(lookup[ranks[pos]], 1) if x == i), None
                            ),
                            "e06a": next(
                                (k for k, x in enumerate(lookup[branks[pos]], 1) if x == i), None
                            ),
                            "score": float(raw[pos, features.item_index[i]]),
                            "support": bool(support[pos, features.item_index[i]]),
                            "historical_buyers": int(data.pop[features.item_index[i]]),
                        }
                        for i in sorted(truth)
                    },
                }
    return result
