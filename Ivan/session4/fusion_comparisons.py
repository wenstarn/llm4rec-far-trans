"""Paired effects, relevant hits and history-depth contrasts for saved June predictions."""
import numpy as np

from analyze import DISCOUNTS
from fusion import ALPHAS, POOLS, SIGNALS, key
from fusion_metrics import TYPES, ndcg_at_10, paired
from i1 import changed_top10
from i1_stats import TIE_TOL

RANK_DISCOUNTS = np.asarray(DISCOUNTS)


def array_for(archive, config, field="ndcg_at_10"):
    idx, = np.flatnonzero(archive["configurations"] == config)
    return archive[field][idx]


def compare(method, comparator):
    if method.shape != comparator.shape or method.ndim != 1 or not len(method):
        raise ValueError("Aligned, nonempty user vectors are required")
    base = float(comparator.mean())
    result = paired(method, comparator)
    return dict(method_ndcg=float(method.mean()), comparator_ndcg=base,
                relative_pct=(100 * result["delta"] / base if base else None), **result)


def i2_tables(archives, active):
    rows, dynamics = [], []
    for scope, sel in (("all", np.ones(len(active), dtype=bool)), ("nonempty", active)):
        for alpha in ALPHAS:
            r = dict(alpha=alpha, scope=scope, users=int(sel.sum()))
            for pool in POOLS:
                a = archives[pool]
                for signal in SIGNALS:
                    name = key(signal, 5, alpha)
                    mean = float(array_for(a, name)[sel].mean())
                    r[f"{pool}_{signal}"] = mean
            dynamics.append(r)
        for pool in POOLS:
            a = archives[pool]
            for signal in ("maxsim", "meansim"):
                method = key(signal, 5, .2)
                for comp, config in (("e29", key("maxsim", 5, 0)), ("recent", key("recent", 5, .2))):
                    rows.append(dict(pool=pool, scope=scope, method=method, comparator=comp,
                                     comparator_configuration=config, alpha=.2, depth=5,
                                     **compare(array_for(a, method)[sel], array_for(a, config)[sel])))
    return {"i2_alpha20_paired.csv": rows, "i2_alpha_dynamics.csv": dynamics}


TRANSITIONS = ("retained", "gained", "lost", "up", "down", "same")
METRICS = ("recall_at_10", "repeat_recall_at_10", "novel_recall_at_10",
           "last5_ndcg", "older_ndcg", "repeat_ndcg", "novel_ndcg", "ndcg_at_10")


def matched_pairs(top, reference, labels, selected):
    counts = {name: dict.fromkeys(TRANSITIONS, 0) for name in TYPES}
    for row in counts.values():
        row.update(gained_ndcg=0., lost_ndcg=0., retained_position_delta=0.)
    n_users = int(selected.sum())
    for i in np.flatnonzero(selected):
        new = {item: rank for rank, item in enumerate(top[i]) if labels[i, item]}
        old = {item: rank for rank, item in enumerate(reference[i]) if labels[i, item]}
        if not new and not old:
            continue
        idcg = RANK_DISCOUNTS[:np.count_nonzero(labels[i])].sum()
        scale = n_users * idcg
        for item in new.keys() | old.keys():
            row = counts[TYPES[labels[i, item] - 1]]
            if item not in old:
                row["gained"] += 1
                row["gained_ndcg"] += RANK_DISCOUNTS[new[item]] / scale
            elif item not in new:
                row["lost"] += 1
                row["lost_ndcg"] -= RANK_DISCOUNTS[old[item]] / scale
            else:
                row["retained"] += 1
                movement = "up" if new[item] < old[item] else "down" if new[item] > old[item] else "same"
                row[movement] += 1
                row["retained_position_delta"] += (RANK_DISCOUNTS[new[item]] - RANK_DISCOUNTS[old[item]]) / scale
    return counts


def hit_tables(archive, labels, active):
    changes, pairs, metrics, intervals = [], [], [], []
    for alpha in (.025, .2):
        method = key("maxsim", 5, alpha)
        for label, comp in (("e29", key("maxsim", 5, 0)), ("recent", key("recent", 5, alpha))):
            top = array_for(archive, method, "order")[:, :10]
            ref = array_for(archive, comp, "order")[:, :10]
            order, membership = changed_top10(top, ref)
            ndcg = np.abs(array_for(archive, method) - array_for(archive, comp)) > TIE_TOL
            for scope, mask in (("all", np.ones(len(order), bool)), ("nonempty", active)):
                ident = dict(alpha=alpha, method=method, comparator=label, scope=scope)
                changes.append(dict(**ident, users=int(mask.sum()), changed_top10=int(order[mask].sum()),
                                    changed_set=int(membership[mask].sum()),
                                    order_only=int((order[mask] & ~membership[mask]).sum()),
                                    changed_ndcg=int(ndcg[mask].sum())))
                for group, counts in matched_pairs(top, ref, labels, mask).items():
                    parts = sum(counts[k] for k in ("gained_ndcg", "lost_ndcg", "retained_position_delta"))
                    levels = array_for(archive, method, group + "_ndcg") - array_for(archive, comp, group + "_ndcg")
                    if abs(parts - levels[mask].mean()) > 1e-14:
                        raise ValueError(f"{group}: attribution does not reproduce the saved difference")
                    pairs.append(dict(**ident, group=group, **counts))
                for field in METRICS:
                    x = array_for(archive, method, field)[mask]
                    y = array_for(archive, comp, field)[mask]
                    metrics.append(dict(**ident, metric=field, method_mean=float(x.mean()),
                                        comparator_mean=float(y.mean()), delta=float((x - y).mean())))
                    if alpha == .2 and label == "recent" and field in ("novel_ndcg", "repeat_ndcg"):
                        intervals.append(dict(**ident, metric=field, **paired(x, y)))
    return {"i2_ranking_changes.csv": changes, "i2_hit_transitions.csv": pairs,
            "i2_change_metrics.csv": metrics, "i2_contribution_ci.csv": intervals}


def contrasts(max3, max5, recent3, recent5, base):
    a = max3 - max5
    b = recent3 - recent5
    return {"A": a, "B": b, "C": max3 - recent3, "D": max5 - recent5,
            "E": max3 - base, "F": recent3 - base, "Interaction": a - b}


def short_history_checks(archive, short):
    shape = (len(archive["configurations"]), len(short))
    fields = [k for k, v in archive.items() if v.shape == shape]
    results = {}
    for signal in ("maxsim", "recent"):
        checks = {}
        for field in ["order", *fields]:
            left = array_for(archive, key(signal, 3, .025), field)[short]
            right = array_for(archive, key(signal, 5, .025), field)[short]
            different = left != right
            by_user = different.any(axis=1) if different.ndim == 2 else different
            checks[field] = int(by_user.sum())
        results[signal] = checks
    return results


def depth_tables(archive, base, active):
    methods = {"e29": base}
    for signal in ("maxsim", "recent"):
        for depth in (3, 5):
            methods[f"{signal}{depth}"] = array_for(archive, key(signal, depth, .025))
    diffs = contrasts(methods["maxsim3"], methods["maxsim5"], methods["recent3"], methods["recent5"], base)
    n = archive["history_length"]
    masks = {"1-3": (n >= 1) & (n <= 3), "4-5": (n >= 4) & (n <= 5), "6+": n >= 6}
    if (n == 0).any():
        masks["0"] = n == 0
    masks["all"] = np.ones(len(n), bool)
    means, comparisons = [], []
    for group, mask in masks.items():
        means.append(dict(group=group, users=int(mask.sum()), nonempty=int((active & mask).sum()),
                          **{k: float(v[mask].mean()) for k, v in methods.items()}))
        for name, difference in diffs.items():
            selected = difference[mask]
            comparisons.append(dict(group=group, contrast=name, **paired(selected, np.zeros_like(selected))))
    mismatches = short_history_checks(archive, masks["1-3"])
    if any(any(fields.values()) for fields in mismatches.values()):
        raise ValueError("Identical history prefixes produced different results")
    return {"i3_depth_groups.csv": means, "i3_depth_paired.csv": comparisons}


def rounding_effect(pool, scores, order, labels, counts):
    raw = np.take_along_axis(pool, np.argsort(-scores.astype(np.float64), axis=1, kind="stable"), axis=1)
    order_changed, set_changed = changed_top10(raw, order)
    # The published sensitivity table accumulates both IDCG and gain in rank order.
    ideal = np.r_[0., RANK_DISCOUNTS.cumsum()][counts.sum(axis=1).clip(max=10)]
    saved_hits = np.take_along_axis(labels, order[:, :10], axis=1) > 0
    exact_hits = np.take_along_axis(labels, raw[:, :10], axis=1) > 0
    saved = ndcg_at_10(saved_hits, ideal, sum_by_rank=True)
    delta = ndcg_at_10(exact_hits, ideal, sum_by_rank=True) - saved
    return dict(changed_top50=int((raw != order).any(axis=1).sum()),
                changed_top10=int(order_changed.sum()), changed_top10_set=int(set_changed.sum()),
                changed_user_ndcg=int((np.abs(delta) > TIE_TOL).sum()),
                delta_unrounded_minus_saved=float(delta.mean()), saved_ndcg=float(saved.mean()))


def rounding_table(archives, labels, counts):
    rows = []
    for pool in POOLS:
        archive = archives[pool]
        for depth in (1, 3, 5, 10, "all"):
            for signal in SIGNALS:
                scores = archive[f"{signal}_scores_d{depth}"]
                saved = array_for(archive, key(signal, depth, 1), "order")
                rows.append(dict(pool=pool, depth=depth, signal=signal,
                                 **rounding_effect(archive["candidate_order"], scores, saved, labels, counts)))
    return rows
