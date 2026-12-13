"""User-level purchase metrics and inference for the June I2/I3 experiments."""
from __future__ import annotations

import numpy as np

from analyze import DISCOUNTS, IDEAL
from i1 import changed_top10
from i1_stats import TIE_TOL

TYPES = ("last5", "older", "novel")


def fixed_targets(targets, histories, n_items):
    """0 = irrelevant; positive labels partition truth by the complete as-of Buy history."""
    labels = np.zeros((len(targets), n_items), dtype=np.int8)
    for row, relevant, history in zip(labels, targets, histories, strict=True):
        known, last = set(history), set(history[:5])
        for item in relevant:
            row[item] = 1 if item in last else 2 if item in known else 3
    return labels


def ratio(a, b):
    return np.divide(a, b, out=np.zeros(a.shape, dtype=np.float64), where=b > 0)


def ndcg_at_10(hits, ideal, *, sum_by_rank=False):
    """Use the recorded FP64 reduction for fusion or its rounding sensitivity table."""
    weights = np.asarray(DISCOUNTS)
    gain = (hits * weights).sum(axis=1) if sum_by_rank else hits @ weights
    return ratio(gain, ideal)


def user_metrics(order, pool, labels, counts):
    hits = np.take_along_axis(labels, order[:, :10], axis=1)
    total = counts.sum(axis=1)
    ideal = np.asarray(IDEAL)[np.minimum(total, 10)]
    metrics = {}
    for code, name in enumerate(TYPES, 1):
        mask = hits == code
        metrics[name + "_hits"] = mask.sum(axis=1)
        metrics[name + "_ndcg"] = ndcg_at_10(mask, ideal)
    repeat_hits = metrics["last5_hits"] + metrics["older_hits"]
    metrics["repeat_ndcg"] = metrics["last5_ndcg"] + metrics["older_ndcg"]
    # Compute the primary outcome directly at the observed ranks.
    metrics["ndcg_at_10"] = ndcg_at_10(hits > 0, ideal)
    metrics["recall_at_10"] = ratio(repeat_hits + metrics["novel_hits"], total)
    metrics["repeat_recall_at_10"] = ratio(repeat_hits, total - counts[:, 2])
    metrics["novel_recall_at_10"] = ratio(metrics["novel_hits"], counts[:, 2])
    metrics["changed_top10"], metrics["changed_top10_set"] = changed_top10(order, pool)
    if not np.allclose(metrics["repeat_ndcg"] + metrics["novel_ndcg"], metrics["ndcg_at_10"],
                       atol=1e-14, rtol=0):
        raise ValueError("nDCG decomposition does not sum to the primary outcome")
    return metrics


def aggregate(metrics, counts, selected):
    c = counts[selected]
    active = c.sum(axis=1) > 0
    m = {key: value[selected] for key, value in metrics.items()}
    row = dict(users=len(c), nonempty_users=int(active.sum()))
    for key, value in m.items():
        if key.endswith("_hits") or key.startswith("changed_"):
            row[key] = int(value.sum())
        else:
            row[key] = float(value.mean())
    row["ndcg_at_10_nonempty"] = float(m["ndcg_at_10"][active].mean()) if active.any() else None
    for name, mask in (("repeat", c[:, :2].sum(axis=1) > 0), ("novel", c[:, 2] > 0)):
        key = name + "_recall_at_10"
        row[key + "_nonempty"] = float(m[key][mask].mean()) if mask.any() else None
    for j, name in enumerate(TYPES):
        row[name + "_targets"] = int(c[:, j].sum())
    return row


def paired(a, b, resamples=10000, seed=42):
    diff = a - b
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 100):
        block = means[start:start + 100]
        sample = rng.integers(len(diff), size=(len(block), len(diff)))
        block[:] = diff[sample].mean(axis=1)
    lo, hi = np.quantile(means, [.025, .975], method="linear")
    w, l = int((diff > TIE_TOL).sum()), int((diff < -TIE_TOL).sum())
    return dict(users=len(diff), delta=float(diff.mean()), wins=w, losses=l, ties=len(diff)-w-l,
                ci_low=float(lo), ci_high=float(hi), resamples=resamples, seed=seed)
