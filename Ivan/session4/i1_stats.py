"""Paired nDCG comparisons used in the June I1 experiment."""
from __future__ import annotations

import numpy as np

PAIRS = (
    ("repeat_first", "original"), ("maxsim", "original"), ("meansim", "original"),
    ("maxsim", "meansim"), ("maxsim", "repeat_first"), ("meansim", "repeat_first"),
)
TIE_TOL = 1e-12


def paired_rows(pool, scope, values, resamples=10_000, seed=42):
    """Sample aligned users with replacement; reuse each draw across all comparisons."""
    delta = np.stack([values[a] - values[b] for a, b in PAIRS], axis=1)
    n = len(delta)
    if n == 0 or delta.ndim != 2 or not np.isfinite(delta).all():
        raise ValueError("Expected finite per-user paired nDCG differences")
    rng = np.random.default_rng(seed)
    means = np.empty((resamples, len(PAIRS)), dtype=np.float64)
    for start in range(0, resamples, 64):
        block = means[start:start + 64]
        draws = rng.integers(n, size=(len(block), n))
        block[:] = delta[draws].mean(axis=1)
    low, high = np.quantile(means, [.025, .975], axis=0, method="linear")
    rows = []
    for j, (a, b) in enumerate(PAIRS):
        d = delta[:, j]
        wins, losses = int((d > TIE_TOL).sum()), int((d < -TIE_TOL).sum())
        rows.append(dict(pool=pool, scope=scope, metric="ndcg_at_10", method=a, comparator=b,
                         users=n, delta=float(d.mean()), wins=wins, losses=losses,
                         ties=n - wins - losses, ci_low=float(low[j]), ci_high=float(high[j]),
                         resamples=resamples, seed=seed))
    return rows
