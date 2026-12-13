"""Support-aware fusion for aligned, cutoff-specific score matrices."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.stats import rankdata


def inverse(order):
    result = np.empty(order.shape, dtype=np.int32)
    np.put_along_axis(result, order, np.arange(1, order.shape[1] + 1)[None, :], axis=1)
    return result


@dataclass
class Signal:
    raw: np.ndarray
    support: np.ndarray
    order: np.ndarray


def normalize(raw, support, method):
    """Return normalized scores, usable support, and 1-based average raw ranks."""
    support = support & np.isfinite(raw)
    low = np.min(raw, where=support, initial=np.inf, axis=1, keepdims=True)
    high = np.max(raw, where=support, initial=-np.inf, axis=1, keepdims=True)
    active = support & (high > low)
    ranks = None
    if method == "minmax":
        values = np.zeros_like(raw, dtype=float)
        np.subtract(raw, low, out=values, where=active)
        np.divide(values, high - low, out=values, where=active)
    elif method in ("rank", "rrf"):
        # Missing pairs have no rank. Constant rows carry no score-fusion signal.
        ranks = rankdata(np.where(support, -raw, np.nan), axis=1, nan_policy="omit")
        size = np.maximum(1, support.sum(axis=1, keepdims=True) - 1)
        values = np.where(active, 1 - (ranks - 1) / size, 0)
    else:
        raise ValueError(f"Unknown normalization: {method}")
    return values, active, ranks


def weighted(matrices, masks, weights, handling):
    if any(not np.isfinite(w).all() or np.any(np.asarray(w) < 0) for w in weights):
        raise ValueError("Weights must be finite and nonnegative")
    if not np.allclose(sum(weights), 1, atol=1e-10, rtol=0):
        raise ValueError("Weights must sum to one")
    scores = np.zeros(matrices[0].shape)
    supported = np.zeros(scores.shape, dtype=bool)
    mass = np.zeros_like(scores) if handling == "renormalized" else None
    for value, mask, weight in zip(matrices, masks, weights, strict=True):
        scores += np.where(mask, value, 0) * weight
        supported |= mask & (weight > 0)
        if mass is not None:
            mass += mask * weight
    if mass is not None:
        np.divide(scores, mass, out=scores, where=mass > 0)
    return scores, supported


def adaptive_weights(features, rule, values):
    seen = features.buy_count > 0
    if rule == "length":
        counts = seen.sum(axis=1, keepdims=True)
        return np.select([counts <= 3, counts <= 10], values[:2], default=values[2])
    if rule == "age":
        days = np.min(np.nan_to_num(features.last_buy, nan=np.inf), axis=1, keepdims=True)
        return np.select([days <= 30, days <= 90], values[:2], default=values[2])
    if rule == "seen":
        return np.where(seen, *values)
    raise ValueError(f"Unknown adaptive rule: {rule}")


class Fusion:
    def __init__(self, signals, features, recent, buyers):
        self.signals = signals
        self.features = features
        self.recent = recent
        self.buyers = buyers
        self.cache = {}
        self.ranking_seconds = 0.0

    def component(self, name, method, full=False, k=None):
        key = name, method, full, k
        if key in self.cache:
            return self.cache[key]
        source = self.signals[name]
        if full:
            ranks = self.cache.get((name, "inverse"))
            if ranks is None:
                ranks = self.cache[name, "inverse"] = inverse(source.order)
            mask = np.ones_like(source.support)
            values = 1 - (ranks - 1) / max(1, ranks.shape[1] - 1)
        else:
            base = name, "rank" if method == "rrf" else method, False, None
            if base not in self.cache:
                norm, active, ranks = normalize(source.raw, source.support, base[1])
                self.cache[base] = (norm, active, ranks)
            values, mask, ranks = self.cache[base]
        if method == "rrf":
            if k is None or k <= 0:
                raise ValueError("RRF k must be positive")
            values = np.divide(1, k + ranks, out=np.zeros_like(values), where=mask)
            # Across k only reciprocal contributions change. Keep one k resident.
            for old in list(self.cache):
                if len(old) == 4 and old[1] == "rrf" and old[3] != k:
                    del self.cache[old]
        result = values, mask, ranks
        self.cache[key] = result
        return result

    def score(self, config):
        self.ranking_seconds = 0.0
        weights = config["weights"]
        method = config["normalization"]
        handling = config.get("support", "fixed")
        full = handling == "full"
        fallback = config.get("fallback", "recent")
        values, masks, _ = zip(
            *(self.component(name, method, full, config.get("k")) for name in weights),
            strict=True,
        )
        applied = list(weights.values())
        if "adaptive" in config:
            rule, levels = config["adaptive"]
            cf = adaptive_weights(self.features, rule, levels)
            applied = [1 - cf if name == "E06a" else cf * w for name, w in weights.items()]
        scores, supported = weighted(values, masks, applied, handling)
        if config.get("method") == "personalized":
            personal = self.signals["E06a"]
            pop = np.broadcast_to(self.recent, scores.shape)
            buyers = np.broadcast_to(self.buyers, scores.shape)
            soft = config.get("soft")
            if soft is None:
                if len(weights) == 1:
                    cf = self.signals[next(iter(weights))]
                    scores = cf.raw.copy()
                    supported = cf.support
                group = np.where(personal.support, 2, supported)
                scores = np.where(personal.support, personal.raw, scores)
                keys = (-buyers, -np.where(group == 0, pop, 0), -scores, -group)
            else:
                prior = pop / max(1, self.recent.max())
                scores = np.where(supported, (1 - soft) * prior + soft * scores, prior)
                scores = np.where(personal.support, personal.raw, scores)
                keys = (-buyers, -scores, ~personal.support)
            return scores, self.rank(scores, keys)
        positive = [name for name, weight in weights.items() if weight > 0]
        if "adaptive" not in config and len(positive) == 1:
            name = positive[0]
            if full or (name == "E06a" and fallback == "recent"):
                return scores, self.signals[name].order
        if fallback == "recent" and not full:
            pop = np.broadcast_to(self.recent, scores.shape)
            buyers = np.broadcast_to(self.buyers, scores.shape)
            keys = (
                -np.where(supported, 0, buyers),
                -np.where(supported, 0, pop),
                -scores,
                ~supported,
            )
            return scores, self.rank(scores, keys)
        return scores, self.rank(scores)

    def rank(self, scores, keys=None):
        start = perf_counter()
        order = np.lexsort(keys) if keys is not None else np.argsort(-scores, axis=1, kind="stable")
        self.ranking_seconds = perf_counter() - start
        return order


def candidate_pool(base, other, k, ratio):
    """Take independent quotas, deduplicate, then alternate sources starting with base."""
    k = min(k, base.shape[1])
    quota = round(k * ratio)
    result = np.empty((len(base), k), dtype=np.int32)
    for row, (left, right) in enumerate(zip(base, other, strict=True)):
        selected = dict.fromkeys([*left[:quota], *right[: k - quota]])
        for pair in zip(left[quota:], right[k - quota :], strict=False):
            for item in pair:
                if len(selected) == k:
                    break
                selected[item] = None
            if len(selected) == k:
                break
        # Quotas can leave unequal suffix lengths. The full baseline guarantees refill.
        if len(selected) < k:
            for item in left:
                selected[item] = None
                if len(selected) == k:
                    break
        result[row] = list(selected)
    return result
