"""Past-only interaction matrices and collaborative scorers for Stage 2."""

from dataclasses import dataclass
from itertools import pairwise
from time import perf_counter

import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy import linalg, sparse

from .stage0_data import digest


def divide(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


class Interactions:
    def __init__(self, events, items, cutoff):
        self.items = sorted(items)
        self.cutoff = cutoff
        item_index = {item: col for col, item in enumerate(self.items)}
        self.users, self.days = [], []
        rows, cols, ages = [], [], []
        for user, records in sorted(events.items()):
            baskets = {}
            row = len(self.users)
            for day, item, kind in records:
                if day >= cutoff or kind != "Buy" or item not in item_index:
                    continue
                col = item_index[item]
                age = int((np.datetime64(cutoff) - np.datetime64(day)).astype(int))
                rows.append(row)
                cols.append(col)
                ages.append(age)
                baskets.setdefault(age, set()).add(col)
            if baskets:
                self.users.append(user)
                self.days.append(sorted(baskets.items(), reverse=True))
        self.user_index = {user: i for i, user in enumerate(self.users)}
        self.mapping_sha256 = digest([self.users, self.items])
        self.rows, self.cols, self.ages = map(np.asarray, (rows, cols, ages))
        self.shape = len(self.users), len(self.items)
        self.cache, self.stats = {}, {}
        binary = self.matrix("binary")
        self.pop = np.asarray(binary.sum(axis=0)).ravel()
        self.recent_pop = np.bincount(
            self.cols[self.ages <= 30].astype(int), minlength=len(self.items)
        )
        self.co = (binary.T @ binary).toarray()

    def matrix(self, kind, tau=60):
        key = f"time-{tau}" if kind == "time" else kind
        if key in self.cache:
            return self.cache[key]
        start = perf_counter()
        if kind not in ("binary", "count", "log", "time") or (kind == "time" and tau <= 0):
            raise ValueError(f"Invalid matrix specification: {kind}, {tau}")
        weights = (
            np.exp(np.maximum(-self.ages / tau, np.log(np.finfo(float).tiny)))
            if kind == "time"
            else np.ones(len(self.ages))
        )
        matrix = sparse.csr_matrix((weights, (self.rows, self.cols)), shape=self.shape)
        if kind == "binary":
            matrix.data.fill(1)
        elif kind == "log":
            np.log1p(matrix.data, out=matrix.data)
        self.stats[key] = {
            "shape": list(matrix.shape),
            "nnz": matrix.nnz,
            "density": matrix.nnz / max(1, np.prod(matrix.shape)),
            "supported_users": int(np.count_nonzero(np.diff(matrix.indptr))),
            "supported_items": int(np.count_nonzero(matrix.getnnz(axis=0))),
            "min": float(matrix.data.min()) if matrix.nnz else None,
            "max": float(matrix.data.max()) if matrix.nnz else None,
            "mean": float(matrix.data.mean()) if matrix.nnz else None,
            "bytes": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
            "seconds": perf_counter() - start,
        }
        self.cache[key] = matrix
        return matrix

    def rows_for(self, users):
        return np.array([self.user_index.get(user, len(self.users)) for user in users], dtype=int)


def confidence(matrix, alpha):
    result = matrix.astype(np.float32, copy=True)
    result.data = 1 + alpha * result.data
    return result


def cosine(matrix, co, shrinkage=0, min_support=1, neighbors=None):
    gram = (matrix.T @ matrix).toarray()
    norms = np.sqrt(np.diag(gram))
    sim = divide(gram, norms[:, None] * norms)
    if shrinkage:
        sim *= divide(co, co + shrinkage)
    sim[co < min_support] = 0
    np.fill_diagonal(sim, 0)
    if neighbors is not None:
        drop = np.argsort(-sim, axis=1, kind="stable")[:, neighbors:]
        np.put_along_axis(sim, drop, 0, axis=1)
    return sim


def associations(co, users, rule, m=20, min_support=1):
    n = np.diag(co)
    if rule == "support":
        result = co / max(1, users)
    elif rule in ("confidence", "smoothed"):
        prior = m if rule == "smoothed" else 0
        result = divide(co + prior * n / max(1, users), (n + prior)[:, None])
    elif rule in ("lift", "shrunk_lift"):
        result = divide(users * co, n[:, None] * n)
        if rule == "shrunk_lift":
            result *= divide(co, co + m)
    else:
        raise ValueError(f"Unknown association rule: {rule}")
    # Restrict the popularity prior to observed pairs with sufficient evidence.
    result[co < max(1, min_support)] = 0
    np.fill_diagonal(result, 0)
    return result


def transitions(data, gap=None, tau=None, self_links=True):
    counts = np.zeros((len(data.items), len(data.items)))
    for days in data.days:
        for (older, left), (newer, right) in pairwise(days):
            if gap is not None and older - newer > gap:
                continue
            weight = np.exp(-newer / tau) if tau else 1.0
            counts[np.ix_(sorted(left), sorted(right))] += weight / (len(left) * len(right))
    if not self_links:
        np.fill_diagonal(counts, 0)
    return counts


def transition_probabilities(counts, m=0, self_links=True):
    totals = counts.sum(axis=1, keepdims=True)
    prior = divide(counts.sum(axis=0), totals.sum())
    prior = np.broadcast_to(prior, counts.shape).copy()
    if not self_links:
        np.fill_diagonal(prior, 0)
        prior = divide(prior, prior.sum(axis=1, keepdims=True))
    return divide(counts + m * prior * (totals > 0), totals + m)


def transition_profile(data, profile):
    if profile == "decay":
        return data.matrix("time", 60)
    rows, cols = [], []
    for row, days in enumerate(data.days):
        items = set()
        for _, basket in reversed(days):
            items.update(basket)
            if len(items) >= profile:
                break  # Include the whole boundary day to preserve same-day ties.
        rows.extend([row] * len(items))
        cols.extend(sorted(items))
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=data.shape)


def ease(matrix, regularization):
    gram = (matrix.T @ matrix).toarray()
    gram.flat[:: len(gram) + 1] += regularization
    inverse = linalg.cho_solve(linalg.cho_factor(gram), np.eye(len(gram)))
    weights = -inverse / np.diag(inverse)
    np.fill_diagonal(weights, 0)
    return weights


@dataclass
class Model:
    config: dict
    arrays: dict
    cutoff: str
    mapping_sha256: str

    def score(self, data, users):
        if (self.cutoff, self.mapping_sha256) != (data.cutoff, data.mapping_sha256):
            raise ValueError("Model cutoff or mapping differs from interaction snapshot")
        rows = data.rows_for(users)
        valid = rows < len(data.users)
        raw = np.zeros((len(users), len(data.items)))
        support = np.zeros_like(raw, dtype=bool)
        if "user_factors" in self.arrays:
            raw[valid] = self.arrays["user_factors"][rows[valid]] @ self.arrays["item_factors"].T
            support[valid] = data.pop > 0
        else:
            c = self.config
            profile = (
                transition_profile(data, c.get("profile", 1))
                if c["id"] == "E12"
                else data.matrix(c.get("profile_kind", c["kind"]), c.get("tau", 60))
            )
            history = profile[rows[valid]]
            weights = self.arrays["weights"]
            # Zero after cancellation may still have support. EASE keeps negative values.
            if c.get("aggregation") == "max":
                for out, row in zip(np.flatnonzero(valid), history, strict=True):
                    if row.nnz:
                        raw[out] = (row.data[:, None] * weights[row.indices]).max(axis=0)
            else:
                raw[valid] = history @ weights
            edges = self.arrays.get("counts", weights)
            support[valid] = (history @ (edges != 0)) > 0
        raw[~support] = 0
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite CF scores")
        return raw, support


def fit(data, config):
    c = config
    family = c["id"][:3]
    x = data.matrix(c["kind"], c.get("tau", 60))
    if family in ("E07", "E08"):
        solver = AlternatingLeastSquares(
            factors=c["factors"],
            regularization=c["regularization"],
            alpha=1,
            iterations=c["iterations"],
            random_state=42,
            num_threads=1,
        )
        solver.fit(confidence(x, c["alpha"]), show_progress=False)
        return Model(
            c,
            {"user_factors": solver.user_factors, "item_factors": solver.item_factors},
            data.cutoff,
            data.mapping_sha256,
        )
    arrays = {}
    if family in ("E09", "E10"):
        weights = cosine(
            x, data.co, c.get("shrinkage", 0), c.get("min_support", 1), c.get("neighbors")
        )
    elif family == "E11":
        weights = associations(
            data.co, len(data.users), c["rule"], c.get("m", 20), c.get("min_support", 1)
        )
    elif family == "E12":
        counts = transitions(data, c.get("gap"), c.get("transition_tau"), c.get("self_links", True))
        arrays["counts"] = counts
        weights = transition_probabilities(counts, c.get("m", 0), c.get("self_links", True))
    elif family == "E13":
        weights = ease(x, c["regularization"])
    else:
        raise ValueError(f"Unknown model: {c}")
    return Model(c, dict(arrays, weights=weights), data.cutoff, data.mapping_sha256)


def rank(raw, support, popularity, k=100):
    # All supported scores, including negatives and zeros, precede fallback items.
    popularity = np.broadcast_to(popularity, raw.shape)
    ranked = np.lexsort((-popularity, -raw, ~support), axis=1)
    return ranked[:, :k]
