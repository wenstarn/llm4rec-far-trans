"""Past-only item similarities and frozen Stage 4 row alignment."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd
from tqdm import tqdm

from .stage0_data import digest
from .stage4_store import atomic, checked, commit

TAUS = (14, 30, 60, 90, 180)
WINDOWS = (7, 30, 90, 180)
GROUPS = {
    "mean": ("mean", "frequency", "profile", "mean_rank", "mean_missing"),
    "max": ("max", "max3", "max5", "top3_mean", "max_rank", "max_missing"),
    "self": ("mean_ex", "max_ex", "ex_missing"),
    "temporal": (
        "latest",
        "recent3",
        "recent5",
        *(f"decay{tau}" for tau in TAUS),
        *(f"decay_profile{tau}" for tau in TAUS),
        *(f"window{days}" for days in WINDOWS),
        *(f"window{days}_missing" for days in WINDOWS),
    ),
    "sell": (
        "sell_mean",
        "sell_max",
        "sell_latest",
        "sell_decay",
        "buy_minus_sell",
        "sell_count",
        "has_sell",
        "sell_missing",
    ),
    "rec": (
        "rec_mean",
        "rec_max",
        "rec_latest",
        "rec_decay60",
        "rec_profile",
        "rec_mean_rank",
        "rec_mean_missing",
        "rec_fallback",
    ),
}
FEATURES = tuple(f"llm__{x}" for cols in GROUPS.values() for x in cols)


def popularity(data):
    index = {item: j for j, item in enumerate(data.items)}
    result = np.zeros(len(index), dtype=np.int64)
    for history in data.history.values():
        for item in history:
            result[index[item]] += 1
    return result


def ranking(scores, pop):
    return np.lexsort(
        (
            -np.broadcast_to(pop, scores.shape),
            -np.nan_to_num(scores, nan=-np.inf, neginf=-np.inf),
        ),
        axis=-1,
    )


def unit_vectors(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Invalid asset vector matrix")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


class SemanticFeatures:
    def __init__(self, items, events, cutoff, vectors, generated, pop, fallback):
        if (
            items != sorted(set(items))
            or len(items) != len(vectors)
            or len(items) != len(generated)
        ):
            raise ValueError("Invalid asset mapping")
        self.items = items
        self.index = {i: j for j, i in enumerate(items)}
        self.cutoff = date.fromisoformat(cutoff)
        self.events = events
        self.pop = pop
        self.fallback = np.asarray(fallback, np.float32)
        self.views = []
        for matrix in (vectors, generated):
            matrix = unit_vectors(matrix)
            self.views.append(
                (matrix, np.clip(matrix @ matrix.T, -1, 1), np.any(matrix != 0, axis=1))
            )

    def history(self, user, action):
        records = []
        for day, item, kind in self.events.get(user, ()):
            if kind.casefold() == action and item in self.index:
                age = (self.cutoff - date.fromisoformat(day)).days
                if age > 0:
                    records.append((age, self.index[item]))
        return records

    def aggregate(self, records, view, compact=False, selling=False):
        vectors, similarity, valid = view
        n = len(vectors)
        if not records:
            records = np.empty((0, 2), dtype=int)
        ages, indices = np.asarray(records, dtype=int).T
        keep = valid[indices]
        ages, indices = ages[keep], indices[keep]
        ids, inverse, counts = np.unique(indices, return_inverse=True, return_counts=True)
        pair = similarity[ids].copy()
        pair[:, ~valid] = np.nan
        empty = np.full(n, np.nan, dtype=np.float32)

        def average(weight, profile=False):
            if not weight.sum():
                return empty.copy()
            if profile:
                centroid = weight @ vectors[ids]
                norm = np.linalg.norm(centroid)
                scores = (vectors @ centroid / norm) if norm > 1e-12 else empty.copy()
                scores[~valid] = np.nan
                return scores
            return (weight / weight.sum()) @ pair

        def maximum(rows):
            return rows.max(axis=0) if len(rows) else empty.copy()

        def decay(tau):
            return np.bincount(inverse, np.exp(-ages / tau), minlength=len(ids))

        recent_age = np.full(len(ids), np.inf)
        np.minimum.at(recent_age, inverse, ages)
        latest = np.where(recent_age == recent_age.min(initial=np.inf), 1.0, 0)
        mean = average(np.ones(len(ids)))
        if selling:
            return {
                "sell_mean": mean,
                "sell_max": maximum(pair),
                "sell_latest": average(latest),
                "sell_decay": average(decay(60)),
                "sell_missing": np.isnan(mean),
            }
        order = ranking(mean, self.pop)
        rank = np.argsort(order).astype(np.float32) + 1
        rank[np.isnan(mean)] = np.nan
        result = {
            "mean": mean,
            "max": maximum(pair),
            "latest": average(latest),
            "profile": average(counts, profile=True),
            "mean_rank": rank,
            "mean_missing": np.isnan(mean),
        }
        if compact:
            return dict(result, decay60=average(decay(60)))

        def recent(k):
            # Include all assets tied on the kth latest date.
            boundary = np.sort(recent_age)[min(k, len(ids)) - 1] if len(ids) else -1
            return recent_age <= boundary

        without = pair.copy()
        without[np.arange(len(ids)), ids] = -np.inf
        max_ex = maximum(without)
        max_ex[np.isneginf(max_ex)] = np.nan
        mean_ex = mean.copy()
        if len(ids) > 1:
            mean_ex[ids] = (mean[ids] * len(ids) - similarity[ids, ids]) / (len(ids) - 1)
        elif len(ids):
            mean_ex[ids] = np.nan
        result.update(
            frequency=average(counts),
            max3=maximum(pair[recent(3)]),
            max5=maximum(pair[recent(5)]),
            recent3=average(recent(3)),
            recent5=average(recent(5)),
            top3_mean=np.sort(pair, axis=0)[-3:].mean(axis=0) if len(ids) >= 3 else empty,
            mean_ex=mean_ex,
            max_ex=max_ex,
            ex_missing=np.isnan(max_ex),
            max_missing=np.isnan(result["max"]),
        )
        result["max_rank"] = np.argsort(ranking(result["max"], self.pop)).astype(np.float32) + 1
        result["max_rank"][result["max_missing"]] = np.nan
        for tau in TAUS:
            weight = decay(tau)
            result[f"decay{tau}"] = average(weight)
            result[f"decay_profile{tau}"] = average(weight, profile=True)
        for days in WINDOWS:
            score = average(np.bincount(inverse[ages <= days], minlength=len(ids)))
            result[f"window{days}"] = score
            result[f"window{days}_missing"] = np.isnan(score)
        return result

    def user(self, user):
        buys, sells = (self.history(user, kind) for kind in ("buy", "sell"))
        main = self.aggregate(buys, self.views[0])
        main.update(self.aggregate(sells, self.views[0], selling=True))
        main["buy_minus_sell"] = main["mean"] - main["sell_mean"]
        main["sell_count"] = np.full(len(self.items), len({i for _, i in sells}))
        main["has_sell"] = main["sell_count"] > 0
        rec = self.aggregate(buys, self.views[1], compact=True)
        main.update({f"rec_{name}": val for name, val in rec.items()})
        main["rec_fallback"] = self.fallback
        return np.stack([main[name.removeprefix("llm__")] for name in FEATURES], axis=1)


KEY_FIELDS = ["group", "item", "target"]


def attach(out, base, data, provider, provenance, check_budget=lambda: None):
    path, source = base
    if source["items"] != provider.items or source["protocol"] != data.protocol["protocol_hash"]:
        raise ValueError(f"{path}: Stage 4 and semantic item/cutoff mappings differ")
    users = data.active if source["mode"] == "train" else data.users
    if users != source["users"]:
        raise ValueError(f"{path}: frozen user mapping differs")
    names = source["batches"]
    key = digest([source["key"], source["files"], provenance])
    started = perf_counter()
    if not (record := checked(out, key, names)):
        for name in tqdm(names, desc=f"{data.cutoff} {source['mode']} semantic", unit="batch"):
            check_budget()
            batch_key = digest([key, name])
            if checked(out, batch_key, [name], marker=f"{name}.json"):
                continue
            frame = pd.read_parquet(path / name)
            if list(frame.columns) != KEY_FIELDS + source["columns"]:
                raise ValueError(f"{path}/{name}: unexpected frozen schema")
            group, mapped = np.unique(frame.group, return_inverse=True)
            if (group < 0).any() or (group >= len(users)).any():
                raise ValueError(f"{path}/{name}: group outside frozen user mapping")
            indexes = frame.item.to_numpy()
            if (indexes < 0).any() or (indexes >= len(provider.items)).any():
                raise ValueError(f"{path}/{name}: item outside frozen catalog mapping")
            semantic = np.stack([provider.user(users[g]) for g in group])
            sidecar = frame.assign(
                **dict(zip(FEATURES, semantic[mapped, indexes].T.astype(np.float32), strict=True))
            )
            atomic(out / name, sidecar.to_parquet)
            restored = pd.read_parquet(out / name, columns=list(frame.columns))
            if not frame.equals(restored):
                raise ValueError(f"{path}/{name}: Stage 4 row IDs, labels, or values changed")
            commit(out, batch_key, [name], marker=f"{name}.json")
        record = commit(out, key, names, base_key=source["key"], seconds=perf_counter() - started)
    return out, dict(
        source,
        key=key,
        base_key=source["key"],
        columns=source["columns"] + list(FEATURES),
        semantic_files=record["files"],
        semantic_seconds=record["seconds"],
    )
