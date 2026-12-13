"""Numeric point-in-time feature providers. Providers never receive targets."""

import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize as unit_norm

from .stage0_data import REPO, TEACHER_LLM, load_module, parse_date
from .stage1_features import WINDOWS, Features
from .stage2_models import (
    Interactions,
    associations,
    divide,
    rank,
    transition_profile,
)

GROUPS = ("behavior", "cf", "context", "content", "financial")
FIELDS = ("assetCategory", "sector", "industry")


def profile_rows(matrix, rows):
    empty = sparse.csr_matrix((1, matrix.shape[1]), dtype=matrix.dtype)
    return sparse.vstack((matrix, empty), format="csr")[rows]


def max_profile(profile, weights):
    output = np.zeros((profile.shape[0], weights.shape[1]))
    for j in range(profile.shape[0]):
        ids = profile.indices[profile.indptr[j] : profile.indptr[j + 1]]
        if len(ids):
            output[j] = weights[ids].max(axis=0)
    return output


def prices_asof(prices, items, cutoff):
    frame = prices if {"day", "price"} <= set(prices) else prepare_prices(prices)
    frame = (
        frame.loc[frame.day.lt(cutoff) & np.isfinite(frame.price) & frame.price.gt(0)]
        .sort_values("day", kind="stable")
        .drop_duplicates(["ISIN", "day"])
    )
    histories = dict(tuple(frame.groupby("ISIN", sort=False)))
    columns = [
        "price",
        "age",
        "count",
        "missing",
        "stale",
        "history_days",
        "to_ma30",
        "drawdown",
        "to_high",
        "to_low",
        "large_jump",
    ]
    columns += [f"return_{w}" for w in WINDOWS]
    for w in (30, 90, 180):
        columns += [f"vol_{w}", f"vol_n_{w}", f"vol_missing_{w}"]
    out = pd.DataFrame(np.nan, index=items, columns=columns)
    end = pd.Timestamp(cutoff)
    for item in items:
        history = histories.get(item)
        out.loc[item, ["missing", "count"]] = [int(history is None), 0]
        if history is None:
            continue
        days = history.day.to_numpy(dtype="datetime64[D]")
        values = history.price.to_numpy(dtype=float)
        last_age = (end - history.day.iloc[-1]).days
        age = (days[-1] - days).astype(int)
        jumps = values[1:] / values[:-1] - 1
        gaps = np.diff(days).astype(int)
        out.loc[item, columns[:11]] = [
            values[-1],
            last_age,
            len(values),
            0,
            int(last_age > 7),
            age[0],
            values[-1] / values[age <= 30].mean(),
            (values / np.maximum.accumulate(values) - 1).min(),
            values[-1] / values.max() - 1,
            values[-1] / values.min() - 1,
            int(np.any(np.abs(jumps) > 0.5)),
        ]
        for w in WINDOWS:
            anchor = np.datetime64(end.date()) - np.timedelta64(w, "D")
            ix = np.searchsorted(days, anchor, side="right") - 1
            if last_age <= 7 and 0 <= ix < len(days) - 1 and (anchor - days[ix]).astype(int) <= 7:
                out.loc[item, f"return_{w}"] = values[-1] / values[ix] - 1
        for w in (30, 90, 180):
            # Calendar-day volatility uses only consecutive daily closes.
            mask = (gaps == 1) & (days[:-1] >= np.datetime64(end.date()) - np.timedelta64(w, "D"))
            n = int(mask.sum())
            out.loc[item, [f"vol_{w}", f"vol_n_{w}", f"vol_missing_{w}"]] = [
                jumps[mask].std(ddof=1) if n >= 3 else np.nan,
                n,
                int(n < 3),
            ]
    return out


def prepare_prices(prices):
    return pd.DataFrame(
        {
            "ISIN": prices.ISIN,
            "day": parse_date(prices.timestamp),
            "price": pd.to_numeric(prices.closePrice, errors="coerce"),
        }
    )


def content_matrices(assets, items):
    path, dont_write = sys.path.copy(), sys.dont_write_bytecode
    try:
        sys.path.insert(0, str(TEACHER_LLM))
        teacher = load_module("stage4_text", TEACHER_LLM / "encoder.py")
        hw2 = load_module("stage4_onehot", REPO / "Vladislav/session2/run_embeddings.py")
    finally:
        sys.path[:], sys.dont_write_bytecode = path, dont_write
    docs = {i: teacher.source_text(assets[i]) for i in items}
    vectors = teacher.tfidf(docs)
    text = DictVectorizer(sparse=False).fit_transform([vectors[i] for i in items])
    if not text.shape[1]:
        text = np.zeros((len(items), 1))
    one = hw2.one_hot_matrix([hw2.feature_values(assets[i]) for i in items])
    return {"tfidf": unit_norm(text), "onehot": unit_norm(one)}


class SnapshotFeatures:
    def __init__(self, events, assets, prices, cutoff):
        self.items = sorted(assets)
        self.cutoff = cutoff
        self.events = {
            u: [(day, item, kind) for day, item, kind in rows if day < cutoff and item in assets]
            for u, rows in events.items()
        }
        self.cf = Interactions(self.events, self.items, cutoff)
        self.models = {}
        self.market = Features([], self.items, self.events, cutoff)
        self.financial = prices_asof(prices, self.items, cutoff)
        if any(assets[i]["timestamp"][:10] >= cutoff for i in self.items):
            raise ValueError("Future asset metadata")
        self.vectors = content_matrices(assets, self.items)
        self.metadata = {
            field: np.asarray([assets[i].get(field, "").strip() for i in self.items], dtype=str)
            for field in (*FIELDS, "assetName", "assetShortName")
        }
        for values in self.metadata.values():
            values[np.isin(np.char.lower(values), ("not_available", "nan", "unknown"))] = ""
        self.categories = {
            field: (values[:, None] == values) & (values != "")
            for field, values in self.metadata.items()
            if field in FIELDS
        }
        self.item_events = self.market.market_buys
        all_events = [
            (item, day, kind, u) for u, rows in self.events.items() for day, item, kind in rows
        ]
        self.item_frame = pd.DataFrame(all_events, columns=["ISIN", "day", "kind", "uid"])
        self.item_frame["age"] = (
            pd.Timestamp(cutoff) - pd.to_datetime(self.item_frame.day)
        ).dt.days
        self.item_stats = self.market_context()
        self.recent_profiles = {f"last{k}": transition_profile(self.cf, k) for k in (1, 3, 5)}
        self.content_similarities = {name: v @ v.T for name, v in self.vectors.items()}

    def profiles(self, users):
        data = self.cf
        rows = data.rows_for(users)
        return {
            "binary": profile_rows(data.matrix("binary"), rows),
            "time": profile_rows(data.matrix("time", 60), rows),
            **{name: profile_rows(matrix, rows) for name, matrix in self.recent_profiles.items()},
        }

    def market_context(self):
        frame = self.item_frame
        buy = frame.loc[frame.kind.eq("Buy")]
        sell = frame.loc[frame.kind.eq("Sell")]
        group = frame.groupby("ISIN")
        counts = buy.groupby(["ISIN", "uid"]).size()
        recent = frame.loc[frame.age.le(30)]
        old = frame.loc[frame.age.between(31, 60)]
        buyer_count = buy.groupby("ISIN").uid.nunique()
        return {
            "unique_buyers": self.cf.pop,
            "unique_sellers": sell.groupby("ISIN").uid.nunique().reindex(self.items, fill_value=0),
            "buy_count": self.market.popularity(None, "events"),
            "sell_count": sell.groupby("ISIN").size().reindex(self.items, fill_value=0),
            "transaction_growth": recent.groupby("ISIN").size().reindex(self.items, fill_value=0)
            - old.groupby("ISIN").size().reindex(self.items, fill_value=0),
            "first_event": group.age.max().reindex(self.items),
            "last_event": group.age.min().reindex(self.items),
            "repeat_per_buyer": counts.gt(1).groupby("ISIN").mean().reindex(self.items),
            "buys_per_buyer": counts.groupby("ISIN").mean().reindex(self.items),
            "cold": np.asarray(buyer_count.reindex(self.items, fill_value=0)) == 0,
            "support": (self.cf.co > 0).sum(axis=0) - (self.cf.pop > 0),
        }

    def behavior(self, f):
        shape = f.shape
        u, i = np.indices(shape)
        u, i = u.ravel(), i.ravel()
        pairs = f.pair_features(np.asarray(f.users)[u], np.asarray(f.items)[i])
        out = {k: pairs[k].to_numpy().reshape(shape) for k in pairs if k not in ("user_id", "ISIN")}
        market = self.market
        for w in WINDOWS:
            out[f"unique_buyers_{w}d"] = market.popularity(w)
            out[f"recent_buy_count_{w}d"] = market.popularity(w, "events")
            out[f"count_sell_{w}d"] = f.count("sell", w)
            out[f"sell_decay_tau_{w}"] = f.decay("sell", w)
        out.pop("sell_decay")
        out["historical_unique_buyers"] = market.global_pop
        out["historical_buy_count"] = market.popularity(None, "events")
        out["decayed_popularity"] = market.popularity(None, "decay")
        out["recent_pop_growth"] = 2 * market.popularity(30, "events") - market.popularity(
            60, "events"
        )
        out["pop_rank"] = rankdata(-market.global_pop, method="min")
        out["recent_pop_rank"] = rankdata(-market.popularity(30), method="min")
        out["transactions"] = f.buy_count + f.sell_count
        out["seen"] = out["transactions"] > 0
        out["repeat"] = f.buy_count > 1
        out["buy_sell_ratio"] = f.buy_count / (1 + f.sell_count)
        out["log_buy_count"] = np.log1p(f.buy_count)
        out["share_of_buys"] = divide(f.buy_count, f.buy_count.sum(axis=1, keepdims=True))
        out["latest_buy_score"] = f.score({"id": "E01"})[0]
        for name in ("last_buy", "last_interaction"):
            age = out[f"days_since_{name}"]
            out[f"{name}_rank"] = rankdata(
                np.where(np.isnan(age), np.inf, age), axis=1, method="min"
            )
        keys = ["user", "item"]
        dates = f.buys.drop_duplicates([*keys, "day"]).sort_values("age", ascending=False)
        dates = dates.assign(interval=-dates.groupby(keys).age.diff())
        intervals = dates.groupby(keys).interval.agg(
            ["mean", "median", "min", "max", "last", "count", "size"]
        )
        index = pd.MultiIndex.from_arrays([u, i], names=keys)
        for key in intervals:
            values = intervals[key].reindex(index).to_numpy().reshape(shape)
            out[f"interval_{key}"] = np.nan_to_num(values) if key in ("count", "size") else values
        for key in ("mean", "median", "last"):
            out.pop(f"{key}_buy_interval")
        out["interval_missing"] = np.isnan(out["interval_median"])
        out["interval_overdue"] = f.last_buy / out["interval_median"]
        out["buy_sell_days"] = f.last_buy - f.last_sell
        sells = f.sells
        newer = sells.age.to_numpy() < f.last_buy[sells.user.to_numpy(dtype=int), sells.item]
        out["sells_after_buy"] = f.reduce(sells.loc[newer])
        chronological = f.events.drop_duplicates([*keys, "day", "kind"]).sort_values("day")
        sell_days = (
            chronological.age.where(chronological.kind.eq("Sell"))
            .groupby([chronological.user, chronological.item])
            .ffill()
        )
        rebuy = (
            chronological.kind.eq("Buy")
            & sell_days.gt(chronological.age)
            & chronological.age.lt(
                out["days_since_first_buy"][
                    chronological.user.to_numpy(dtype=int), chronological.item
                ]
            )
        )
        out["buy_dates_after_sell"] = f.reduce(chronological.loc[rebuy])
        return out, f

    def collaborative(self, users, profiles):
        data = self.cf
        out, ranks, support = {}, [], []
        binary, time = profiles["binary"], profiles["time"]
        sizes = np.diff(binary.indptr)[:, None]
        for name, model in self.models.items():
            raw, supported = model.score(data, users)
            order = rank(raw, supported, data.pop, len(self.items))
            positions = np.argsort(order, axis=1) + 1
            ranks.append(positions)
            support.append(supported)
            out.update(
                {
                    f"{name}_raw": raw,
                    f"{name}_rank": positions,
                    f"{name}_supported": supported,
                    f"{name}_missing": ~supported,
                    f"{name}_normalized": divide(
                        raw - raw.min(axis=1, keepdims=True), np.ptp(raw, axis=1, keepdims=True)
                    ),
                }
            )
            if "user_factors" in model.arrays:
                factors = np.linalg.norm(model.arrays["user_factors"], axis=1)
                out[f"{name}_user_norm"] = np.r_[factors, 0][data.rows_for(users), None]
                out[f"{name}_item_norm"] = np.where(
                    data.pop > 0, np.linalg.norm(model.arrays["item_factors"], axis=1), np.nan
                )
                out[f"{name}_item_support"] = data.pop > 0
                continue
            weights = model.arrays["weights"]
            out[f"{name}_time_profile"] = time @ weights
            if name.startswith(("E09", "E10")):
                out[f"{name}_max_cosine"] = max_profile(binary, weights)
                out[f"{name}_mean_cosine"] = divide(binary @ weights, sizes)
                for k in (1, 3, 5):
                    out[f"{name}_last{k}"] = profiles[f"last{k}"] @ weights
                co = data.co * (weights > 0)
                count = binary @ (co > 0)
                out[f"{name}_neighbors"] = count
                out[f"{name}_co_max"] = max_profile(binary, co)
                out[f"{name}_co_mean"] = divide(binary @ co, count)
            if name == "E11":
                confidence = associations(data.co, len(data.users), "confidence")
                lift = associations(data.co, len(data.users), "lift")
                out["confidence_max"] = max_profile(binary, confidence)
                out["confidence_sum"] = binary @ confidence
                out["confidence_mean"] = divide(out["confidence_sum"], sizes)
                out["lift_max"] = max_profile(binary, lift)
                out["shrunk_lift_max"] = max_profile(binary, weights)
                out["association_support"] = max_profile(binary, data.co * (weights > 0))
            if name.startswith("E12"):
                recent = profiles["last1"]
                out[f"{name}_recent"] = divide(recent @ weights, np.diff(recent.indptr)[:, None])
                out[f"{name}_maximum"] = max_profile(recent, weights)
                out[f"{name}_support_count"] = recent @ model.arrays["counts"]
                out[f"{name}_self"] = weights.diagonal()
        ranks = np.asarray(ranks)
        out.update(
            {
                "support_count": np.sum(support, axis=0),
                "top10": (ranks <= 10).sum(axis=0),
                "top50": (ranks <= 50).sum(axis=0),
                "rank_mean": ranks.mean(axis=0),
                "rank_min": ranks.min(axis=0),
                "rank_max": ranks.max(axis=0),
                "rank_sd": ranks.std(axis=0),
            }
        )
        return out

    def context(self, f, profiles):
        out = {f"item_{k}": v for k, v in self.item_stats.items()}
        out["item_buyer_growth"] = self.market.popularity(30) - np.bincount(
            self.item_events.loc[self.item_events.age.between(31, 60)]
            .drop_duplicates(["uid", "item"])
            .item.to_numpy(dtype=int),
            minlength=f.shape[1],
        )
        out["item_age"] = out["item_first_event"]
        buy, sell = f.buy_count, f.sell_count
        n = buy.sum(axis=1, keepdims=True)
        share = divide(buy, n)
        binary = profiles["binary"]
        size = np.diff(binary.indptr)[:, None]
        out.update(
            {
                "user_buy": n,
                "user_sell": sell.sum(axis=1, keepdims=True),
                "user_transactions": (buy + sell).sum(axis=1, keepdims=True),
                "user_unique_buy": size,
                "user_unique_sell": (sell > 0).sum(axis=1, keepdims=True),
                "user_repeat": divide((buy > 1).sum(axis=1, keepdims=True), size),
                "user_concentration": (share**2).sum(axis=1, keepdims=True),
                "user_entropy": -(share * np.log(np.maximum(share, 1e-20))).sum(
                    axis=1, keepdims=True
                ),
                "item_relative_support": self.cf.pop - divide(binary @ self.cf.pop[:, None], size),
                "similar_support": divide(binary @ (self.cf.co > 0), size),
            }
        )
        for name, frame in (("buy", f.buys), ("sell", f.sells), ("event", f.events)):
            g = frame.groupby("user")
            out[f"user_last_{name}"] = g.age.min().reindex(range(len(f.users))).to_numpy()[:, None]
            out[f"user_recent_{name}"] = (
                frame.age.le(30)
                .groupby(frame.user)
                .sum()
                .reindex(range(len(f.users)), fill_value=0)
                .to_numpy()[:, None]
            )
        out["user_recent_fraction"] = divide(out["user_recent_buy"], n)
        g = f.events.groupby("user")
        out["user_first_event"] = g.age.max().reindex(range(len(f.users))).to_numpy()[:, None]
        out["user_history_days"] = out["user_first_event"] - out["user_last_event"]
        out["user_active_days"] = (
            g.day.nunique().reindex(range(len(f.users)), fill_value=0).to_numpy()[:, None]
        )
        buy_days = f.buys.drop_duplicates(["user", "day"]).sort_values("age", ascending=False)
        gaps = -buy_days.groupby("user").age.diff()
        for stat in ("mean", "median"):
            out[f"user_interval_{stat}"] = (
                gaps.groupby(buy_days.user)
                .agg(stat)
                .reindex(range(len(f.users)))
                .to_numpy()[:, None]
            )
        for field in FIELDS:
            values = self.metadata[field][f.buys.item]
            distinct = (
                pd.Series(values, index=f.buys.index).replace("", np.nan).groupby(f.buys.user)
            )
            out[f"user_distinct_{field}"] = (
                distinct.nunique().reindex(range(len(f.users)), fill_value=0).to_numpy()[:, None]
            )
            out[f"buy_share_{field}"] = share @ self.categories[field]
        return out

    def content(self, profiles):
        out = {f"missing_{k}": v == "" for k, v in self.metadata.items()}
        binary, time = profiles["binary"], profiles["time"]
        size = np.diff(binary.indptr)[:, None]
        for field, same in self.categories.items():
            out[f"{field}_share"] = divide(binary @ same, size)
            out[f"{field}_latest"] = (profiles["last1"] @ same) > 0
            out[f"{field}_weighted"] = divide(time @ same, np.asarray(time.sum(axis=1)))
        for key, vectors in self.vectors.items():
            weights = self.content_similarities[key]
            out[f"{key}_mean"] = divide(binary @ weights, size)
            out[f"{key}_max"] = max_profile(binary, weights)
            out[f"{key}_profile"] = unit_norm(binary @ vectors) @ vectors.T
            out[f"{key}_weighted"] = unit_norm(time @ vectors) @ vectors.T
            for k in (1, 3, 5):
                p = profiles[f"last{k}"]
                out[f"{key}_last{k}"] = divide(p @ weights, np.diff(p.indptr)[:, None])
        return out

    def finance(self, profiles):
        out = {k: self.financial[k].to_numpy(dtype=float) for k in self.financial}
        binary = profiles["binary"]
        for key in ("price", "vol_90", "return_30", "return_90"):
            values = out[key]
            present = np.isfinite(values)
            count = binary @ present.astype(float)
            mean = np.divide(
                binary @ np.nan_to_num(values),
                count,
                out=np.full(binary.shape[0], np.nan),
                where=count > 0,
            )
            out[f"user_{key}"] = mean[:, None]
            out[f"relative_{key}"] = values - mean[:, None]
        return out

    def batch(self, users, measured=None):
        def time_call(group, provider, *args):
            start = perf_counter()
            result = provider(*args)
            if measured is not None:
                measured[group] = measured.get(group, 0) + perf_counter() - start
            return result

        f = Features(users, self.items, {u: self.events.get(u, ()) for u in users}, self.cutoff)
        behavior, f = time_call("behavior", self.behavior, f)
        profiles = self.profiles(users)
        grouped = (
            behavior,
            time_call("cf", self.collaborative, users, profiles),
            time_call("context", self.context, f, profiles),
            time_call("content", self.content, profiles),
            time_call("financial", self.finance, profiles),
        )
        return {
            f"{group}__{k}": np.broadcast_to(np.asarray(value, dtype=np.float32), f.shape)
            for group, values in zip(GROUPS, grouped, strict=True)
            for k, value in values.items()
        }
