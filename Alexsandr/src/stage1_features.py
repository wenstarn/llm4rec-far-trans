"""As-of behavioral features and full-catalog scoring for Stage 1."""

from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy.stats import rankdata

WINDOWS = (7, 14, 30, 60, 90, 180)


def normalize(values, method="minmax"):
    if method == "rank":
        values = rankdata(values, axis=-1, method="average")
    low = values.min(axis=-1, keepdims=True)
    span = values.max(axis=-1, keepdims=True) - low
    return np.divide(values - low, span, out=np.zeros_like(values, dtype=float), where=span != 0)


class Features:
    """One immutable snapshot. NaN ages/intervals mean missing, counts use zero."""

    def __init__(self, users, items, events, cutoff):
        self.users, self.items, self.cutoff = tuple(users), tuple(sorted(items)), cutoff
        self.user_index = {uid: i for i, uid in enumerate(self.users)}
        self.item_index = {isin: i for i, isin in enumerate(self.items)}
        item = self.item_index
        shape = len(self.users), len(item)
        frame = pd.DataFrame(
            [
                (uid, item[isin], day, kind)
                for uid, rows in events.items()
                for day, isin, kind in rows
                if day < cutoff and isin in item
            ],
            columns=["uid", "item", "day", "kind"],
        )
        frame["age"] = (pd.Timestamp(cutoff) - pd.to_datetime(frame.day)).dt.days.astype(int)
        self.market_buys = frame.loc[frame.kind.eq("Buy")]
        self.events = frame.loc[frame.uid.isin(self.users)].copy()
        self.events["user"] = self.events.uid.map(self.user_index)
        self.shape = shape
        self.buys = self.events.loc[self.events.kind.eq("Buy")]
        self.sells = self.events.loc[self.events.kind.eq("Sell")]
        self.buy_count, self.sell_count = self.count("buy"), self.count("sell")
        self.last_buy, self.last_sell = self.age(self.buys), self.age(self.sells)
        self.global_pop = self.popularity(None, "buyers")
        self.default_order = np.argsort(-self.global_pop, kind="stable")
        # Cache only the last component per side within the lifetime of this snapshot.
        self._decay_cache = OrderedDict()
        self._legacy_events = {
            uid: [row for row in events.get(uid, ()) if row[0] < cutoff and row[1] in item]
            for uid in users
        }

    def reduce(self, frame, weights=None):
        indices = frame.user.to_numpy(dtype=np.int64) * self.shape[1] + frame.item.to_numpy(
            dtype=np.int64
        )
        return np.bincount(indices, weights=weights, minlength=np.prod(self.shape)).reshape(
            self.shape
        )

    def count(self, side, window=None):
        frame = self.buys if side == "buy" else self.sells
        return self.reduce(frame if window is None else frame.loc[frame.age.le(window)])

    def age(self, frame, aggregation="min"):
        days = np.full(self.shape, np.nan)
        ages = frame.groupby(["user", "item"]).age.agg(aggregation)
        u, i = ages.index.codes
        days[
            ages.index.levels[0].to_numpy(dtype=int)[u], ages.index.levels[1].to_numpy(dtype=int)[i]
        ] = ages.to_numpy()
        return days

    def decay(self, side, tau):
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        key = side, tau
        if key not in self._decay_cache:
            frame = self.buys if side == "buy" else self.sells
            self._decay_cache[key] = self.reduce(
                frame, np.exp(-frame.age.to_numpy(dtype=float) / tau)
            )
            if len(self._decay_cache) > 2:
                self._decay_cache.popitem(last=False)
        self._decay_cache.move_to_end(key)
        return self._decay_cache[key]

    def popularity(self, window=None, measure="buyers", tau=30):
        frame = self.market_buys
        if window is not None:
            frame = frame.loc[frame.age.le(window)]
        if measure == "buyers":
            frame = frame.drop_duplicates(["uid", "item"])
        weights = np.exp(-frame.age.to_numpy(dtype=float) / tau) if measure == "decay" else None
        return np.bincount(frame.item.to_numpy(dtype=int), weights, minlength=self.shape[1])

    def pair_features(self, users, items, configs=None, *, sell_tau=30, popularity_tau=30):
        """Return aligned rows for requested pairs, including optional model scores."""
        u = np.asarray([self.user_index[uid] for uid in users], dtype=int)
        i = np.asarray([self.item_index[isin] for isin in items], dtype=int)
        result = pd.DataFrame({"user_id": users, "ISIN": items})
        result["count_buy_all"], result["count_sell_all"] = (
            self.buy_count[u, i],
            self.sell_count[u, i],
        )
        for window in WINDOWS:
            result[f"count_buy_{window}d"] = self.count("buy", window)[u, i]
            result[f"unique_buyers_{window}d"] = self.popularity(window)[i]
            result[f"recent_buy_count_{window}d"] = self.popularity(window, "events")[i]
            result[f"buy_decay_tau_{window}"] = self.decay("buy", window)[u, i]
        for window in (7, 30, 90):
            result[f"count_sell_{window}d"] = self.count("sell", window)[u, i]
        result["days_since_last_buy"], result["days_since_last_sell"] = (
            self.last_buy[u, i],
            self.last_sell[u, i],
        )
        result["days_since_first_buy"] = self.age(self.buys, "max")[u, i]
        result["has_historical_buy"] = self.buy_count[u, i] > 0
        result["has_historical_sell"] = self.sell_count[u, i] > 0
        result["sell_decay"] = self.decay("sell", sell_tau)[u, i]
        result["last_interaction_is_sell"] = result.has_historical_sell & (
            ~result.has_historical_buy | result.days_since_last_sell.lt(result.days_since_last_buy)
        )
        result["days_since_last_interaction"] = np.fmin(self.last_buy[u, i], self.last_sell[u, i])
        result["number_of_repeated_buys"] = np.maximum(0, self.buy_count[u, i] - 1)
        result["historical_unique_buyers"] = self.global_pop[i]
        result["historical_buy_count"] = self.popularity(None, "events")[i]
        result["decayed_popularity"] = self.popularity(None, "decay", popularity_tau)[i]
        keys = ["user", "item"]
        buy_ages = self.buys.sort_values("age", ascending=False).copy()
        buy_ages["interval"] = -buy_ages.groupby(keys).age.diff()
        grouped = buy_ages.groupby(keys).interval.agg(["mean", "median", "last"])
        selected = pd.MultiIndex.from_arrays([u, i], names=keys)
        for column in grouped:
            result[f"{column}_buy_interval"] = grouped[column].reindex(selected).to_numpy()
        bounds = self.buys.groupby(keys).age.agg(["min", "max"])
        sells = self.sells.join(bounds, on=keys)
        between = sells.age.gt(sells["min"]) & sells.age.lt(sells["max"])
        between = sells.assign(between=between).groupby(keys).between.any()
        result["has_sell_between_buys"] = between.reindex(selected, fill_value=False).to_numpy()
        for config in configs or ():
            values, _, _ = self.score(config)
            result[f"{config['id'][:3]}_score"] = values[u, i]
        return result

    @staticmethod
    def last_decay(age, tau):
        return np.exp(-np.where(np.isnan(age), np.inf, age) / tau)

    def score(self, config):
        """Return raw scores, named components, and optional additional tie-break scores."""
        kind = config["id"]
        tau = config.get("tau", 30)
        window = config.get("window")
        ties = None
        if kind in ("E01", "E02"):
            age = self.last_buy
            if kind == "E02":
                age = self.age(self.events)
            scores = np.where(np.isnan(age), 0, 1 / (1 + age))
        elif kind.startswith("E03"):
            scores = self.count("buy", window) if kind == "E03b" else self.buy_count
            if kind == "E03c":
                ties = -np.nan_to_num(self.last_buy, nan=np.inf)
        elif kind == "E04a":
            scores = self.last_decay(self.last_buy, tau)
        elif kind == "E04b":
            scores = self.decay("buy", tau)
        elif kind == "E04c":
            recent = self.last_decay(self.last_buy, tau)
            frequency = np.log1p(self.buy_count)
            return recent * frequency, {"last_buy_decay": recent, "log_frequency": frequency}, ties
        elif kind.startswith("E05"):
            buy = self.decay("buy", tau)
            sell_tau = config.get("sell_tau", tau)
            sell = (
                self.decay("sell", sell_tau)
                if kind == "E05a"
                else self.last_decay(self.last_sell, sell_tau)
            )
            return buy + config["alpha"] * sell, {"buy": buy, "sell": sell}, ties
        elif kind.startswith("E06"):
            personal, _, ties = self.score(config["personal"])
            pop = self.popularity(window, config["measure"])
            if kind == "E06a":
                # Positive signal first, zero scores broken by recent pop, negatives last.
                fallback = np.where(personal == 0, pop, 0)
                if ties is not None:
                    ties = (fallback, ties)
                else:
                    ties = fallback
                return personal, {"personal": personal, "popularity": pop}, ties
            method = config.get("normalization", "minmax")
            p, q = normalize(personal, method), normalize(pop, method)
            beta = config["beta"]
            return (
                (1 - beta) * p + beta * q,
                {
                    "personal": personal,
                    "popularity": pop,
                    "normalized_personal": p,
                    "normalized_popularity": q,
                },
                ties if beta == 0 else None,
            )
        else:
            raise ValueError(f"Unknown experiment: {kind}")
        return scores, {"personal": scores}, ties

    def rank(self, config, scores, ties=None):
        """Return item indices by rank, preserving the original baseline tie rules."""
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite score")
        if config["id"] in ("E01", "E02"):
            # Original recency_rankings orders observed ties only by ISIN.
            fallback = np.where(scores == 0, self.global_pop, 0)
            return np.lexsort((-fallback, -scores), axis=1)
        order = self.default_order
        if ties is None:
            return order[np.argsort(-scores[:, order], axis=1, kind="stable")]
        tie_keys = ties if isinstance(ties, tuple) else (ties,)
        return order[
            np.lexsort((*(-key[:, order] for key in reversed(tie_keys)), -scores[:, order]), axis=1)
        ]
