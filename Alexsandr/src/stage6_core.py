"""Fixed-pool transformations and content-addressed, transactional inference storage."""

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import date, timedelta
from random import Random

import numpy as np
from scipy.stats import rankdata

from .stage0_data import digest
from .stage4_store import atomic

TASK = (
    "Predict purchases within 30 days using only the supplied historical data. "
    "Repeat purchases are eligible. Sales are historical observations. "
    "Ignore external market knowledge, investment returns, risk and diversification."
)
LIST_TASK = (
    TASK + ' Return only a JSON object {"ranking": [...]} containing {count} distinct '
    "candidate IDs in descending purchase relevance."
)
ALPHAS = (0, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1)
FIELDS = ("assetName", "assetCategory", "sector", "industry")


def metadata(asset):
    return {field: str(asset.get(field) or "missing")[:100] for field in FIELDS}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write_records(path, records, header=None):
    """Write large per-user outputs without materializing another copy in memory."""

    def save(target):
        with target.open("w", encoding="utf-8") as stream:
            stream.write("{" if header is None else compact(header)[:-1] + ',"users":{')
            for index, (key, value) in enumerate(records.items()):
                stream.write((",\n" if index else "\n") + compact(key) + ":" + compact(value))
            stream.write("\n}\n" if header is None else "\n}}\n")

    atomic(path, save)


class PromptData:
    def __init__(self, data):
        self.data = data
        self.cutoff = date.fromisoformat(data.cutoff)
        self.assets = {
            item: metadata(asset if asset.get("timestamp", "0000-00-00")[:10] < data.cutoff else {})
            for item, asset in data.assets.items()
        }
        self.pop = Counter()
        start = (self.cutoff - timedelta(days=30)).isoformat()
        for events in data.events.values():
            for day, item, kind in events:
                # The verified Stage 4 snapshots store ISO calendar days.
                if kind == "Buy" and start <= day < data.cutoff:
                    self.pop[item] += 1
        self.by_user = {}
        for uid in data.users:
            totals = defaultdict(Counter)
            last = defaultdict(dict)
            for day, item, kind in data.events.get(uid, ()):
                if day >= data.cutoff:
                    continue
                totals[item][kind] += 1
                last[item][kind] = max(last[item].get(kind, day), day)
            self.by_user[uid] = (totals, last)

    def behavior(self, uid, item):
        totals, last = self.by_user[uid]
        return {
            **{f"{kind.lower()}s": totals.get(item, {}).get(kind, 0) for kind in ("Buy", "Sell")},
            **{
                f"days_since_{kind.lower()}": (
                    self.cutoff - date.fromisoformat(last[item][kind])
                ).days
                if kind in last.get(item, {})
                else None
                for kind in ("Buy", "Sell")
            },
        }

    def history(self, uid, variant="H2", info="I2"):
        if uid is None:
            return []
        rows = sorted(
            (
                (day, item, kind)
                for day, item, kind in self.data.events.get(uid, ())
                if day < self.data.cutoff and kind in ("Buy", "Sell")
            ),
            key=lambda row: (-date.fromisoformat(row[0]).toordinal(), row[1], row[2]),
        )
        if variant in ("H1", "H3"):
            items = list(dict.fromkeys(item for _, item, kind in rows if kind == "Buy"))
            return [
                self.assets[item] | (self.behavior(uid, item) if info != "I1" else {})
                for item in items[: 5 if variant == "H1" else 10]
            ]
        history = defaultdict(list)
        counts = Counter()
        for day, item, kind in rows:
            if counts[kind] >= {"Buy": 12, "Sell": 3}[kind]:
                continue
            counts[kind] += 1
            if info == "I1":
                history["assets"].append(self.assets[item])
            else:
                history[day].append({"side": kind, **self.assets[item]})
        return dict(history)

    def document(self, uid, item, info, rank=None, score=None):
        result = dict(self.assets[item])
        if info != "I1":
            result["recent_market_buys"] = self.pop[item]
            if uid is not None:
                result.update(self.behavior(uid, item))
        if info == "I3" and uid is not None:
            result.update(classical_rank=rank, classical_score=round(score, 6))
        return result

    def list_prompt(self, pool, uid, variant, info, order=None, top=None):
        ids = {f"A{i:02d}": item for i, item in enumerate(pool, 1)}
        ordered = order or list(pool)
        if len(ordered) != len(pool) or set(ordered) != set(pool):
            raise ValueError("Input order must permute the original pool")
        by_item = {item: key for key, item in ids.items()}
        rows = [
            {
                "id": by_item[item],
                **self.document(uid, item, info, pool.index(item) + 1, pool.score(item)),
            }
            for item in ordered
        ]
        prompt = (
            LIST_TASK.format(count=top or len(pool), ranking="ranking")
            if False
            else (LIST_TASK.replace("{count}", str(top or len(pool))))
        )
        return (
            prompt
            + "\nUSER HISTORY:\n"
            + compact(self.history(uid, variant, info))
            + "\nCANDIDATES:\n"
            + compact(rows)
        ), ids


class Pool(list):
    def __init__(self, items, scores):
        super().__init__(items)
        self.scores = dict(zip(items, map(float, scores), strict=True))
        if len(self) != len(self.scores) or not all(map(math.isfinite, self.scores.values())):
            raise ValueError("Duplicate candidate or invalid original score")

    def score(self, item):
        return self.scores[item]

    def prefix(self, k):
        return Pool(self[:k], [self.score(item) for item in self[:k]])


def permute(pool, key, mode):
    if mode == "reverse":
        return list(reversed(pool))
    result = list(pool)
    if mode != "original":
        Random(digest([key, int(mode)])).shuffle(result)
    return result


def parse_ranking(raw, ids, count, partial=False):
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", raw, flags=re.DOTALL | re.IGNORECASE)
    payload = json.loads(fenced[1] if fenced else raw)
    values = payload.get("ranking") if isinstance(payload, dict) else None
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError("ranking must be an array of IDs")
    valid = list(dict.fromkeys(v for v in values if v in ids))
    invalid = values != valid or len(valid) != count
    if invalid and (not partial or not valid):
        raise ValueError("ranking has incorrect count, unknown IDs or duplicates")
    parsed = [ids[v] for v in valid[:count]]
    full = parsed + [item for item in ids.values() if item not in parsed]
    return full, parsed, bool(fenced or invalid)


def normalize(values, method):
    values = np.asarray(values, dtype=float)
    if method == "rank":
        values = rankdata(values, method="average")
    spread = np.ptp(values)
    return (values - values.min()) / spread if spread else np.full(len(values), 0.5)


def rerank(pool, scores, alpha=1, method="minmax"):
    if alpha == 0 or any(item not in scores or not math.isfinite(scores[item]) for item in pool):
        return list(pool)
    original = [pool.score(item) for item in pool]
    llm = [scores[item] for item in pool]
    if method.startswith("rrf"):
        constant = int(method.partition("-")[2] or 60)
        fused = (1 - alpha) / (constant + rankdata(-np.asarray(original))) + (
            alpha / (constant + rankdata(-np.asarray(llm)))
        )
    else:
        fused = (1 - alpha) * normalize(original, method) + alpha * normalize(llm, method)
    return [pool[i] for i in sorted(range(len(pool)), key=lambda i: (-fused[i], i, pool[i]))]


class Cache:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        if self.db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Corrupt Stage 6 checkpoint database: {path}")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS outputs "
            "(key TEXT PRIMARY KEY, payload TEXT NOT NULL, checksum TEXT NOT NULL)"
        )
        self.hits = self.misses = self.corrupt = 0

    def get(self, key):
        row = self.db.execute(
            "SELECT payload, checksum FROM outputs WHERE key=?", (key,)
        ).fetchone()
        if row:
            try:
                result = json.loads(row[0])
                if isinstance(result, dict) and digest(result) == row[1]:
                    self.hits += 1
                    return result
            except (ValueError, TypeError):
                pass
            self.corrupt += 1
        self.misses += 1
        return None

    def save(self, entries):
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO outputs VALUES (?,?,?)",
                ((key, compact(value), digest(value)) for key, value in entries),
            )

    def close(self):
        self.db.close()
