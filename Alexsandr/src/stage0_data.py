"""Dataset schema and adapters to the original teaching split."""

import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
STARTER = REPO / "shared/far-trans/starter.py"
TEACHER_LLM = REPO / "shared/far-trans-llm"

SCHEMAS = {
    "transactions": "customerID ISIN transactionID transactionType timestamp totalValue units channel marketID",
    "asset_information": "ISIN assetName assetShortName assetCategory assetSubCategory marketID sector industry timestamp",
    "customer_information": "customerID customerType riskLevel investmentCapacity lastQuestionnaireDate timestamp",
    "close_prices": "ISIN timestamp closePrice",
    "limit_prices": "ISIN minDate maxDate priceMinDate priceMaxDate profitability",
    "markets": "exchangeID marketID name description country tradingDays tradingHours marketClass",
}
DATES = {"timestamp", "lastQuestionnaireDate", "minDate", "maxDate"}
NUMBERS = {"totalValue", "units", "closePrice", "priceMinDate", "priceMaxDate", "profitability"}
INPUTS = ("transactions", "asset_information", "customer_information", "close_prices")


def load_module(name, path):
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
        return module
    finally:
        sys.dont_write_bytecode = previous


starter = load_module("far_trans_starter", STARTER)


def dataset_dir(explicit=None):
    configured = explicit or os.environ.get("FAR_TRANS_DATA_DIR")
    candidate = Path(configured).expanduser() if configured else REPO / "shared/data/FAR-Trans"
    path = (ROOT / candidate).resolve()
    missing = [name for name in INPUTS if not (path / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"{path}: missing CSVs for {missing}")
    return path


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_hashes(path, tables=INPUTS):
    return {f"{name}.csv": file_hash(path / f"{name}.csv") for name in tables}


def load_table(path, name):
    """Keep lexical values, including IDs and numeric spellings, for row audits."""
    import pandas as pd

    frame = pd.read_csv(
        path / f"{name}.csv", dtype="string[python]", keep_default_na=False, encoding="utf-8-sig"
    )
    if set(frame.columns) != set(SCHEMAS[name].split()) or (
        len(frame.columns) != len(SCHEMAS[name].split())
    ):
        raise ValueError(f"Unexpected columns in {name}: {list(frame.columns)}")
    return frame


def parse_date(series):
    import pandas as pd

    return pd.to_datetime(series.str.slice(0, 10), format="%Y-%m-%d", errors="coerce")


def retained_transactions(frame):
    """EDA version of starter's row policy, retaining all ISINs for dataset diagnostics."""
    import pandas as pd

    unique = frame.drop_duplicates()
    ids = pd.to_numeric(unique["transactionID"], errors="raise")
    dates = parse_date(unique["timestamp"])
    if ids.isna().any() or dates.isna().any() or (ids % 1 != 0).any():
        raise ValueError("Invalid transaction ID or timestamp in retained transaction data")
    return unique.loc[ids >= 0].assign(day=dates.loc[ids >= 0])


def historical_transactions(retained, cutoff, eligible):
    return retained.loc[(retained.day < cutoff) & retained.ISIN.isin(eligible)]


def load_split(path, cutoff, horizon, *, with_events=False):
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    for name in INPUTS:
        with (path / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        if sorted(header) != sorted(SCHEMAS[name].split()):
            raise ValueError(f"Unexpected columns in {name}: {header}")
    assets, profiles, history, truth, end, excluded = starter.load_data(path, cutoff, horizon)
    if any(row["timestamp"][:10] >= cutoff for row in (*assets.values(), *profiles.values())):
        raise ValueError("As-of metadata at or after cutoff")
    events = starter.scan_recent_events(path, cutoff, assets) if with_events else None
    if events is not None and any(
        day >= cutoff or isin not in assets
        for records in events.values()
        for day, isin, _ in records
    ):
        raise ValueError("Invalid historical event")
    return assets, profiles, history, truth, end, excluded, events


def load_frozen(path, data, hashes):
    protocol = read_json(path / "protocol.json")
    payload = {key: value for key, value in protocol.items() if key != "protocol_hash"}
    if digest(payload) != protocol["protocol_hash"] or protocol["source_sha256"] != hashes:
        raise ValueError(f"Frozen protocol or source data changed: {path}")
    users = starter.select_users(data[1], data[2], "warm", 0, path / "users.txt")
    expected_users = starter.select_users(data[1], data[2], "warm", len(users), None)
    labels = {uid: sorted(data[3].get(uid, ())) for uid in users}
    if (
        users != protocol["users"]
        or users != expected_users
        or digest(users) != protocol["users_sha256"]
        or sorted(data[0]) != protocol["eligible_assets"]
        or data[4] != protocol["end_exclusive"]
        or digest(labels) != protocol["ground_truth_sha256"]
        or read_json(path / "ground_truth.json") != labels
    ):
        raise ValueError(f"Frozen split does not match reconstructed data: {path}")
    return protocol


class AsOfTables:
    """Load Stage 0 tables once and derive splits with the starter row policy."""

    def __init__(self, path):
        from collections import Counter

        self.assets = load_table(path, "asset_information")
        self.profiles = load_table(path, "customer_information")
        self.prices = load_table(path, "close_prices")
        transactions = load_table(path, "transactions")
        self.events = retained_transactions(transactions)
        exact = int(transactions.duplicated().sum())
        reconstructed = len(transactions) - exact - len(self.events)
        self.excluded = dict(Counter({
            key: value for key, value in (("exact_duplicate_rows", exact),
                                          ("reconstructed_initial_position_rows", reconstructed))
            if value
        }))

    @staticmethod
    def latest(frame, key, cutoff):
        return (frame.loc[frame.timestamp.str.slice(0, 10).lt(cutoff)]
                .sort_values("timestamp", ascending=False, kind="stable")
                .drop_duplicates(key).set_index(key, drop=False).to_dict("index"))

    def split(self, cutoff, horizon, *, with_events=False):
        from collections import defaultdict

        import pandas as pd

        if horizon <= 0:
            raise ValueError("horizon must be positive")
        day = pd.Timestamp(cutoff)
        end = day + pd.Timedelta(days=horizon)
        priced = set(self.prices.loc[self.prices.timestamp.str.slice(0, 10).lt(cutoff)
                    & pd.to_numeric(self.prices.closePrice, errors="raise").gt(0), "ISIN"])
        assets = {k: v for k, v in self.latest(self.assets, "ISIN", cutoff).items() if k in priced}
        profiles = self.latest(self.profiles, "customerID", cutoff)
        history, truth = {}, {}
        past = historical_transactions(self.events, day, assets)
        buy = past.loc[past.transactionType.eq("Buy")]
        for (uid, isin), count in buy.groupby(["customerID", "ISIN"], sort=False).size().items():
            history.setdefault(uid, {})[isin] = int(count)
        labels = self.events.loc[self.events.day.ge(day) & self.events.day.lt(end)
                                 & self.events.transactionType.eq("Buy")
                                 & self.events.ISIN.isin(assets)]
        for uid, isin in labels[["customerID", "ISIN"]].itertuples(index=False, name=None):
            truth.setdefault(uid, set()).add(isin)
        events = None
        if with_events:
            events = defaultdict(list)
            for uid, isin, stamp, kind in past[
                ["customerID", "ISIN", "timestamp", "transactionType"]
            ].itertuples(index=False, name=None):
                events[uid].append((stamp[:10], isin, kind))
        return assets, profiles, history, truth, end.date().isoformat(), dict(self.excluded), events
