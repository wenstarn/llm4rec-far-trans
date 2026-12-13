"""Reproduce the dataset audit and cutoff-aware descriptive analysis."""

import numpy as np
import pandas as pd

from .stage0_data import (
    DATES,
    NUMBERS,
    ROOT,
    SCHEMAS,
    historical_transactions,
    load_table,
    parse_date,
    retained_transactions,
    starter,
)

USER = "customerID"
ASSET = "ISIN"
PAIR = [USER, ASSET]
KEYS = {
    "transactions": ["transactionID"],
    "asset_information": [ASSET, "timestamp"],
    "customer_information": [USER, "timestamp"],
    "close_prices": [ASSET, "timestamp"],
    "limit_prices": [ASSET],
    "markets": ["marketID"],
}


def describe(series):
    numbers = series.dropna()
    return {
        "n": len(numbers),
        "mean": numbers.mean(),
        "median": numbers.median(),
        **{f"p{q:02}": numbers.quantile(q / 100) for q in (0, 10, 25, 75, 90, 95, 99, 100)},
    }


def missing(series):
    return series.str.strip().str.lower().isin(["", "not_available", "nan", "nat", "null"])


def inventory(path, tables, out):
    files, fields = [], []
    for file in sorted(path.iterdir()):
        if not file.is_file():
            continue
        name = file.stem
        row = {
            "file": file.name,
            "bytes": file.stat().st_size,
            "format": "CSV" if name in tables else "text",
        }
        if name in tables:
            frame = tables[name]
            row.update(
                rows=len(frame),
                exact_duplicates=int(frame.duplicated().sum()),
                rows_beyond_first_on_key=int(frame.duplicated(KEYS[name]).sum()),
                key=" + ".join(KEYS[name]),
            )
            for col in frame:
                values = frame[col]
                absent = missing(values)
                is_date = col in DATES
                is_numeric = col in NUMBERS or col == "transactionID"
                converted = (
                    parse_date(values)
                    if is_date
                    else pd.to_numeric(values, errors="coerce")
                    if is_numeric
                    else values
                )
                fields.append(
                    {
                        "table": name,
                        "field": col,
                        "storage_dtype": str(values.dtype),
                        "logical_type": (
                            "date"
                            if is_date
                            else "integer"
                            if col == "transactionID"
                            else "numeric"
                            if is_numeric
                            else "string"
                        ),
                        "present": int((~absent).sum()),
                        "missing": int(absent.sum()),
                        "missing_fraction": float(absent.mean()),
                        "unique_present": values[~absent].nunique(),
                        "invalid": int((converted.isna() & ~absent).sum())
                        if is_date or is_numeric
                        else 0,
                        "date_min": str(converted.min().date())
                        if is_date and converted.notna().any()
                        else "",
                        "date_max": str(converted.max().date())
                        if is_date and converted.notna().any()
                        else "",
                    }
                )
        else:
            row["lines"] = len(file.read_text(encoding="utf-8-sig").splitlines())
        files.append(row)
    pd.DataFrame(files).to_csv(out / "files.csv", index=False)
    pd.DataFrame(fields).to_csv(out / "fields.csv", index=False)


def activity(events, users, cutoff):
    groups = events.groupby(USER)
    dates = groups.day.agg(["min", "max"]).reindex(users)
    buys = events[events.transactionType.eq("Buy")].groupby(USER)
    counts = groups.size().reindex(users, fill_value=0)
    return pd.DataFrame(
        {
            "transactions": counts,
            "buys": buys.size().reindex(users, fill_value=0),
            "sells": events[events.transactionType.eq("Sell")]
            .groupby(USER)
            .size()
            .reindex(users, fill_value=0),
            "distinct_buys": buys.ISIN.nunique().reindex(users, fill_value=0),
            "history_days": (dates["max"] - dates["min"]).dt.days,
            "days_since_buy": (cutoff - buys.day.max().reindex(users)).dt.days,
            "days_since_event": (cutoff - dates["max"]).dt.days,
        }
    )


def repeat_history(events):
    buys = events[events.transactionType.eq("Buy")].sort_values("day", kind="stable").copy()
    sells = events[events.transactionType.eq("Sell")][PAIR + ["day"]].sort_values("day")
    buys["previous_buy"] = buys.groupby(PAIR).day.shift()
    buys["same_asset_gap_days"] = (buys.day - buys.previous_buy).dt.days
    buys["previous_any_buy_gap_days"] = buys.groupby(USER).day.diff().dt.days
    repeat = buys[buys.previous_buy.notna()]
    prior = pd.merge_asof(
        repeat,
        sells.rename(columns={"day": "previous_sell"}),
        by=PAIR,
        left_on="day",
        right_on="previous_sell",
        allow_exact_matches=False,
    )
    strict_sell = prior.previous_sell.gt(prior.previous_buy)
    return buys, {
        "buy_events": len(buys),
        "repeat_buys": len(repeat),
        "new_buys": len(buys) - len(repeat),
        "repeat_buy_fraction": len(repeat) / len(buys),
        "same_day_repeat_buys": int(repeat.same_asset_gap_days.eq(0).sum()),
        "repeat_buys_with_sell_strictly_between_dates": int(strict_sell.sum()),
        "fraction_of_repeats_with_intervening_sell": float(strict_sell.mean()),
    }


def future_coverage(history, labels):
    recent = (
        history.groupby(PAIR, as_index=False)
        .day.max()
        .sort_values([USER, "day", ASSET], ascending=[True, False, True])
    )
    recent["past_rank"] = recent.groupby(USER).cumcount() + 1
    future = labels.merge(recent[PAIR + ["past_rank"]], on=PAIR, how="left", validate="many_to_one")
    rows = []
    for unit, values in (
        ("buy_events", future),
        ("distinct_user_isin", future.drop_duplicates(PAIR)),
    ):
        hits = {"any_past_buy": values.past_rank.notna()}
        hits.update({f"latest_{k}": values.past_rank.le(k) for k in (1, 3, 5, 10)})
        for key, matched in hits.items():
            rows.append(
                {
                    "unit": unit,
                    "evidence": key,
                    "numerator": int(matched.sum()),
                    "denominator": len(values),
                    "fraction": float(matched.mean()),
                }
            )
    return pd.DataFrame(rows)


def popularity(history, assets, cutoff, out):
    global_count = history.groupby(ASSET).size().reindex(assets, fill_value=0)
    buyers = history.groupby(ASSET).customerID.nunique().reindex(assets, fill_value=0)
    popularity = pd.DataFrame({"buy_events": global_count, "distinct_buyers": buyers})
    row_stats = []
    ranks = {"all_history": starter.order(global_count.to_dict())}
    for days in (7, 14, 30, 60, 90, 180):
        for offset in (0, days):
            end = cutoff - pd.Timedelta(days=offset)
            sample = history[history.day.ge(end - pd.Timedelta(days=days)) & history.day.lt(end)]
            tag = f"last_{days}d" if not offset else f"previous_{days}d"
            counts = sample.groupby(ASSET).size().reindex(assets, fill_value=0)
            popularity[tag] = counts
            popularity[tag + "_buyers"] = (
                sample.groupby(ASSET).customerID.nunique().reindex(assets, fill_value=0)
            )
            ranks[tag] = starter.order(counts[counts.gt(0)].to_dict())
            if offset:
                continue
            for k in (10, 50, 100):
                current = set(ranks[tag][:k])
                overall = set(ranks["all_history"][:k])
                row_stats.append(
                    {
                        "days": days,
                        "k": k,
                        "vs_global_overlap": len(current & overall),
                        "vs_global_jaccard": len(current & overall) / len(current | overall),
                        "recent_buys": int(counts.sum()),
                    }
                )
    for row in row_stats:
        days, k = row["days"], row["k"]
        current, previous = (set(ranks[f"{tag}_{days}d"][:k]) for tag in ("last", "previous"))
        row["adjacent_overlap"] = len(current & previous)
        row["adjacent_jaccard"] = (
            len(current & previous) / len(current | previous) if (current | previous) else None
        )
    popularity.to_csv(out / "asset_popularity.csv", index_label=ASSET)
    pd.DataFrame(row_stats).to_csv(out / "popularity_stability.csv", index=False)
    history.groupby([history.day.dt.to_period("M"), ASSET]).size().rename("buys").to_csv(
        out / "monthly_popularity.csv"
    )
    concentration = [
        {
            "k": k,
            "buy_fraction": global_count.nlargest(k).sum() / len(history),
            "buy_events": int(global_count.nlargest(k).sum()),
            "all_buys": len(history),
        }
        for k in (1, 5, 10, 20, 50, 100)
    ]
    pd.DataFrame(concentration).to_csv(out / "popularity_concentration.csv", index=False)
    return popularity, concentration


def price_audit(prices, assets, cutoff, out):
    prices = prices.assign(
        day=parse_date(prices.timestamp), close=pd.to_numeric(prices.closePrice, errors="coerce")
    )
    valid = prices.day.notna() & np.isfinite(prices.close) & prices.close.gt(0)
    known = prices[valid].drop_duplicates([ASSET, "day"])
    details = known.groupby(ASSET).day.agg(["min", "max", "count"])
    weekdays = np.is_busday(known.day.to_numpy(dtype="datetime64[D]"))
    details["unobserved_weekdays_between_min_max"] = np.busday_count(
        details["min"].to_numpy(dtype="datetime64[D]"),
        details["max"].to_numpy(dtype="datetime64[D]") + np.timedelta64(1, "D"),
    ) - known[weekdays].groupby(ASSET).size().reindex(details.index, fill_value=0)
    past = known[known.day.lt(cutoff)].groupby(ASSET).day.agg(["max", "count"])
    details["positive_observations_before_cutoff"] = past["count"].reindex(
        details.index, fill_value=0
    )
    details["days_since_last_positive_price"] = (cutoff - past["max"]).dt.days
    details.to_csv(out / "price_series.csv")
    return {
        "assets_with_positive_price": len(known.ISIN.unique()),
        "assets_with_positive_price_before_cutoff": len(past),
        "eligible_with_at_least_two_past_prices": int(past["count"].reindex(assets).ge(2).sum()),
        "eligible_with_at_least_30_past_prices": int(past["count"].reindex(assets).ge(30).sum()),
        "duplicate_isin_day_rows": int(prices.duplicated([ASSET, "timestamp"]).sum()),
        "conflicting_positive_price_keys": int(
            prices[valid].groupby([ASSET, "day"]).close.nunique().gt(1).sum()
        ),
        "nonpositive": int(prices.close.le(0).sum()),
        "invalid_or_nonfinite": int((~np.isfinite(prices.close)).sum()),
        "missing_or_invalid_dates": int(prices.day.isna().sum()),
        "unobserved_weekdays": int(details.unobserved_weekdays_between_min_max.sum()),
        "minimum_positive_price": float(known.close.min()),
        "maximum_positive_price": float(known.close.max()),
    }


def relationship_audit(tables, raw):
    assets = set(tables["asset_information"].ISIN)
    prices = set(tables["close_prices"].ISIN)
    limits = set(tables["limit_prices"].ISIN)
    customers = set(tables["customer_information"].customerID)
    markets = set(tables["markets"].marketID)
    return {
        "rows": len(raw),
        "transaction_users": raw.customerID.nunique(),
        "transaction_assets": raw.ISIN.nunique(),
        "metadata_assets": len(assets),
        "profile_users": len(customers),
        "exact_duplicates": int(raw.duplicated().sum()),
        "distinct_transaction_id": raw.transactionID.nunique(),
        "reused_transaction_id_rows": int(raw.duplicated("transactionID").sum()),
        "negative_transaction_id": int(
            pd.to_numeric(raw.transactionID, errors="coerce").lt(0).sum()
        ),
        "unknown_asset_rows": int((~raw.ISIN.isin(assets)).sum()),
        "unknown_profile_rows": int((~raw.customerID.isin(customers)).sum()),
        "unknown_market_rows": int((~raw.marketID.isin(markets)).sum()),
        "assets_without_market_metadata": len(set(tables["asset_information"].marketID) - markets),
        "assets_without_close_prices": len(assets - prices),
        "prices_without_metadata": len(prices - assets),
        "assets_without_limit_prices": len(assets - limits),
        "limit_prices_without_metadata": len(limits - assets),
        "price_assets_without_limits": len(prices - limits),
        "limit_assets_without_prices": len(limits - prices),
        "transaction_type_counts": {
            str(k): int(v) for k, v in raw.transactionType.value_counts().items()
        },
    }


def plot(out, activity_frame, repeats, coverage, popularity_frame, prices):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for label, series, ax in (
        ("Development: historical buys per user", activity_frame.buys, axes[0, 0]),
        (
            "Full data: same-asset repeat gap (days)",
            repeats.same_asset_gap_days.dropna(),
            axes[0, 1],
        ),
    ):
        ax.hist(np.log10(1 + series.astype(float)), bins=36)
        ax.set(title=label, xlabel="log10(1 + value)", ylabel="Count")
    events = coverage[coverage.unit.eq("buy_events")]
    axes[1, 0].bar(events.evidence, events.fraction)
    axes[1, 0].set(
        title="Development: future buy coverage", ylabel="Share of eligible buy events", ylim=(0, 1)
    )
    axes[1, 0].tick_params(axis="x", labelrotation=20)
    for col in ("buy_events", "last_30d", "last_180d"):
        counts = popularity_frame[col].sort_values(ascending=False).to_numpy()
        axes[1, 1].plot(np.arange(len(counts)) + 1, counts.cumsum() / counts.sum(), label=col)
    axes[1, 1].set(
        xscale="log",
        title="Concentration of buys by asset",
        xlabel="Assets ranked within window",
        ylabel="Cumulative share of buys",
    )
    axes[1, 1].legend()
    fig.savefig(out / "activity_repeat_popularity.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.hist(prices["days_since_last_positive_price"].dropna(), bins=40)
    ax.set(title="Age of last positive price at cutoff", xlabel="Calendar days", ylabel="Assets")
    fig.savefig(out / "price_staleness.png", dpi=150)
    plt.close(fig)


def check_slices(slices, events, tables, out):
    assets = tables["asset_information"]
    profiles = tables["customer_information"]
    prices = tables["close_prices"]
    valid_prices = prices.loc[pd.to_numeric(prices.closePrice, errors="coerce").gt(0)]
    buys = events[events.transactionType.eq("Buy")]
    results = []
    for role, spans in (
        ("train", slices["train"]),
        ("validation", [slices["validation"]]),
        ("development_holdout", [slices["development_holdout"]]),
    ):
        for span in spans:
            day, end = pd.Timestamp(span["cutoff"]), pd.Timestamp(span["end_exclusive"])
            isin = set(assets.loc[assets.timestamp.lt(span["cutoff"]), ASSET]).intersection(
                valid_prices.loc[valid_prices.timestamp.lt(span["cutoff"]), ASSET]
            )
            known_users = set(profiles.loc[profiles.timestamp.lt(span["cutoff"]), USER])
            past = buys[buys.day.lt(day) & buys.ISIN.isin(isin)]
            warm = known_users.intersection(past.customerID)
            sample = starter.select_users(
                dict.fromkeys(warm), dict.fromkeys(warm, True), "warm", span.get("size", 0), None
            )
            if not sample or (span.get("size") and len(sample) != span["size"]):
                raise ValueError(f"{role}: insufficient warm users at {span['cutoff']}")
            if day < events.day.min() or end > events.day.max():
                raise ValueError(f"{role}: window outside the observed transaction period")
            results.append(
                {
                    "role": role,
                    "cutoff": span["cutoff"],
                    "end_exclusive": span["end_exclusive"],
                    "eligible_assets": len(isin),
                    "warm_users": len(warm),
                    "selected_users": len(sample),
                    "historical_buy_events": int(past.customerID.isin(sample).sum()),
                }
            )
    pd.DataFrame(results).to_csv(out / "future_slices.csv", index=False)


def run_eda(path, data, protocol, slices):
    out = ROOT / "artifacts/eda"
    out.mkdir(parents=True, exist_ok=True)
    tables = {name: load_table(path, name) for name in SCHEMAS}
    raw = tables["transactions"]
    inventory(path, tables, out)
    stats = {"raw": relationship_audit(tables, raw)}
    events = retained_transactions(raw)
    assets, profiles, history, truth = data[:4]
    eligible = sorted(assets)
    cutoff, end = pd.Timestamp(protocol["cutoff"]), pd.Timestamp(protocol["end_exclusive"])
    asof = historical_transactions(events, cutoff, eligible)
    dev = asof[asof.customerID.isin(protocol["users"])]
    full_users = sorted(set(tables["customer_information"].customerID) | set(events.customerID))
    dev_users = protocol["users"]
    label_events = events[
        events.day.ge(cutoff)
        & events.day.lt(end)
        & events.ISIN.isin(eligible)
        & events.customerID.isin(dev_users)
        & events.transactionType.eq("Buy")
    ]
    asof_counts = asof[asof.transactionType.eq("Buy")].groupby(PAIR).size().to_dict()
    label_pairs = set(label_events[PAIR].itertuples(index=False, name=None))
    if asof_counts != {(u, i): n for u, counts in history.items() for i, n in counts.items()} or (
        label_pairs != {(u, i) for u in dev_users for i in truth.get(u, ())}
    ):
        raise ValueError("EDA and starter disagree about historical buys or future labels")
    distributions = []
    for scope, sample, users, anchor in (
        ("full_retained", events, full_users, events.day.max() + pd.Timedelta(days=1)),
        ("all_asof_profiles", asof[asof.customerID.isin(profiles)], sorted(profiles), cutoff),
        ("development_history", dev, dev_users, cutoff),
    ):
        user_stats = activity(sample, users, anchor)
        buys, repeats = repeat_history(sample)
        stats[scope] = dict(
            repeats,
            users=len(users),
            events=len(sample),
            anchor=anchor.date().isoformat(),
            no_past_transactions=int(user_stats.transactions.eq(0).sum()),
            no_past_buys=int(user_stats.buys.eq(0).sum()),
            short_history_one_to_three_distinct_buys=int(
                user_stats.distinct_buys.between(1, 3).sum()
            ),
        )
        series = {
            **{col: user_stats[col] for col in user_stats},
            "same_asset_gap_days": buys.same_asset_gap_days,
            "previous_any_buy_gap_days": buys.previous_any_buy_gap_days,
        }
        distributions.extend(
            dict(scope=scope, metric=key, **describe(values)) for key, values in series.items()
        )
        if scope == "full_retained":
            full_buys = buys
        if scope == "development_history":
            dev_activity, dev_buys = user_stats, buys
    coverage = future_coverage(dev_buys, label_events)
    coverage.to_csv(out / "future_coverage.csv", index=False)
    past_buys = asof[asof.transactionType.eq("Buy")]
    popularity_frame, concentration = popularity(past_buys, eligible, cutoff, out)
    for key in ("buy_events", "distinct_buyers"):
        distributions.append(
            dict(scope="eligible_assets_asof", metric=key, **describe(popularity_frame[key]))
        )
    pairs = len(asof_counts)
    shape = (len(set(profiles) | set(past_buys.customerID)), len(eligible))
    stats["buy_matrix"] = {
        "users": shape[0],
        "assets": shape[1],
        "nonzero": pairs,
        "density": pairs / np.prod(shape),
        "sparsity": 1 - pairs / np.prod(shape),
        "repeat_buy_events": len(past_buys) - pairs,
        "dense_float32_bytes": int(np.prod(shape)) * 4,
        "csr_float32_int32_bytes": pairs * 8 + (shape[0] + 1) * 4,
        "eligible_assets_without_past_buys": int(popularity_frame.buy_events.eq(0).sum()),
        "transaction_buyers_without_asof_profile": len(set(past_buys.customerID) - set(profiles)),
    }
    stats["labels"] = {
        "active": len({u for u in dev_users if truth.get(u)}),
        "inactive": len(dev_users) - protocol["active_users"],
        "buy_events": len(label_events),
        "distinct_pairs": len(label_pairs),
    }
    stats["concentration"] = concentration
    stats["prices"] = price_audit(tables["close_prices"], eligible, cutoff, out)
    if stats["prices"]["assets_with_positive_price_before_cutoff"] < len(eligible):
        raise ValueError("EDA positive price coverage is smaller than the eligible universe")
    check_slices(slices, events, tables, out)
    versions, metadata = [], []
    for name, key, snapshot in (
        ("asset_information", ASSET, assets),
        ("customer_information", USER, profiles),
    ):
        frame = tables[name]
        group = frame.groupby(key).timestamp.nunique()
        asof_frame = pd.DataFrame(snapshot.values(), dtype="string")
        versions.append(
            {
                "table": name,
                "ids": len(group),
                "ids_multiple_dates": int(group.gt(1).sum()),
                "known_asof": len(snapshot),
            }
        )
        for col in asof_frame:
            absent = missing(asof_frame[col])
            metadata.append(
                {
                    "table": name,
                    "field": col,
                    "known_rows": len(asof_frame),
                    "present": int((~absent).sum()),
                    "missing_fraction": float(absent.mean()),
                    "unique_present": asof_frame.loc[~absent, col].nunique(),
                }
            )
        if name == "customer_information":
            date = parse_date(asof_frame.lastQuestionnaireDate)
            stats["profiles_asof"] = {
                "questionnaire_date_at_or_after_cutoff": int(date.ge(cutoff).sum()),
                "questionnaire_date_after_profile_timestamp": int(
                    date.gt(parse_date(asof_frame.timestamp)).sum()
                ),
                "placeholder_timestamp": int(
                    asof_frame.timestamp.str.startswith("2000-01-01").sum()
                ),
                "predicted_risk": int(asof_frame.riskLevel.str.startswith("Predicted_").sum()),
                "predicted_capacity": int(
                    asof_frame.investmentCapacity.str.startswith("Predicted_").sum()
                ),
            }
    pd.DataFrame(versions).to_csv(out / "metadata_versions.csv", index=False)
    pd.DataFrame(metadata).to_csv(out / "asof_metadata_fields.csv", index=False)
    pd.DataFrame(distributions).to_csv(out / "distributions.csv", index=False)
    starter.json_file(out / "summary.json", stats)
    plot(
        out,
        dev_activity,
        full_buys,
        coverage,
        popularity_frame,
        pd.read_csv(out / "price_series.csv"),
    )
    print(f"EDA written to {out}")
