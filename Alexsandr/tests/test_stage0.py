import csv
import math
from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest

from src.stage0_data import SCHEMAS, digest, load_frozen, load_split, source_hashes, starter
from src.stage0_eval import evaluate, from_rank_rows

ASSETS = [f"A{i:02}" for i in range(12)]
CUTOFF = "2021-06-01"


@pytest.mark.parametrize(
    ("truth", "expected", "recall", "mrr"),
    [
        ({"A00"}, 1, 1, 1),
        ({"A02"}, 0.5, 1, 1 / 3),
        (
            {"A01", "A02", "A10"},
            (1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3) + 0.5),
            2 / 3,
            0.5,
        ),
        ({"A10"}, 0, 0, 0),
        (set(), 0, 0, 0),
    ],
)
def test_metrics(truth, expected, recall, mrr):
    rows, summary = evaluate(
        {"001": ASSETS[:10]}, ["001"], ASSETS, {"001": {"A02": 2}}, {"001": truth}, {"001": ASSETS}
    )
    row = rows.iloc[0]
    assert row.ndcg_at_10 == pytest.approx(expected)
    assert row.ndcg_at_10 == starter.ndcg10(ASSETS[:10], truth)
    assert row.recall_at_10 == recall
    assert row.mrr_at_10 == mrr
    assert row.hit_rate_at_10 == float(recall > 0)
    assert row.repeated_relevant == int("A02" in truth)
    assert row.new_relevant + row.repeated_relevant == len(truth)
    assert row.candidate_recall_at_50 == float(bool(truth))
    assert summary["ndcg_at_10_nonempty"] == (row.ndcg_at_10 if truth else None)


@pytest.mark.parametrize("failure", ["missing", "unknown", "duplicate", "ineligible", "short"])
def test_invalid_predictions_fail(failure):
    ranking = ASSETS[:10]
    predictions = {"001": ranking}
    if failure == "missing":
        predictions.clear()
    if failure == "unknown":
        predictions["002"] = ranking
    if failure in ("duplicate", "ineligible"):
        ranking[0] = ranking[1] if failure == "duplicate" else "other"
    if failure == "short":
        ranking.pop()
    with pytest.raises(ValueError):
        evaluate(predictions, ["001"], ASSETS, {}, {})


def test_rank_rows():
    rows = pd.DataFrame({"user_id": "001", "rank": range(1, 11), "ISIN": ASSETS[:10]})
    assert from_rank_rows(rows.iloc[::-1]) == {"001": ASSETS[:10]}
    for ranks in ([1] * 10, range(2, 12), [float(r) for r in range(1, 11)]):
        with pytest.raises(ValueError):
            from_rank_rows(rows.assign(rank=ranks))


def write_table(directory, name, rows):
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, SCHEMAS[name].split())
        writer.writeheader()
        writer.writerows(rows)


def event(uid, isin, day, tid, kind="Buy"):
    return {
        "customerID": uid,
        "ISIN": isin,
        "timestamp": day,
        "transactionID": tid,
        "transactionType": kind,
    }


def test_temporal_integration_and_frozen_users(tmp_path):
    write_table(
        tmp_path,
        "asset_information",
        [{"ISIN": isin, "timestamp": "2021-01-01", "assetCategory": "Stock"} for isin in ASSETS]
        + [{"ISIN": "A00", "timestamp": CUTOFF, "assetCategory": "Future"}],
    )
    write_table(
        tmp_path,
        "close_prices",
        [{"ISIN": isin, "timestamp": "2021-01-01", "closePrice": 1} for isin in ASSETS[:-1]]
        + [{"ISIN": ASSETS[-1], "timestamp": CUTOFF, "closePrice": 1}],
    )
    write_table(
        tmp_path,
        "customer_information",
        [{"customerID": uid, "timestamp": "2021-01-01"} for uid in ("003", "002", "001")]
        + [{"customerID": "004", "timestamp": CUTOFF}],
    )
    past = event("001", "A00", "2021-05-31", 1)
    initial = [
        past,
        past,
        event("001", "A00", "2021-05-30", 2),
        event("002", "A07", "2021-05-29", 3),
        event("001", "A01", "2021-05-31", 4, "Sell"),
        event("003", "A06", "2021-05-31", -1),
    ]
    future = [
        event("001", "A00", CUTOFF, 5),
        event("001", "A02", "2021-06-30", 6),
        event("001", "A03", "2021-07-01", 7),
        event("001", ASSETS[-1], CUTOFF, 8),
        event("003", "A04", CUTOFF, 9),
        event("001", "A05", CUTOFF, 10, "Sell"),
    ]
    write_table(tmp_path, "transactions", initial)
    without_future = load_split(tmp_path, CUTOFF, 30, with_events=True)
    write_table(tmp_path, "transactions", initial + future)
    full = load_split(tmp_path, CUTOFF, 30, with_events=True)
    assets, profiles, history, truth, end, excluded, events = full
    assert full[:3] == without_future[:3]
    assert events == without_future[-1]
    assert end == "2021-07-01"
    assert assets["A00"]["assetCategory"] == "Stock"
    assert ASSETS[-1] not in assets and "004" not in profiles
    assert history["001"] == {"A00": 2}
    assert truth["001"] == {"A00", "A02"}
    assert excluded == {"exact_duplicate_rows": 1, "reconstructed_initial_position_rows": 1}
    users = starter.select_users(profiles, history, "warm", 2, None)
    assert users == starter.select_users(
        dict(reversed(list(profiles.items()))), history, "warm", 2, None
    )
    assert set(users) == {"001", "002"}
    features = {i: starter.tokens(asset) for i, asset in assets.items()}
    pop = starter.popularity_scores(history, assets)
    contexts, predictions = starter.contexts_for(
        users, assets, profiles, history, features, pop, CUTOFF, 50, False
    )
    assert "truth" not in contexts["001"]
    assert pop["A02"] == 0
    recent = starter.recency_rankings(contexts, pop, events)
    assert recent["001"]["latest_buy"][0] == "A00"
    predictions = {uid: prediction["cbf"] for uid, prediction in predictions.items()}
    per_user, metrics = evaluate(predictions, users, assets, history, truth)
    assert metrics["nonempty_truth_users"] == 1
    assert per_user.set_index("user_id").loc["002", "ndcg_at_10"] == 0
    hashes = source_hashes(tmp_path)
    frozen = {
        "users": users,
        "users_sha256": digest(users),
        "source_sha256": hashes,
        "eligible_assets": sorted(assets),
        "end_exclusive": end,
        "ground_truth_sha256": digest({uid: sorted(truth.get(uid, ())) for uid in users}),
    }
    frozen["protocol_hash"] = digest(frozen)
    starter.json_file(tmp_path / "protocol.json", frozen)
    starter.json_file(tmp_path / "ground_truth.json", {uid: sorted(truth.get(uid, ())) for uid in users})
    users_file = tmp_path / "users.txt"
    users_file.write_text("\n".join(users), encoding="utf-8")
    assert load_frozen(tmp_path, full, hashes) == frozen
    users_file.write_text("\n".join(reversed(users)), encoding="utf-8")
    with pytest.raises(ValueError):
        load_frozen(tmp_path, full, hashes)


def test_configured_temporal_windows():
    import json
    from datetime import date, timedelta

    config = json.loads((Path(__file__).parents[1] / "configs/stage0.json").read_text())
    slices = config["future_slices"]
    spans = slices["train"] + [
        slices["validation"],
        {"cutoff": config["cutoff"], "end_exclusive": "2021-07-01"},
        slices["development_holdout"],
    ]
    for span in spans:
        assert date.fromisoformat(span["end_exclusive"]) - date.fromisoformat(
            span["cutoff"]
        ) == timedelta(days=slices["horizon_days"])
    assert all(a["end_exclusive"] <= b["cutoff"] for a, b in pairwise(spans))
