"""V0 evaluation on one ordered HW3 cohort. All recall averages weight users equally."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "far-trans"))
import starter


def mean_defined(values):
    observed = [value for value in values if value is not None]
    return sum(observed) / len(observed) if observed else None


def summarize(rows, rankings, asset_count, cohort_users, method):
    nonempty = [row for row in rows if row["relevant_count"]]
    recommended = {isin for row in rows for isin in rankings[row["user_id"]]}
    return {
        "cohort_users": cohort_users,
        "method": method,
        **starter.aggregate(rows),
        "recall_at_10": mean_defined(row["recall_at_10"] for row in rows),
        "recall_at_10_nonempty": mean_defined(row["recall_at_10"] for row in nonempty),
        "repeat_truth_users": sum(row["repeat_count"] > 0 for row in rows),
        "repeat_recall_at_10": mean_defined(row["repeat_recall_at_10"] for row in rows),
        "novel_truth_users": sum(row["novel_count"] > 0 for row in rows),
        "novel_recall_at_10": mean_defined(row["novel_recall_at_10"] for row in rows),
        "catalog_recommended": len(recommended),
        "catalog_coverage": len(recommended) / asset_count,
        "boundary_tie_frequency": mean_defined(row["boundary_tie"] for row in rows),
    }


def analyze(users, assets, history, truth, rankings, boundary_ties):
    """Evaluate validated Top-10s. Empty truth contributes zero to all-user means.

    Repeat and novel recall condition on at least one eligible target of that
    type. A method can supply a flag per user for an exact primary-score tie
    between ranks 10 and 11. None means this statistic is unavailable.
    """
    roster, eligible = set(users), set(assets)
    if len(roster) != len(users) or len(eligible) != len(assets) or len(eligible) < 10:
        raise ValueError("Invalid user roster or eligible universe")
    past = {uid: set(history[uid]) for uid in users}
    if any(not bought or not bought <= eligible for bought in past.values()):
        raise ValueError("Expected warm users with eligible historical buys")
    targets = {uid: eligible.intersection(truth.get(uid, ())) for uid in users}
    short = [uid for uid in users if 1 <= len(past[uid]) <= 3]
    short_set = set(short)
    tables, short_tables, records = [], [], []
    ndcg = {}
    for method, by_user in rankings.items():
        if set(by_user) != roster:
            raise ValueError(f"{method}: rankings differ from roster")
        flags = boundary_ties.get(method)
        if flags is not None and set(flags) != roster:
            raise ValueError(f"{method}: boundary-tie keys differ from roster")
        rows = []
        for uid in users:
            ranking = starter.validate_ranking(by_user[uid], eligible)
            relevant = targets[uid]
            repeat = relevant & past[uid]
            novel = relevant - repeat
            hits = relevant.intersection(ranking)
            repeat_hits, novel_hits = len(hits & repeat), len(hits & novel)
            rows.append({
                "cohort_users": len(users), "method": method, "user_id": uid,
                "history_size": len(past[uid]), "relevant_count": len(relevant),
                "repeat_count": len(repeat), "novel_count": len(novel),
                "hits": len(hits), "repeat_hits": repeat_hits, "novel_hits": novel_hits,
                "ndcg_at_10": starter.ndcg10(ranking, relevant),
                "recall_at_10": len(hits) / len(relevant) if relevant else 0.0,
                "repeat_recall_at_10": repeat_hits / len(repeat) if repeat else None,
                "novel_recall_at_10": novel_hits / len(novel) if novel else None,
                "boundary_tie": bool(flags[uid]) if flags is not None else None,
            })
        records.extend(rows)
        ndcg[method] = {row["user_id"]: row["ndcg_at_10"] for row in rows}
        tables.append(summarize(rows, by_user, len(assets), len(users), method))
        short_rows = [row for row in rows if row["user_id"] in short_set]
        short_tables.append(summarize(short_rows, by_user, len(assets), len(users), method))

    paired = {}
    groups = {"all": users, "short_history": short,
              "short_history_nonempty": [uid for uid in short if targets[uid]]}
    for name, group in groups.items():
        deltas = [ndcg["qwen3"][uid] - ndcg["one_hot"][uid] for uid in group]
        paired[name] = {
            "users": len(deltas), "wins": sum(d > 0 for d in deltas),
            "losses": sum(d < 0 for d in deltas), "ties": sum(d == 0 for d in deltas),
            "mean_paired_difference": mean_defined(deltas),
        }
    return tables, short_tables, records, paired
