"""Strict ranking validation and diagnostics around the instructor's evaluator."""

from .stage0_data import starter

KS = (10, 20, 50, 100)


def evaluate(predictions, users, eligible, history, truth, candidates=None):
    import pandas as pd

    if len(set(users)) != len(users) or not users:
        raise ValueError("Evaluation users must be unique and nonempty")
    if set(predictions) != set(users) or candidates is not None and set(candidates) != set(users):
        raise ValueError("Rankings must cover exactly the evaluation cohort")
    allowed = set(eligible)
    records = []
    for uid in users:
        ranking = predictions[uid]
        starter.validate_ranking(ranking, allowed)
        candidate = candidates[uid] if candidates is not None else ranking
        if (
            not isinstance(candidate, list)
            or not set(ranking) <= set(candidate)
            or len(set(candidate)) != len(candidate)
            or not set(candidate) <= allowed
        ):
            raise ValueError(f"{uid}: invalid ordered candidate pool")
        relevant = set(truth.get(uid, ()))
        if not relevant <= allowed:
            raise ValueError(f"{uid}: ground truth includes an ineligible asset")
        hits = [rank for rank, isin in enumerate(ranking, 1) if isin in relevant]
        repeated = len(relevant.intersection(history.get(uid, {})))
        row = {
            "user_id": uid,
            "relevant_count": len(relevant),
            "active": bool(relevant),
            "ndcg_at_10": starter.ndcg10(ranking, relevant),
            "hits_at_10": len(hits),
            "recall_at_10": len(hits) / len(relevant) if relevant else 0.0,
            "hit_rate_at_10": float(bool(hits)),
            "mrr_at_10": 1 / hits[0] if hits else 0.0,
            "repeated_relevant": repeated,
            "new_relevant": len(relevant) - repeated,
        }
        for k in KS:
            if len(candidate) < min(k, len(allowed)):
                recall = None
            else:
                recall = (
                    len(relevant.intersection(candidate[:k])) / len(relevant) if relevant else 0.0
                )
            row[f"candidate_recall_at_{k}"] = recall
        records.append(row)
    summary = starter.aggregate(records)
    frame = pd.DataFrame(records)
    extra = ["recall_at_10", "hit_rate_at_10", "mrr_at_10"]
    extra.extend(f"candidate_recall_at_{k}" for k in KS)
    for key in extra:
        for suffix, sample in (("", frame), ("_nonempty", frame[frame.active])):
            summary[key + suffix] = (
                float(sample[key].mean()) if len(sample) and (sample[key].notna().all()) else None
            )
    return frame, summary


def from_rank_rows(frame):
    import pandas as pd

    if not {"user_id", "rank", "ISIN"} <= set(frame.columns):
        raise ValueError("Expected user_id, rank, ISIN")
    result = {}
    for uid, group in frame.groupby("user_id", dropna=False, sort=False):
        if (
            not isinstance(uid, str)
            or not uid
            or not pd.api.types.is_integer_dtype(group["rank"])
            or group["rank"].isna().any()
            or sorted(group["rank"]) != list(range(1, 11))
        ):
            raise ValueError(f"Invalid rank sequence for {uid!r}")
        result[uid] = group.sort_values("rank")["ISIN"].tolist()
    return result
