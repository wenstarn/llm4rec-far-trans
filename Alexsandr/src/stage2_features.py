"""Produce aligned CF features for requested pairs at a single verified cutoff."""

import numpy as np
import pandas as pd

from .stage2_models import associations, cosine, rank, transition_profile

FEATURES = {
    "ALS": ("raw", "rank", "user_norm", "item_norm", "supported"),
    "Item2Item": (
        "sum_cosine",
        "max_cosine",
        "time_similarity",
        "recent_similarity",
        "positive_neighbors",
        "max_cooccurrence",
        "rank",
    ),
    "Association": (
        "max_confidence",
        "sum_confidence",
        "max_lift",
        "shrunk_lift",
        "association_support",
        "rank",
    ),
    "Sequential": (
        "recent_probability",
        "max_probability",
        "transition_support",
        "time_transition",
        "rank",
    ),
    "EASE": ("raw", "rank", "time_score", "supported"),
}


def model_pair_features(data, models, pairs, *, cutoff, top_k=50):
    """Use models from stage2.load_model to enforce dataset and mapping provenance."""
    if cutoff != data.cutoff:
        raise ValueError("Feature cutoff differs from interaction snapshot")
    users = list(dict.fromkeys(user for user, _ in pairs))
    user_pos = {user: pos for pos, user in enumerate(users)}
    item_pos = {item: pos for pos, item in enumerate(data.items)}
    cols = np.asarray([item_pos[item] for _, item in pairs], dtype=int)
    rows = np.asarray([user_pos[user] for user, _ in pairs], dtype=int)
    mapped = data.rows_for([user for user, _ in pairs])
    known = mapped < len(data.users)
    binary = data.matrix("binary")
    user_support = np.r_[np.diff(binary.indptr), 0][mapped]
    result = pd.DataFrame(
        {
            "user_id": [u for u, _ in pairs],
            "ISIN": [i for _, i in pairs],
            "item_buyers": data.pop[cols],
            "user_items": user_support,
            "models_in_top_k": np.zeros(len(cols), dtype=int),
            "models_with_support": np.zeros(len(cols), dtype=int),
        }
    )
    if not len(cols):
        return result
    for name, model in models.items():
        raw, support = model.score(data, users)
        ordered = rank(raw, support, data.pop, len(data.items))
        inverse = np.empty_like(ordered)
        np.put_along_axis(inverse, ordered, np.arange(1, len(data.items) + 1)[None, :], axis=1)
        pair_rank = inverse[rows, cols]
        has_score = support[rows, cols]
        result[f"{name}_raw"] = raw[rows, cols]
        result[f"{name}_rank"] = pair_rank
        result[f"{name}_supported"] = has_score
        result[f"{name}_missing"] = ~has_score
        result["models_in_top_k"] += pair_rank <= top_k
        result["models_with_support"] += has_score
        if "user_factors" in model.arrays:
            score = np.linalg.norm(model.arrays["user_factors"], axis=1)
            result[f"{name}_user_norm"] = np.r_[score, 0][mapped]
            result[f"{name}_item_norm"] = np.linalg.norm(model.arrays["item_factors"][cols], axis=1)
        elif name.startswith(("E09", "E10")):
            weights = model.arrays["weights"]
            original = data.matrix(
                model.config.get("profile_kind", model.config["kind"]), model.config.get("tau", 60)
            )
            time = data.matrix("time", model.config.get("tau", 60))
            time_sim = cosine(
                time,
                data.co,
                model.config.get("shrinkage", 0),
                model.config.get("min_support", 1),
                model.config.get("neighbors"),
            )
            details = []
            for row, col, seen in zip(mapped, cols, known, strict=True):
                if not seen:
                    details.append((0.0, 0.0, 0.0, 0.0, 0, 0.0))
                    continue
                hist, recent = original.getrow(row), time.getrow(row)
                sim = weights[hist.indices, col]
                weighted = hist.data * sim
                details.append(
                    (
                        weighted.sum(),
                        weighted.max(initial=0),
                        hist.data @ time_sim[hist.indices, col],
                        recent.data @ weights[recent.indices, col],
                        (sim > 0).sum(),
                        data.co[hist.indices[sim > 0], col].max(initial=0),
                    )
                )
            for key, values in zip(FEATURES["Item2Item"][:-1], np.asarray(details).T, strict=True):
                result[f"{name}_{key}"] = values
        elif name.startswith("E11"):
            co, n = data.co, len(data.users)
            confidence = associations(co, n, "confidence")
            lift = associations(co, n, "lift")
            shrunk = associations(co, n, "shrunk_lift", m=model.config.get("m", 20))
            details = []
            for row, col, seen in zip(mapped, cols, known, strict=True):
                h = binary.getrow(row).indices if seen else np.array([], dtype=int)
                values = confidence[h, col]
                details.append(
                    (
                        values.max(initial=0),
                        values.sum(),
                        lift[h, col].max(initial=0),
                        shrunk[h, col].sum(),
                        co[h[values > 0], col].max(initial=0),
                    )
                )
            for key, values in zip(
                FEATURES["Association"][:-1], np.asarray(details).T, strict=True
            ):
                result[f"{name}_{key}"] = values
        elif name.startswith("E12"):
            recent = transition_profile(data, 1)
            decay = data.matrix("time", 60)
            weights = model.arrays["weights"]
            counts = model.arrays["counts"]
            details = []
            for row, col, seen in zip(mapped, cols, known, strict=True):
                if not seen:
                    details.append((0.0, 0.0, 0.0, 0.0))
                    continue
                h = recent.getrow(row).indices
                time = decay.getrow(row)
                values = weights[h, col]
                details.append(
                    (
                        values.mean(),
                        values.max(initial=0),
                        counts[h, col].sum(),
                        time.data @ weights[time.indices, col],
                    )
                )
            for key, values in zip(FEATURES["Sequential"][:-1], np.asarray(details).T, strict=True):
                result[f"{name}_{key}"] = values
    return result
