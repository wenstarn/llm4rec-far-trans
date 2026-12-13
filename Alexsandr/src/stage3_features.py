"""Hybrid features for requested pairs without materializing a training dataset."""

import numpy as np
import pandas as pd

from .stage3_fusion import inverse
from .stage3_grid import config

DEFAULT_WEIGHTED = config("fixed_weighted", {"E06a": 0.8, "E07": 0.1, "E12": 0.1})
DEFAULT_RRF = config("fixed_rrf", {"E06a": 0.8, "E07": 0.1, "E12": 0.1}, "rrf", k=60)
DEFAULT_FALLBACK = config("fixed_fallback", {"E12": 1.0}, method="personalized", soft=0.20)


def hybrid_pair_features(
    fusion,
    pairs,
    *,
    cutoff,
    weighted_config=None,
    rrf_config=None,
    weight_origin=None,
    purpose="training",
    top_k=50,
):
    """Extract aligned features from an as-of Fusion snapshot in the input pair order."""
    features = fusion.features
    if cutoff != features.cutoff:
        raise ValueError("Feature cutoff differs from the score snapshot")
    if purpose not in ("training", "evaluation"):
        raise ValueError("Unknown feature purpose")
    if (weighted_config is not None or rrf_config is not None) and weight_origin not in (
        "predeclared",
        "development",
        "past_only",
    ):
        raise ValueError("Custom hybrid weights require explicit provenance")
    if purpose == "training" and weight_origin == "development":
        raise ValueError("Development-selected weights cannot generate training features")
    pairs = list(pairs)
    rows = np.array([features.user_index[user] for user, _ in pairs], dtype=int)
    cols = np.array([features.item_index[item] for _, item in pairs], dtype=int)
    result = {
        "user_id": [user for user, _ in pairs],
        "ISIN": [item for _, item in pairs],
        "seen_item": features.buy_count[rows, cols] > 0,
    }
    ranks, supported, top = [], [], []
    for name, signal in fusion.signals.items():
        valid = signal.support[rows, cols]
        normalized = fusion.component(name, "minmax")[0][rows, cols]
        position = inverse(signal.order)[rows, cols]
        result[f"{name}_raw"] = np.where(valid, signal.raw[rows, cols], np.nan)
        result[f"{name}_normalized"] = normalized
        result[f"{name}_supported"] = valid
        result[f"{name}_standalone_rank"] = position
        ranks.append(position)
        supported.append(valid)
        top.append(position <= top_k)
    result["models_with_support"] = np.sum(supported, axis=0)
    result["models_in_top_k"] = np.sum(top, axis=0)
    result["rank_agreement_std"] = np.std(ranks, axis=0)
    for name, conf in (
        ("weighted", weighted_config or DEFAULT_WEIGHTED),
        ("rrf", rrf_config or DEFAULT_RRF),
        ("personalized_fallback", DEFAULT_FALLBACK),
    ):
        values, order = fusion.score(conf)
        result[f"{name}_score"] = values[rows, cols]
        result[f"{name}_rank"] = inverse(order)[rows, cols]
    frame = pd.DataFrame(result)
    frame.attrs.update(cutoff=cutoff, weight_origin=weight_origin or "predeclared", purpose=purpose)
    return frame
