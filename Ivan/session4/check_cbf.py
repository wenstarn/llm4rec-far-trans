"""Recompute the Stage 0 CBF control and compare its ordering with Ivan's saved CBF."""

import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    session = Path(__file__).resolve().parent
    parser.add_argument("--repo-root", type=Path, default=session.parents[1])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=session / "outputs")
    parser.add_argument("--results-dir", type=Path, default=session / "results/I0")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Use the Python 3.11 E29 environment with PYTHONHASHSEED=0.")
    sys.path.insert(0, str(args.repo_root / "Alexsandr"))
    from src.stage0_data import starter, file_hash
    from analyze import atomic_write, reference_scores

    start = perf_counter()
    assets, profiles, history, truth, _, _ = starter.load_data(args.data_dir, "2021-06-01", 30)
    users = starter.select_users(profiles, history, "warm", 2000, None)
    items = sorted(assets)
    features = {item: starter.tokens(row) for item, row in assets.items()}
    pop = starter.popularity_scores(history, items)
    results, changes, max_score_diff = [], [], 0.0
    with np.load(args.output_dir / "dev_vladislav_2000/cbf.npz", allow_pickle=False) as archive:
        if archive["users"].tolist() != users or archive["items"].tolist() != items:
            raise ValueError("Both runs must use the same users and catalog in the same order.")
        primary_order = archive["order"]
        primary_scores = archive["scores"]
        for uid, order, original_scores in zip(users, primary_order, primary_scores, strict=True):
            scores = starter.content_scores(history[uid], features)
            if not any(scores.values()):
                scores = pop
            ranking = starter.order(scores)
            primary = [items[i] for i in order]
            max_score_diff = max(
                max_score_diff, max(abs(scores[i] - v) for i, v in zip(items, original_scores))
            )
            a = starter.ndcg10(ranking, truth.get(uid, ()))
            b = starter.ndcg10(primary, truth.get(uid, ()))
            results.append(a)
            changes.append(
                (
                    ranking[:10] != primary[:10],
                    ranking[:50] != primary[:50],
                    set(ranking[:50]) != set(primary[:50]),
                    abs(a - b) > 1e-12,
                )
            )
    ndcg = sum(results) / len(users)
    control, source = reference_scores(args.repo_root)["dev_vladislav_2000", "cbf"]
    with (args.repo_root / "Alexsandr/results/baseline_results.csv").open(newline="") as stream:
        fresh = next(
            float(row["ndcg_at_10"])
            for row in csv.DictReader(stream)
            if row["run_id"] == "stage0-reference-1"
            and row["method"] == "cbf"
            and row["protocol"] == "dev_vladislav_2000"
        )
    counts = dict(
        zip(
            (
                "changed_top10_order",
                "changed_top50_order",
                "changed_top50_set",
                "changed_user_ndcg",
            ),
            np.sum(changes, axis=0).tolist(),
        )
    )
    audit = dict(
        python=platform.python_version(),
        seed=0,
        users=len(users),
        ndcg_at_10=ndcg,
        fresh_stage0_reference=fresh,
        delta_vs_fresh=ndcg - fresh,
        alternate_reference=control,
        alternate_source=source,
        delta_vs_alternate=ndcg - control,
        max_abs_cbf_score_difference=max_score_diff,
        **counts,
        starter_sha256=file_hash(Path(starter.__file__)),
        seconds=perf_counter() - start,
    )
    atomic_write(
        args.results_dir / "cbf_python311.json", (json.dumps(audit, indent=2) + "\n").encode()
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
