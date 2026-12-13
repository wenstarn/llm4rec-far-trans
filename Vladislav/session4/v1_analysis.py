"""Paired HW1 statistics from frozen per-user records, aligned to protocol roster order."""
import argparse
import csv
from pathlib import Path
import numpy as np

from run import HERE, ROOT, hw2, write_csv

METHODS = ("one_hot", "qwen3")
METRICS = ("ndcg_at_10", "recall_at_10", "repeat_recall_at_10", "novel_recall_at_10")
COUNTS = ("history_size", "relevant_count", "repeat_count", "novel_count")


def read_pairs(path, users):
    index = {u: i for i, u in enumerate(users)}
    if not users or len(index) != len(users):
        raise ValueError("Invalid protocol roster")
    seen = np.zeros((len(users), 2), dtype=bool)
    counts = np.zeros((len(users), 4), dtype=int)
    scores = np.full((len(users), 2, 4), np.nan)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["method"] not in METHODS:
                continue
            user = row["user_id"]
            if user not in index or int(row["cohort_users"]) != len(users):
                raise ValueError("Unexpected user or cohort size")
            i, j = index[user], METHODS.index(row["method"])
            current = tuple(int(row[k]) for k in COUNTS)
            history, relevant, repeat, novel = current
            if history < 1 or min(repeat, novel) < 0 or repeat + novel != relevant:
                raise ValueError("Incorrect history or targets")
            if seen[i, j] or (seen[i].any() and not np.array_equal(counts[i], current)):
                raise ValueError("Duplicate record or unmatched target counts")
            hits = tuple(int(row[k]) for k in ("hits", "repeat_hits", "novel_hits"))
            sizes = (relevant, repeat, novel)
            if hits[0] != hits[1] + hits[2] or hits[0] > 10 or any(not 0 <= h <= n for h, n in zip(hits, sizes)):
                raise ValueError("Incorrect hit counts")
            seen[i, j], counts[i] = True, current
            for k, metric in enumerate(METRICS):
                if (k == 2 and not repeat) or (k == 3 and not novel):
                    if row[metric] != "":
                        raise ValueError("Conditional recall should be undefined")
                    continue
                value = float(row[metric])
                if not 0 <= value <= 1 or (not relevant and value):
                    raise ValueError("Invalid user score")
                if k and sizes[k-1] and value != hits[k-1] / sizes[k-1]:
                    raise ValueError("Recall disagrees with hits")
                scores[i, j, k] = value
    if not seen.all():
        raise ValueError("Missing method or user")
    return counts, scores


def paired_bootstrap(delta):
    if not len(delta):
        return None, None
    samples = np.random.default_rng(42).integers(len(delta), size=(1000, len(delta)))
    return tuple(np.quantile(delta[samples].mean(axis=1), [.025, .975], method="linear"))


def summarize(data, protocol, variant):
    counts, scores = data
    history, relevant, repeat, novel = counts.T
    groups = {"all": history > 0, "1-3": (history >= 1) & (history <= 3),
              "1": history == 1, "2": history == 2, "3": history == 3}
    table, pairs = [], []
    for group, mask in groups.items():
        for scope in ("all", "nonempty"):
            select = mask if scope == "all" else mask & (relevant > 0)
            fields = dict(protocol=protocol, variant=variant, history_group=group, truth_scope=scope,
                          cohort_users=len(history), users=int(select.sum()),
                          nonempty_truth_users=int((select & (relevant > 0)).sum()),
                          repeat_truth_users=int((select & (repeat > 0)).sum()),
                          novel_truth_users=int((select & (novel > 0)).sum()))
            arms = [dict(fields, method=m) for m in METHODS]
            for k, metric in enumerate(METRICS):
                values = scores[select, :, k]
                values = values[~np.isnan(values[:, 0])]
                for j, arm in enumerate(arms):
                    arm[metric] = float(values[:, j].mean()) if len(values) else None
                delta = values[:, 1] - values[:, 0]
                lower, upper = paired_bootstrap(delta)
                pairs.append(dict(fields, metric=metric, paired_users=len(delta),
                                  delta_qwen3_minus_one_hot=float(delta.mean()) if len(delta) else None,
                                  wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                                  ties=int((delta == 0).sum()), ci95_low=lower, ci95_high=upper,
                                  bootstrap_resamples=1000, bootstrap_seed=42))
            table.extend(arms)
    return table, pairs


def build(args):
    dev_users = hw2.read_json(args.development_dir / "protocol.json")["users"]
    official_users = (ROOT / "shared/FAR_Trans_GSB_FKN_Final_433_v2/users.txt").read_text().splitlines()
    if (len(dev_users), len(official_users)) != (2000, 433):
        raise ValueError("Incomplete development or official roster")
    dev = read_pairs(args.development_dir / "per_user.csv", dev_users)
    stable = read_pairs(args.stability_dir / "per_user.csv", dev_users)
    official = read_pairs(args.fkn_dir / "per_user.csv", official_users)
    if not np.array_equal(dev[0], stable[0]):
        raise ValueError("Development target counts differ between configurations")
    table, pairs = [], []
    for protocol, variant, data in [("development", "original", dev), ("development", "stability", stable),
                                    ("fkn", "original", official)]:
        arm_rows, pair_rows = summarize(data, protocol, variant)
        table.extend(arm_rows)
        pairs.extend(pair_rows)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.results_dir / "table_results.csv", table)
    write_csv(args.results_dir / "paired_results.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development-dir", type=Path, default=HERE / "outputs/V0/main/2000")
    p.add_argument("--stability-dir", type=Path, default=HERE / "outputs/V0.1/2000")
    p.add_argument("--fkn-dir", type=Path, default=HERE / "outputs/V1/fkn")
    p.add_argument("--results-dir", type=Path, default=HERE / "results/V1")
    build(p.parse_args())
