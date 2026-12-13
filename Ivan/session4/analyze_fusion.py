"""Additional I2 and I3 analysis from saved June predictions and fixed targets."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from analyze import csv_bytes, write_new_result
from fusion import POOLS, SIGNALS, key
from fusion_comparisons import array_for, depth_tables, hit_tables, i2_tables, rounding_table
from fusion_metrics import fixed_targets
from i1 import CUTOFF, REPO, SESSION

sys.path[:0] = [str(REPO / "Alexsandr"), str(REPO / "Ivan/session2")]
from experiments.benchmark_mps import last_distinct_buys
from src.stage0_data import digest, file_hash, load_split, source_hashes, starter


def load_inputs(data_dir):
    assets, profiles, past, truth, end, _, events = load_split(data_dir, CUTOFF, 30, with_events=True)
    users = starter.select_users(profiles, past, "warm", 2000, None)
    items = sorted(assets)
    index = {item: j for j, item in enumerate(items)}
    targets = {u: sorted(truth.get(u, ())) for u in users}
    histories = []
    tied_dates = 0
    buy_count = 0
    latest_day = ""
    for u in users:
        records = events[u]
        buys = last_distinct_buys(records, CUTOFF, len(items))
        dates = [day for _, day in buys]
        histories.append([index[item] for item, _ in buys])
        tied_dates += len(set(dates)) < len(dates)
        buy_count += sum(kind == "Buy" for _, _, kind in records)
        latest_day = max(latest_day, max(dates, default=""))
    lengths = np.array([len(row) for row in histories])
    labels = fixed_targets([[index[item] for item in targets[u]] for u in users], histories, len(items))
    counts = np.column_stack([(labels == category).sum(axis=1) for category in (1, 2, 3)])
    active = counts.sum(axis=1) > 0
    if end != "2021-07-01" or (len(users), int(active.sum()), len(items), int(counts.sum())) != (2000, 234, 767, 553):
        raise ValueError("Unexpected June split")
    summary = dict(retained_pre_cutoff_buys=buy_count, distinct_historical_pairs=int(lengths.sum()),
                   users_with_equal_latest_dates=tied_dates, eligible_relevant_pairs=int(counts.sum()),
                   nonempty=int(active.sum()), max_history_day=latest_day)
    fingerprints = dict(source_sha256=source_hashes(data_dir), users_sha256=digest(users),
                        catalog_sha256=digest(items), truth_sha256=digest(targets))
    stages = {}
    constant_rows, outside = {}, {}
    for stage in ("I2", "I3"):
        report = json.loads((SESSION / "results" / stage / "diagnostics.json").read_text())
        if any(report[k] != value for k, value in fingerprints.items()):
            raise ValueError(f"{stage}: June input fingerprints differ")
        stages[stage] = {}
        for pool in POOLS:
            path = SESSION / "outputs" / stage / (pool + ".npz")
            if file_hash(path) != report["pools"][pool]["output_sha256"]:
                raise ValueError(f"{path}: prediction archive differs from its manifest")
            with np.load(path, allow_pickle=False) as archive:
                a = {name: archive[name] for name in archive.files}
            if (a["users"].tolist() != users or a["items"].tolist() != items or
                    not np.array_equal(a["history_length"], lengths) or not np.array_equal(a["target_counts"], counts)):
                raise ValueError(f"{stage}/{pool}: axes or target groups differ")
            stages[stage][pool] = a
            if stage == "I3":
                if not np.array_equal(a["candidate_order"], stages["I2"][pool]["candidate_order"]):
                    raise ValueError(f"{pool}: different I2/I3 candidate order")
                covered = np.take_along_axis(labels, a["candidate_order"], axis=1)
                outside[pool] = int(counts.sum() - np.count_nonzero(covered))
                constant_rows[pool] = {"e29": report["pools"][pool]["constant_e29_users"]}
                for depth in (1, 3, 5, 10, "all"):
                    for signal in SIGNALS:
                        scores = a[f"{signal}_scores_d{depth}"]
                        constant_rows[pool][f"{signal}_d{depth}"] = int((scores == scores[:, :1]).all(axis=1).sum())
    summary.update(relevant_pairs_outside_top50=outside, constant_signal_rows=constant_rows)
    return stages, labels, counts, active, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    stages, labels, counts, active, summary = load_inputs(args.data_dir)
    i2, i3 = stages["I2"], stages["I3"]
    tables2 = i2_tables(i2, active)
    tables2.update(hit_tables(i2["e29_generated"], labels, active))
    base = array_for(i2["e29_generated"], key("maxsim", 5, 0))
    tables3 = depth_tables(i3["e29_generated"], base, active)
    tables3["tie_rounding.csv"] = rounding_table(i3, labels, counts)
    outputs = {SESSION / "results" / stage / name: csv_bytes(rows)
               for stage, tables in (("I2", tables2), ("I3", tables3)) for name, rows in tables.items()}
    outputs[SESSION / "results/I3/history_context.json"] = (json.dumps(summary, indent=2) + "\n").encode()
    for path in outputs:
        if path.exists() or path.is_symlink():
            parser.error(f"{path} already exists. Use a fresh replay checkout.")
    for path, data in outputs.items():
        write_new_result(path, data)


if __name__ == "__main__":
    main()
