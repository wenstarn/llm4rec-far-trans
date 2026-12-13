"""Audit four-field metadata using saved June 2000 rankings, without model inference."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean

import numpy as np

from run import HERE, PROTOCOL_HASHES, hw2, sha256_file, starter, write_csv
from stability import load_rankings
from v2_catalog import catalog_tables, extended_rows

K = 10
CASES = ("hit", "structurally_unreachable", "tuple_present_other_isin", "tuple_absent")
TYPES = ("all", "repeat", "novel")
DISCOUNTS = tuple(1 / math.log2(rank + 1) for rank in range(1, K+1))


def ideal_dcg(count):
    return sum(DISCOUNTS[:min(count, K)])


def upper_bound(reachable_targets, total_targets):
    return ideal_dcg(reachable_targets) / ideal_dcg(total_targets) if total_targets else 0.0


def within_tuple_positions(ids, groups, popularity):
    members = defaultdict(list)
    for isin in ids:
        members[groups[isin]].append(isin)
    positions = {}
    for items in members.values():
        items.sort(key=lambda i: (-popularity[i], i))
        positions.update({isin: rank for rank, isin in enumerate(items, 1)})
    return positions, {group: len(items) for group, items in members.items()}


def failure_case(isin, picks, picked_groups, groups, positions):
    if isin in picks:
        if positions[isin] > K:
            raise ValueError("A structurally unreachable ISIN was recommended")
        return "hit"
    if positions[isin] > K:
        return "structurally_unreachable"
    if groups[isin] in picked_groups:
        return "tuple_present_other_isin"
    return "tuple_absent"


def expected_ndcg(ranking, truth, groups, sizes):
    if not truth:
        return 0.0
    relevant_by_group = Counter(groups[isin] for isin in truth)
    gain = sum(weight * relevant_by_group[groups[isin]] / sizes[groups[isin]]
               for weight, isin in zip(DISCOUNTS, ranking))
    return gain / ideal_dcg(len(truth))


def protected_digests():
    """Fingerprint prior local artifacts as opaque bytes, outside the June analysis."""
    fingerprints = {}
    for stage in ("V0", "V0.1", "V1"):
        digest = hashlib.sha256()
        count = 0
        for parent in ("results", "outputs"):
            for path in sorted((HERE / parent / stage).rglob("*")):
                if path.is_file():
                    digest.update(f"{path.relative_to(HERE)}|{sha256_file(path)}\n".encode())
                    count += 1
        fingerprints[stage] = {"files": count, "sha256": digest.hexdigest()}
    return fingerprints


def validate_scores(path, users, ids, groups, popularity, rankings):
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (len(users), len(ids)) or not np.isfinite(matrix).all():
        raise ValueError("Bad score matrix or axis")
    indices = defaultdict(list)
    for j, isin in enumerate(ids):
        indices[groups[isin]].append(j)
    for columns in indices.values():
        if not (matrix[:, columns] == matrix[:, columns[:1]]).all():
            raise ValueError("Members of a four-field tuple differ in score")
    index = np.arange(len(ids))  # V0 asset axis is ascending ISIN.
    neg_pop = -np.array([popularity[i] for i in ids], dtype=np.int64)
    for j, uid in enumerate(users):
        ranked = np.lexsort((index, neg_pop, -matrix[j]))[:K]
        if [ids[k] for k in ranked] != rankings[uid]:
            raise ValueError("Saved ranking differs from full-catalog scores and tie-break")


def read_metrics(path):
    with path.open(newline="", encoding="utf-8") as file:
        return {(r["method"], r["user_id"]): r for r in csv.DictReader(file) if r["method"] in hw2.METHODS}


def summarize_structure(cohorts, truth, history, positions):
    rows = []
    for cohort, users in cohorts.items():
        by_type = defaultdict(list)
        for uid in users:
            targets = truth[uid]
            for kind, subset in [("all", targets), ("repeat", targets & history[uid]),
                                 ("novel", targets - history[uid])]:
                blocked = sum(positions[isin] > K for isin in subset)
                bound = upper_bound(len(subset)-blocked, len(targets))
                by_type[kind].append((len(subset), blocked, bound))
        for kind, values in by_type.items():
            total = sum(n for n, _, _ in values)
            lost = sum(blocked for _, blocked, _ in values)
            affected = sum(blocked > 0 for _, blocked, _ in values)
            rows.append(dict(cohort=cohort, users=len(users), target_type=kind,
                             users_with_type_targets=sum(n > 0 for n, _, _ in values),
                             relevant_pairs=total, unreachable_pairs=lost,
                             unreachable_pair_share=lost/total if total else None,
                             affected_users=affected, affected_user_share=affected/len(users),
                             optimistic_ndcg_full_idcg=mean(bound for _, _, bound in values)))
    return rows


def audit_rankings(label, source_method, users, rankings, saved_metrics, groups, positions, sizes, truth, history):
    pairs, metrics = [], []
    for uid in users:
        ranking = rankings[uid]
        seen = Counter()
        for isin in ranking:
            group = groups[isin]
            seen[group] += 1
            if seen[group] != positions[isin]:
                raise ValueError("Top-10 violates the within-tuple prefix")
        targets = truth[uid]
        picks = set(ranking)
        cases = Counter()
        repeat_hits = 0
        for isin in sorted(targets):
            kind = "repeat" if isin in history[uid] else "novel"
            case = failure_case(isin, picks, seen, groups, positions)
            cases[case] += 1
            repeat_hits += int(kind == "repeat" and case == "hit")
            pairs.append(dict(method=label, user_id=uid, ISIN=isin, target_type=kind, tuple_id=groups[isin],
                              within_tuple_position=positions[isin], case=case))
        actual = starter.ndcg10(ranking, targets)
        reachable = len(targets) - cases["structurally_unreachable"]
        bound = upper_bound(reachable, len(targets))
        old = saved_metrics[source_method, uid]
        if (sum(cases.values()) != len(targets) or len(targets) != int(old["relevant_count"])
                or len(history[uid]) != int(old["history_size"]) or len(targets & history[uid]) != int(old["repeat_count"])
                or cases["hit"] != int(old["hits"]) or repeat_hits != int(old["repeat_hits"])
                or actual != float(old["ndcg_at_10"]) or actual > bound + 1e-14):
            raise ValueError("Pair coverage, hit counts, observed nDCG or bound disagrees with inputs")
        random = expected_ndcg(ranking, targets, groups, sizes)
        metrics.append(dict(method=label, user_id=uid, history_size=len(history[uid]), relevant_pairs=len(targets),
                            actual_ndcg=actual, expected_random_ndcg=random, optimistic_fixed_tie_bound=bound))
    return pairs, metrics


def summarize_methods(cohorts, methods, pair_rows, user_rows, structural):
    decomposition, sensitivity = [], []
    constraints = {(r["cohort"], r["target_type"]): r for r in structural}
    for cohort, users in cohorts.items():
        roster = set(users)
        for method in methods:
            pairs = [r for r in pair_rows if r["method"] == method and r["user_id"] in roster]
            metrics = [r for r in user_rows if r["method"] == method and r["user_id"] in roster]
            actual = mean(r["actual_ndcg"] for r in metrics)
            random = mean(r["expected_random_ndcg"] for r in metrics)
            sensitivity.append(dict(cohort=cohort, users=len(users), method=method, popularity_ndcg=actual,
                                    expected_random_ndcg=random, random_minus_popularity=random-actual))
            for kind in TYPES:
                counts = Counter(r["case"] for r in pairs if kind == "all" or r["target_type"] == kind)
                total = sum(counts.values())
                ref = constraints[cohort, kind]
                if total != ref["relevant_pairs"] or counts["structurally_unreachable"] != ref["unreachable_pairs"]:
                    raise ValueError("Decomposition disagrees with method-independent target counts")
                row = dict(cohort=cohort, users=len(users), method=method, target_type=kind, relevant_pairs=total)
                for case in CASES:
                    row[case] = counts[case]
                    row[case + "_share"] = counts[case] / total if total else None
                decomposition.append(row)
    return decomposition, sensitivity


def run(args):
    destinations = [path.resolve() for path in (args.output_dir, args.results_dir)]
    protected = [HERE / parent / stage for parent in ("results", "outputs") for stage in ("V0", "V0.1", "V1")]
    protected.extend([args.v0_dir.resolve(), args.stable_dir.resolve(), args.v0_diagnostics.resolve().parent])
    for dest, other in zip(destinations, reversed(destinations)):
        if dest.is_relative_to(other) or any(dest.is_relative_to(root) for root in protected):
            raise ValueError("V2 destinations must be separate from each other and the input stages")
        if dest.exists() and any(dest.iterdir()):
            raise ValueError(f"Choose an empty V2 destination: {dest}")
    before = protected_digests()
    source = args.v0_dir
    june = source / "2000"
    known = hw2.read_json(args.v0_diagnostics)["determinism"]["sha256"]
    inputs = ["metadata.json", "popularity.npy", "evaluation_inputs.json", "2000/protocol.json",
              "2000/rankings.csv", "2000/per_user.csv", "2000/one_hot_scores.npy", "2000/qwen3_scores.npy"]
    digests = {name: sha256_file(source/name) for name in inputs}
    if any(digests[name] != known[name] for name in inputs):
        raise ValueError("V0 source fingerprint mismatch")
    protocol = hw2.read_json(june / "protocol.json")
    data_file = args.data_dir / "asset_information.csv"
    if (protocol["protocol_hash"] != PROTOCOL_HASHES[2000] or protocol["cutoff"] != "2021-06-01"
            or protocol["end_exclusive"] != "2021-07-01" or sha256_file(data_file) != protocol["source_sha256"][data_file.name]):
        raise ValueError("Unexpected June protocol or asset metadata source")
    users, ids = protocol["users"], protocol["eligible_assets"]
    meta = hw2.read_json(source / "metadata.json")
    if len(set(users)) != 2000 or len(users) != 2000 or ids != sorted(set(ids)) or len(ids) != 767 or ids != meta["asset_ids"]:
        raise ValueError("Unexpected catalog or roster")
    catalog = extended_rows(data_file, meta, protocol["cutoff"])
    tables = catalog_tables(catalog)
    popularity = dict(zip(ids, map(int, np.load(source / "popularity.npy")), strict=True))
    groups = dict(zip(ids, meta["asset_tuple_indices"], strict=True))
    if len(set(groups.values())) != len(set(row[:4] for row in catalog)) or len(meta["tuples"]) != len(set(groups.values())):
        raise ValueError("Tuple identifiers disagree with four-field equality")
    positions, sizes = within_tuple_positions(ids, groups, popularity)
    evaluation = hw2.read_json(source / "evaluation_inputs.json")
    history = {u: set(evaluation[u]["past_buy_counts"]) for u in users}
    truth = {u: set(evaluation[u]["future_eligible_buys"]) for u in users}
    eligible = set(ids)
    if any(not history[u] or not (history[u] | truth[u]) <= eligible for u in users):
        raise ValueError("Invalid history or targets")
    short = [u for u in users if 1 <= len(history[u]) <= 3]
    cohorts = {"all": users, "nonempty": [u for u in users if truth[u]],
               "short": short, "short_nonempty": [u for u in short if truth[u]]}
    if [len(c) for c in cohorts.values()] != [2000,234,1378,55]:
        raise ValueError("Cohort counts differ from V0")
    structural = summarize_structure(cohorts, truth, history, positions)
    tables["structural_limits"] = structural

    original = load_rankings(june / "rankings.csv", users)
    stable = load_rankings(args.stable_dir / "rankings.csv", users)
    original_metrics = read_metrics(june / "per_user.csv")
    stable_metrics = read_metrics(args.stable_dir / "per_user.csv")
    variants = [("one_hot", "one_hot", june, original, original_metrics),
                ("qwen3", "qwen3", june, original, original_metrics),
                ("qwen3_stable", "qwen3", args.stable_dir, stable, stable_metrics)]
    pair_rows, user_rows = [], []
    for label, method, folder, rankings, saved in variants:
        validate_scores(folder / f"{method}_scores.npy", users, ids, groups, popularity, rankings[method])
        pairs, metrics = audit_rankings(label, method, users, rankings[method], saved, groups, positions, sizes, truth, history)
        pair_rows.extend(pairs)
        user_rows.extend(metrics)
    tables["failure_decomposition"], tables["tie_sensitivity"] = summarize_methods(
        cohorts, [v[0] for v in variants], pair_rows, user_rows, structural)
    blocked = sum(p > K for p in positions.values())
    diagnostics = dict(protocol_hash=protocol["protocol_hash"], cutoff=protocol["cutoff"],
                       end_exclusive=protocol["end_exclusive"], cohorts={k:len(v) for k,v in cohorts.items()},
                       catalog_assets=len(ids), structurally_unreachable_assets=blocked,
                       structurally_unreachable_asset_share=blocked/len(ids), eligible_target_pairs=sum(map(len,truth.values())),
                       rankings_checked=len(user_rows), method_target_pairs_classified=len(pair_rows),
                       v0_inputs_sha256=digests, asset_information_sha256=protocol["source_sha256"][data_file.name],
                       v01_inputs_sha256={f:sha256_file(args.stable_dir/f) for f in ("qwen3_scores.npy","rankings.csv","per_user.csv")})
    outputs = {"asset_positions": [dict(ISIN=i, tuple_id=groups[i], tuple_size=sizes[groups[i]],
                   within_tuple_position=positions[i], popularity=popularity[i], **dict(zip([*hw2.FIELDS, "assetName", "marketID"], row, strict=True)))
                   for i, row in zip(ids, catalog, strict=True)], "target_pairs": pair_rows, "per_user": user_rows}
    for dest in (args.output_dir, args.results_dir):
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            raise ValueError(f"Choose an empty V2 destination: {dest}")
    for name, rows in outputs.items():
        write_csv(args.output_dir / (name+".csv"), rows)
    for name, rows in tables.items():
        write_csv(args.results_dir / (name+".csv"), rows)
    after = protected_digests()
    if before != after:
        raise ValueError("Previous stage artifacts changed during V2")
    diagnostics.update(previous_artifacts_unchanged=True, previous_stage_fingerprints=after)
    hw2.write_json(args.results_dir / "diagnostics.json", diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="FAR-Trans folder containing asset_information.csv")
    parser.add_argument("--v0-dir", type=Path, default=HERE / "outputs/V0/main")
    parser.add_argument("--v0-diagnostics", type=Path, default=HERE / "results/V0/diagnostics.json")
    parser.add_argument("--stable-dir", type=Path, default=HERE / "outputs/V0.1/2000")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results/V2")
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs/V2")
    run(parser.parse_args())
