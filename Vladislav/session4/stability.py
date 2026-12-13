"""Equalize the two historical tuple scores on saved June V0 cohorts."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from run import HERE, PROTOCOL_HASHES, analyze, hw2, rankings_for, sha256_file, write_csv


def restore_two_isin_tie(scores, asset_tuples, past_indices):
    adjusted = scores.copy()
    for j, history in enumerate(past_indices):
        if len(history) == 2:
            a, b = history
            mask = (asset_tuples == asset_tuples[a]) | (asset_tuples == asset_tuples[b])
            adjusted[j, mask] = (scores[j, a] + scores[j, b]) / 2
    return adjusted


def load_rankings(path, users):
    ranks = {m: {u: [] for u in users} for m in hw2.METHODS}
    with path.open(newline="") as file:
        for r in csv.DictReader(file):
            if r["method"] in ranks:
                order = ranks[r["method"]][r["user_id"]]
                if int(r["rank"]) != len(order) + 1:
                    raise ValueError("Invalid rank in V0")
                order.append(r["ISIN"])
    return ranks


def paired(values):
    return dict(wins=sum(x > 0 for x in values), losses=sum(x < 0 for x in values),
                ties=sum(x == 0 for x in values), delta=sum(values)/len(values) if values else None)


def by_group(groups, n, old, new):
    table, pairs = [], []
    for group, users in groups.items():
        fields = dict(cohort_users=n, group=group, users=len(users))
        for m in hw2.METHODS:
            a = [old[m, u] for u in users]
            b = [new[m, u] for u in users]
            change = paired([y-x for x,y in zip(a,b,strict=True)])
            table.append(dict(fields, method=m, original_ndcg_at_10=sum(a)/len(a) if a else None,
                              adjusted_ndcg_at_10=sum(b)/len(b) if b else None, change=change["delta"],
                              improved=change["wins"], worsened=change["losses"], unchanged=change["ties"]))
        for variant, values in [("original",old), ("two_isin_tie",new)]:
            pairs.append(dict(fields, variant=variant,
                              **paired([values["qwen3",u]-values["one_hot",u] for u in users])))
    return table, pairs


def evaluate(n, source, out, meta, evaluation, popularity):
    src = source / str(n)
    protocol = hw2.read_json(src / "protocol.json")
    ids, users = protocol["eligible_assets"], protocol["users"]
    if protocol["protocol_hash"] != PROTOCOL_HASHES[n] or ids != meta["asset_ids"] or len(users) != n:
        raise ValueError("V0 protocol or axes differ")
    index = {isin:k for k,isin in enumerate(ids)}
    asset_tuples = np.array(meta["asset_tuple_indices"])
    history = {u:evaluation[u]["past_buy_counts"] for u in users}
    past = [[index[i] for i in sorted(history[u])] for u in users]
    truth = {u:set(evaluation[u]["future_eligible_buys"]) for u in users}
    original = load_rankings(src / "rankings.csv", users)
    adjusted, boundary, effects, changes = {}, {}, [], []
    out.mkdir()
    for m in hw2.METHODS:
        scores = np.load(src / f"{m}_scores.npy")
        matrix = np.load(source / f"{m}_vectors.npy")
        replay = hw2.centroid_scores(matrix, [[asset_tuples[i] for i in h] for h in past])[:,asset_tuples]
        recovered, _ = rankings_for(m, scores, ids, users, popularity)
        if recovered != original[m]:
            raise ValueError("V0 ranks disagree with saved scores")
        new = restore_two_isin_tie(scores, asset_tuples, past)
        adjusted[m], boundary[m] = rankings_for(m, new, ids, users, popularity)
        np.save(out / f"{m}_scores.npy", new)
        details = []
        for j,(u,h) in enumerate(zip(users,past,strict=True)):
            before, after = original[m][u], adjusted[m][u]
            if len(h) != 2:
                if before != after:
                    raise ValueError("Ranking changed outside two-ISIN group")
                continue
            a,b = h
            details.append(dict(user_id=u, method=m, distinct_tuples=1+int(asset_tuples[a]!=asset_tuples[b]),
                                historical_score_gap=abs(float(scores[j,a]-scores[j,b])),
                                corrected_candidate_scores=int(np.count_nonzero(scores[j]!=new[j])),
                                top10_positions_changed=sum(x!=y for x,y in zip(before,after,strict=True)),
                                top10_assets_replaced=len(set(before)-set(after))))
        changes.extend(details)
        effects.append(dict(cohort_users=n, method=m, two_isin_users=len(details),
                            distinct_tuple_users=sum(r["distinct_tuples"]==2 for r in details),
                            unequal_historical_scores=sum(r["historical_score_gap"]>0 for r in details),
                            users_with_score_changes=sum(r["corrected_candidate_scores"]>0 for r in details),
                            max_abs_historical_score_gap=max(r["historical_score_gap"] for r in details),
                            top10_order_changed_users=sum(r["top10_positions_changed"]>0 for r in details),
                            top10_membership_changed_users=sum(r["top10_assets_replaced"]>0 for r in details),
                            top10_positions_changed=sum(r["top10_positions_changed"] for r in details),
                            top10_assets_replaced=sum(r["top10_assets_replaced"] for r in details),
                            saved_scores_reproduced_exactly=np.array_equal(scores.view(np.uint64), replay.view(np.uint64))))
    _, _, rows, _ = analyze(users, ids, history, truth, adjusted, boundary)
    write_csv(out / "per_user.csv", rows)
    write_csv(out / "two_isin_changes.csv", changes)
    with (out / "rankings.csv").open("x", newline="") as file:
        writer=csv.writer(file, lineterminator="\n")
        writer.writerow(("method","user_id","rank","ISIN"))
        for m, by_user in adjusted.items():
            for u in users:
                writer.writerows((m,u,i,isin) for i,isin in enumerate(by_user[u],1))
    with (src / "per_user.csv").open(newline="") as file:
        old = {(r["method"],r["user_id"]):float(r["ndcg_at_10"]) for r in csv.DictReader(file) if r["method"] in hw2.METHODS}
    current = {(r["method"],r["user_id"]):r["ndcg_at_10"] for r in rows}
    groups = {"all":users, "history_1_3":[u for u in users if 1<=len(history[u])<=3],
              "history_2":[u for u in users if len(history[u])==2]}
    groups.update({g+"_nonempty":[u for u in members if truth[u]] for g,members in groups.items()})
    table, pairs = by_group(groups, n, old, current)
    for effect in effects:
        m = effect["method"]
        effect["ndcg_changed_users"] = sum(old[m,u]!=current[m,u] for u in users)
    return effects, table, pairs


def main(args):
    started = perf_counter()
    source = args.v0_dir
    for target in (args.output_dir, args.results_dir):
        if target.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(target.resolve()):
            raise ValueError("Choose paths separate from V0")
    checksums = hw2.read_json(args.v0_diagnostics)["determinism"]["sha256"]
    for name,digest in checksums.items():
        if sha256_file(source/name)!=digest:
            raise ValueError(f"V0 checksum mismatch: {name}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError("Choose an empty output directory")
    meta = hw2.read_json(source / "metadata.json")
    evaluation = hw2.read_json(source / "evaluation_inputs.json")
    popularity = dict(zip(meta["asset_ids"], np.load(source/"popularity.npy"), strict=True))
    effects, tables, pairs = [], [], []
    for n in PROTOCOL_HASHES:
        e,t,p = evaluate(n,source,args.output_dir/str(n),meta,evaluation,popularity)
        effects.extend(e)
        tables.extend(t)
        pairs.extend(p)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.results_dir/"ranking_changes.csv", effects)
    write_csv(args.results_dir/"table_results.csv", tables)
    write_csv(args.results_dir/"paired_results.csv", pairs)
    hw2.write_json(args.results_dir/"diagnostics.json", dict(variant="two_isin_tie", v0_input_sha256=checksums,
                                                              elapsed_seconds=perf_counter()-started))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v0-dir", type=Path, default=HERE / "outputs/V0/main")
    p.add_argument("--v0-diagnostics", type=Path, default=HERE / "results/V0/diagnostics.json")
    p.add_argument("--output-dir", type=Path, default=HERE / "outputs/V0.1")
    p.add_argument("--results-dir", type=Path, default=HERE / "results/V0.1")
    main(p.parse_args())
