"""Compare the two frozen HW1 arms with Alexander's archived runs on matched cohorts."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from run import HERE, ROOT, hw2, write_csv


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(fkn_per_user, development_per_user):
    results = []

    def record(protocol, group, n, method, metric, current, previous, label, source):
        results.append({
            "protocol": protocol, "group": group, "users": n, "method": method,
            "metric": metric, "v1": current, "alexander": previous,
            "v1_minus_alexander": current - previous, "reference_run": label, "source": source,
        })

    june = read_rows(development_per_user)
    dev = {}
    for method in hw2.METHODS:
        matched = [r for r in june if r["method"] == method]
        if len(matched) != 2000 or len({r["user_id"] for r in matched}) != 2000:
            raise ValueError("Expected 2,000 distinct development users per arm")
        dev[method] = mean(float(r["ndcg_at_10"]) for r in matched)

    for ref in read_rows(HERE / "results/V0/reproduction_comparison.csv"):
        if ref["cohort_users"] == "2000" and ref["reference_run"].startswith("Alexander Stage"):
            record("development", "all", 2000, ref["method"], ref["metric"],
                   dev[ref["method"]], float(ref["reference_value"]),
                   ref["reference_run"], ref["source"])

    official = read_rows(fkn_per_user)
    catalog = "research/master_results.csv"
    segments = "research/analysis/segments/segment_metrics.csv"
    metrics = ("ndcg_at_10", "recall_at_10", "repeat_recall_at_10", "novel_recall_at_10")
    for group, source in [("all", catalog), ("1-5", segments)]:
        references = [r for r in read_rows(ROOT / source) if r["method_id"] in hw2.METHODS]
        if group == "1-5":
            references = [r for r in references
                          if r["axis"] == "history_unique_buy_count" and r["segment"] == "≤5"]
        if sorted(r["method_id"] for r in references) != sorted(hw2.METHODS):
            raise ValueError(f"Expected two archived references for {group}")
        for ref in references:
            method = ref["method_id"]
            rows = [r for r in official if r["method"] == method
                    and (group == "all" or 1 <= int(r["history_size"]) <= 5)]
            if len({r["user_id"] for r in rows}) != len(rows) or len(rows) != int(ref.get("n", ref.get("users"))):
                raise ValueError("Current and archived cohort counts disagree")
            if group == "1-5":
                for count, archived_n in [("repeat_count", "repeat_n"), ("novel_count", "novel_n")]:
                    if sum(int(r[count]) > 0 for r in rows) != int(ref[archived_n]):
                        raise ValueError("Conditional recall denominators disagree")
            for metric in metrics:
                ref_col = "official_ndcg_at_10" if group == "all" and metric == "ndcg_at_10" else metric
                value = mean(float(r[metric]) for r in rows if r[metric] != "")
                record("fkn", group, len(rows), method, metric, value, float(ref[ref_col]),
                       "Stage 6.5.4A" if method == "one_hot" else "Stage 6.5.4B CUDA", source)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fkn-per-user", type=Path, default=HERE / "outputs/V1/fkn/per_user.csv")
    parser.add_argument("--development-per-user", type=Path, default=HERE / "outputs/V0/main/2000/per_user.csv")
    parser.add_argument("--result", type=Path, default=HERE / "results/V1/alexander_comparison.csv")
    args = parser.parse_args()
    write_csv(args.result, compare(args.fkn_per_user, args.development_per_user))
