"""June development references from the HW3 report and the team's archived runs."""

import csv
import math
from pathlib import Path


HW3_REPORT = "Vladislav/session3/session3_neklyudov_vladislav_report.pdf"
METRICS = ("ndcg_at_10", "ndcg_at_10_nonempty")
# Table 1, page 2. Columns are 100 all/nonempty and 2000 all/nonempty.
HW3 = {
    "popularity": ("0.0286", "0.2599", "0.0299", "0.2555"),
    "cbf": ("0.0201", "0.1827", "0.0330", "0.2822"),
    "latest_buy": ("0.0277", "0.2520", "0.0567", "0.4845"),
    "latest_buy_or_sell": ("0.0271", "0.2464", "0.0552", "0.4717"),
    "one_hot": ("0.0319", "0.2898", "0.0387", "0.3308"),
    "qwen3": ("0.0403", "0.3667", "0.0366", "0.3131"),
}


def compare(root: Path, table_rows: list[dict], short_rows: list[dict], paired: dict) -> list[dict]:
    """Keep distinct runs separate and compare at the source's reported precision."""
    table = {(r["cohort_users"], r["method"]): r for r in table_rows}
    short = {(r["cohort_users"], r["method"]): r for r in short_rows}
    result = []

    def record(n, subgroup, method, metric, value, reference, run, source, precision="full"):
        expected = float(reference)
        if precision == "4dp":
            matches = f"{value:.4f}" == reference
        elif precision == "integer":
            matches = value == expected
        else:
            matches = math.isclose(value, expected, abs_tol=1e-12, rel_tol=0.0)
        result.append({
            "cohort_users": n, "subgroup": subgroup, "method": method, "metric": metric,
            "current_value": value, "reference_value": reference, "reference_precision": precision,
            "current_minus_reference": value - expected, "matches_reference": matches,
            "reference_run": run, "source": source,
        })

    for (n, method), row in table.items():
        offset = {100: 0, 2000: 2}[n]
        for i, metric in enumerate(METRICS):
            record(n, "all_histories", method, metric, row[metric], HW3[method][offset + i],
                   "HW3", HW3_REPORT + "#page=2 (Table 1)", "4dp")

    for method, references in (("one_hot", ("0.0193", "0.4841")),
                               ("qwen3", ("0.0190", "0.4769"))):
        for metric, reference in zip(METRICS, references):
            record(2000, "1-3_unique_buys", method, metric, short[2000, method][metric],
                   reference, "HW3", HW3_REPORT + "#page=2 (Table 2)", "4dp")

    for key, group, ties, difference in (
        ("short_history", "1-3_unique_buys", 1358, "-0.0003"),
        ("short_history_nonempty", "1-3_unique_buys_nonempty", 35, "-0.0073"),
    ):
        for metric, expected, precision in (
            ("wins", 11, "integer"), ("losses", 9, "integer"), ("ties", ties, "integer"),
            ("mean_paired_difference", difference, "4dp"),
        ):
            record(2000, group, "qwen3_minus_one_hot", metric, paired[2000][key][metric],
                   expected, "HW3", HW3_REPORT + "#page=2 (Table 2)", precision)

    # HW2's CSV has full precision for five methods on the identical 100-user roster.
    source = "Vladislav/session2/table_results.csv"
    with (root / source).open(encoding="utf-8", newline="") as stream:
        for archived in csv.DictReader(stream):
            n, method = int(archived["users"]), archived["method"]
            for metric in METRICS:
                record(n, "all_histories", method, metric, table[n, method][metric],
                       archived[metric], "HW2 archived", source)

    source = "Alexsandr/results/baseline_results.csv"
    supported = {"dev_starter_100": 100, "dev_vladislav_2000": 2000}
    with (root / source).open(encoding="utf-8", newline="") as stream:
        for archived in csv.DictReader(stream):
            if archived["protocol"] in supported:
                n, method = supported[archived["protocol"]], archived["method"]
                for metric in METRICS:
                    record(n, "all_histories", method, metric, table[n, method][metric],
                           archived[metric], archived["run_id"], source)

    source = "Alexsandr/experiments/review/stage5/replications.csv"
    methods = {"Vladislav One-hot": "one_hot", "Vladislav Qwen": "qwen3"}
    with (root / source).open(encoding="utf-8", newline="") as stream:
        for archived in csv.DictReader(stream):
            if archived["protocol"] == "dev_vladislav_2000" and archived["method"] in methods:
                method = methods[archived["method"]]
                record(2000, "all_histories", method, "ndcg_at_10", table[2000, method]["ndcg_at_10"],
                       archived["reproduced"], "Alexander Stage 5", source)

    for method, run, source, values in (
        ("one_hot", "Alexander Stage 6.5.4A", "research/stage654a_report.md",
         ("0.03187399033500605", "0.0387062932297533")),
        ("qwen3", "Alexander Stage 6.5.4B CUDA", "research/stage654b_report.md",
         ("0.039463341603039374", "0.03533191489818163")),
    ):
        for n, reference in zip((100, 2000), values):
            record(n, "all_histories", method, "ndcg_at_10", table[n, method]["ndcg_at_10"],
                   reference, run, source)

    return result
