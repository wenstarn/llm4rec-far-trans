# Find an experiment

The [experiment log](experiment_results.csv) contains 1,321 entries, including repeat runs and results for different cohorts and time windows. If GitHub truncates the preview, download the CSV and open it in a spreadsheet using UTF-8 encoding. The [stage overview](../experiments/README.md) links to smaller tables.

1. Choose `protocol` and `users`. For the main June comparison, use `dev_vladislav_2000` with 2,000 users and a 30-day window. The log also includes cohorts of 100 and 500 users and results for historical windows.
2. Filter by `stage` and `method`. For example, compare `E29-generated-tfidf` with `E29-original-tfidf` in `stage51`. Some early entries lack a stage label. Look them up by `run_id` in the [baseline results](baseline_results.csv).
3. Compare `ndcg_at_10` across all users. The `ndcg_at_10_nonempty` metric includes only users with at least one target. Keep conditional metrics and intervals from different protocols separate when ranking methods.
4. Check `run_id`, `experiment_id`, `params`, `hyperparameters` and any warnings before interpreting the results. The available fields vary by stage. A blank field indicates a missing value. The `artifact_dir` and `artifact` fields point to directories in the full local archive.

The [official evaluation](../../research/master_results.csv) used a separate 60-day window starting on 1 September and covered 433 buyers. Check the [pairwise comparisons](../../research/statistics/all_pairwise_comparisons.csv) for each claim of statistical significance.
