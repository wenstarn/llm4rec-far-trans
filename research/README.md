# Official benchmark · Stage 6.5

The team selected [E29-generated-tfidf](../final/README.md) before the official evaluation. It scored **0.5321461468978652** mean nDCG@10. E24-coarse-0 had the highest observed score at **0.539921711636902**. The official comparison evaluates the team's earlier choice.

| Task | Resources |
|---|---|
| Review the main findings | [Final report](final_benchmark_report.md) · [All 33 prediction sets](master_results.csv) |
| Check the effect of rewriting | [Rows 1–3 of the 31 pairwise comparisons](statistics/all_pairwise_comparisons.csv) · [Methodology](statistics/methodology.md) · [Analysis plan](statistics/statistical_analysis_plan.json) |
| Examine one model's results | [Evaluator JSON files](evaluations/) · [Metric summary](stage655_comparison.csv) · [Definitions](analysis/metric_definitions.md) · [Resource usage](analysis/efficiency/runtime_comparison.csv) |
| Investigate ranking limitations | [Candidate pools](analysis/candidate_analysis/candidate_recall.csv) · [Oracle upper bound](analysis/candidate_analysis/oracle_ceiling.csv) · [Failure analysis](analysis/failure_analysis/) · [Anonymized cases](analysis/failure_analysis/case_studies.md) |
| Prepare the paper and defence | [Supporting evidence](paper_evidence.md) · [47 research claims](research_claims.csv) · [Figures](figure_index.md) · [Checklist at the time of validation](submission_readiness.md) |
| Review the development work | [Alexsandr's experiments](../Alexsandr/experiments/README.md) · [Ivan's work](../Ivan/session3/) · [Vladislav's work](../Vladislav/session3/) |

## What the two comparisons measure

| Comparison | Δ nDCG@10 | 95% CI | Holm-adjusted p-value |
|---|---:|---|---:|
| E29-generated minus E29-original | +0.002457 | [−0.002836, +0.007797] | 1.000000 |
| E29-generated minus Latest Buy | +0.030414 | [+0.017347, +0.043672] | 0.000145 |

The first row measures the effect of replacing the original descriptions with generated text, with a separate ranker trained for each version. The second row compares complete systems. The gain over Latest Buy is statistically significant. The evidence for a benefit from rewriting remains inconclusive.

![Distribution of paired E29 score differences](statistics/figures/02_e29.png)

## Sources and archive scope

- [6.5.1 · Protocol](audit/official_protocol.md) · [Leakage audit](audit/leakage_audit.md) · [6.5.2 · Baselines](stage652_report.md) · [6.5.3 · Reproducing E29](stage653_report.md).
- [6.5.4A · Collaborative filtering, hybrids and learning to rank](stage654a_report.md) · [6.5.4B · Semantic features](stage654b_report.md) · [6.5.4C · Reranking](stage654c_report.md).
- [6.5.5 · Metrics and failures](stage655_report.md) · [6.5.6 · Statistics](stage656_report.md) · [6.5.7 · Consistency checks](stage657_report.md).

Paths in the [research claims table](research_claims.csv) start at the repository root. In the [master results table](master_results.csv), `evaluator_json` points to the available evaluations. For CSV paths to the v2 package, including `official_score_source`, replace the first of the two identically named directories with `shared`. The `source_artifact` and `evaluated_csv` fields preserve the original paths and SHA hashes from local runs.

The six reference scores come from the [instructor's package](../shared/FAR_Trans_GSB_FKN_Final_433_v2/reference_metrics/result.json). The team's submission file is in [final/](../final/). Other per-user recommendations remain local.

Links to files omitted from the repository are marked as local. The [team snapshot manifest](run_manifest.json) records file checksums and the hash of the original Stage 6.5.7 manifest. Older reports describe the state of the project at the time of each check. For the compact E29 bundle, follow the [current instructions](../final/README.md).

Run `python research/verify.py` from the repository root to check the archive. The script needs only Python 3.11 and its standard library. It checks files against the manifest and lists the paths of any missing or modified files. You can run it without the dataset or machine learning packages.
