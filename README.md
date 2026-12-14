# FAR-Trans · VibeCoding Team 7

Ivan Nikulin, Vladislav Neklyudov and Alexsandr Golomazov

## Reproduce the final submission

**[Step-by-step instructions](final/README.md)** · [Source code](Alexsandr/src/official_final.py) · [Run configuration](final/run_config.json) · [Submission commit `b83c431`](https://github.com/wenstarn/llm4rec-far-trans/tree/b83c43102ba378a37a7de44bbe8b351cd2457cd3)

**E29-generated-tfidf** scored **0.5321461468978652** mean nDCG@10 across all 433 official users. The [submitted predictions](final/predictions.csv) contain 10 recommendations per user, or 4,330 data rows. The [official evaluator output](final/evaluation.json) records the score and the file's SHA-256 hash.

After setting up Python 3.11 and the [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/) as described in the guide, run this command from `Alexsandr/` with the project environment active.

```powershell
python -B -X faulthandler -m src.official_final --bundle
```

The CPU run rebuilds features and evaluates both E29 variants using saved CatBoost models and cached Qwen descriptions. It writes the results to `outputs/bundle_replay/`. No GPU or new LLM calls are required.

## Does rewriting asset descriptions improve ranking?

We selected E29 Generated on the June development cohort. On the official test cohort, it scored **0.002457** above E29 Original. The paired 95% bootstrap interval [−0.002836, +0.007797] includes zero, so the evidence for a benefit from rewriting is inconclusive.

The **0.030414** gain over Latest Buy measures the whole system. E24-coarse-0 had the highest observed test score (0.539922) among the 33 archived results. We kept the method selected in June.

| Explore the results | Where to start |
| --- | --- |
| Compare the methods | [Benchmark report](research/final_benchmark_report.md) and [scores for all 33 prediction sets](research/master_results.csv) |
| Check the evidence | [Paired comparisons](research/statistics/primary_comparisons.csv) and [figures, failure cases and 47 research claims](research/README.md) |
| Follow Alexsandr's experiments | [Stages 0–6](Alexsandr/experiments/README.md) and [1,321 experiment records](Alexsandr/results/README.md) |

## Original research hypotheses

These hypotheses draw on [Vladislav's Session 1 report](Vladislav/session1/session1_neklyudov_vladislav_report.pdf).

- **Vladislav** hypothesized that frozen Qwen3 embeddings would outperform one-hot metadata on nDCG@10 for users who previously bought one to three distinct assets, with the cosine ranker held fixed.
- **Ivan** hypothesized that an LLM reranking candidates using individual past purchases would improve nDCG@10 over the initial order by preserving interests lost when averaging embeddings.
- **Alexsandr** hypothesized that one-hot metadata could remain competitive with LLM embeddings because asset categories are broad and purchases concentrate on popular assets.

## Repository layout

- [Official evaluation package v2](shared/FAR_Trans_GSB_FKN_Final_433_v2/) contains the protocol, the 433 user IDs, the evaluator and reference scores.
- [Shared code](shared/) includes the instructor's starter and LLM baselines from [RecSys-LLMs](https://github.com/dryjins/RecSys-LLMs). See [version and license](shared/UPSTREAM.md).
- `shared/data/FAR-Trans/` holds the local dataset. Raw data, historical training caches and user-level intermediate files stay outside Git.
- [Ivan](Ivan/), [Vladislav](Vladislav/) and [Alexsandr](Alexsandr/) maintain their individual experiments in separate directories.
