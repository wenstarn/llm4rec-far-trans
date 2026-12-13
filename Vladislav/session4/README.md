# Homework 4 · Neklyudov Vladislav

VibeCoding Team 7 · FAR-Trans frozen-encoder comparison

## Research question · One to three distinct past buys

I carried forward my HW1 question. Does frozen Qwen3 improve nDCG@10 for users with one to three distinct eligible past buys? I kept the four HW2 metadata fields and the same centroid scorer in both arms. I used the June HW3 run to check the scoring and the September FKN roster to test the original comparison. [Paired results](results/V1/paired_results.csv)

| Protocol and scoring | Users | Mean paired Qwen3 minus one-hot nDCG@10 | 95% bootstrap interval | Qwen wins / losses / ties |
|---|---:|---:|---:|---:|
| June development, original | 1,378 | −0.00133 | [−0.00401, 0.00092] | 7 / 13 / 1,358 |
| June development, restored two-ISIN ties | 1,378 | −0.00033 | [−0.00244, 0.00131] | 5 / 5 / 1,368 |
| Official FKN `433_v2`, original | 23 | −0.09203 | [−0.13936, −0.05053] | 0 / 13 / 10 |

The saved runs give no evidence of a Qwen3 gain for this subgroup. Restoring the exact ties moved the June difference closer to zero. All 23 short-history users on the official roster had future truth, and one-hot won 13 of those comparisons. V1 uses the original scoring on FKN. [June ranking changes](results/V0.1/ranking_changes.csv) · [FKN configuration](results/V1/frozen_config.json)

Only aggregate results are included here. Keep full score matrices, customer-level rankings, and caches in the ignored `outputs/` directory. [Saved aggregates](results/) · [Tests](tests/)

## V0 · Reproducing HW3

The June development protocol uses a cutoff of 2021-06-01 and a purchase window of [2021-06-01, 2021-07-01). Six methods are evaluated on the first 100 and the first 2,000 users in the starter's deterministic roster of users with a purchase history. Each user receives a top-10 ranking drawn from all 767 eligible assets. One-hot and Qwen3 use the four input fields `assetCategory`, `assetSubCategory`, `sector`, and `industry`. The primary metric is mean binary nDCG@10, with a value of zero for users who have no relevant purchases. V1 covers the official September benchmark.

### Run from the repository root

Reuse the HW2 Python 3.12 environment and the extracted HW3 data. The four CSVs are `transactions.csv`, `asset_information.csv`, `customer_information.csv`, and `close_prices.csv`. Full reproduction uses Apple Silicon with MPS and the local `Qwen/Qwen3-Embedding-0.6B` snapshot at `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. If your data, Hub cache, or interpreter lives elsewhere, set `DATA_DIR`, `HF_CACHE`, or `PY` before running the block. To use a new activated environment, install `python -m pip install -r Vladislav/session4/requirements.txt` and set `PY=python`.

```sh
S=Vladislav/session4
DATA_DIR="${DATA_DIR:-$PWD/data/FAR-Trans}"
HF_CACHE="${HF_CACHE:-$PWD/Vladislav/session3/outputs/hf_http/hub}"
PY="${PY:-$PWD/Vladislav/session2/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTORCH_ENABLE_MPS_FALLBACK=0
"$PY" -B -m unittest discover -s "$S/tests" -v

mkdir -p "$S/outputs/V0"
R="$(mktemp -d "$S/outputs/V0/verify.XXXXXX")"
"$PY" -B "$S/run.py" --data-dir "$DATA_DIR" --hf-cache "$HF_CACHE" \
  --output-dir "$R/first" --results-dir "$R/first/aggregates"
"$PY" -B "$S/run.py" --data-dir "$DATA_DIR" --hf-cache "$HF_CACHE" \
  --output-dir "$R/second" --results-dir "$R/second/aggregates" --verify-against "$R/first"
"$PY" -B "$S/check_hw3.py" --data-dir "$DATA_DIR" --hf-cache "$HF_CACHE" \
  --output-dir "$R/second" --results-dir "$R/second/aggregates"
```

Both runs use local weights offline and get separate vector caches. The second run checks its output hashes against the first. The final command reuses the 143 saved vectors to check the rankings and paired summaries against the HW3 code. Fresh aggregates go under `$R/second/aggregates`. Keep `--results-dir` pointed at that fresh directory when verifying the saved tables.

## Methods and checks

- Popularity counts distinct historical buyers per asset. The starter's content-based filtering (CBF) baseline uses purchase frequencies and metadata tokens, including `marketID`. Latest Buy and Latest Buy or Sell rank by the date of the most recent qualifying event and fill the remaining slots by popularity.
- One-hot and Qwen3 use the same `assetCategory`, `assetSubCategory`, `sector`, and `industry` values. Missing values map to `[MISSING]`. HW2 serializes each tuple as four labeled lines with JSON-quoted values. Tuple order follows the first occurrence of each tuple when assets are traversed in ascending ISIN order.
- For both four-field models, the original HW2 function normalizes the asset vectors, averages one vector per distinct purchased ISIN, normalizes the resulting user profile, and computes cosine similarity in FP64. Ties are resolved by descending popularity and then ascending ISIN. All methods allow repeat purchases and rank the full eligible catalog.
- The experiments use `Evaluation.load` and `protocol_for` from HW3, Ivan's QwenEmbedder, and his cache with a namespace for the four fields. Inference uses FP16 with SDPA, a batch size of 8, left padding, explicit `position_ids`, last non-padding token pooling, and L2 normalization in FP32. Fixing `PYTHONHASHSEED` makes set iteration reproducible in the starter CBF.
- Each run checks both published protocol SHA-256 values, the date boundaries, membership of the short-history cohorts, and every top-10 ranking. The original starter CLI independently checks the four baselines on 100 users. Both recency rankings are checked against the starter for all 2,000 users. The HW3 check compares every rank for One-hot and Qwen3 and both paired summaries for users with short histories.

## V0 results and file formats

- `results/V0/table_results.csv` and `short_history_results.csv` contain one row per method and original cohort. A short history contains 1–3 distinct eligible ISINs in historical Buy events. `cohort_users` gives the size of the full cohort. `users` is the denominator for that row.
- Recall@10 is averaged across users, with zero for an empty target set. Nonempty-target averages, Repeat Recall, and Novel Recall use only users with at least one target of the corresponding type. The CSV files report each denominator. Catalog coverage is the fraction of the catalog appearing in at least one recommendation list. Boundary tie frequency is the fraction of users whose primary scores at ranks 10 and 11 are exactly equal before tie-breaking.
- `results/V0/diagnostics.json` records input hashes, subgroup sizes, model settings, metadata coverage, timings, determinism checks, and paired outcomes. `hw3_check.json` records the comparison with the original HW3 code and the hashes of the snapshot files.
- `outputs/V0/main/{100,2000}/` holds `protocol.json` with the ordered user and asset axes, full One-hot and Qwen3 score matrices (users × ISINs), `rankings.csv`, and `per_user.csv`. The run root contains both models' vectors by tuple. `metadata.json` maps each ISIN to its tuple row. The CBF and recency arrays use the axes from the 2,000-user protocol. Popularity is a single vector indexed by ISIN. Positive recency scores are the ordinal dates of the most recent events. Negative scores, used to fill remaining slots, are calculated as `popularity − max(popularity) − 1`. `evaluation_inputs.json` stores the histories and labels for re-evaluation. Git excludes these individual artifacts.

## V0.1 · Numerical stability of tied scores

For two unit-length historical vectors `x` and `y` with a nonzero sum, both dot products with the normalized centroid equal `(1 + x·y) / ‖x+y‖`. If the sum is zero, HW3 assigns a score of zero to every candidate. For each user with two distinct historical ISINs, V0.1 takes their two original V0 scores. Every candidate whose four-field tuple matches either historical tuple receives the arithmetic mean of those two scores. All other candidates retain their V0 scores. Both methods use the original ordering by score, popularity, and ISIN, at full precision without a tolerance threshold or rounding.

V0.1 checks both cohorts using their saved scores. In the archived 2,000-user run, the largest gap between scores that should have tied was `2.78e-15`. Restoring the ties changed Qwen3's top-10 order for 255 users, the set of recommended ISINs for 75, and nDCG@10 for 10. The one-hot rankings were identical. [Ranking changes](results/V0.1/ranking_changes.csv)

## V1 · Testing the original HW1 hypothesis

The primary measure is the mean paired difference in nDCG@10 (Qwen3 minus One-hot) for users with 1–3 distinct historical Buy ISINs. The original V0 configurations are evaluated on the 2,000 June users with purchase histories and the official FKN `433_v2` roster. The FKN cutoff is 2021-09-01, its purchase window is [2021-09-01, 2021-10-31), and the catalog contains 785 eligible assets. Ranking uses metadata and all historical Buy events strictly before the cutoff. The official roster selection window places no limit on the length of a user's history.

Each cohort is also evaluated on its nonempty-target subset. An empty target set contributes zero to the primary nDCG and Recall averages. Repeat and Novel Recall are averaged over users with at least one target of the corresponding type. The 95% confidence interval uses the 2.5th and 97.5th percentiles of 1,000 paired bootstrap resamples of users, sampled with replacement using seed 42. Each sampled user contributes both methods' results. A win, loss, or tie is determined by the sign of the individual difference before rounding.

The numerically stable variant is evaluated on the June development cohort. FKN uses the two original configurations.

### Reproducing V0.1 and V1

Continue in the same shell after the V0 commands. V0.1 reads the full scores from the second V0 run. V1 uses that run's `diagnostics.json`, `hw3_check.json`, and vector cache. The official stage uses MPS to encode one new tuple.

```sh
V0_DIR="$R/second"
V0_RESULTS="$V0_DIR/aggregates"
mkdir -p "$S/outputs/V1"
V1_RUN="$(mktemp -d "$S/outputs/V1/recheck.XXXXXX")"
AGG="$V1_RUN/results"
"$PY" -B "$S/stability.py" --v0-dir "$V0_DIR" --v0-diagnostics "$V0_RESULTS/diagnostics.json" \
  --output-dir "$V1_RUN/stability" --results-dir "$V1_RUN/stability_results"
"$PY" -B "$S/official_v1.py" freeze --v0-results "$V0_RESULTS" --results-dir "$AGG"
"$PY" -B "$S/official_v1.py" run --v0-dir "$V0_DIR" --v0-results "$V0_RESULTS" \
  --results-dir "$AGG" --output-dir "$V1_RUN/fkn" --data-dir "$DATA_DIR" --hf-cache "$HF_CACHE"
"$PY" -B "$S/v1_analysis.py" --development-dir "$V0_DIR/2000" --stability-dir "$V1_RUN/stability/2000" \
  --fkn-dir "$V1_RUN/fkn" --results-dir "$AGG"
"$PY" -B "$S/compare_v1.py" --fkn-per-user "$V1_RUN/fkn/per_user.csv" \
  --development-per-user "$V0_DIR/2000/per_user.csv" --result "$AGG/alexander_comparison.csv"
"$PY" -B -m unittest discover -s "$S/tests" -v
```

The [top-10 changes](results/V0.1/ranking_changes.csv), [nDCG changes](results/V0.1/table_results.csv), and [paired outcomes before and after the correction](results/V0.1/paired_results.csv) belong to V0.1. The local adjusted score matrices use the same axes as V0. `outputs/V0.1/{100,2000}/two_isin_changes.csv` records the original score gap and the changes for each two-ISIN case.

The [V1 results table](results/V1/table_results.csv) reports means for each method. The [paired results](results/V1/paired_results.csv) report differences, win/loss/tie counts, and intervals for all four metrics. `users` is the size of the selected cohort, and `paired_users` is the denominator for the metric. Each FKN cohort coincides with its nonempty-target subset. The CSV retains both rows so the same queries work across protocols. On the official roster, the groups with one, two, and three historical ISINs contain 7, 6, and 10 users, respectively.

The [frozen configuration](results/V1/frozen_config.json) records the model revision and the hashes of the code and official package files. The [prediction manifest](results/V1/prediction_manifest.json) links the configuration to both sets of predictions before the evaluator runs. Evaluator outputs are available for [One-hot](results/V1/evaluator_one_hot.json) and [Qwen3](results/V1/evaluator_qwen3.json). Locally, `outputs/V1/fkn/` contains each method's top-10 predictions, vectors, raw score matrices, the protocol with its ordered axes, histories, targets, and per-user metrics. All 143 shared vectors matched V0 bit for bit. One new tuple was encoded on MPS.

## V2 · Limitations of four-field metadata

V2 uses the June V0 results for 2,000 users, the stable Qwen3 rankings from V0.1, and `asset_information.csv`. For each of the 767 ISINs, it selects the latest record strictly before 2021-06-01. It checks the original four fields against the saved V0 tuple and applies the same missing-value handling to `assetName` and `marketID`. The catalog comparison measures how many assets the extra fields distinguish. The entire stage runs on CPU using saved scores and rankings.

V2 requires only the June V0 and V0.1 results. After running `stability.py` in the previous section, run the following in the same shell.

```sh
mkdir -p "$S/outputs/V2"
V2_RUN="$(mktemp -d "$S/outputs/V2/recheck.XXXXXX")"
"$PY" -B "$S/v2.py" --data-dir "$DATA_DIR" --v0-dir "$V0_DIR" \
  --v0-diagnostics "$V0_RESULTS/diagnostics.json" --stable-dir "$V1_RUN/stability/2000" \
  --output-dir "$V2_RUN/individual" --results-dir "$V2_RUN/aggregates"
"$PY" -B -m unittest discover -s "$S/tests" -p 'test_v2.py' -v
```

By default, the script reads `outputs/V0/main`, `results/V0/diagnostics.json`, and `outputs/V0.1/2000`. To use another copy of the June results, set `--v0-dir`, `--v0-diagnostics`, and `--stable-dir`. Published aggregates are in [results/V2](results/V2/). Local per-asset, per-user, and per-target files are in `outputs/V2/`.

- **V2.1. Metadata informativeness.** In `mean_group_size`, each group contributes once. In `mean_group_size_per_asset`, a group contributes once per asset it contains. The missingness results describe the association between field coverage and group size. [Field coverage](results/V2/field_coverage.csv) · [Three metadata schemas](results/V2/catalog_summary.csv) · [Group size distribution](results/V2/group_size_distribution.csv) · [Ten largest groups](results/V2/largest_groups.csv) · [Groups by missing-field count](results/V2/missingness.csv)
- **V2.2. Structural reachability.** Within each tuple, assets rank by descending number of historical buyers, then by ascending ISIN. An asset in position 11 or later within its tuple cannot enter the top 10 under this tie-break. For a user with T relevant assets, of which R are reachable, the numerator sums the discounts at the first min(R, 10) ranks. The denominator is the full ideal discounted cumulative gain (IDCG) for all T targets. The value is zero for an empty target set. This is an optimistic upper bound because it allows all reachable targets to rank first, regardless of group-order constraints. Repeat and Novel targets each have a separate maximum contribution using the same full IDCG. These maxima are not additive. [Bounds and denominators](results/V2/structural_limits.csv)
- **V2.3. Failure decomposition.** The unit of analysis is a unique user–target ISIN pair. The four categories are top-10 hits, structurally unreachable targets, reachable targets whose tuple appears in the top 10 through a different ISIN, and reachable targets whose tuple is absent from the top 10. Shares use all target pairs of the selected type in the selected cohort as the denominator. [Failure decomposition](results/V2/failure_decomposition.csv)
- **V2.4. Random ordering within tuples.** Each of the ten observed ranking positions keeps its tuple, including when tuples are interleaved. All assets within each group are permuted uniformly. If t of the group's m assets are relevant, the probability of a relevant asset at any one of its positions is t/m. Summing these probabilities with their rank discounts and dividing by the user's full IDCG gives the exact expected nDCG@10. Randomizing within a tuple can change an asset's position, so the bound for the fixed popularity tie-break applies only to the original ordering rule. [Expected and observed nDCG](results/V2/tie_sensitivity.csv)

The four fields distinguish 143 tuples across 767 assets. Adding `assetName` increases that to 683. Adding `marketID` as well brings it to 703. The fixed popularity and ISIN ordering blocks 373 assets from the top 10, but only one of the 553 relevant user–asset pairs is blocked that way. None of the 69 pairs for short-history users is blocked. The catalog count shows how often assets share identical inputs. The target counts show how often the fixed tie-break alone rules out a hit. [Catalog summary](results/V2/catalog_summary.csv) · [Relevant pairs](results/V2/structural_limits.csv)

In the local outputs, `asset_positions.csv` records each ISIN's tuple, group size, popularity, and within-group position. `target_pairs.csv` records the target type and outcome category for each method. `per_user.csv` contains the observed nDCG, expected nDCG, and optimistic bound. The [V2 diagnostics](results/V2/diagnostics.json) record input hashes, cohort sizes, checks for complete coverage of the target pairs, and integrity checks for earlier results.
