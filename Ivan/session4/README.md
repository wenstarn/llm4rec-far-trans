# Ivan · Session 4

This study tests whether Ivan's HW3 embedding reranker transfers to the stronger candidate pools from E29 Original and E29 Generated. Comparing each reranker with the original E29 ranking and a binary repeat-purchase control helps distinguish the contribution of semantic similarity from the effect of repeat purchases.

## Protocol and methods

The development set uses the June FAR-Trans split. User histories contain eligible Buy transactions strictly before June 1, 2021. Targets are distinct eligible assets bought in the interval [2021-06-01, 2021-07-01). The starter selects warm users in order of the SHA-256 hash of `42:<user_id>`. The main cohort contains 2,000 users, 234 users with at least one target, 767 eligible assets and 553 relevant user–ISIN pairs. The HW3 reproduction uses the first 500 users, of whom 62 have targets. The official evaluation cohort is outside the scope of this study.

Each ISIN appears once in a user's history. Assets are ordered by their most recent Buy date, newest first, with ties broken by ISIN in ascending order. MaxSim takes the maximum cosine similarity between a candidate and any asset in the history. MeanSim compares the candidate with the L2-normalized centroid of the history. Both methods use the same normalized FP32 vectors.

The primary metric is mean binary nDCG@10 across all users. Users with no targets contribute zero. For nDCG, `nonempty` includes users with at least one target of any type. Recall@10 and IDCG account for all eligible targets, including those outside the Top-50. Repeat Recall and Novel Recall use targets of their respective types. The conditional `*_recall_at_10_nonempty` metrics average over users with at least one target of the corresponding type. A zero denominator gives a score of zero. Recent-5, Older and Novel form a fixed partition based on the full history, regardless of the history depth used for ranking. Their nDCG contributions share the same user-level IDCG. The oracle can place only assets from the original Top-50 among its hits.

Paired comparisons use per-user nDCG differences and count wins, losses and ties with a tolerance of 1e-12. Percentile 95% confidence intervals (CIs) use 10,000 bootstrap samples drawn with replacement from users within the group, with `default_rng(42)`.

## I0 · Reproduction

Both cohorts were evaluated with Popularity, CBF, Latest Buy, Latest Buy or Sell, MaxSim and MeanSim. The semantic methods use the original CBF Top-50 and up to five distinct assets from the user's most recent purchases. For the 2,000-user cohort, the two saved E29 CatBoost models each score all 767 assets and produce their own ordered Top-50 pools. I0 builds eight collaborative filtering components and derives TF-IDF features from the original descriptions or the saved generated descriptions. August data are used in I0 only to check coverage of the description bank.

The HW3 reproduction matched all 3,000 user-level Top-10 rankings and all 500 ordered CBF Top-50 pools. On the June cohort, E29 Original and E29 Generated achieved nDCG@10 of 0.059083 and 0.060318, respectively. Ivan's CBF scored 0.033021163 in Python 3.12. The same starter scored 0.033049393 in Python 3.11, and the `stage0-reconfirmed` archive reports 0.032983928. All primary comparisons use the same CBF ranking from Python 3.12.

## I1 · Full semantic reranking

Within each pool, every method receives the same 50 candidates from I0. Original preserves their order. Repeat-first promotes candidates among the user's five most recently purchased distinct assets, preserving the original order within both groups. MaxSim and MeanSim apply the HW3 method to the same pool. After Python's `round(raw_score, 6)`, ties retain the candidate generator's original order.

| Top-50 source | Original | Repeat-first | MaxSim | MeanSim |
|---|---:|---:|---:|---:|
| CBF | 0.033021 | 0.042026 | 0.040374 | 0.039601 |
| E29 Original | 0.059083 | 0.059411 | 0.055654 | 0.052251 |
| E29 Generated | 0.060318 | 0.060254 | 0.056444 | 0.052405 |

## I2 · Score Fusion

The raw E29 score and the additional signal (MaxSim, MeanSim or Recent) are independently min-max normalized within each user's Top-50. A constant signal receives a normalized value of 0.5. Recent indicates whether a candidate is among the user's five most recently purchased distinct assets. The final score is `(1-alpha)*E29_norm + alpha*extra_norm`. At α=0, fusion reproduces E29. For 0<α<1, the sort key is the unrounded FP64 score. At α=1, a separate branch applies `round(raw_score, 6)` to reproduce HW3. Equal keys retain the original E29 order.

The prespecified configuration was **E29 Generated + MaxSim, α=0.025, history depth 5**. Its nDCG@10 was 0.060188. The difference relative to E29 was −0.000130, with a 95% CI of [−0.000368, +0.000077]. MaxSim, Recent and E29 retrieved the same 322 relevant pairs. Their nDCG differences came entirely from the positions of those hits.

The weight **α=0.20 was selected after reviewing the development grid** (0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.50, 1). Generated + MaxSim scored 0.060886. The difference was +0.000568 [−0.000167, +0.001354] relative to E29 and +0.000624 [+0.000159, +0.001184] relative to Recent. In the latter comparison, one additional hit and changes in the positions of retained hits increased the Novel contribution by 0.000369. The Repeat contribution increased by 0.000256. These exploratory intervals are nominal and do not account for configuration selection. The results do not establish an improvement over the original E29 ranking.

## I3 · History Length Ablation

For MaxSim, MeanSim and the binary Recent control, both pools were evaluated with the 1, 3, 5 and 10 most recently purchased distinct assets and with the full distinct Buy history, at α=0.025, 0.10 and 1. The 6+ group contained 357 users, 135 of whom had targets. For E29 Generated at α=0.025, reducing the depth from 5 to 3 increased mean nDCG@10 by +0.001382 for MaxSim and +0.001839 for Recent. The mean paired difference between these effects (Interaction) was −0.000457, with a nominal 95% CI of [−0.001018, +0.000011]. The interaction was nonzero for 13 users. These results do not establish a benefit specific to semantic similarity when shortening the history. For the 1,378 users with 1–3 distinct historical purchases, depths 3 and 5 produced identical full rankings and per-user metrics within each method.

Rounding affects positions under full reranking. For Generated + MaxSim at depth 5, using the unrounded key would change the Top-10 order for 715 users while preserving Top-10 membership for everyone, and would lower nDCG by 0.001740. The results directory contains the comparison across all depths in `I3/tie_rounding.csv`.

E29 Generated was also selected on the June development set. The local feature sources, dates and available manifests can be verified. The full history of how the external weights were produced and the contents of Qwen's pretraining data could not be independently verified.

## Files

| Path | Contents |
|---|---|
| `run.py`, `ivan.py`, `e29.py`, `check_cbf.py`, `analyze.py` | Generate and evaluate I0 rankings and compare them with archived results |
| `i1.py`, `i1_stats.py`, `fusion.py`, `fusion_metrics.py` | I1–I3 ranking, metrics and bootstrap comparisons |
| `analyze_fusion.py`, `fusion_comparisons.py` | Additional I2/I3 tables based on saved rankings and June targets |
| `results/I0/` | `metrics.csv` (14 rows), `diagnostics.json`, the `ivan_replay.json` and `e29_replay.json` manifests, and the `cbf_python311.json` check |
| `results/I1/` | `metrics.csv` (12 variants), `paired.csv`, `history.csv` and `diagnostics.json` |
| `results/I2/`, `results/I3/` | Each stage contains `metrics.csv`, `paired.csv`, exploratory maxima in `best.csv`, and `diagnostics.json`. I2 contains 48 variants. I3 reports 90 for the full cohort and the same 90 for the 6+ group. |
| `results/I2/i2_*.csv` | `alpha20_paired` and `alpha_dynamics` give paired comparisons and scores across weights. `ranking_changes`, `hit_transitions`, `change_metrics` and `contribution_ci` cover changes in Top-10 rankings, relevant pairs, recall and nDCG contributions. |
| `results/I3/i3_depth_*.csv` | `groups` gives group means. `paired` reports six contrasts and the Interaction for each group. |
| `results/I3/tie_rounding.csv`, `results/I3/history_context.json` | Sensitivity to rounding (unrounded minus saved), history characteristics, pool coverage and constant signals |
| `outputs/` | Local NPZ files with user and catalog axes, individual rankings and metrics, scores, caches, features and environments. Git ignores this directory. |
| `tests/` | Synthetic tests of the methods and reproduction workflow |

## Reproducing the results

A full run requires the four FAR-Trans source files (`transactions.csv`, `customer_information.csv`, `asset_information.csv`, `close_prices.csv`), the repository code and the frozen E29 models. The HW3 environment uses Python 3.12 with the dependencies in `requirements.txt`. I0, I1 and I3 require MPS. On a cache miss, I0 reads the local snapshot of `Qwen/Qwen3-Embedding-0.6B` at revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` from `$MAIN/Ivan/session2/outputs/hf_cache`. E29 dependencies are pinned in `Alexsandr/uv.lock` for Python 3.11. The original experiments used base commit `194fd810931b9e7b28f770b14511ab6c890ec76b`.

Run the commands from the root of the source worktree. The copy uses the same HEAD and the current Session 4 source files, including local edits. Each stage reads the standard `outputs/` and `results/` directories **in the copy**. `MAIN` points to the main working copy with Ivan's environment and data. Set `DATA` if the CSV files are elsewhere.

```bash
set -eu
SRC=$(git rev-parse --show-toplevel)
MAIN=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
DATA=${DATA:-"$MAIN/data"}
IVAN="$MAIN/Ivan/session2/.venv/bin/python"
RUN=$(mktemp -d)
git clone --local "$SRC" "$RUN/repo"
cd "$RUN/repo"
test "$(git rev-parse HEAD)" = "$(git -C "$SRC" rev-parse HEAD)"
S="$PWD/Ivan/session4"
if [ -d "$S" ]; then mv "$S" "$RUN/session4-from-commit"; fi
mkdir -p "$S/tests"
cp "$SRC"/Ivan/session4/*.py "$SRC/Ivan/session4/requirements.txt" "$S/"
cp "$SRC"/Ivan/session4/tests/*.py "$S/tests/"

E29="$SRC/Ivan/session4/outputs/.venv-e29/bin/python"
if [ ! -x "$E29" ]; then
  export UV_PROJECT_ENVIRONMENT="$RUN/e29-venv"
  uv sync --project Alexsandr --frozen --no-dev --python 3.11
  E29="$UV_PROJECT_ENVIRONMENT/bin/python"
fi
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
"$IVAN" -B "$S/run.py" --cache-root "$MAIN" --data-dir "$DATA" --e29-python "$E29"
"$IVAN" -B "$S/i1.py" --data-dir "$DATA"
"$IVAN" -B "$S/fusion.py" I2 --data-dir "$DATA"
"$IVAN" -B "$S/fusion.py" I3 --data-dir "$DATA"
"$IVAN" -B "$S/analyze_fusion.py" --data-dir "$DATA"
```

I0 creates the local matrices, cache and manifests for later stages. When comparing runs, check the metrics and the hashes of the ordered rankings. The file-level SHA hashes of new NPZ files and manifests also depend on runtime and code version. The published manifests describe the original run. When rerunning I1, I2 or I3 separately, `--run-id` sets the output location. For I3, `--i2-run-id` selects the I2 run used for comparison. The additional analysis reads the standard I2/I3 outputs from the same run and writes only new tables.

**Re-evaluating an existing I0 run.** The inputs are the same four CSV files and the NPZ files for both cohorts under `$S/outputs/`. The command reads the matrices and writes per-user results and aggregates to a fresh local directory.

```bash
CHECK=$(mktemp -d "$S/outputs/recheck.XXXXXXXX")
"$IVAN" -B "$S/analyze.py" --data-dir "$DATA" --output-dir "$S/outputs" \
  --per-user-dir "$CHECK/users" --results-dir "$CHECK/aggregates"
```

For an optional Top-10 comparison with the HW3 archive, pass `--hw3-predictions "$MAIN/Ivan/session3/results/final_results/evaluation/predictions.csv"`. The archive is optional for ordinary evaluation. The full `run.py` workflow uses it automatically when available.

Run the tests from the root of the experiment copy with `"$IVAN" -B -m unittest discover -s Ivan/session4/tests -v`.
