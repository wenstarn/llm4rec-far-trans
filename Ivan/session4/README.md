# Session 4 — FAR-Trans reranking on E29 candidates

We test whether the HW3 embedding reranker improves the fixed Top-50 from E29 Original and E29 Generated. Of 2,000 warm users, 234 bought an eligible asset in June 2021 (553 relevant user–asset pairs). Histories end before June 1. The primary metric is binary nDCG@10 averaged over all 2,000 users.

## Method

MaxSim takes the highest cosine similarity to the five most recent distinct purchases. MeanSim compares the candidate with their normalized mean embedding. Repeat-first moves those purchases to the front, retaining order within each group.

Fusion combines E29 with MaxSim, MeanSim or a binary recent-purchase indicator. Each signal is min-max normalized within the user's Top-50. The extra signal gets weight α. At α=1, HW3 rounds raw scores to six decimals and breaks ties by original candidate order.

## Requirements and commands

Use the Session 2 Python 3.12 environment (`requirements.txt`) on Apple Silicon with PyTorch MPS. Embedding cache misses require the pinned Qwen snapshot from Session 2. E29 uses frozen models in `final/` and Python 3.11. [Session 2 setup](../session2/README.md)

Run from the main repository root with the FAR-Trans CSVs in `data/`. The clone keeps replay outputs separate from published results.

```bash
set -eu
MAIN=$PWD
DATA=${DATA:-"$MAIN/data"}
IVAN="$MAIN/Ivan/session2/.venv/bin/python"
"$IVAN" -B -m unittest discover -s Ivan/session4/tests -v

RUN=$(mktemp -d)
git clone --quiet --no-hardlinks "$MAIN" "$RUN/repo"
cd "$RUN/repo"
S=Ivan/session4
mv "$S/results" "$RUN/published-results"
UV_PROJECT_ENVIRONMENT="$PWD/Alexsandr/.venv" uv sync --project Alexsandr --frozen --no-dev --python 3.11
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0

"$IVAN" -B "$S/run.py" --cache-root "$MAIN" --data-dir "$DATA" --e29-python "$PWD/Alexsandr/.venv/bin/python"
"$IVAN" -B "$S/i1.py" --data-dir "$DATA"
"$IVAN" -B "$S/fusion.py" I2 --data-dir "$DATA"
"$IVAN" -B "$S/fusion.py" I3 --data-dir "$DATA"
"$IVAN" -B "$S/analyze_fusion.py" --data-dir "$DATA"
```

## Results

- **I0 · Baselines.** All six HW3 methods reproduced their Top-10 rankings for all 500 reference users. [Baseline metrics](results/I0/metrics.csv)
- **I1 · Reranking.** MaxSim improved CBF nDCG@10 from 0.033021 to 0.040374. Both semantic methods scored below the original ranking on both E29 pools. [Reranker comparison](results/I1/metrics.csv)
- **I2 · Score fusion.** The prespecified E29 Generated + MaxSim (α=0.025) showed no confirmed improvement over E29 (paired Δ −0.000130, 95% CI −0.000368 to +0.000077). We selected α=0.20 after reviewing the development grid, so its intervals are nominal. [Primary comparison](results/I2/paired.csv) · [Exploratory comparison](results/I2/i2_alpha20_paired.csv)
- **I3 · History length.** We tested 1, 3, 5, 10 and all distinct purchases. For users with 6+ assets, shortening history from five to three helped both MaxSim and the binary control on E29 Generated at α=0.025. Their gains showed no confirmed semantic advantage (difference −0.000457, nominal 95% CI −0.001018 to +0.000011). [Depth comparisons](results/I3/i3_depth_paired.csv)

Intervals use 10,000 paired user bootstrap samples (seed 42). E29 Generated was selected on June development data. The full provenance of the external weights and Qwen's pretraining data could not be independently verified.

Git includes the aggregates in `results/`. Individual rankings and caches stay local in `outputs/`.
