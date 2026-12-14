# FAR-Trans · Alexsandr's experiments

[Stages 0–6](experiments/README.md) · [Official evaluation](../research/README.md) · [Reproduce E29](../final/README.md)

The commands below reproduce the original experiments and create run directories locally. You can review the saved results without training any models.

## Stage 0 · Data and baselines

This directory contains Alexsandr's uv project. Stage 0 covers the repository audit, three fixed cohorts, exploratory data analysis (EDA), recommendation validation and evaluation, four baselines from the instructor and two control methods from Vladislav.

### Run Stage 0

Run these commands in PowerShell from the repository root.

```powershell
Set-Location .\Alexsandr
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.cache/python"
$env:UV_NO_SYNC = '1'  # Keep the existing .venv and its optional packages
$env:PYTHONDONTWRITEBYTECODE = '1'
uv run python -m src.stage0 prepare
uv run python -m src.stage0 eda
uv run python -m src.stage0 baselines
uv run pytest -q
uv run ruff check .
```

To run a single cohort, add `--protocol dev_vladislav_2000`. To name a new run directory, add `--run-id name`. The default data directory is `../shared/data/FAR-Trans`. Override it with `--data-dir` or `FAR_TRANS_DATA_DIR`. See [configs/stage0.json](configs/stage0.json) for the settings.

The baseline runner starts the original CLI in a separate process with `PYTHONHASHSEED=0` by default. This fixes the iteration order of the CBF token set and leaves SHA-256 sampling unchanged. To reuse saved CLI output, pass `--starter-output dev_vladislav_2000=artifacts/starter_reference_2000` together with `--protocol dev_vladislav_2000`. The runner labels this as a reevaluation and leaves the original runtime unspecified.

- [Repository audit](experiments/review/stage0/repository_audit.md)
- [EDA and data dictionary](experiments/review/stage0/eda_report.md)
- [Evaluation protocol and time cutoff checks](experiments/review/stage0/evaluation_protocol.md)
- [Baseline reproduction](experiments/review/stage0/baseline_reproduction.md)

Stage 0 writes user lists, eligibility data and ground truth to `artifacts/splits` and EDA tables and figures to `artifacts/eda`. Each run under `experiments/stage0` stores predictions and per-user metrics in Parquet files. Summary CSV files are in `results`.

## Environment setup

Use Windows x64, Python 3.11.9 (downloaded automatically by uv) and uv 0.13.1. Allow space for the CUDA wheel download (about 2.6 GiB) and extraction. GPU runs require a compatible NVIDIA driver. The system CUDA Toolkit is optional.

Install uv with the official PowerShell installer.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Start at the repository root. The first command switches to `Alexsandr/` for the remaining commands in this section.

```powershell
Set-Location .\Alexsandr
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.cache/python"
uv sync --locked
uv run python --version
uv run python -c "import sys; print(sys.executable)"
uv run python scripts/check_environment.py
uv run pytest -q
uv run ruff check .
```

Set `UV_PYTHON_INSTALL_DIR` in each new PowerShell session to keep the managed Python installation inside the project directory. The uv cache is also local. You can use `uv run` without activating `.venv` manually. Avoid pointing `UV_PROJECT_ENVIRONMENT` at another project's environment. The check script verifies environment isolation.

uv always installs the core dependencies and includes the `dev` group by default. For classical methods alone, run `uv sync --locked --no-dev`. To include the optional `llm` group, use the following commands.

```powershell
uv sync --locked --group llm
uv run --group llm python scripts/check_environment.py --require-llm
uv run --group llm pytest -q
uv run --group llm ruff check .
```

Keep passing `--group llm` when running LLM code. A plain `uv run` may remove optional packages during synchronization. The `uv.lock` file pins all dependency groups. The setting `no-build = true` disables source builds. PyTorch 2.11.0 with CUDA 12.8 uses a dedicated explicit index. Other packages come from PyPI.

The `torch` and `transformers` versions match the instructor's `requirements.txt`. Earlier MPS instructions from teammates apply to macOS. These checks cover Windows and CUDA. The resolver selects a NumPy version compatible with Python 3.11 without pinning the team's 2.5.5 version. The environment excludes PEFT, TRL and bitsandbytes. Setup does not download any models.

If you already have the dataset elsewhere, point `FAR_TRANS_DATA_DIR` to the directory containing `transactions.csv`, `asset_information.csv`, `customer_information.csv` and `close_prices.csv`.

```powershell
$env:FAR_TRANS_DATA_DIR = 'D:\Project data\FAR-Trans'
uv run python scripts/check_environment.py
```

The absolute path above is an example. The code has no hard-coded absolute paths. Relative paths start at `Alexsandr/`. The environment check looks in `../shared/data/FAR-Trans`, `../data` and `../data/FAR-Trans`. If automatic discovery finds no data, the check reports `SKIP`. An invalid path set explicitly produces `FAIL`. This check covers file availability only. Stage 0 handles data exploration and validation.

A check reports `PASS` on success, `FAIL` on error and `SKIP` if it did not run. Any failure produces a nonzero exit code. The script tests NVIDIA and CatBoost GPU support explicitly and never falls back to CPU automatically. The `implicit` package uses CPU ALS, so GPU ALS is optional. The CUDA check multiplies matrices, synchronizes the device and compares the result with the CPU output. Importing the LLM packages does not load model weights.

The project directories are `src/`, `scripts/`, `tests/`, `configs/`, `notebooks/`, `experiments/` and `results/`. Short checks write results to `results/`, which can be versioned. Git excludes local caches, environments, data, secrets and weights. Keep large artifacts in the ignored `data/`, `weights/` or `.cache/` directories.

### References

- https://docs.astral.sh/uv/guides/integration/pytorch/
- https://pytorch.org/get-started/locally/
- https://pypi.org/project/implicit/ (prebuilt cp311 wheel for Windows)

### Environment checks from the original run

The sandbox initially blocked network access and the default uv directory. Installation succeeded with approved expanded access. Local `cache-dir` and `UV_PYTHON_INSTALL_DIR` settings kept writes out of the shared cache. On Windows, uv retried temporary file rename failures successfully.

During checks with Python 3.11.17, importing seaborn raised a `TypeError` in `inspect.cleandoc`. We recreated the environment with Python 3.11.9, pinned it with `uv python pin` and kept the same `uv.lock`. We added a smoke test that imports all core dependencies and lets errors surface.

Additional diagnostics showed intermittent failures when importing matplotlib or PyTorch after running CPU ALS with two latent factors. We switched the synthetic environment check to 16 factors. The change to Python 3.11.9 alone does not establish that the underlying issue is resolved.

The final ALS check uses the direct CPU solver (`use_cg=False`), 16 factors and 3 iterations. The full LLM check and all 8 smoke tests passed without warnings in this configuration. We previously observed instability with the conjugate gradient solver on a tiny matrix. The direct solver is a workaround for the smoke test. The cause of the native failures remains unknown.

## Stage 1 · Recency, frequency and popularity

Run these commands from `Alexsandr/` with the existing `.venv`.

```powershell
$env:UV_NO_SYNC = '1'
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.cache/python"
$env:PYTHONHASHSEED = '0'
$env:PYTHONMALLOC = 'malloc'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'

uv run python -X faulthandler -m src.stage1 --checks
uv run python -m src.stage1 --protocol dev_vladislav_2000 --experiment E04
uv run python -m src.stage1 --protocol dev_ivan_500 --best-configs
uv run python -m src.stage1 --config configs/stage1_selected.json
uv run pytest -q
uv run ruff check .
```

The `--checks` option adds the nested June cohorts and five historical windows from Stage 0. Use `--experiment all` for the main June grid search alone. Use `--experiment E04` to repeat the fixed grid for that family or `--best-configs` to rerun the best June configurations under the selected protocol. The `--config` option takes one JSON file with model parameters.

After a run, find the relevant configuration in the CSV. Pass its directory to `--reevaluate`. The directory must contain `predictions.parquet`, `candidates.parquet` and `run.json`.

```powershell
$run = 'experiments/stage1/stage1-reference-5'
$best = Get-Content "$run/best_configs.json" -Raw | ConvertFrom-Json
$winner = $best.winner_rows.($best.selected).artifact
uv run python -m src.stage1 --reevaluate "$run/dev_vladislav_2000/$winner"
uv run python -m src.stage1 --report $run
```

### Reports and artifacts

- [Study results](experiments/review/stage1/stage1_recency_frequency.md)
- [Analysis of ranking changes](experiments/review/stage1/stage1_failure_analysis.md)
- [All measurements](results/stage1_results.csv)
- [Selected hyperparameters](results/stage1_best_configs.json)

The selected run directory contains the protocols, top 10 and top 100 recommendations, per-user metrics, settings and separate timing measurements. For the best models in the June grid search, it also contains dense scores, score components and mappings.

`Features.rank` sorts the entire catalog by descending score. For fallback items tied at zero, it breaks ties by the selected popularity measure, then by the historical number of distinct buyers, then by ISIN. Use `--report --refresh-analysis` to rebuild the June diagnostic tables from the original transactions and saved per-user metrics.

## Stage 2 · Collaborative filtering

Start PowerShell at the repository root and use the existing uv environment.

```powershell
Set-Location '.\Alexsandr'
$env:UV_NO_SYNC = '1'
$env:PYTHONHASHSEED = '0'
$env:PYTHONMALLOC = 'malloc'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

uv run pytest -q
uv run ruff check .
uv run python -X faulthandler -m src.stage2 --checks --matrices --run-id cf-matrices
uv run python -X faulthandler -m src.stage2 --experiment E07 --run-id cf-als
uv run python -X faulthandler -m src.stage2 --experiment all --cohorts --historical --run-id cf-reproduction
uv run python -X faulthandler -m src.stage2 --resume --run-id cf-reproduction
uv run python -m src.stage2 --report experiments/stage2/cf-reproduction
```

The search uses `dev_vladislav_2000` by default. Add `--cohorts` for two nested cohorts and `--historical` for five fixed historical windows. Stage 2 excludes August.

- To run a single model, use `--config path.json` with the same structure as a model family entry in `best_configs.json`.
- To evaluate fixed parameters and skip the hyperparameter search, pass `--best-configs experiments/stage2/stage2-reference/best_configs.json`.
- To reevaluate a run, pass `--protocol <ID> --reevaluate <directory>`. The directory must contain `run.json` and `predictions.parquet`.
- Choose an unused `--run-id` for a new run. To continue an existing run, reuse its ID with `--resume`.

Stage 2 reads data from `../shared/data/FAR-Trans` and stores artifacts and models under `experiments/stage2/<run-id>`. Each cutoff has its own `mapping.json`. The `models/<cutoff>/<digest>` directories hold weights, configuration and provenance. Result directories contain top 10 recommendations, per-user metrics and metrics for each configuration.

For the June finalists, the archive also includes the top 100 recommendations, raw scores, support, bootstrap results, case studies and diagnostics for the union of candidate sets. Use `src.stage2_features.model_pair_features` to retrieve the raw score and rank for a given user–ISIN pair.

- [Stage 2 report](experiments/review/stage2/stage2_collaborative_filtering.md)
- [All scores](results/stage2_results.csv)
- [Fixed parameters](experiments/review/stage2/best_configs.json)

## Stage 3 · Hybrid scoring

Run these commands in PowerShell from the repository root.

```powershell
Set-Location .\Alexsandr
$env:UV_NO_SYNC = '1'
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.cache/python"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONMALLOC = 'malloc'
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

uv run python -X faulthandler -m src.stage3 --checks --run-id stage3-local-checks
uv run python -X faulthandler -m src.stage3 --benchmark --run-id stage3-local-benchmark
uv run python -X faulthandler -m src.stage3 --experiment E14 --run-id stage3-local-e14
uv run python -X faulthandler -m src.stage3 --experiment all --run-id stage3-local
uv run python -X faulthandler -m src.stage3 --best-configs experiments/stage3/stage3-local/best_configs.json --cohorts --historical --run-id stage3-local-validation
uv run python -m src.stage3 --report experiments/stage3/stage3-local
```

To resume an interrupted run, reuse its original `--run-id`.

```powershell
uv run python -X faulthandler -m src.stage3 --resume --run-id stage3-local
uv run python -X faulthandler -m src.stage3 --resume --run-id stage3-local-validation
```

The `--experiment` option also accepts `E15`, `E16`, `E17`, `E18`, `E19`, `fallback` and `history` in place of `E14`. For `E18`, `E19` and `history`, the CLI builds the required paired controls for June. To run a single configuration, supply a JSON file containing either the recipe or the `config` field from `run.json`.

```powershell
$best = Get-Content -Raw results/stage3_best_configs.json | ConvertFrom-Json
$config = Join-Path $PWD (Join-Path $best.picks.overall.artifact 'run.json')
uv run python -X faulthandler -m src.stage3 --config $config --run-id stage3-local-one
uv run python -X faulthandler -m src.stage3 --best-configs results/stage3_best_configs.json --experiment coverage --run-id stage3-local-coverage
uv run python -X faulthandler -m src.stage3 --best-configs results/stage3_best_configs.json --experiment ablation --run-id stage3-local-ablation
```

The run records `request.json`, source provenance and the protocol. It writes a separate `run.json` after saving the top 10 recommendations, top 100 indices and per-user metrics. The `--resume` option checks the configuration and protocol fingerprint and reuses completed checkpoints. To reconstruct a finalist's saved ranking, use `top100.parquet`, the recipe and `sources.json`.

The `experiments/stage3/stage3-reference` directory contains the June search and diagnostics. The `experiments/stage3/stage3-validation` directory contains results for the fixed configurations on two nested and five historical cohorts. Summary tables are in `results` and the run directories.

- [Main report](experiments/review/stage3/stage3_hybrid_scoring.md)
- [Failure analysis](experiments/review/stage3/stage3_failure_analysis.md)
- [Stage 3 checks](experiments/review/stage3/stage3_checks.md)
- [Feature schema for user–ISIN pairs](configs/stage3_feature_schema.json)

## Stage 4 · CatBoostRanker

Start PowerShell at the repository root. After setting the environment variables, a single `uv run` command runs the entire stage.

```powershell
Set-Location .\Alexsandr
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:PYTHONMALLOC = 'malloc'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = Join-Path $PWD '.venv\Lib\site-packages'
$stage4Python = Join-Path $PWD '.cache\python\cpython-3.11.17-windows-x86_64-none\python.exe'
uv run --no-project --python $stage4Python python -X faulthandler -m src.stage4 --experiment all --device auto --run-id stage4-reference --resume
```

Repeat the same command after an interruption. Locks prevent simultaneous runs with the same ID. Checkpoints verify SHA-256 hashes for input snapshots, batches, models and evaluation results.

On this Windows installation, a long-running Python 3.11.9 process encountered an access violation during data processing. The command above uses the existing Python 3.11.17 installation with packages from the current `.venv` and the system memory allocator. Loading snapshots and training run in separate processes.

The [Stage 4 configuration](configs/stage4.json) limits each run to 27 training jobs, 400 trees per configuration and 10 hours for the search phase. If resources are insufficient for the full training set, the runner uses a fixed sample of negative pairs. Validation and June development use the entire eligible catalog.

April validation determines the objective, parameters, tree count and final recipe. The runner retrains the main model with the April groups and the selected number of trees. It evaluates both versions in June. Stage 4 excludes August.

Follow progress in `experiments/stage4/stage4-reference/logs/progress.log`. The report is in `experiments/stage4/stage4-reference/stage4_catboost_ranker.md`. The same run directory holds configurations, CBM models, top 10 and top 100 recommendations, scores and per-user metrics. Use the following commands to rebuild the report from saved results.

```powershell
$env:PYTHONMALLOC = 'default'
uv run --no-project --python $stage4Python python -m src.stage4 --report-only --run-id stage4-reference
```

The `--checks` and `--smoke-test` diagnostics have separate default run IDs. Use `--prepare-features` to prepare historical batches before the search. Feature generation accepts only transaction history, dated metadata and prices. For the matched control, the runner saves the schema, training pairs and labels alongside the mapping for each cutoff.

[Stage 4 checks and resource estimates](experiments/review/stage4/stage4_checks.md)

## Stage 5 · LLM encoder features

Run this PowerShell command from the repository root to start the reference experiment in the existing `.venv`. On the first run, Hugging Face downloads about 5.3 GB to the default cache or the directory specified by `HF_HOME`.

```powershell
Set-Location '.\Alexsandr'; $env:PYTHONHASHSEED='0'; $env:PYTHONMALLOC='malloc'; $env:PYTHONDONTWRITEBYTECODE='1'; uv run --no-sync python -X faulthandler -m src.stage5 --experiment all --device auto --run-id stage5-reference --resume
```

To resume, repeat the command with the same `--run-id`. The `PYTHONMALLOC=malloc` setting retains the workaround for native Windows failures tested in Stage 4. Stage 5 reads the archived Stage 4 models and cohorts and writes batches with additional features to its own directory. It verifies the original rows and feature values for each batch.

The main comparison uses the fixed E25 and E30 models before refitting. E25 uses the full E24 feature set. The search uses April validation data to select parameters. Evaluation uses June data, and the August holdout remains untouched.

The plan covers 34 CatBoost training runs across E25–E30, matched controls, parameter search, random seeds, refitting and ablations. The `--embedding-4b` flag adds a 35th run and downloads about 8.1 GB if the weights are missing. The runner stores that result alongside the fixed E30 result for the 0.6B model.

- [Experiment settings](configs/stage5.json)
- [Required model revisions and parameters](configs/stage5_models.json)
- [Checks and resource estimates](experiments/review/stage5/stage5_checks.md)
- Progress log — `experiments/stage5/stage5-reference/logs/progress.log`
- Final report — `experiments/stage5/stage5-reference/stage5_llm_encoder.md`
- Predictions, CBM models, metrics, plots and checkpoints — `experiments/stage5/stage5-reference`

From `Alexsandr/`, run `uv run --no-sync python -m src.stage5 --checks` for diagnostics. The same module supports `--smoke-test`, `--prepare-embeddings`, `--prepare-features`, `--experiment E30` and `--report-only --run-id stage5-reference`.

The smoke test uses a small fixed sample and synthetic vectors for its CatBoost training runs. When models are available in the local cache, it also runs a short inference check with those models. The standard reference run uses real Qwen inference throughout.

## Stage 6 · LLM reranking

A single run prepares fixed candidate pools, runs model inference, selects settings on the April cohort and evaluates them on 2,000 June users. The saved E24-coarse-0 model generates the main pool before refitting. The April cohort consists of the first 500 warm users ordered by their Stage 0 hashes. The pilot uses the first 100 of those users.

```powershell
Set-Location '.\Alexsandr'; $env:PYTHONHASHSEED='0'; $env:PYTHONMALLOC='malloc'; $env:PYTHONDONTWRITEBYTECODE='1'; uv run --no-sync python -X faulthandler -m src.stage6 --experiment all --device auto --run-id stage6-reference --resume
```

The same command downloads missing weights according to the [model manifest](configs/stage6_models.json). On an RTX 4080 Laptop GPU, expect about 9.3 GB of downloads if neither E31 nor E33 is cached. The runner skips E32 because of the size of the BF16 weights and the lack of a tested 4-bit backend for Windows. The LLMRank replication uses the saved Qwen3-1.7B model for 30 of the original 500 users. At K=50, E31 requests only the top 10 items and keeps the remaining items in their original order.

Each session has a 6-hour budget. The runner records the initial timing in `benchmark.json`. If the estimated runtime exceeds 85% of the budget, both rankers switch to a smaller grid with K=20. The main cohort still contains 2,000 users.

Repeat the command after a pause or interruption. SQLite transactions save pointwise batches and each completed listwise request. As in Stage 5, the runner uses `PYTHONMALLOC=malloc` and restarts the worker after a native Windows failure.

- [Settings](configs/stage6.json)
- Progress log — `experiments/stage6/stage6-reference/logs/progress.log`
- Report — `experiments/stage6/stage6-reference/stage6_report.md`
- Cache and checkpoint — `experiments/stage6/stage6-reference/inference.sqlite3`
- Single-example check — `experiments/stage6/stage6-reference/personal_verification.json`

If Python 3.11.9 encounters a native Windows failure, you can resume from the repository root in Git Bash using the existing Python 3.11.17 installation. The command loads packages from the current `.venv` and reuses the checkpoint identified by `--run-id`.

```bash
PYTHONPATH="$(cygpath -aw "$PWD/Alexsandr/.venv/Lib/site-packages")" PYTHONHASHSEED=0 PYTHONMALLOC=default PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --directory ./Alexsandr --no-project --python ./.cache/python/cpython-3.11.17-windows-x86_64-none/python.exe python -X faulthandler -m src.stage6 --experiment all --device auto --run-id stage6-reference --resume
```

The same module supports `--checks`, `--prepare-candidates`, `--offline-smoke`, `--smoke-test` and `--report-only`. Use a separate `--run-id` for diagnostic runs. The `--experiment E31` and `--experiment E33` options run the April pilot. Use `--experiment E34` to tune score fusion on April data.

To check an existing checkpoint, add `--resume-check` to the command with its `--run-id`. If April tuning is complete, the check loads the fixed parameters and evaluates E33 on three June users. While tuning is incomplete, it checks the first three April requests for each ranker.
