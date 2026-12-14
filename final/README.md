# Reproduce the E29 predictions

[Submission commit `b83c431`](https://github.com/wenstarn/llm4rec-far-trans/tree/b83c43102ba378a37a7de44bbe8b351cd2457cd3) · [Python entry point](../Alexsandr/src/official_final.py) · [Run configuration](run_config.json) · [Locked dependencies](../Alexsandr/uv.lock)

The team's [predictions.csv](predictions.csv) contains only **E29-generated-tfidf**, with one header and 4,330 data rows for 433 users. The second model provides the original-text control for the paper.

| Method | Role | Official mean nDCG@10 | Evaluator output |
| --- | --- | ---: | --- |
| E29-generated-tfidf | Submitted method | 0.5321461468978652 | [evaluation.json](evaluation.json) |
| E29-original-tfidf | Matched control | 0.5296890516355106 | [matched_control_evaluation.json](matched_control_evaluation.json) |

Use **Windows PowerShell, Git, Python 3.11 and uv**. Start in the repository root and run the steps in the same PowerShell session. Step 1 works without the dataset. Steps 2 and 3 regenerate and verify both prediction files on CPU.

## 1. Set up the environment and check the saved files

For the exact version used in the paper, use a fresh Git clone at `b83c43102ba378a37a7de44bbe8b351cd2457cd3`. The `git_commit` field in [run_config.json](run_config.json) records the environment of the earlier archived run.

```powershell
$repo = (Get-Location).Path
$env:UV_PROJECT_ENVIRONMENT = Join-Path $repo 'Alexsandr/.venv-bundle'
$python = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts/python.exe'
Push-Location (Join-Path $repo 'Alexsandr')
try {
    uv sync --frozen --group dev
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    & $python -B -m pytest -q tests/test_official_bundle.py
    if ($LASTEXITCODE -ne 0) { throw 'Bundle checks failed' }
} finally {
    Pop-Location
}
```

Expect **3 tests to pass**. They check the official user list, prediction format and checksum, both saved models, training and validation windows, and rejection of missing or corrupted cache entries.

## 2. Regenerate predictions on CPU

Download [FAR-Trans](https://researchdata.gla.ac.uk/1658/) separately. Place the four original files directly under `shared/data/FAR-Trans/` in the repository.

```text
shared/data/FAR-Trans/
    transactions.csv
    asset_information.csv
    customer_information.csv
    close_prices.csv
```

Keep the original file bytes, including line endings. The [official protocol](../shared/FAR_Trans_GSB_FKN_Final_433_v2/protocol.json) specifies their SHA-256 hashes.

```powershell
$env:PYTHONHASHSEED = '0'
$env:PYTHONMALLOC = 'malloc'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
Push-Location (Join-Path $repo 'Alexsandr')
try {
    & $python -B -X faulthandler -m src.official_final --bundle
    if ($LASTEXITCODE -ne 0) { throw 'E29 replay failed' }
} finally {
    Pop-Location
}
```

The script rebuilds features for all 785 eligible assets, fits eight collaborative filtering models on pre-cutoff events, scores both E29 variants, and runs the [official evaluator](../shared/FAR_Trans_GSB_FKN_Final_433_v2/fkn_final_evaluate.py) on each CSV. The saved CatBoost weights and cached descriptions let it run without a GPU, CUDA or new Qwen calls.

The default output directory is `outputs/bundle_replay/`. A repeat run overwrites the previous replay files. To keep runs separate, pass `--output-dir` with a fresh directory and update `$out` in step 3 accordingly. Keep `--bundle` enabled. The original generation mode requires additional local archives and the language model.

## 3. Verify both CSV files

Compare the SHA-256 of each new CSV with the value recorded in its archived evaluator output. The printed metrics should match the table above.

```powershell
$out = Join-Path $repo 'outputs/bundle_replay'
foreach ($prefix in '', 'matched_control_') {
    $name = "${prefix}evaluation.json"
    $expected = Get-Content -Raw -LiteralPath (Join-Path $repo "final/$name") -ErrorAction Stop | ConvertFrom-Json
    $report = Get-Content -Raw -LiteralPath (Join-Path $out $name) -ErrorAction Stop
    $actual = $report | ConvertFrom-Json
    $csv = Join-Path $out "${prefix}predictions.csv"
    $hash = (Get-FileHash -LiteralPath $csv -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($hash -ne $expected.predictions_sha256 -or $hash -ne $actual.predictions_sha256) {
        throw "SHA-256 mismatch for $csv"
    }
    Write-Output $report
}
```

The expected SHA-256 for the submitted CSV is `03f08d4e4334347b54088418802a9b8fc49ccbb8c549ae44175813ae012cbdb9`.

## What the replay verifies

The CPU replay reproduced both CSV files byte for byte (Level B). We verified this in a clean clone of `b83c431` on Windows with Python 3.11.9. We installed the locked dependencies from the local uv package cache into a fresh environment. Numerical results can vary across platforms. Full CatBoost retraining and fresh generation of all descriptions (Level C) were outside this check.

- **Rankers.** Each CatBoost 1.2.10 PairLogit model includes weights, parameters and training history. [Generated](models/E29-generated-tfidf/) has 76 trees and [Original](models/E29-original-tfidf/) has 58. The archive uses repository-relative paths and updated JSON checksums. The model bytes are unchanged.
- **Training data.** [Five historical windows](windows.json) preserve the Stage 4 manifest fields and source hashes needed for verification. User-level snapshots and training matrices remain local.
- **Text generation.** The [cache](descriptions.json) maps SHA-256 hashes of 719 distinct pre-cutoff source records to descriptions for 785 assets. The original run used `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, with greedy decoding, thinking disabled and a limit of 128 new tokens.
- **Fallback policy.** Generation retried a rejected response once, then kept the source text. The cache history records 231 rejected attempts, including retries. The fallback affected 52 distinct records covering 73 assets. No top-10 rankings required a fallback. Replay stops if cache keys, settings or checksums differ.
- **Results and timing.** [Method comparison](comparison.csv) includes the official baselines. [Runtime measurements](runtime.json) describe the [archived run](../research/stage653_report.md). Each replay writes its own `runtime.json` in the output directory.
