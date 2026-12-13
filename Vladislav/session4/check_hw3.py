"""Cross-check saved V0 rankings with the unchanged HW3 paired-comparison entry point."""
import argparse
import csv
import os
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace

from run import Evaluation, HERE, hw2, sha256_file
from run_experiments import COHORTS, main_comparison


def check(args):
    started = perf_counter()
    out, result = args.output_dir, args.results_dir
    diagnostics = hw2.read_json(result / "diagnostics.json")
    metadata = diagnostics["encoder"]["cache_metadata"]
    snapshot = args.hf_cache / "models--Qwen--Qwen3-Embedding-0.6B" / "snapshots" / metadata["revision"]
    files = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")
    hashes = {name: sha256_file(snapshot / name) for name in files}
    weight = (snapshot / "model.safetensors").resolve().name
    if len(weight) == 64 and weight != hashes["model.safetensors"]:
        raise ValueError("Weight digest differs from its content-addressed HF blob name")
    os.environ.update(HF_HOME=str(out / "hf_home"), HF_HUB_CACHE=str(args.hf_cache.resolve()),
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    with tempfile.TemporaryDirectory(dir=out) as folder:
        local = Path(folder)
        for cohort, n in COHORTS.items():
            (local / cohort).mkdir()
            (local / cohort / "protocol.json").write_bytes((out / str(n) / "protocol.json").read_bytes())
        rerun = local / "original"
        config = SimpleNamespace(controls_dir=local, cache_dir=args.cache_dir or out / "cache",
                                 output_dir=rerun, one_hot_only=False)
        main_comparison(config, Evaluation.load(args.data_dir))
        cache = hw2.read_json(rerun / "run.json")["cache"]
        if cache["cache_hits"] != 143 or cache["cache_misses"] != 0:
            raise ValueError("Expected complete reuse of the V0 embedding cache")
        counts = {}
        for cohort, n in COHORTS.items():
            with (rerun / cohort / "predictions.csv").open(newline="") as reference:
                original = list(csv.DictReader(reference))
            with (out / str(n) / "rankings.csv").open(newline="") as saved:
                actual = [r for r in csv.DictReader(saved) if r["method"] in hw2.METHODS]
            if len(actual) != 2 * n * 10 or actual != original:
                raise ValueError(f"{cohort}: HW3 and V0 ordered predictions differ")
            counts[n] = len(actual)
        original_short = hw2.read_json(rerun / "development2000" / "short_history.json")
        paired = diagnostics["paired_qwen3_minus_one_hot"]["2000"]
        for name in ("short_history", "short_history_nonempty"):
            if original_short[name] != paired[name]:
                raise ValueError(f"HW3 and V0 paired statistics differ in {name}")
    report = {"original_hw3_entry_point": "Vladislav/session3/run_experiments.py::main_comparison",
              "verified_prediction_rows_one_hot_and_qwen": counts, "short_paired_statistics_match": True,
              "pinned_snapshot_file_sha256": hashes, "cache_reuse": cache,
              "wall_seconds": perf_counter() - started}
    hw2.write_json(result / "hw3_check.json", report)
    print(f"HW3 check passed in {report['wall_seconds']:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs/V0/main")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results/V0")
    parser.add_argument("--cache-dir", type=Path)
    check(parser.parse_args())
