"""Reproduce the two June I0 experiments with isolated model environments."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=HERE.parents[1])
    parser.add_argument(
        "--cache-root",
        type=Path,
        required=True,
        help="Checkout containing Ivan's existing HW2/HW3 caches and Python.",
    )
    parser.add_argument("--data-dir", type=Path, help="FAR-Trans CSVs (default: CACHE_ROOT/data).")
    parser.add_argument(
        "--ivan-python", type=Path, help="Default: CACHE_ROOT/Ivan/session2/.venv/bin/python"
    )
    parser.add_argument("--e29-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results/I0")
    args = parser.parse_args()
    cache = args.cache_root.resolve()
    data = (args.data_dir or cache / "data").resolve()
    outputs, results = args.output_dir.resolve(), args.results_dir.resolve()
    if (
        (outputs / "hw3_500").exists()
        or (outputs / "dev_vladislav_2000").exists()
        or (results / "metrics.csv").exists()
    ):
        parser.error(
            "Choose fresh --output-dir and --results-dir to preserve this run. "
            "Use analyze.py to evaluate existing predictions."
        )
    ivan = (args.ivan_python or cache / "Ivan/session2/.venv/bin/python").absolute()
    e29 = args.e29_python.absolute()
    for python in (ivan, e29):
        if not python.is_file():
            parser.error(f"Missing interpreter: {python}")
    if not (data / "transactions.csv").is_file():
        parser.error(f"Missing FAR-Trans data in {data}")
    env = {
        **os.environ,
        "PYTHONHASHSEED": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HOME": str(cache / "Ivan/session2/outputs/hf_cache"),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    common = [
        "--repo-root",
        str(args.repo_root.resolve()),
        "--data-dir",
        str(data),
        "--output-dir",
        str(outputs),
        "--results-dir",
        str(results),
    ]
    archive = cache / "Ivan/session3/results/final_results/evaluation/predictions.csv"
    audit = ["--hw3-predictions", str(archive)] if archive.is_file() else []
    for python, script, extra in [
        (ivan, "ivan.py", ["--cache-root", str(cache)]),
        (e29, "e29.py", []),
        (e29, "check_cbf.py", []),
        (ivan, "analyze.py", audit),
    ]:
        subprocess.run(
            [str(python), "-B", str(HERE / script), *common, *extra], check=True, env=env
        )


if __name__ == "__main__":
    main()
