"""Synthetic environment checks; no research experiments or model downloads."""

import argparse
import importlib
import importlib.metadata
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "pyarrow": "pyarrow",
    "catboost": "catboost",
    "implicit": "implicit",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "tqdm": "tqdm",
    "pyyaml": "yaml",
    "psutil": "psutil",
}


def basic_operations():
    import numpy as np
    import pandas as pd
    from scipy import sparse

    np.testing.assert_array_equal(np.eye(2) @ np.ones((2, 2)), np.ones((2, 2)))
    frame = pd.DataFrame({"value": [1, 2, 3]})
    assert frame.value.sum() == 6
    assert sparse.eye(3).tocsr().sum() == 3
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as folder:
        path = Path(folder) / "smoke.parquet"
        frame.to_parquet(path)
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path))
    return "NumPy, pandas, SciPy, Parquet round-trip"


def catboost_check(device):
    import numpy as np
    from catboost import CatBoostClassifier

    x = np.arange(64, dtype=float).reshape(32, 2)
    y = np.arange(32) % 2
    model = CatBoostClassifier(
        iterations=3,
        depth=2,
        task_type=device,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    model.fit(x, y)
    assert np.isfinite(model.predict_proba(x)).all()
    return f"{device}: 3 iterations, finite predictions"


def als_check():
    import numpy as np
    from implicit.cpu.als import AlternatingLeastSquares
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_limits

    matrix = csr_matrix([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    with threadpool_limits(limits=1):
        model = AlternatingLeastSquares(factors=16, use_cg=False, iterations=3, num_threads=1, random_state=42)
        model.fit(matrix, show_progress=False)
    assert np.isfinite(model.user_factors).all()
    assert model.user_factors.shape == (3, 16)
    return "CPU ALS: 3 iterations, finite factors"


def cuda_check():
    import torch

    assert torch.cuda.is_available(), "CUDA unavailable; no CPU fallback"
    a = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    b = torch.eye(8) * 2
    result = a.cuda() @ b.cuda()
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), a @ b)
    return (
        f"PyTorch {torch.__version__}; runtime={torch.version.cuda}; "
        f"GPU={torch.cuda.get_device_name(0)}; BF16={torch.cuda.is_bf16_supported()}; "
        "CUDA matmul matches CPU"
    )


def dataset_path():
    configured = os.environ.get("FAR_TRANS_DATA_DIR")
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else ROOT / path
    for path in (
        ROOT.parent / "shared" / "data" / "FAR-Trans",
        ROOT.parent / "data",
        ROOT.parent / "data" / "FAR-Trans",
    ):
        if (path / "transactions.csv").is_file():
            return path
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-llm", action="store_true")
    args = parser.parse_args()
    failed = 0

    def check(name, operation):
        nonlocal failed
        try:
            detail = operation()
            print(f"PASS | {name} | {detail}")
        except Exception as exc:  # noqa: BLE001 - report each independent failed check
            failed += 1
            print(f"FAIL | {name} | {type(exc).__name__}: {exc}")

    def python_check():
        assert sys.version_info[:2] == (3, 11), sys.version
        assert Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), sys.prefix
        return f"{sys.version}; executable={sys.executable}"

    check("Python isolation", python_check)
    print(f"PASS | OS / CPU | {platform.platform()}; CPUs={os.cpu_count()}")

    def ram():
        import psutil

        return f"available={psutil.virtual_memory().available / 2**30:.2f} GiB"

    check("RAM", ram)
    check(
        "NVIDIA",
        lambda: subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
            text=True,
            timeout=30,
        ).strip(),
    )
    for package, module in PACKAGES.items():

        def load(package=package, module=module):
            importlib.import_module(module)
            return importlib.metadata.version(package)

        check(package, load)
    check("CPU operations", basic_operations)
    check("CatBoost CPU", lambda: catboost_check("CPU"))
    check("CatBoost GPU", lambda: catboost_check("GPU"))
    check("implicit ALS CPU", als_check)
    if importlib.util.find_spec("torch") or args.require_llm:
        for package in (
            "torch",
            "transformers",
            "sentence-transformers",
            "accelerate",
            "safetensors",
            "huggingface-hub",
        ):

            def load_llm(package=package):
                importlib.import_module(package.replace("-", "_"))
                return importlib.metadata.version(package)

            check(package, load_llm)
        check("CUDA computation", cuda_check)
    else:
        print("SKIP | LLM / CUDA | optional llm group is not installed")
    path = dataset_path()
    if path is None:
        print("SKIP | dataset | not found; set FAR_TRANS_DATA_DIR")
    else:

        def data_check():
            for name in (
                "transactions",
                "asset_information",
                "customer_information",
                "close_prices",
            ):
                with (path / f"{name}.csv").open("rb") as stream:
                    assert stream.read(1), f"{name}: empty file"
            return str(path)

        check("dataset files readable", data_check)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())



