import sys
from pathlib import Path

import pytest

from scripts.check_environment import (
    ROOT,
    als_check,
    basic_operations,
    catboost_check,
    cuda_check,
    dataset_path,
)


def test_isolation():
    assert sys.version_info[:2] == (3, 11)
    assert Path(sys.prefix).resolve() == ROOT / ".venv"


def test_cpu_operations():
    basic_operations()


def test_catboost_cpu():
    catboost_check("CPU")


def test_als_cpu():
    als_check()


def test_dataset_override(monkeypatch):
    monkeypatch.setenv("FAR_TRANS_DATA_DIR", "example data")
    assert dataset_path() == ROOT / "example data"


def test_cuda():
    pytest.importorskip("torch")
    cuda_check()


def test_catboost_gpu():
    catboost_check('GPU')


def test_required_imports():
    import importlib

    from scripts.check_environment import PACKAGES

    for module in PACKAGES.values():
        importlib.import_module(module)
