"""Build a semantic Parquet slice in a process with no PyTorch DLLs."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .stage0_data import read_json
from .stage2 import atomic_json
from .stage4_store import Slice
from .stage5_features import SemanticFeatures, attach, popularity


def build(out, base, slice_file, vectors, name, provenance, budget, logger):
    out.mkdir(parents=True, exist_ok=True)
    request_path = out / "worker_request.json"
    atomic_json(
        request_path,
        {
            "base": [str(base[0]), base[1]],
            "slice": str(slice_file),
            "vectors": str(vectors),
            "name": name,
            "provenance": provenance,
        },
    )
    command = [
        sys.executable,
        "-X",
        "faulthandler",
        "-m",
        "src.stage5_feature_worker",
        str(request_path),
    ]
    environment = {**os.environ, "PYTHONMALLOC": "malloc"}
    for attempt in range(3):
        status = subprocess.run(command, env=environment, timeout=budget(), check=False).returncode
        if status == 0:
            return out, read_json(out / "worker_result.json")
        # UCRT abort uses 3 on Windows. The worker's Python exceptions exit with 1.
        if attempt == 2 or (status & 0xFFFFFFFF) not in (
            3,
            0x40000015,
            0xC0000005,
            0xC0000374,
            0xC0000409,
        ):
            raise RuntimeError(f"Semantic feature worker failed for {out} (exit {status})")
        logger.warning(
            "Native Parquet worker exit %s for %s. Retrying from batch checkpoints.", status, out
        )
    raise AssertionError("Unreachable retry state")


def main(request_path):
    request = read_json(request_path)
    fields = read_json(Path(request["slice"]))
    data = Slice(**fields)
    name = request["name"]
    provenance = request["provenance"]
    order = np.arange(len(data.items))
    if provenance[-1] == "shuffled":
        np.random.default_rng(42).shuffle(order)
    with np.load(request["vectors"], allow_pickle=False) as vectors:
        provider = SemanticFeatures(
            data.items,
            data.events,
            data.cutoff,
            vectors[name + "_original"][order],
            vectors[name + "_generated"][order],
            popularity(data),
            vectors[name + "_fallback"][order],
        )
    source, record = request["base"]
    out = request_path.parent
    _, result = attach(out, (Path(source), record), data, provider, provenance)
    atomic_json(out / "worker_result.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
