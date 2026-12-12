"""Build each feature dataset in a fresh process."""

import logging
import os
import subprocess
import sys
import traceback
from pathlib import Path

from .stage0_data import load_table, read_json

NATIVE_FAILURES = (0xC0000005, 0xC0000374)
RETRYABLE_TYPE_ERROR = 75


def build_in_worker(directory, slice_file, source, config, version, mode, strategy, logger):
    from .stage2 import atomic_json
    from .stage4_store import checked

    directory.mkdir(parents=True, exist_ok=True)
    request = directory / "feature_request.json"
    response = directory / "feature_worker_result.json"
    atomic_json(
        request,
        {
            "slice": str(slice_file),
            "source": str(source),
            "config": config,
            "version": version,
            "mode": mode,
            "strategy": strategy,
        },
    )
    command = [
        sys.executable,
        "-X",
        "faulthandler",
        "-m",
        "src.stage4_feature_worker",
        str(request),
    ]
    log_path = directory / "feature_worker.log"
    for attempt in range(1, 4):
        response.unlink(missing_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\nFeature worker attempt {attempt}\n")
            log.flush()
            status = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=3600,
                check=False,
                env={**os.environ, "PYTHONMALLOC": "default"},
            ).returncode
        if response.exists():
            result = read_json(response)
            manifest = checked(directory, result["key"], result["batches"])
            if manifest is not None:
                logger.info(
                    "Features %s %s: %s rows (%s)",
                    manifest["cutoff"],
                    mode,
                    manifest["rows"],
                    "cache hit" if result["cache_hit"] else "prepared",
                )
                return manifest, result["memory"]
        if (status & 0xFFFFFFFF) not in (*NATIVE_FAILURES, RETRYABLE_TYPE_ERROR):
            raise RuntimeError(f"Feature worker stopped ({status}). See {log_path}")
        logger.warning(
            "Feature worker %s attempt %s exited %s. See %s", directory, attempt, status, log_path
        )
    raise RuntimeError(f"Feature worker exhausted retries. See {log_path}")


def main(request):
    from .stage2 import atomic_json
    from .stage4_features import prepare_prices
    from .stage4_ranker import memory_peaks
    from .stage4_store import Slice, stage_features

    args = read_json(request)
    directory = request.parent
    data = read_json(Path(args["slice"]))
    data["truth"] = {u: set(items) for u, items in data["truth"].items() if items}
    marker = directory / "complete.json"
    before = marker.stat().st_mtime_ns if marker.exists() else None
    with memory_peaks() as memory:
        prices = prepare_prices(load_table(Path(args["source"]), "close_prices").astype(object))
        record = stage_features(
            directory,
            Slice(**data),
            prices,
            args["config"],
            args["version"],
            args["mode"],
            args["strategy"],
            logging.getLogger("features"),
        )
    atomic_json(
        directory / "feature_worker_result.json",
        {
            "key": record["key"],
            "batches": record["batches"],
            "memory": memory,
            "cache_hit": before == marker.stat().st_mtime_ns,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        main(Path(sys.argv[1]))
    except (TypeError, SystemError):
        # Windows has intermittently raised impossible type errors in otherwise valid rows.
        # Confirm in a clean process; a repeatable error still exhausts the bounded retry.
        traceback.print_exc()
        sys.exit(RETRYABLE_TYPE_ERROR)
