"""Use the Stage 4 ranker with sidecar batches inside isolated Stage 5.1 workers."""

import sys
import traceback
from pathlib import Path

import pandas as pd
from catboost import CatBoostError

from .. import stage4_ranker, stage4_worker
from ..stage0_data import digest
from ..stage2 import atomic_json
from ..stage4_store import checked, parquet_batches
from ..stage5 import CHECKPOINTS, VALIDATION
from ..stage5_features import KEY_FIELDS, popularity


def overlay_batches(path, record, columns):
    overlay = record["overlay"]
    replacement = [col for col in columns if col in overlay["columns"]]
    if not replacement:
        yield from parquet_batches(Path(overlay["base"]), record, columns)
        return
    original = list(dict.fromkeys([*KEY_FIELDS, *(c for c in columns if c not in replacement)]))
    for name in record["batches"]:
        frozen = pd.read_parquet(Path(overlay["base"]) / name, columns=original)
        derived = pd.read_parquet(Path(path) / name, columns=[*KEY_FIELDS, *replacement])
        if not frozen[KEY_FIELDS].equals(derived[KEY_FIELDS]):
            raise ValueError(f"{path}/{name}: semantic overlay changed frozen row identities")
        yield pd.concat([frozen, derived[replacement]], axis=1)[columns]


def fit_arm(path, stage4, train, val, validation, model, columns, device, meta, worker):
    # Keep Stage 4 pool construction, snapshot handling and full-catalog validation.
    key = digest(
        [
            meta["run_key"],
            model,
            columns,
            device,
            [record["key"] for _, record in train],
            val[1]["key"],
        ]
    )
    model_record = checked(path, key, CHECKPOINTS, marker="fit.json")
    evaluated = checked(path, key, VALIDATION, marker="validation.json")
    resumed = bool(model_record and evaluated)
    if not resumed:
        training_metadata = {key: value for key, value in meta.items() if key != "device"}
        if "device" in meta:
            training_metadata["inference_device"] = meta["device"]
        path.mkdir(parents=True, exist_ok=True)
        request = path / "request.json"

        def payload(source):
            directory, record = source
            keys = (
                "rows",
                "positives",
                "users",
                "items",
                "batches",
                "catalog_size",
                "active",
                "overlay",
            )
            return str(directory), {name: record[name] for name in keys}

        atomic_json(
            request,
            {
                "key": key,
                "config": stage4,
                "train": [payload(s) for s in train],
                "val": payload(val),
                "model": model,
                "columns": columns,
                "device": device,
                "validation": {
                    "users": validation.users,
                    "items": validation.items,
                    "history": validation.history,
                    "truth": {u: sorted(t) for u, t in validation.truth.items()},
                },
                "metadata": training_metadata,
                "pop": popularity(validation).tolist(),
                "refit": False,
            },
        )
        worker("src.stage51.ranker", request)
        model_record = checked(path, key, CHECKPOINTS, marker="fit.json")
        evaluated = checked(path, key, VALIDATION, marker="validation.json")
        if not model_record or not evaluated:
            raise RuntimeError(
                f"{path}: CatBoost worker did not commit model and validation outputs"
            )
    return dict(
        model_record, validation=evaluated["metrics"], validation_seconds=evaluated["seconds"]
    ), resumed


if __name__ == "__main__":
    # The worker process exists solely to fit with the Stage 5.1 batch reader.
    stage4_ranker.parquet_batches = overlay_batches
    sys.argv.insert(1, "fit")
    try:
        stage4_worker.main()
    except CatBoostError:
        traceback.print_exc()
        sys.exit(2)
    except ValueError:
        traceback.print_exc()
        sys.exit(4)
