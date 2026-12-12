"""Isolate native CatBoost calls from the pipeline controller on Windows."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from catboost import CatBoostError

from .stage0_data import AsOfTables, read_json
from .stage2 import atomic_json
from .stage4_ranker import fit_run, probe
from .stage4_store import commit, load_slice


def main():
    action, request = sys.argv[1:]
    path = Path(request)
    args = read_json(path)
    if action == "probe":
        result = probe(path.parent / "logs/probes", args["config"], args["device"])
        atomic_json(path.parent / "device_checks.json", result)
    elif action == "slice":
        tables = AsOfTables(Path(args["source"]))
        for name in ("assets", "profiles", "prices", "events"):
            frame = getattr(tables, name)
            # Avoid iterating pandas StringArray in the teaching adapter on Windows.
            setattr(tables, name, frame.astype({c: object for c in frame.select_dtypes("string")}))
        data = load_slice(args["pid"], tables, args["hashes"], args["spec"], args["limit"])
        payload = vars(data).copy()
        payload["truth"] = {u: sorted(data.truth.get(u, ())) for u in data.users}
        atomic_json(path.parent / "slice.json", payload)
        commit(path.parent, args["key"], ("slice.json",))
    elif action == "fit":
        validation = args["validation"]
        validation["truth"] = {u: set(items) for u, items in validation["truth"].items()}
        fit_run(
            path.parent,
            args["key"],
            args["config"],
            [(Path(location), source) for location, source in args["train"]],
            (Path(args["val"][0]), args["val"][1]),
            args["model"],
            args["columns"],
            args["device"],
            SimpleNamespace(**validation),
            np.asarray(args["pop"]),
            args["metadata"],
            refit=args["refit"],
        )
    else:
        raise ValueError(f"Unknown worker action: {action}")


if __name__ == "__main__":
    import traceback

    try:
        main()
    except CatBoostError:
        traceback.print_exc()
        sys.exit(2)
    except ValueError:
        traceback.print_exc()
        sys.exit(3)
