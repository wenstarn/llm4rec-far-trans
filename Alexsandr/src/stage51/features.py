"""Write compact description-dependent semantic overlays."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..stage0_data import digest, read_json
from ..stage2 import atomic_json
from ..stage4_store import Slice, atomic, checked, commit
from ..stage5_features import FEATURES, GROUPS, KEY_FIELDS, SemanticFeatures, popularity

REC_COLUMNS = [f"llm__{name}" for name in GROUPS["rec"]]


def build(out, source, semantic, slice_file, vectors, mode, provenance):
    base_path, base = source
    names = base["batches"]
    stage5 = read_json(semantic / "complete.json")
    if stage5["base_key"] != base["key"] or not checked(semantic, stage5["key"], names):
        raise ValueError(f"{semantic}: Stage 5 semantic source differs from the frozen source")
    key = digest([provenance, mode, base["key"], stage5["key"], stage5["files"]])
    record = checked(out, key, names)
    if not record:
        started = perf_counter()
        data = Slice(**read_json(slice_file))
        users = data.active if base["mode"] == "train" else data.users
        if users != base["users"] or data.items != base["items"] or data.cutoff != base["cutoff"]:
            raise ValueError("Frozen row mapping differs from the frozen slice")
        with np.load(vectors, allow_pickle=False) as arrays:
            if not np.array_equal(arrays["items"], data.items):
                raise ValueError("Embedding and frozen ISIN order differ")
            matrix = arrays["generated" if mode == "shuffled" else mode]
            fallback = (
                arrays["fallback"]
                if mode in ("shuffled", "generated")
                else np.zeros(len(data.items), dtype=bool)
            )
        if mode == "shuffled":
            order = np.arange(len(data.items))
            np.random.default_rng(42).shuffle(order)
            matrix, fallback = matrix[order], fallback[order]
            atomic_json(
                out / "permutation.json",
                {"seed": 42, "source_indices": order.tolist(), "items": data.items},
            )
        provider = SemanticFeatures(
            data.items, data.events, data.cutoff, matrix, matrix, popularity(data), fallback
        )
        for name in tqdm(names, desc=f"{data.cutoff} {base['mode']} {mode}", unit="batch"):
            batch_key = digest([key, name])
            if checked(out, batch_key, [name], marker=f"{name}.json"):
                continue
            frozen = pd.read_parquet(base_path / name, columns=KEY_FIELDS)
            archived = pd.read_parquet(semantic / name, columns=KEY_FIELDS)
            if not frozen.equals(archived):
                raise ValueError(f"{name}: Stage 4 and Stage 5 row IDs or labels differ")
            groups, inverse = np.unique(frozen.group.to_numpy(), return_inverse=True)
            loc = frozen.item.to_numpy()
            values = []
            for group in groups:
                rec = provider.aggregate(
                    provider.history(users[group], "buy"), provider.views[1], compact=True
                )
                rec["fallback"] = fallback
                values.append(
                    np.stack([rec[col.removeprefix("llm__rec_")] for col in REC_COLUMNS], axis=-1)
                )
            rows = np.stack(values)[inverse, loc].astype(np.float32)
            sidecar = frozen.assign(**dict(zip(REC_COLUMNS, rows.T, strict=True)))
            atomic(out / name, sidecar.to_parquet)
            commit(out, batch_key, [name], marker=f"{name}.json")
        record = commit(out, key, names, seconds=perf_counter() - started)
    return dict(
        base,
        key=key,
        base_key=base["key"],
        columns=base["columns"] + list(FEATURES),
        semantic_seconds=record["seconds"],
        overlay={"base": str(semantic), "columns": REC_COLUMNS},
    )


def main(request_path):
    request = read_json(request_path)
    base, record = request["source"]
    result = build(
        request_path.parent,
        (Path(base), record),
        Path(request["semantic"]),
        Path(request["slice_file"]),
        Path(request["vectors"]),
        request["mode"],
        request["provenance"],
    )
    atomic_json(request_path.parent / "result.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
