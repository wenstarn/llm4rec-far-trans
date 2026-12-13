"""Read the preserved Stage 4 and 5.1 artifacts without modifying them."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd

from .stage0_data import ROOT, dataset_dir, digest, file_hash, read_json, source_hashes
from .stage1 import MAIN
from .stage1_features import Features
from .stage4_store import atomic, checked, commit, parquet_batches
from .stage5 import frozen_slice, frozen_source
from .stage6_core import Pool, write_records

STAGE4 = ROOT / "experiments/stage4/stage4-reference"
STAGE51 = ROOT / "experiments/stage51/stage51-reference"
APRIL = "2021-04-30"
JUNE = "2021-06-01"
ENCODER = "E30-fixed"


def subset(data, users):
    return replace(data, users=list(users))


def pools(data, ranks, scores=None):
    if (
        ranks.shape != (len(data.users), 100)
        or not np.issubdtype(ranks.dtype, np.integer)
        or ranks.min() < 0
        or ranks.max() >= len(data.items)
    ):
        raise ValueError("Artifact rankings differ from the expected ordered catalogue")
    if scores is not None and scores.shape != (len(data.users), len(data.items)):
        raise ValueError("Artifact scores differ from the expected ordered catalogue")
    items = np.asarray(data.items)
    return {
        uid: Pool(items[row].tolist(), -np.arange(len(row)) if scores is None else scores[i, row])
        for i, (uid, row) in enumerate(zip(data.users, ranks, strict=True))
    }


def archived_model(folder, data, expected_key=None):
    fit = read_json(folder / "fit.json")
    if not checked(folder, fit["key"], ("model.cbm", "training.json"), "fit.json"):
        raise ValueError(f"{folder}: invalid fitted model")
    record = read_json(folder / "development.json")
    if expected_key is not None and record["key"] != expected_key(fit["files"]["model.cbm"]):
        raise ValueError(f"{folder}: development outputs do not match the model and slice")
    for name in ("scores.npy", "top100.npy"):
        if file_hash(folder / name) != record["files"][name]:
            raise ValueError(f"{folder}: invalid {name}")
    scores = np.load(folder / "scores.npy", allow_pickle=False)
    ranks = np.load(folder / "top100.npy", allow_pickle=False)
    return pools(data, ranks, scores), scores


def april_scores(out, full, selected, model_path):
    from catboost import CatBoostRanker

    request = read_json(model_path / "request.json")
    if request["refit"]:
        raise ValueError("April candidates require the pre-refit CatBoost model")
    folder, source = frozen_source(STAGE4 / "features" / APRIL / "evaluation", full)
    key = digest([file_hash(model_path / "model.cbm"), source["key"], selected.users])
    names = ("scores.npy",)
    path = out / "april"
    if not checked(path, key, names):
        groups = {uid: i for i, uid in enumerate(full.users)}
        wanted = {groups[uid]: i for i, uid in enumerate(selected.users)}
        model = CatBoostRanker().load_model(model_path / "model.cbm")
        cols = model.feature_names_
        scores = np.empty((len(wanted), len(full.items)))
        seen = set()
        for batch in parquet_batches(folder, source, ["group", "item", *cols]):
            rows = batch.loc[batch.group.isin(wanted)]
            if rows.empty:
                continue
            sizes = rows.groupby("group", sort=False).size()
            ids = sizes.index.tolist()
            if (
                not sizes.eq(len(full.items)).all()
                or set(ids) & seen
                or not np.array_equal(rows.item, np.tile(np.arange(len(full.items)), len(ids)))
                or not np.array_equal(rows.group, np.repeat(ids, len(full.items)))
            ):
                raise ValueError("April feature rows are not complete ordered catalogue groups")
            scores[[wanted[i] for i in ids]] = model.predict(rows[cols], thread_count=4).reshape(
                len(ids), -1
            )
            seen.update(ids)
        if seen != set(wanted) or not np.isfinite(scores).all():
            raise ValueError("Missing or non-finite April scores")
        atomic(path / names[0], lambda p: np.save(p, scores))
        commit(path, key, names)
    scores = np.load(path / names[0], allow_pickle=False)
    pop = pd.Series([item for purchases in full.history.values() for item in purchases])
    pop = pop.value_counts().reindex(full.items, fill_value=0).to_numpy()
    ranks = np.lexsort((-np.broadcast_to(pop, scores.shape), -scores), axis=1)
    return pools(selected, ranks[:, :100], scores)


def saved_pool(path, data, source):
    name = f"{source}-100.json"
    marker = f"{source}-100.complete.json"
    if not (path / marker).is_file():
        return None
    record = read_json(path / marker)
    if not checked(path, record["key"], (name,), marker):
        return None
    result = {}
    with (path / name).open(encoding="utf-8") as stream:
        header = read_pool_header(stream)
        if (header["cutoff"], header["source"], header["budget"]) != (data.cutoff, source, 100):
            raise ValueError(f"{path / name}: candidate provenance differs")
        for uid in data.users:
            row = read_pool_row(stream, uid)
            if len(row) != 100 or any(item not in data.assets for item, _, _ in row):
                raise ValueError(f"{path / name}: invalid frozen candidates")
            result[uid] = Pool([item for item, _, _ in row], [score for _, _, score in row])
        if stream.readline().strip() != "}}":
            raise ValueError(f"{path / name}: unexpected end of frozen candidates")
    return result


def read_pool_header(stream):
    return json.loads(stream.readline().removesuffix(',"users":{\n') + "}")


def read_pool_row(stream, uid):
    line = stream.readline().rstrip().removesuffix(",")
    return json.loads("{" + line + "}")[uid]["candidates"]


def prepare(out, val_users, smoke=False):
    dev = frozen_slice(STAGE4, MAIN)
    cohorts = {MAIN: dev.users} | {
        pid: read_json(ROOT / "artifacts/splits" / pid / "protocol.json")["users"]
        for pid in ("dev_starter_100", "dev_ivan_500")
    }
    full = frozen_slice(STAGE4, APRIL)
    source = dataset_dir()
    hashes = source_hashes(source)
    if any(data.protocol["source_sha256"] != hashes for data in (dev, full)):
        raise ValueError("Dataset changed since the preserved Stage 4 snapshots")
    if (
        dev.cutoff != JUNE
        or full.cutoff != APRIL
        or len(dev.users) != 2000
        or any(not set(users) <= set(dev.users) for users in cohorts.values())
    ):
        raise ValueError("Unexpected Stage 6 cohorts")
    validation = sorted(
        full.users, key=lambda uid: (sha256(f"42:{uid}".encode()).hexdigest(), uid)
    )[:val_users]
    val = subset(full, validation)
    selected = read_json(STAGE4 / "selection.json")["selected"]
    model_path = STAGE4 / "models" / selected
    source_path = STAGE4 / "features" / JUNE / "evaluation"
    feature_record = read_json(source_path / "complete.json")
    if (
        feature_record["users"] != dev.users
        or feature_record["items"] != dev.items
        or feature_record["protocol"] != dev.protocol["protocol_hash"]
    ):
        raise ValueError("June scores have incompatible feature mappings")
    other_cohorts = {name: cohort for name, cohort in cohorts.items() if name != MAIN}
    s2, _ = archived_model(
        model_path, dev, lambda h: digest([h, feature_record["key"], other_cohorts])
    )
    if smoke:
        dev = subset(dev, dev.users[:val_users])
        cohorts = {MAIN: dev.users}
    dev_pools = {"S2": {uid: s2[uid] for uid in dev.users}}
    val_pools = {"S2": april_scores(out, full, val, model_path)}
    for phase, data, collection in (
        ("validation", val, val_pools),
        ("development", dev, dev_pools),
    ):
        frozen = saved_pool(out / "candidates" / phase, data, "S1")
        if frozen is not None:
            collection["S1"] = frozen
            continue
        features = Features(data.users, data.items, data.events, data.cutoff)
        config = read_json(ROOT / "configs/stage1_selected.json")
        raw, _, ties = features.score(config)
        ranks = features.rank(config, raw, ties)[:, :100]
        collection["S1"] = pools(data, ranks, raw)
    fallback = read_json(ROOT / "results/stage3_best_configs.json")
    if fallback["protocol_hash"] != dev.protocol["protocol_hash"]:
        raise ValueError("Incompatible Stage 3 ranking protocol")
    artifact = ROOT / fallback["picks"]["fallback"]["artifact"]
    ranks = np.load(artifact / "ranks.npy", allow_pickle=False)
    encoder_scores = None
    if not smoke:
        dev_pools["S3"] = pools(dev, ranks[:, :100])
        stage51_source = read_json(STAGE51 / "provenance.json")
        for source_id, name in (
            ("S4", "E29-generated-tfidf"),
            ("S5", "E30-fixed-no-content"),
            ("S6", ENCODER),
        ):
            folder = STAGE51 / "models" / name
            marker = read_json(folder / "development.json")
            # Stage 5.1 develops against the Stage 4 catalogue mapping and its own features.
            feature_path = STAGE51 / "semantic_features"
            development_keys = {
                read_json(path)["key"]
                for path in feature_path.glob("**/complete.json")
                if path.parent.name == "development"
            }
            fit = read_json(folder / "fit.json")
            if development_keys and marker["key"] not in {
                digest([fit["files"]["model.cbm"], k]) for k in development_keys
            }:
                raise ValueError(
                    f"{name}: Stage 5.1 development scores do not match its saved model"
                )
            dev_pools[source_id], scores = archived_model(folder, dev)
            if source_id == "S6":
                encoder_scores = scores
        atomic_input = {"stage4_selected": selected, "stage51": digest(stage51_source)}
    else:
        atomic_input = {"stage4_selected": selected}
    return val, dev, val_pools, dev_pools, cohorts, encoder_scores, atomic_input


def candidate_rows(mapping, k):
    for uid, pool in mapping.items():
        yield uid, [[item, rank, pool.score(item)] for rank, item in enumerate(pool[:k], 1)]


def verify_legacy_pool(file, mapping, cutoff):
    # Compare one full pool per source before adopting checkpoints that lack a source signature.
    with file.open(encoding="utf-8") as stream:
        if read_pool_header(stream)["cutoff"] != cutoff:
            return False
        for uid, candidates in candidate_rows(mapping, 100):
            if read_pool_row(stream, uid) != candidates:
                return False
        return stream.readline().strip() == "}}"


def freeze(path, data, sources):

    path.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for source, mapping in sources.items():
        state_path = path / f"{source}.signature.json"
        # Bind the whole source once using the raw ordered indices and scores.
        indices = {item: index for index, item in enumerate(data.items)}
        ordered_ids = np.asarray(
            [[indices[i] for i in pool] for pool in mapping.values()], dtype="<i4"
        )
        scores = np.asarray(
            [[pool.score(i) for i in pool] for pool in mapping.values()], dtype="<f8"
        )
        signature = digest(
            [
                data.cutoff,
                list(mapping),
                data.items,
                ordered_ids.shape,
                sha256(ordered_ids).hexdigest(),
                sha256(scores).hexdigest(),
            ]
        )
        same = state_path.exists() and read_json(state_path)["signature"] == signature
        budgets = (100, 50, 20, 10)
        if not state_path.exists():
            try:
                whole = read_json(path / f"{source}-100.complete.json")
                same = bool(
                    checked(
                        path, whole["key"], (f"{source}-100.json",), f"{source}-100.complete.json"
                    )
                ) and verify_legacy_pool(path / f"{source}-100.json", mapping, data.cutoff)
            except (OSError, ValueError, KeyError):
                same = False
        for k in budgets:
            key = f"{source}-{k}"
            name = f"{key}.json"
            marker = f"{key}.complete.json"
            if same and (path / marker).is_file():
                saved = read_json(path / marker)
                if checked(path, saved["key"], (name,), marker):
                    manifest[key] = saved["key"]
                    continue
            rows = {
                uid: {"candidates": candidates, "candidate_hash": digest(candidates)}
                for uid, candidates in candidate_rows(mapping, k)
            }
            manifest[key] = digest([(uid, rows[uid]["candidate_hash"]) for uid in rows])
            header = {
                "cutoff": data.cutoff,
                "source": source,
                "budget": k,
                "hash": manifest[key],
                "score_kind": "rank surrogate" if source == "S3" else "native",
            }

            write_records(path / name, rows, header)
            commit(path, manifest[key], (name,), marker)
        atomic(
            path / state_path.name,
            lambda p, signature=signature: p.write_text(
                json.dumps({"signature": signature}) + "\n", encoding="utf-8"
            ),
        )
    return manifest
