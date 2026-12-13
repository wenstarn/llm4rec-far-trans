"""Replay the frozen Stage 5.1 arms on the official FAR-Trans protocol."""

import argparse
import csv
import logging
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from .stage0_data import REPO, ROOT, digest, file_hash, load_module, load_table, read_json
from .stage2 import atomic_json
from .stage2_models import fit
from .stage4_features import SnapshotFeatures, prepare_prices
from .stage4_ranker import score_model
from .stage4_store import Slice, atomic, checked
from .stage5_features import SemanticFeatures, popularity
from .stage5_text import asset_texts, source_modules, tfidf_matrix
from .stage51.features import REC_COLUMNS
from .stage51.text import (
    MAX_TOKENS,
    PARSER_VERSION,
    PROMPT,
    RETRY,
    VALIDATOR_VERSION,
    Generator,
    descriptions,
)

DEFAULT_OUT = REPO / "outputs/official_final"
BUNDLE = REPO / "final"
PACKAGE = REPO / "shared/FAR_Trans_GSB_FKN_Final_433_v2"
ARCHIVE = ROOT / "experiments/stage51/stage51-reference/models"
STAGE4 = ROOT / "experiments/stage4/stage4-reference"
LOG = logging.getLogger(__name__)


def past_snapshot(package, data_dir, protocol):
    starter = load_module("official_starter", package / "far_trans_starter/starter.py")
    cutoff = protocol["cutoff"]
    prices = prepare_prices(load_table(data_dir, "close_prices"))
    prices = prices.loc[prices.day.lt(cutoff)].copy()
    priced = set(prices.loc[prices.price.gt(0), "ISIN"])
    assets = starter.latest_before(data_dir / "asset_information.csv", "ISIN", cutoff)
    assets = {item: row for item, row in assets.items() if item in priced}
    profiles = starter.latest_before(data_dir / "customer_information.csv", "customerID", cutoff)
    events = starter.scan_recent_events(data_dir, cutoff, assets)
    history = {
        user: Counter(item for _, item, kind in rows if kind == "Buy")
        for user, rows in events.items()
    }
    users = starter.select_users(profiles, history, "warm", None, package / protocol["users_file"])
    if (
        len(users) != protocol["users"]
        or len(assets) != protocol["eligible_assets"]
        or any(not history.get(user) for user in users)
        or any(row["timestamp"][:10] >= cutoff for row in (*assets.values(), *profiles.values()))
        or any(
            day >= cutoff or item not in assets for rows in events.values() for day, item, _ in rows
        )
    ):
        raise ValueError("Invalid as-of inputs or coverage")
    return Slice(protocol, users, sorted(assets), history, {}, assets, events), prices


def bundle_json(selection, name):
    path = BUNDLE / name
    if file_hash(path) != selection["bundle_sha256"][name]:
        raise ValueError(f"Unexpected bundle file: {name}")
    return read_json(path)


def frozen_descriptions(selection, texts):
    """Use only the checked, as-of text view. Never generate on a cache miss."""
    settings = selection["qwen"]
    cache = bundle_json(selection, "descriptions.json")
    if (
        cache["namespace"] != digest(settings)
        or settings["prompt_hash"] != digest([PROMPT, RETRY])
        or settings["parser_version"] != PARSER_VERSION
        or settings["validator_version"] != VALIDATOR_VERSION
        or settings["max_new_tokens"] != MAX_TOKENS
    ):
        raise ValueError("Frozen rewrite settings differ")
    keys = [digest(text) for text in texts]
    if set(keys) != set(cache["rows"]):
        raise ValueError("Frozen description coverage differs from as-of texts")
    rows = [cache["rows"][key] for key in keys]
    return (
        rows,
        settings,
        {
            "hits": len(cache["rows"]),
            "inferred": 0,
            "model_calls": 0,
            "fallback_assets": sum(row["fallback"] for row in rows),
            "fallback_cases": sum(row["fallback"] for row in cache["rows"].values()),
        },
    )


def load_rankers(selection, protocol, *, bundle=False):
    historical = bundle_json(selection, "windows.json") if bundle else None
    plan = read_json(ROOT / "configs/stage0.json")["future_slices"]
    windows = plan["train"] + [plan["validation"]]
    if any(w["end_exclusive"] > protocol["cutoff"] for w in windows):
        raise ValueError("Archived labels overlap official evaluation")
    if [max(w["end_exclusive"] for w in plan["train"]), plan["validation"]["end_exclusive"]] != [
        selection["training_label_end_exclusive"],
        selection["validation_label_end_exclusive"],
    ]:
        raise ValueError("Archived label windows differ from the frozen selection")
    rankers, provenance = {}, {}
    for arm in (selection["method"], selection["matched_control"]):
        path = (BUNDLE / "models" if bundle else ARCHIVE) / arm
        meta = (
            bundle_json(selection, f"models/{arm}/fit.json")
            if bundle
            else read_json(path / "fit.json")
        )
        if (
            not checked(path, meta["key"], ("model.cbm", "training.json"), "fit.json")
            or meta["files"]["model.cbm"] != selection["model_sha256"][arm]
            or meta["model"] != selection["catboost"]
            or meta["trees"] != selection["saved_trees"][arm]
        ):
            raise ValueError(f"{arm}: archived model differs from the frozen selection")
        for index, window in enumerate(windows):
            cutoff = window["cutoff"]
            validation = index == len(plan["train"])
            mode = "evaluation" if validation else "train"
            if bundle:
                base = historical[cutoff]["features"]
                frozen = historical[cutoff]["protocol"]
            else:
                base = read_json(STAGE4 / "features" / cutoff / mode / "complete.json")
                frozen = read_json(STAGE4 / "input_slices" / cutoff / "slice.json")["protocol"]
            if (
                meta["cutoffs"][cutoff] != cutoff
                or base["end"] != window["end_exclusive"]
                or base["key"] != meta["frozen_keys"][cutoff]
                or base["protocol"] != frozen["protocol_hash"]
                or frozen["source_sha256"] != protocol["source_sha256"]
                or (validation and base["protocol"] != meta["validation_protocol"])
                or (
                    not validation
                    and (
                        base["key"] != meta["train_keys"][index]
                        or base["files"] != meta["frozen_row_files"][cutoff]
                    )
                )
            ):
                raise ValueError(f"{arm}: incompatible historical input manifest for {cutoff}")
        model = CatBoostRanker().load_model(path / "model.cbm")
        if model.feature_names_ != meta["columns"] or model.tree_count_ != meta["trees"]:
            raise ValueError(f"{arm}: incompatible model feature schema")
        rankers[arm] = model
        provenance[arm] = {
            "model_path": str((path / "model.cbm").relative_to(REPO)),
            "sha256": meta["files"]["model.cbm"],
            "historical_fit_seconds": meta["seconds"],
            "trees": meta["trees"],
            "training_keys": meta["train_keys"],
            "validation_protocol": meta["validation_protocol"],
        }
    return rankers, provenance, windows


def rewrite(out, texts, generator):
    settings = dict(
        generator.settings,
        prompt_hash=digest([PROMPT, RETRY]),
        parser_version=PARSER_VERSION,
        validator_version=VALIDATOR_VERSION,
        max_new_tokens=MAX_TOKENS,
    )
    ns = Path("descriptions") / digest(settings)
    old = ROOT / "artifacts/stage51" / ns
    copied = 0
    if (old / "settings.json").is_file() and read_json(old / "settings.json") == settings:
        for source in dict.fromkeys(texts):
            key = digest([settings, source])
            target = out / ns / key
            if target.exists() or not checked(old / key, key, ("value.json",)):
                continue
            manifest = read_json(old / key / "complete.json")
            row = read_json(old / key / "value.json")
            if manifest["input"] != source or row["source_text_hash"] != digest(source):
                raise ValueError("Cached rewrite source differs from as-of metadata")
            shutil.copytree(old / key, target)
            copied += 1
    try:
        rows, stats = descriptions(out, generator, texts, lambda: None)
    finally:
        generator.close()
    if any(
        row["source_text_hash"] != digest(source) for row, source in zip(rows, texts, strict=True)
    ):
        raise ValueError("Description source hash mismatch")
    if all(row["fallback"] for row in rows):
        raise ValueError("The Stage 5.1 arm has no valid LLM rewrites")
    unique = dict(zip(texts, rows, strict=True))
    stats.update(
        copied_development_cache_entries=copied,
        invalid_outputs=sum(bool(a["reasons"]) for row in unique.values() for a in row["attempts"]),
        fallback_cases=sum(row["fallback"] for row in unique.values()),
        fallback_assets=sum(row["fallback"] for row in rows),
        model_load=generator.stats,
    )
    return rows, settings, stats


def build_batches(out, data, provider, semantics, rankers, batch_size):
    batches = []
    for start in range(0, len(data.users), batch_size):
        users = data.users[start : start + batch_size]
        base = pd.DataFrame(
            {
                name: values.ravel().astype(np.float32)
                for name, values in provider.batch(users, {}).items()
            }
        )
        base.insert(0, "item", np.tile(np.arange(len(data.items)), len(users)))
        base.insert(0, "group", np.repeat(np.arange(start, start + len(users)), len(data.items)))
        name = f"batch-{start:04}.parquet"
        for arm, semantic in semantics.items():
            rows = []
            for user in users:
                rec = semantic.aggregate(
                    semantic.history(user, "buy"), semantic.views[1], compact=True
                )
                rec["fallback"] = semantic.fallback
                rows.append([rec[column.removeprefix("llm__rec_")] for column in REC_COLUMNS])
            values = np.asarray(rows, dtype=np.float32).transpose(0, 2, 1)
            overlay = pd.DataFrame(values.reshape(-1, len(REC_COLUMNS)), columns=REC_COLUMNS)
            columns = ["group", "item", *rankers[arm].feature_names_]
            frame = pd.concat([base, overlay], axis=1)[columns]
            if np.isinf(frame.to_numpy()).any():
                raise ValueError(f"{arm}: infinite feature")
            atomic(out / arm / name, lambda tmp, frame=frame: frame.to_parquet(tmp, index=False))
        LOG.info(
            "Prepared full-catalog feature batch for users %s–%s", start + 1, start + len(users)
        )
        batches.append(name)
    return {"users": data.users, "items": data.items, "batches": batches}


def write_predictions(path, arm, data, ranks, k):
    if ranks.shape != (len(data.users), k) or any(
        len(set(row)) != k or min(row) < 0 or max(row) >= len(data.items) for row in ranks
    ):
        raise ValueError(f"{arm}: invalid Top-K ranking")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        for user, row in zip(data.users, ranks, strict=True):
            writer.writerows((arm, user, i, data.items[item]) for i, item in enumerate(row, 1))


def compare(package, out, scores, protocol_hash, primary, control):
    reference = read_json(package / "reference_metrics/result.json")
    if reference["protocol_sha256"] != protocol_hash:
        raise ValueError("Reference score protocol differs")
    rows = {
        name: (metrics["ndcg_at_10"], "official_reference")
        for name, metrics in reference["metrics"].items()
    }
    strongest = max(rows, key=lambda name: rows[name][0])
    rows.update({name: (score, "local_official_evaluator") for name, score in scores.items()})
    comparators = {control, strongest}
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "method",
                "mean_ndcg_at_10",
                "source",
                "final_minus_comparator",
                "final_relative_to_comparator_pct",
            ]
        )
        for name, (score, source) in sorted(rows.items(), key=lambda row: -row[1][0]):
            delta = scores[primary] - score
            writer.writerow(
                [
                    name,
                    score,
                    source,
                    delta if name in comparators else "",
                    100 * delta / score if name in comparators else "",
                ]
            )


def run(args):
    bundle = getattr(args, "bundle", False)
    if not bundle:
        import torch
    start = perf_counter()
    out, package, data_dir = (
        args.output_dir.resolve(),
        args.package.resolve(),
        args.data_dir.resolve(),
    )
    selection = read_json(args.selection)
    primary, control = selection["method"], selection["matched_control"]
    protocol_file = package / "protocol.json"
    protocol = read_json(protocol_file)
    protocol_hash = file_hash(protocol_file)
    if (
        protocol["cutoff"],
        protocol["end_exclusive"],
        protocol["horizon_days"],
        protocol["cohort"],
        protocol["users"],
        protocol["eligible_assets"],
        protocol["k"],
        protocol["repeat_allowed"],
    ) != (selection["official_cutoff"], "2021-10-31", 60, "warm", 433, 785, 10, True) or protocol[
        "end_exclusive"
    ] != (
        date.fromisoformat(protocol["cutoff"]) + timedelta(days=protocol["horizon_days"])
    ).isoformat():
        raise ValueError("Incompatible official protocol")
    verified = {name: file_hash(data_dir / name) for name in protocol["source_sha256"]}
    users_hash = file_hash(package / protocol["users_file"])
    if verified != protocol["source_sha256"] or users_hash != protocol["users_sha256"]:
        raise ValueError("Official source checksums differ")
    LOG.info("Verified four dataset hashes and the official user list")
    if bundle:
        if protocol_hash != selection["protocol_sha256"]:
            raise ValueError("Bundle protocol differs from official protocol")
        rankers, provenance, windows = load_rankers(selection, protocol, bundle=True)
    else:
        rankers, provenance, windows = load_rankers(selection, protocol)
    data, prices = past_snapshot(package, data_dir, protocol)
    LOG.info("Historical data ready for %s users and %s assets", len(data.users), len(data.items))
    stage4 = read_json(ROOT / "configs/stage4.json")
    if bundle and stage4["cf"] != selection["cf_config"]:
        raise ValueError("CF settings differ from the frozen selection")
    provider = SnapshotFeatures(data.events, data.assets, prices, data.cutoff)
    prep_before_cf = perf_counter() - start
    fit_start = perf_counter()
    cf_seconds = {}
    for name, config in stage4["cf"].items():
        tick = perf_counter()
        provider.models[name] = fit(provider.cf, config)
        cf_seconds[name] = perf_counter() - tick
        LOG.info("Fitted %s on pre-cutoff eligible events in %.2fs", name, cf_seconds[name])
    training = perf_counter() - fit_start
    prep_after_cf = perf_counter()
    if not bundle:
        spec = read_json(ROOT / "configs/stage5_models.json")["generator"]
        generator = Generator(spec, args.device, True, True)
    teacher, _ = source_modules()
    texts = asset_texts(data, teacher)
    rewrite_start = perf_counter()
    if bundle:
        rows, generator_settings, cache = frozen_descriptions(selection, texts)
    else:
        rows, generator_settings, cache = rewrite(out / "work/qwen", texts, generator)
    rewrite_seconds = perf_counter() - rewrite_start
    LOG.info(
        "Qwen rewrites ready. Cache hits %s, newly inferred %s", cache["hits"], cache["inferred"]
    )
    pop = popularity(data)
    semantics = {}
    for arm, docs, fallback in (
        (primary, [row["description"] for row in rows], [row["fallback"] for row in rows]),
        (control, texts, np.zeros(len(texts), dtype=bool)),
    ):
        matrix = tfidf_matrix(teacher, data.items, docs).astype(np.float32)
        semantics[arm] = SemanticFeatures(
            data.items, data.events, data.cutoff, matrix, matrix, pop, fallback
        )
    features = out / "work/features"
    record = build_batches(features, data, provider, semantics, rankers, stage4["batch_users"])
    prep = prep_before_cf + perf_counter() - prep_after_cf
    predictions = {
        primary: out / "predictions.csv",
        control: out / "matched_control_predictions.csv",
    }
    generation = {}
    for arm, model in rankers.items():
        tick = perf_counter()
        _, ranks = score_model(model, features / arm, record, pop, stage4["threads"])
        write_predictions(predictions[arm], arm, data, ranks[:, : protocol["k"]], protocol["k"])
        generation[arm] = perf_counter() - tick
        LOG.info("Generated %s recommendations in %.3fs", arm, generation[arm])
    hardware = {
        "platform": platform.platform(),
        "cpu": os.getenv("PROCESSOR_IDENTIFIER", platform.processor()),
        "logical_cpu_count": os.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if not bundle and torch.cuda.is_available() else None,
        "qwen_device": "frozen_cache" if bundle else args.device,
        "catboost_device": "cpu",
    }
    atomic_json(
        out / "run_config.json",
        dict(
            selection,
            protocol=protocol,
            protocol_sha256=protocol_hash,
            evaluator_sha256=file_hash(package / "fkn_final_evaluate.py"),
            verified_source_sha256=verified,
            verified_users_sha256=users_hash,
            historical_windows=windows,
            ranker_provenance=provenance,
            cf_config=stage4["cf"],
            qwen=generator_settings,
            hardware=hardware,
            versions={
                name: version(name)
                for name in (
                    "catboost",
                    "numpy",
                    "pandas",
                    "scipy",
                    "pyarrow",
                    "torch",
                    "transformers",
                )
                if not bundle or name not in ("torch", "transformers")
            },
            python=sys.version,
            python_executable=sys.executable,
            git_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
            ).strip(),
            git_status=subprocess.check_output(
                ["git", "status", "--short"], cwd=REPO, text=True
            ).splitlines(),
        ),
    )
    runtime = {
        "data_preparation_seconds": prep,
        "qwen_rewrite_wall_seconds_in_preparation": rewrite_seconds,
        "training_seconds": training,
        "catboost_training_seconds_this_run": 0.0,
        "collaborative_fit_seconds": cf_seconds,
        "recommendation_generation_seconds": generation,
        "final_end_to_end_seconds": perf_counter() - start - generation[control],
        "qwen_cache": cache,
        "invalid_rankings": 0,
        "ranking_fallbacks": 0,
        "evaluator_seconds": {},
        "hardware": hardware,
    }
    atomic_json(out / "runtime.json", runtime)

    scores = {}
    for arm, output_name in (
        (primary, "evaluation.json"),
        (control, "matched_control_evaluation.json"),
    ):
        tick = perf_counter()
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "fkn_final_evaluate.py",
                "--data-dir",
                str(data_dir),
                "--predictions",
                str(predictions[arm]),
            ],
            cwd=package,
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
        output = out / output_name
        atomic(output, lambda tmp, payload=result.stdout: tmp.write_bytes(payload))
        metrics = read_json(output)
        if (
            metrics["method"] != arm
            or metrics["protocol_sha256"] != protocol_hash
            or metrics["predictions_sha256"] != file_hash(predictions[arm])
            or metrics["metrics"]["users"] != protocol["users"]
        ):
            raise ValueError("Evaluator response differs from the run manifest")
        scores[arm] = metrics["metrics"]["ndcg_at_10"]
        runtime["evaluator_seconds"][arm] = perf_counter() - tick
        atomic_json(out / "runtime.json", runtime)
        LOG.info("Official evaluator accepted %s, nDCG@10 %.17g", arm, scores[arm])
    compare(package, out, scores, protocol_hash, primary, control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO / "shared/data/FAR-Trans")
    parser.add_argument("--package", type=Path, default=PACKAGE)
    parser.add_argument(
        "--bundle", action="store_true", help="Replay from the compact final/ files"
    )
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.selection = args.selection or (BUNDLE if args.bundle else DEFAULT_OUT) / "run_config.json"
    args.output_dir = args.output_dir or (
        REPO / "outputs/bundle_replay" if args.bundle else DEFAULT_OUT
    )
    if args.bundle and (
        args.output_dir.resolve().is_relative_to(BUNDLE.resolve())
        or args.output_dir.resolve().is_relative_to(DEFAULT_OUT.resolve())
    ):
        parser.error("Choose a separate output directory for the bundle replay")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(args.output_dir / "run.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    try:
        run(args)
    except Exception:
        LOG.exception("Official run failed")
        raise


if __name__ == "__main__":
    main()
