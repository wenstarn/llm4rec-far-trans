"""Resume the Stage 5.1 matched experiment from immutable Stage 4/5 artifacts."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

CHILD = "FAR_TRANS_STAGE51_CHILD"
NATIVE = {3, 1114, 0x40000015, 0x80000003, 0xC0000005, 0xC0000374, 0xC0000409}
PRE_DEVICE_METADATA_FIX = {
    "__main__.py": "adaa6d5b42654f6154a6d0390a99d8690520960cf3750fcb916b262020c13300",
    "ranker.py": "19b25a3e7fc648e66e8745363d5346faec688029cf9c19f283cd2c0800dd700e",
}
PRE_WORKER_RETRY_FIX = {
    "__main__.py": "f9b4f7d6c96033d054588e304e7c22dba7b696c357f9246f043ce060a5a9fc96",
}
PRE_REPORT_DIRECTORY_FIX = {
    "__main__.py": "de9f729a2e357470580f365f98c926233a55826a8592be44bad47921f27a99de",
    "report.py": "462aaa5063ff17d9c9997c052aedd2fedc63e9f8909d43edaba05828fd154e27",
}


def load_torch():
    try:
        import torch
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1114:
            print(exc, file=sys.stderr)
            sys.exit(1114)
        raise
    return torch


def run_worker(out, logger, budget, module, request):
    log_path = out / "logs/workers.log"
    environment = os.environ.copy()
    for attempt in range(3):
        with log_path.open("ab") as log:
            offset = log.tell()
            status = subprocess.run(
                [sys.executable, "-X", "faulthandler", "-m", module, str(request)],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=budget(),
                check=False,
            ).returncode
        if status == 0:
            return
        scipy_import_failure = False
        if os.name == "nt" and status == 1:
            with log_path.open("rb") as log:
                log.seek(offset)
                traceback = log.read()
            scipy_import_failure = (
                b"_docscrape.py" in traceback
                and b"AttributeError: 'function' object has no attribute 'seek_next_non_empty_line'"
                in traceback
            )
        if attempt == 2 or not (scipy_import_failure or (status & 0xFFFFFFFF) in NATIVE):
            raise RuntimeError(f"{module} exited {status}. See {log_path}")
        if scipy_import_failure:
            environment.pop("PYTHONMALLOC", None)
            logger.warning(
                "SciPy failed during import. Retrying %s with Python's default allocator", module
            )
        else:
            logger.warning("Native worker exit %s. Resuming %s from checkpoints", status, module)


def execute(args, out, logger):
    import numpy as np
    from tqdm import tqdm

    from ..stage0 import CONFIG, git_output
    from ..stage0_data import ROOT, dataset_dir, digest, file_hash, read_json, source_hashes
    from ..stage1 import MAIN
    from ..stage2 import atomic_json
    from ..stage4 import columns_for, run_lock
    from ..stage4_features import GROUPS as BASE_GROUPS
    from ..stage4_store import atomic, checked, commit, temporal_plan
    from ..stage5 import (
        CHECKPOINTS,
        EXPERIMENTS,
        STAGE4,
        environment,
        frozen_file,
        frozen_slice,
        frozen_source,
    )
    from ..stage5_features import GROUPS
    from ..stage5_models import MODELS, Qwen, cached_batches, vector_ok
    from ..stage5_text import asset_texts, source_modules, tfidf_matrix
    from .audit import REFERENCE, frozen_baselines, legacy_rows, root_cause, smoke
    from .ranker import fit_arm
    from .text import Generator, descriptions, template

    config = read_json(ROOT / "configs/stage5.json")
    started = perf_counter()

    def budget():
        remaining = args.runtime_hours * 3600 - (perf_counter() - started)
        if remaining <= 0:
            raise TimeoutError("Stage 5.1 runtime budget reached")
        return remaining

    def worker(module, request):
        run_worker(out, logger, budget, module, request)

    manifest_path = REFERENCE / "text/stage5_embedding_manifest.json"
    old_rep = REFERENCE / "text/representations.npz"
    archived = frozen_file(REFERENCE / "text", (old_rep.name, manifest_path.name))
    legacy = read_json(manifest_path)
    if legacy["synthetic"]:
        raise ValueError("Stage 5 reference embeddings must come from real inference")
    old = legacy_rows(legacy)
    root_cause(out / "root_cause", old)
    specs = read_json(MODELS)
    if legacy["models"] != specs:
        raise ValueError("Pinned model configurations differ from Stage 5")
    device, info = environment(
        out, SimpleNamespace(device=args.device, checks=False, smoke_test=False), config, logger
    )
    reference = STAGE4 / config["stage4_reference"]
    stage4 = read_json(ROOT / "configs/stage4.json")
    old_meta = read_json(REFERENCE / "provenance.json")
    if str(reference).casefold() != old_meta["stage4_reference"].casefold():
        raise ValueError("Stage 5 refers to a different Stage 4 checkpoint")
    if info["device"] != old_meta["environment"]["device"] or any(
        info["libraries"][name] != old_meta["environment"]["libraries"][name]
        for name in ("catboost", "torch", "transformers")
    ):
        raise ValueError("Matched run requires the archived device and library versions")
    cutoffs, val_day = temporal_plan(read_json(CONFIG))
    pids = {day: day for day in (*cutoffs, val_day)} | {"development": MAIN}
    slices = {key: frozen_slice(reference, pid) for key, pid in pids.items()}
    dev, validation = slices["development"], slices[val_day]
    if len(dev.users) != 2000 or dev.protocol["source_sha256"] != source_hashes(dataset_dir()):
        raise ValueError("FAR-Trans input files or the frozen June cohort differ")
    sources = {}
    for key, data in slices.items():
        mode = "train" if key in cutoffs else "evaluation"
        sources[key] = frozen_source(reference / "features" / data.cutoff / mode, data)
    counts = (
        sum(sources[k][1]["rows"] for k in cutoffs),
        sum(len(sources[k][1]["users"]) for k in cutoffs),
        sum(sources[k][1]["positives"] for k in cutoffs),
    )
    if counts != (929226, 6110, 12726):
        raise ValueError(f"Unexpected frozen row/group/positive counts: {counts}")
    teacher, _ = source_modules()
    originals = {key: asset_texts(value, teacher) for key, value in slices.items()}
    for key, texts in originals.items():
        mapping = legacy["mapping"][key]
        expected = [
            (i, s, slices[key].assets[i]["timestamp"], digest(s))
            for i, s in zip(slices[key].items, texts, strict=True)
        ]
        if [(r["ISIN"], r["text"], r["timestamp"], r["text_sha256"]) for r in mapping] != expected:
            raise ValueError(f"{key}: Stage 5 ISIN or as-of metadata differs")

    controls = {}
    old_development = REFERENCE / "semantic_features/main/development/evaluation"
    old_development_key = read_json(old_development / "complete.json")["key"]
    for name in ("E25", "E29", "E30"):
        model_path = REFERENCE / "models" / name
        record = read_json(model_path / "fit.json")
        groups = EXPERIMENTS[name]
        columns = columns_for(sources[val_day][1]["columns"], BASE_GROUPS) + [
            f"llm__{col}" for group in groups for col in GROUPS[group]
        ]
        if (
            not checked(model_path, record["key"], CHECKPOINTS, marker="fit.json")
            or record["train_keys"] != [sources[k][1]["key"] for k in cutoffs]
            or record["frozen_row_files"] != {k: sources[k][1]["files"] for k in cutoffs}
            or record["validation_protocol"] != validation.protocol["protocol_hash"]
            or record["columns"] != columns
        ):
            raise ValueError(f"{name}: archived control fails matched provenance checks")
        prediction = read_json(model_path / "development.json")
        expected = digest([record["files"]["model.cbm"], old_development_key])
        if not checked(model_path, expected, tuple(prediction["files"]), marker="development.json"):
            raise ValueError(f"{name}: archived development predictions fail integrity checks")
        controls[name] = record

    selection = read_json(reference / "selection.json")
    stage4_selected = selection["selected"]
    frozen_baselines(out / "root_cause", stage4_selected, selection["primary"])
    encoder = Qwen(specs["embedding"], device, False, True)
    encoder_cache = Path(legacy["settings"]["original"]["namespace"])
    legacy_settings = read_json(encoder_cache / "settings.json")
    if any(encoder.settings[k] != legacy_settings[k] for k in encoder.settings):
        raise ValueError("Original and derived Qwen embedding settings differ")
    if args.check_inputs:
        atomic_json(
            out / "frozen_inputs.json",
            {
                "rows": counts[0],
                "groups": counts[1],
                "positives": counts[2],
                "unique_texts": len(old),
                "development_users": len(dev.users),
                "keys": {k: r["key"] for k, (_, r) in sources.items()},
                "archives": {k: r["files"] for k, r in controls.items()},
            },
        )
        logger.info("Input verification complete. Frozen row/group/positive counts %s", counts)
        return
    implementations = {
        path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob("*.py"))
    }

    def fingerprint(code):
        return digest(
            [
                archived,
                old_meta["run_key"],
                info["device"],
                info["libraries"],
                list(code.values()),
                file_hash(ROOT / "src/stage4_store.py"),
                stage4,
                [record["files"] for _, record in sources.values()],
            ]
        )

    implementation_key = fingerprint(implementations)
    provenance = out / "provenance.json"
    meta = {
        "run_key": implementation_key,
        "stage4_reference": str(reference),
        "stage5_reference": str(REFERENCE),
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_output("status", "--short")),
        "run_command": "uv run --no-sync python " + " ".join(sys.orig_argv[1:]),
        "frozen_counts": dict(zip(("rows", "groups", "positives"), counts, strict=True)),
        "frozen_keys": {k: r["key"] for k, (_, r) in sources.items()},
        "cutoffs": {k: s.cutoff for k, s in slices.items()},
        "device": device,
    }
    if provenance.exists():
        meta = read_json(provenance)
        recorded = meta.get("implementation_key", meta["run_key"])
        if recorded != implementation_key:
            compatible = tuple(
                fingerprint(implementations | PRE_REPORT_DIRECTORY_FIX | previous)
                for previous in ({}, PRE_WORKER_RETRY_FIX, PRE_DEVICE_METADATA_FIX)
            )
            if recorded not in compatible:
                raise ValueError("Stage 5.1 provenance changed. Choose a new run-id.")
            # Compatible fixes change worker orchestration, not the contents of the checkpoints.
            meta["implementation_key"] = implementation_key
            atomic_json(provenance, meta)
            logger.info("Preserved existing checkpoints after worker recovery fixes")
    else:
        atomic_json(provenance, meta)
    run_key = meta["run_key"]
    cache = ROOT / "artifacts/stage51"
    cache.mkdir(parents=True, exist_ok=True)
    logger.info("Verified six cutoffs, 2000 June users and frozen rows %s", counts)
    logger.info("Preparing descriptions and embeddings")
    with run_lock(cache / "cache.lock"):
        generator = Generator(specs["generator"], device, True, True)
        docs = list(dict.fromkeys(text for texts in originals.values() for text in texts))
        try:
            smoked = smoke(out / "generation", cache, generator, old, budget, 24)
            logger.info(
                "Generation smoke: %s accepted, %s fallback",
                smoked["accepted"],
                smoked["fallbacks"],
            )
            if not smoked["accepted"]:
                raise RuntimeError("No accepted Qwen rewrites in the real smoke sample")
            rows, description_stats = descriptions(cache, generator, docs, budget)
        finally:
            generator.close()
        generated = dict(zip(docs, rows, strict=True))
        if not any(not row["fallback"] for row in rows):
            raise RuntimeError("All descriptions fell back to the original metadata")
        templates = {text: template(text) for text in docs}
        atomic_json(
            out / "generation/descriptions.json",
            {
                "legacy_generation_seconds": legacy["settings"]["description_cache"]["seconds"],
                "cache": description_stats,
                "smoke_cache": {k: v for k, v in smoked.items() if k != "records"},
                "rows": [
                    dict(row, source=text, template=templates[text], legacy=old[text])
                    for text, row in generated.items()
                ],
            },
        )
        with np.load(old_rep, allow_pickle=False) as arrays:
            existing = {key: arrays[key + "_original"] for key in slices}
        reused = {}
        for key, texts in originals.items():
            if not vector_ok(existing[key], len(texts), specs["embedding"]["dimension"]):
                raise ValueError(f"{key}: invalid Stage 5 original embeddings")
            for text, vector in zip(texts, existing[key], strict=True):
                reused.setdefault(text, vector)
        new_texts = [
            text
            for text in dict.fromkeys(
                [row["description"] for row in rows] + list(templates.values())
            )
            if text not in reused
        ]
        try:
            vectors, embedding_stats = cached_batches(
                cache,
                new_texts,
                dict(encoder.settings, protocol="stage51-qwen-text-v1"),
                encoder.encode,
                "embeddings",
                budget,
            )
        finally:
            encoder.close()
        embeddings = reused | dict(zip(new_texts, vectors, strict=True))

    vector_paths = {}
    for key, texts in originals.items():
        path = out / "representations" / key
        name = "vectors.npz"
        items = slices[key].items
        derived = [generated[text]["description"] for text in texts]
        deterministic = [templates[text] for text in texts]
        version = digest(
            [
                run_key,
                items,
                texts,
                derived,
                deterministic,
                [generated[t]["fallback"] for t in texts],
            ]
        )
        if not checked(path, version, (name,)):
            matrices = {
                "items": np.array(items),
                "generated": np.stack([embeddings[text] for text in derived]),
                "template": np.stack([embeddings[text] for text in deterministic]),
                "fallback": np.array([generated[text]["fallback"] for text in texts]),
                **{
                    f"{view}-tfidf": tfidf_matrix(teacher, items, documents).astype(np.float32)
                    for view, documents in (
                        ("original", texts),
                        ("template", deterministic),
                        ("generated", derived),
                    )
                },
            }
            atomic(path / name, lambda tmp, values=matrices: np.savez_compressed(tmp, **values))
            commit(path, version, (name,), items_digest=digest(items))
        vector_paths[key] = (path / name, version)
    atomic_json(
        out / "representations/manifest.json",
        {
            "settings": encoder.settings,
            "cache": embedding_stats,
            "original_archive": str(old_rep),
            "original_sha256": archived["files"][old_rep.name],
            "reused_original_unique": len(reused),
            "cutoffs": {
                k: {"path": str(path), "key": key} for k, (path, key) in vector_paths.items()
            },
        },
    )

    arms = {
        "E29-fixed": ("generated", "E29", BASE_GROUPS),
        "E30-fixed": ("generated", "E30", BASE_GROUPS),
        "E29-template": ("template", "E29", BASE_GROUPS),
        "E29-original-tfidf": ("original-tfidf", "E29", BASE_GROUPS),
        "E29-generated-tfidf": ("generated-tfidf", "E29", BASE_GROUPS),
        "E30-fixed-shuffled": ("shuffled", "E30", BASE_GROUPS),
        "E30-fixed-no-content": (
            "generated",
            "E30",
            tuple(g for g in BASE_GROUPS if g != "content"),
        ),
    }
    if args.experiment == "primary":
        arms = {name: arms[name] for name in ("E29-fixed", "E30-fixed")}
    overlay_sources = {}
    resumed = []
    arm_results = {}
    with tqdm(arms.items(), desc="Stage 5.1 CatBoost", unit="fit") as progress:
        for name, (mode, matched, groups) in progress:
            progress.set_postfix_str(name)
            if mode not in overlay_sources:
                overlaid = {}
                for key, source in sources.items():
                    base_path, base = source
                    location = out / "semantic_features" / mode / key
                    location.mkdir(parents=True, exist_ok=True)
                    vector, vector_version = vector_paths[key]
                    request = location / "request.json"
                    atomic_json(
                        request,
                        {
                            "source": [str(base_path), base],
                            "mode": mode,
                            "vectors": str(vector),
                            "semantic": str(
                                REFERENCE / "semantic_features/main" / key / base["mode"]
                            ),
                            "slice_file": str(
                                reference / "input_slices" / pids[key] / "slice.json"
                            ),
                            "provenance": [run_key, vector_version],
                        },
                    )
                    logger.info("Semantic overlay %s %s", mode, key)
                    worker("src.stage51.features", request)
                    overlaid[key] = (location, read_json(location / "result.json"))
                overlay_sources[mode] = overlaid
            overlaid = overlay_sources[mode]
            columns = columns_for(sources[val_day][1]["columns"], groups) + [
                f"llm__{col}" for group in EXPERIMENTS[matched] for col in GROUPS[group]
            ]
            if groups == BASE_GROUPS and columns != controls[matched]["columns"]:
                raise ValueError(f"{name}: matched feature schema changed")
            logger.info("CatBoost %s: %s feature columns, %s", name, len(columns), mode)
            result, reused_fit = fit_arm(
                out / "models" / name,
                stage4,
                [overlaid[k] for k in cutoffs],
                overlaid[val_day],
                validation,
                controls[matched]["model"],
                columns,
                "GPU" if device == "cuda" else "CPU",
                dict(
                    meta,
                    experiment_id=name,
                    parent_control=matched,
                    source_mode=mode,
                    train_keys=[sources[k][1]["key"] for k in cutoffs],
                    frozen_row_files={k: sources[k][1]["files"] for k in cutoffs},
                    validation_protocol=validation.protocol["protocol_hash"],
                    overlay_keys=[overlaid[k][1]["key"] for k in (*cutoffs, val_day)],
                    feature_groups=[*groups, *EXPERIMENTS[matched]],
                ),
                worker,
            )
            if reused_fit:
                resumed.append(name)
            arm_results[name] = {
                "control": matched,
                "fit": result,
                "development": [str(overlaid["development"][0]), overlaid["development"][1]],
            }
    atomic_json(
        out / "stage51_best_configs.json",
        {
            "arms": arm_results,
            "resumed": resumed,
            "stage4_selected": stage4_selected,
            "skipped": ["extra seeds", "refit"],
            "stage4": stage4,
            "semantic_seconds": {
                mode: sum(r["semantic_seconds"] for _, r in src.values())
                for mode, src in overlay_sources.items()
            },
        },
    )
    logger.info("Evaluating models and rendering reports")
    worker("src.stage51.report", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all", "primary"), default="all")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--run-id", default="stage51-reference")
    parser.add_argument("--runtime-hours", type=float, default=10)
    parser.add_argument("--resume", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--report-only", action="store_true")
    actions.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.runtime_hours <= 0:
        parser.error("--runtime-hours must be positive")
    if not args.report_only:
        load_torch()
    from ..stage0_data import ROOT
    from ..stage2 import atomic_json
    from ..stage4 import run_lock
    from ..stage4_ranker import configure_log, safe_id

    out = ROOT / "experiments/stage51" / safe_id(args.run_id)
    if args.report_only and not (out / "stage51_best_configs.json").is_file():
        parser.error("No completed fit table for this Stage 5.1 run")
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out / "run.lock"):
        if args.report_only:
            from .report import analyze

            analyze(out, force=True)
            atomic_json(out / "status.json", {"status": "complete", "mode": "report-only"})
            return 0
        if (out / "provenance.json").exists() and not args.resume:
            parser.error("Use --resume to reopen this run.")
        logger = configure_log(out / "logs")
        atomic_json(out / "status.json", {"status": "running"})
        try:
            execute(args, out, logger)
        except (KeyboardInterrupt, TimeoutError, subprocess.TimeoutExpired) as exc:
            atomic_json(out / "status.json", {"status": "interrupted", "error": str(exc)})
            logger.warning("Interrupted. Resume with --resume.")
            return 2
        except Exception as exc:
            atomic_json(out / "status.json", {"status": "failed", "error": str(exc)})
            logger.exception("Stage 5.1 failed")
            return 1
        atomic_json(
            out / "status.json", {"status": "inputs_verified" if args.check_inputs else "complete"}
        )
    return 0


def supervise():
    if os.name != "nt" or os.environ.get(CHILD) == "1":
        return main()
    env = {**os.environ, CHILD: "1", "PYTHONHASHSEED": "0"}
    if "--report-only" not in sys.argv:
        env.setdefault("PYTHONMALLOC", "malloc")
    command = [sys.executable, "-X", "faulthandler", "-m", "src.stage51", *sys.argv[1:]]
    for attempt in range(3):
        status = subprocess.run(command, env=env, check=False).returncode
        if status & 0xFFFFFFFF not in NATIVE or attempt == 2:
            return status
        print("Stage 5.1 native Windows failure. Resuming checkpoints.", file=sys.stderr)
        if "--resume" not in command:
            command.append("--resume")
    return 1


if __name__ == "__main__":
    sys.exit(supervise())
