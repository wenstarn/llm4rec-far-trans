"""One-command experiment on the immutable Stage 4 controls."""

import argparse
import os
import shutil
import subprocess
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

# Load the Windows PyTorch DLLs before importing CatBoost and NumPy in the worker.
if (
    __name__ == "__main__"
    and os.environ.get("FAR_TRANS_STAGE5_CHILD") == "1"
    and "--report-only" not in sys.argv
):
    try:
        import_module("torch")
    except OSError as error:
        if getattr(error, "winerror", None) != 1114:
            raise
        print(error, file=sys.stderr)
        sys.exit(1114)

import psutil
from tqdm import tqdm

from .stage0 import CONFIG, git_output
from .stage0_data import ROOT, dataset_dir, digest, file_hash, read_json, source_hashes
from .stage1 import MAIN
from .stage2 import atomic_json
from .stage4 import columns_for, run_lock
from .stage4_features import GROUPS as BASE_GROUPS
from .stage4_ranker import configure_log, safe_id
from .stage4_store import Slice, checked, temporal_plan
from .stage5_feature_worker import build as build_features
from .stage5_features import FEATURES, GROUPS, popularity
from .stage5_models import MODELS, cache_status
from .stage5_text import alternate_embeddings, representations

STAGE4 = ROOT / "experiments/stage4"
STAGE5 = ROOT / "experiments/stage5"
COHORTS = ("dev_starter_100", "dev_ivan_500", MAIN)
EXPERIMENTS = {
    "E25": (),
    "E26": ("mean",),
    "E27": ("max",),
    "E28": ("temporal", "sell"),
    "E29": ("rec",),
    "E30": tuple(GROUPS),
}
CHECKPOINTS = ("model.cbm", "training.json")
VALIDATION = ("validation_predictions.parquet", "validation_metrics.parquet")
PRE_WORKER_ORCHESTRATION = "159c521150a0f2ff5ab4b9be4c4f2d7a06ffe687c5b7971c024b697a851c71ee"


def frozen_file(path, names):
    record = read_json(path / "complete.json")
    if not checked(path, record["key"], names):
        raise ValueError(f"{path}: Stage 4 frozen artifact failed integrity verification")
    return record


def frozen_source(path, data):
    candidate = read_json(path / "complete.json")
    record = frozen_file(path, candidate["batches"])
    if (
        record["cutoff"] != data.cutoff
        or record["protocol"] != data.protocol["protocol_hash"]
        or data.items != record["items"]
        or record["users"] != (data.active if record["mode"] == "train" else data.users)
    ):
        raise ValueError(f"{path}: Stage 4 mappings differ from frozen split")
    return path, record


def frozen_slice(reference, pid):
    path = reference / "input_slices" / pid
    frozen_file(path, ("slice.json",))
    metadata = read_json(path / "slice.json")
    meta_truth = metadata.pop("truth")
    data = Slice(truth={u: set(items) for u, items in meta_truth.items() if items}, **metadata)
    if any(
        day >= data.cutoff or item not in data.assets
        for events in data.events.values()
        for day, item, _ in events
    ):
        raise ValueError(f"{pid}: historical event outside snapshot")
    return data


def environment(out, args, config, logger):
    import torch

    available = torch.cuda.is_available()
    if args.device == "gpu" and not available:
        raise RuntimeError("CUDA request cannot be satisfied by PyTorch")
    gpu = not args.smoke_test and args.device != "cpu" and available
    device = "cuda" if gpu else "cpu"
    models = read_json(MODELS)
    cached = {name: cache_status(spec) for name, spec in models.items()}
    if gpu:
        tensor = torch.ones((8, 8), device=device, dtype=torch.float16)
        (tensor @ tensor).sum().item()
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The pinned generator precision requires CUDA BF16")
        tensor = tensor.to(torch.bfloat16)
        (tensor @ tensor).sum().item()
    info = {
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if available else None,
        "cuda_available": available,
        "cuda_build": torch.version.cuda,
        "bf16": torch.cuda.is_bf16_supported() if available else False,
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory if available else None,
        "ram_available": psutil.virtual_memory().available,
        "disk_available": shutil.disk_usage(out).free,
        "cached": cached,
        "libraries": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "sentence-transformers",
                "huggingface-hub",
                "catboost",
                "numpy",
                "pandas",
                "pyarrow",
            )
        },
    }
    atomic_json(out / "environment.json", info)
    logger.info("Environment %s", info)
    if not args.smoke_test and not args.checks:
        for field in ("ram", "disk"):
            if (
                info[f"{field}_available"]
                < config[f"min_{'available_ram' if field == 'ram' else 'free_disk'}_gib"] * 2**30
            ):
                raise RuntimeError(f"Insufficient available {field} for preserved Stage 4 rows")
    if args.checks:
        from .stage4_ranker import probe

        atomic_json(
            out / "device_checks.json",
            probe(out / "logs/probe", read_json(ROOT / "configs/stage4.json"), args.device),
        )
    return device, info


class Experiment:
    def __init__(self, out, logger, config, stage4, sources, val, validation, device, budget, meta):
        self.out, self.logger, self.config, self.stage4 = out, logger, config, stage4
        self.sources, self.val, self.validation = sources, val, validation
        self.device, self.budget, self.meta = device, budget, meta
        self.fit_records = {}
        self.skipped = []
        self.pop = popularity(validation)
        self.progress = tqdm(desc="CatBoost", unit="fit")

    def fit(self, name, model, base=BASE_GROUPS, groups=(), *, refit=False, shuffled=False):
        mode = "4b" if name.endswith("-4b") else "shuffled" if shuffled else "main"
        source = self.sources[mode]
        train = [*source["train"], source["refit"]] if refit else source["train"]
        val = source["val"]
        columns = columns_for(self.val[1]["columns"], base)
        columns += [f"llm__{feature}" for group in groups for feature in GROUPS[group]]
        excluded = model.get("excluded_features", [])
        columns = [col for col in columns if col not in excluded]
        policy = {
            k: model[k]
            for k in ("iterations", "depth", "learning_rate", "l2_leaf_reg", "seed", "objective")
        }
        parent = (
            "E25-refit"
            if name == "E30-refit"
            else f"{name.split('-seed-')[0].replace('E30', 'E25')}-seed-{policy['seed']}"
            if name.startswith("E30-seed-")
            else name.removesuffix("-llm")
            if name.endswith("-llm")
            else "E30"
            if name.startswith("E30-without-") or name == "E30-shuffled"
            else "E25"
            if name != "E25"
            else None
        )
        metadata = dict(
            self.meta,
            experiment_id=name,
            parent_control=parent,
            feature_groups=[*base, *groups],
            train_keys=[record.get("base_key", record["key"]) for _, record in train],
            frozen_row_files={record["cutoff"]: record["files"] for _, record in train},
            rows=sum(record["rows"] for _, record in train),
            positive_rows=sum(record["positives"] for _, record in train),
            train_cutoffs=[record["cutoff"] for _, record in train],
            schema_hash=digest(columns),
            validation_protocol=self.validation.protocol["protocol_hash"],
            sampled=train[0][1]["strategy"],
            refit=refit,
            shuffled=shuffled,
            source_mode=mode,
        )
        key = digest(
            [
                metadata,
                policy,
                self.stage4,
                columns,
                self.device,
                [s["key"] for _, s in train],
                val[1]["key"],
            ]
        )
        path = self.out / "models" / name
        path.mkdir(parents=True, exist_ok=True)
        record = checked(path, key, CHECKPOINTS, marker="fit.json")
        early = None if refit else checked(path, key, VALIDATION, marker="validation.json")
        if record and (refit or early):
            self.skipped.append(name)
        else:
            minimal = ("rows", "positives", "users", "items", "batches", "catalog_size", "active")

            def source_payload(source):
                directory, record = source
                return str(directory), {k: record[k] for k in (*minimal, "overlay") if k in record}

            validation = self.validation
            request = path / "request.json"
            atomic_json(
                request,
                {
                    "key": key,
                    "config": self.stage4,
                    "train": [source_payload(s) for s in train],
                    "val": source_payload(val),
                    "model": policy,
                    "columns": columns,
                    "device": self.device,
                    "validation": {
                        "users": validation.users,
                        "items": validation.items,
                        "history": validation.history,
                        "truth": {u: sorted(t) for u, t in validation.truth.items()},
                    },
                    "metadata": metadata,
                    "pop": self.pop.tolist(),
                    "refit": refit,
                },
            )
            command = [
                sys.executable,
                "-X",
                "faulthandler",
                "-m",
                "src.stage4_worker",
                "fit",
                str(request),
            ]
            self.logger.info(
                "%s: %s rows, %s columns, %s", name, metadata["rows"], len(columns), self.device
            )
            for attempt in range(2):
                with (path / "worker.log").open("a", encoding="utf-8") as logs:
                    status = subprocess.run(
                        command,
                        check=False,
                        stdout=logs,
                        stderr=subprocess.STDOUT,
                        timeout=self.budget(),
                    ).returncode
                record = checked(path, key, CHECKPOINTS, marker="fit.json")
                early = None if refit else checked(path, key, VALIDATION, marker="validation.json")
                if record and (refit or early):
                    break
                if status in (2, 3) or attempt:
                    raise RuntimeError(f"{name}: worker exited {status}. See {path / 'worker.log'}")
        result = (
            record
            if refit
            else dict(record, validation=early["metrics"], validation_seconds=early["seconds"])
        )
        self.fit_records[name] = result
        self.progress.update()
        self.progress.set_postfix_str(name)
        return result

    def run(self, args, selected):
        base = selected["model"]
        if args.smoke_test:
            base = dict(base, iterations=10)
        sequence = (
            EXPERIMENTS
            if args.experiment == "all"
            else {
                name: groups
                for name, groups in EXPERIMENTS.items()
                if name in {"E25", args.experiment}
            }
        )
        control = self.fit("E25", base)
        if not args.smoke_test:
            expected, actual = (r["validation"]["ndcg_at_10"] for r in (selected, control))
            tolerance = self.config["validation_reproduction_tolerance"]
            if abs(expected - actual) > tolerance:
                raise ValueError(f"E25 April nDCG {actual:.8f} differs from Stage 4 {expected:.8f}")
        for name, groups in sequence.items():
            if name != "E25":
                self.fit(name, base, groups=groups)
        if args.smoke_test or args.experiment != "all":
            return {"primary": ["E25", "E30"], "smoke": args.smoke_test}

        def validation(name):
            return self.fit_records[name]["validation"]["ndcg_at_10"]

        intermediate = max(("E26", "E27", "E28", "E29"), key=validation)
        tuned = {}
        for arm in ("E25", "E30", intermediate):
            candidates = [arm]
            for i, overrides in enumerate(self.config["tuning"], 1):
                name = f"{arm}-tune-{i}"
                self.fit(name, dict(base, **overrides), groups=EXPERIMENTS[arm])
                candidates.append(name)
            tuned[arm] = max(candidates, key=validation)
        for group, base_groups in (("E22", BASE_GROUPS[:3]), ("E23", BASE_GROUPS[:4])):
            self.fit(f"{group}-control", base, base_groups)
            self.fit(f"{group}-control-llm", base, base_groups, EXPERIMENTS["E30"])
        for seed in self.config["seed_checks"]:
            for arm in ("E25", "E30"):
                self.fit(f"{arm}-seed-{seed}", dict(base, seed=seed), groups=EXPERIMENTS[arm])
        for arm in ("E25", "E30"):
            fixed = self.fit_records[arm]
            self.fit(
                f"{arm}-refit",
                dict(fixed["model"], iterations=fixed["trees"]),
                groups=EXPERIMENTS[arm],
                refit=True,
            )
        for group in EXPERIMENTS["E30"]:
            kept = tuple(g for g in EXPERIMENTS["E30"] if g != group)
            self.fit(f"E30-without-{group}", base, groups=kept)
        self.fit(
            "E30-without-content",
            base,
            tuple(g for g in BASE_GROUPS if g != "content"),
            EXPERIMENTS["E30"],
        )
        self.fit("E30-shuffled", base, groups=EXPERIMENTS["E30"], shuffled=True)
        self.fit(
            "E30-without-inclusive",
            base,
            groups=tuple(g for g in EXPERIMENTS["E30"] if g not in {"mean", "max"}),
        )
        return {
            "primary": ["E25", "E30"],
            "tuned": tuned,
            "intermediate": intermediate,
            "refit": ["E25-refit", "E30-refit"],
            "smoke": False,
        }


def execute(args, out, logger):
    from .stage5_report import analyze, render, standalone

    config = read_json(args.config)
    if args.report_only:
        render(out)
        return
    started = perf_counter()
    max_seconds = (args.runtime_hours or config["max_runtime_hours"]) * 3600

    def budget():
        remaining = max_seconds - (perf_counter() - started)
        if remaining <= 0:
            raise TimeoutError("Stage 5 runtime budget reached. Resume with the same command.")
        return remaining

    device, info = environment(out, args, config, logger)
    if args.checks:
        return
    reference = STAGE4 / safe_id(config["stage4_smoke" if args.smoke_test else "stage4_reference"])
    stage4 = read_json(ROOT / "configs/stage4.json")
    cutoffs, val_cutoff = temporal_plan(read_json(CONFIG))
    slices = {day: frozen_slice(reference, day) for day in (*cutoffs, val_cutoff)}
    slices["development"] = dev = frozen_slice(reference, MAIN)
    validation = slices[val_cutoff]
    cohorts = {
        pid: dev if pid == MAIN else frozen_slice(STAGE4 / safe_id(config["stage4_reference"]), pid)
        for pid in COHORTS
    }
    inputs = source_hashes(dataset_dir())
    if dev.protocol["source_sha256"] != inputs:
        raise ValueError("Current FAR-Trans source hashes differ from the frozen Stage 4 inputs")
    features = reference / "features"
    baseline = {
        "train": [frozen_source(features / day / "train", slices[day]) for day in cutoffs],
        "refit": frozen_source(features / val_cutoff / "train", validation),
        "val": frozen_source(features / val_cutoff / "evaluation", validation),
        "development": frozen_source(features / dev.cutoff / "evaluation", dev),
    }
    selection = read_json(reference / "selection.json")
    selected_names = [selection["selected"], selection["primary"]]
    models = {}
    for name in selected_names:
        location = reference / "models" / name
        model = read_json(location / "fit.json")
        if not checked(location, model["key"], CHECKPOINTS, marker="fit.json"):
            raise ValueError(f"{location}: invalid frozen Stage 4 model")
        models[name] = model
    selected = models[selected_names[0]]
    locked = read_json(reference / "models" / selected_names[0] / "validation.json")
    selected = dict(selected, validation=locked["metrics"])
    if (
        selected["train_keys"] != [source["key"] for _, source in baseline["train"]]
        or selected["columns"] != columns_for(baseline["val"][1]["columns"], BASE_GROUPS)
        or selected["validation_protocol"] != validation.protocol["protocol_hash"]
    ):
        raise ValueError("Stage 4 selected model does not match the frozen feature sources")
    scripts = {
        path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob("stage5*.py"))
    }

    def fingerprint(implementations):
        return digest(
            [
                config,
                stage4,
                inputs,
                info["libraries"],
                device,
                args.smoke_test,
                list(implementations.values()),
                file_hash(MODELS),
                file_hash(ROOT / "configs/stage5_optional_4b.json"),
                [r["key"] for _, r in baseline["train"]],
            ]
        )

    run_key = fingerprint(scripts)
    frozen = out / "provenance.json"
    if frozen.exists():
        meta = read_json(frozen)
        if meta.get("implementation_key", meta["run_key"]) != run_key:
            previous = scripts.copy()
            previous.pop("stage5_feature_worker.py")
            previous["stage5.py"] = PRE_WORKER_ORCHESTRATION
            if "implementation_key" in meta or fingerprint(previous) != meta["run_key"]:
                raise RuntimeError("Stage 5 provenance changed. Use a new run-id.")
            # Only the native process boundary changed. Preserve the existing batch keys.
            meta["implementation_key"] = run_key
            atomic_json(frozen, meta)
            logger.info("Preserved artifact keys for the isolated Parquet worker migration")
        run_key = meta["run_key"]
    else:
        meta = {
            "run_key": run_key,
            "git_commit": git_output("rev-parse", "HEAD"),
            "git_dirty": bool(git_output("status", "--short")),
            "source_hashes": inputs,
            "environment": info,
            "smoke": args.smoke_test,
            "stage4_models": models,
            "model_manifest": read_json(MODELS),
            "stage4_reference": str(reference),
            "run_command": "uv run --no-sync python " + " ".join(sys.orig_argv[1:]),
        }
        atomic_json(frozen, meta)
    logger.info("Frozen Stage 4 selections and row manifests verified")
    cache = out / "mock_cache" if args.smoke_test else ROOT / "artifacts/stage5"
    cache.mkdir(parents=True, exist_ok=True)
    with run_lock(cache / "cache.lock"):
        arrays, text = representations(
            out / "text", cache, slices, device, budget, smoke=args.smoke_test
        )
    if args.prepare_embeddings:
        return
    standalone(out, dev, arrays, text, run_key, args.smoke_test, cohorts["dev_ivan_500"])
    representations_key = read_json(out / "text/complete.json")["key"]
    required = args.experiment == "all" and not args.smoke_test

    def build_sources(mode, vectors, key):

        def overlay(base, name):
            path = out / "semantic_features" / mode / name / base[1]["mode"]
            slice_file = (
                reference
                / "input_slices"
                / (MAIN if name == "development" else name)
                / "slice.json"
            )
            return build_features(
                path, base, slice_file, vectors, name, [run_key, key, mode], budget, logger
            )

        return {
            "train": [
                overlay(base, day) for base, day in zip(baseline["train"], cutoffs, strict=True)
            ],
            "val": overlay(baseline["val"], val_cutoff),
            "refit": overlay(baseline["refit"], val_cutoff) if mode == "main" else None,
            "development": overlay(baseline["development"], "development"),
        }

    sources = {
        mode: build_sources(mode, out / "text/representations.npz", representations_key)
        for mode in (("main", "shuffled") if required else ("main",))
    }
    atomic_json(
        out / "stage5_feature_schema.json",
        {
            "base": selected["columns"],
            "groups": GROUPS,
            "all_semantic": FEATURES,
            "protocol": [*cutoffs, val_cutoff, dev.cutoff],
            "representation_key": representations_key,
            "fixed_train_rows": [r["rows"] for _, r in baseline["train"]],
            "fixed_train_keys": [r["key"] for _, r in baseline["train"]],
        },
    )
    if args.prepare_features:
        return
    fit = Experiment(
        out,
        logger,
        config,
        stage4,
        sources,
        baseline["val"],
        validation,
        "GPU" if device == "cuda" else "CPU",
        budget,
        {k: meta[k] for k in ("run_key", "git_commit", "git_dirty", "run_command")},
    )
    optional = "skipped: use --embedding-4b to enable the comparison"
    try:
        frozen_choices = fit.run(args, selected)
        if args.embedding_4b:
            try:
                # Leave time for the mandatory development artifacts after the optional fit.
                if budget() < 45 * 60:
                    raise TimeoutError("Insufficient time remaining for the optional 4B experiment")
                spec = read_json(ROOT / "configs/stage5_optional_4b.json")
                if not cache_status(spec) and shutil.disk_usage(out).free < 12 * 2**30:
                    raise RuntimeError("Insufficient disk space for optional 4B model")
                manifest = read_json(out / "text/stage5_embedding_manifest.json")
                with run_lock(cache / "cache.lock"):
                    _, key = alternate_embeddings(
                        out / "optional_4b", cache, manifest, device, budget, spec
                    )
                sources["4b"] = build_sources("4b", out / "optional_4b/representations.npz", key)
                fit.fit("E30-4b", selected["model"], groups=EXPERIMENTS["E30"])
                optional = "completed: E30-4b"
            except Exception as exc:
                sources.pop("4b", None)
                optional = f"failed: {exc}"
                logger.exception("Optional 4B comparison failed")
                atomic_json(
                    out / "optional_4b_status.json", {"status": "failed", "error": str(exc)}
                )
    finally:
        fit.progress.close()
    atomic_json(
        out / "stage5_best_configs.json",
        dict(
            frozen_choices,
            runs=fit.fit_records,
            resumed=fit.skipped,
            optional_4b=optional,
        ),
    )
    analyze(
        out,
        args,
        dev,
        cohorts,
        arrays,
        text,
        sources,
        baseline,
        reference,
        selected_names,
        fit.fit_records,
        stage4,
        config,
        budget,
        logger,
    )
    render(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["all", *EXPERIMENTS], default="all")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--run-id", default="stage5-reference")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage5.json")
    parser.add_argument("--runtime-hours", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--embedding-4b", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    for flag in ("checks", "smoke-test", "prepare-embeddings", "prepare-features", "report-only"):
        actions.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    if args.embedding_4b and (args.smoke_test or args.experiment != "all"):
        parser.error("--embedding-4b requires the full reference protocol")
    default = "stage5-smoke" if args.smoke_test else "stage5-checks" if args.checks else args.run_id
    out = STAGE5 / safe_id(default if args.run_id == "stage5-reference" else args.run_id)
    if args.runtime_hours is not None and args.runtime_hours <= 0:
        parser.error("--runtime-hours must be positive")
    out.mkdir(parents=True, exist_ok=True)
    phase = next(
        (
            name
            for name in (
                "checks",
                "smoke_test",
                "prepare_embeddings",
                "prepare_features",
                "report_only",
            )
            if getattr(args, name)
        ),
        args.experiment,
    )
    with run_lock(out / "run.lock"):
        if (out / "provenance.json").exists() and not (
            args.resume or args.report_only or args.checks
        ):
            parser.error("Use --resume to reopen this run.")
        logger = configure_log(out / "logs")
        atomic_json(out / "status.json", {"status": "running", "mode": phase})
        try:
            execute(args, out, logger)
        except (KeyboardInterrupt, TimeoutError, subprocess.TimeoutExpired) as exc:
            atomic_json(out / "status.json", {"status": "interrupted", "error": str(exc)})
            logger.warning("Interrupted. Resume with --resume.")
            return 2
        except Exception as exc:
            atomic_json(out / "status.json", {"status": "failed", "error": str(exc)})
            logger.exception("Stage 5 failed")
            return 1
        atomic_json(out / "status.json", {"status": "complete", "mode": phase})
    return 0


def supervise_windows():
    if os.name != "nt" or os.environ.get("FAR_TRANS_STAGE5_CHILD") == "1":
        return main()
    environment = {**os.environ, "FAR_TRANS_STAGE5_CHILD": "1"}
    environment.setdefault("PYTHONHASHSEED", "0")
    environment.setdefault("PYTHONMALLOC", "malloc")
    command = [sys.executable, "-X", "faulthandler", "-m", "src.stage5", *sys.argv[1:]]
    for attempt in range(3):
        status = subprocess.run(command, env=environment, check=False).returncode
        if (status & 0xFFFFFFFF) not in (
            3,
            1114,
            0x40000015,
            0xC0000005,
            0xC0000374,
            0xC0000409,
        ) or attempt == 2:
            return status
        print("Stage 5: native Windows exception; resuming from checkpoints.", file=sys.stderr)
        if "--resume" not in command:
            command.append("--resume")
    return 1


if __name__ == "__main__":
    sys.exit(supervise_windows())
