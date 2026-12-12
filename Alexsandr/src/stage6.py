"""One-command Stage 6 research runner for the preserved FAR-Trans splits."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import psutil

from .stage0 import git_output
from .stage0_data import ROOT, digest, file_hash, read_json
from .stage1 import MAIN
from .stage1_analysis import user_groups
from .stage1_features import Features
from .stage2 import atomic_json
from .stage4 import run_lock
from .stage4_ranker import configure_log, safe_id
from .stage4_store import atomic
from .stage5 import frozen_slice
from .stage5_models import cache_status
from .stage6_analysis import (
    Results,
    cases,
    compare,
    controls,
    coverage,
    evaluate,
    order_diagnostics,
    publish,
    retrieval_subgroups,
    verification,
)
from .stage6_core import ALPHAS, LIST_TASK, TASK, Cache, Pool, PromptData, write_records
from .stage6_data import STAGE4, freeze, prepare, subset
from .stage6_inference import fuse_listwise, listwise, model, point_ranks, pointwise
from .stage6_replication import replicate
from .stage6_worker import ModelWorker, NativeWorkerExit


class BudgetExhausted(RuntimeError):
    pass


def resume_request(previous, current):
    if previous == current:
        return True
    # This release changes candidate checkpoint I/O and how equivalent padded tensors
    # are constructed. It keeps the original inference cache protocol and inputs.
    old_code = previous["code"]
    return (
        digest(old_code)
        in (
            "70819737eca1d7f4518b8812f73993c69b8adbb0705073ed5b5f756d840554c4",
            "f522c616a72cb4f80dbc8bdc351979d83ae28e11ffc4b8494e16e6a8521f2ce4",
            "e98af08ac9476e255204ac3a1a4c34f2fd3fef9809b1ddfb98a0c7164b610a09",
            "d2f53e2b3fe58bdd33b314bce54d8c7f03bee08c66cec53d260dc7c854815600",
            "0b38cbe322a14d3a4c99b6004045696421c491f1f1e51c8f7f84a465176cb8f3",
            "92b85f5d5d0a44d03908c4ebc25a2e8e3465ce614203a589d2d536d49412c711",
        )
        and previous | {"code": current["code"]} == current
        and all(
            current["code"].get(name) == sha
            for name, sha in old_code.items()
            if name
            not in (
                "stage6.py",
                "stage6_core.py",
                "stage6_data.py",
                "stage6_inference.py",
                "stage6_models.py",
                "stage6_replication.py",
            )
        )
    )


def csv(out, name, rows):
    atomic(out / f"{name}.csv", lambda p: pd.DataFrame(rows).to_csv(p, index=False))


def prefix(pools, k, users=None):
    return {uid: pools[uid].prefix(k) for uid in (pools if users is None else users)}


def list_ranks(records):
    return {uid: output["ranking"] for uid, output in records.items()}


def quality(data, pool, ranks):
    return evaluate(data, ranks, pool)[1]["ndcg_at_10"]


def runtime_summary(records, point=False):
    if point:
        entries = [r for by_item in records.values() for r in by_item.values()]
        calls = entries
        invalid = sum("failure" in r for r in entries)
        repaired = 0
    else:
        entries = list(records.values())
        calls = [a for r in entries for a in r["attempts"]]
        invalid = sum(r["fallback"] for r in entries)
        repaired = sum(r["repaired"] for r in entries)
    times = [r.get("seconds", 0) for r in calls]
    seconds = float(sum(times))
    return {
        "entries": len(entries),
        "calls": len(calls),
        "inference_seconds": seconds,
        "throughput": len(entries) / seconds if seconds else None,
        "fallback": invalid,
        "repaired": repaired,
        "retries": sum(r.get("retries", 0) for r in entries),
        "input_tokens": sum(r.get("input_tokens", 0) for r in calls),
        "generated_tokens": sum(r.get("output_tokens", 0) for r in calls),
        "tokenization_seconds": sum(r.get("tokenization_seconds", 0) for r in calls),
        "parsing_seconds": sum(r.get("parsing_seconds", 0) for r in calls),
        "median_seconds": float(np.median(times)),
        "p95_seconds": float(np.percentile(times, 95)),
        "p99_seconds": float(np.percentile(times, 99)),
        "fallback_rate": invalid / len(entries),
    }


def environment(out, args, settings, specs, log):
    from importlib.metadata import version

    with ModelWorker() as worker:
        hardware = worker.call("probe", args.device)
    args.device = hardware["device"]
    cached = {key: cache_status(spec) for key, spec in specs.items() if "revision" in spec}
    disk = shutil.disk_usage(out).free
    ram = psutil.virtual_memory().available
    info = {
        **hardware,
        "available_ram": ram,
        "disk_bytes": disk,
        "cached": cached,
        "libraries": {
            p: version(p)
            for p in ("torch", "transformers", "huggingface-hub", "catboost", "pandas", "pyarrow")
        },
        "config": settings,
        "model_manifest": specs,
    }
    atomic_json(out / "environment.json", info)
    log.info("Environment %s", info)
    if not args.checks and not args.smoke_test:
        from huggingface_hub.constants import HF_HUB_CACHE

        location = Path(HF_HUB_CACHE).resolve()
        while not location.exists():
            location = location.parent
        needed = sum(specs[key]["size_gb"] for key, exists in cached.items() if not exists)
        if shutil.disk_usage(location).free < (needed + 1) * 10**9 or disk < 2 * 10**9:
            raise RuntimeError("Insufficient Hugging Face cache or result disk space")
    return cached


def resume_selection(out, settings, specs, data, manifest, results):
    val, _, pools, _, _, _, provenance = data
    target = out / "selection_provenance.json"
    if not target.is_file():
        return None
    selection = read_json(target)
    expected = {
        "models": {name: specs[name] for name in ("E31", "E33")},
        "source": "S2",
        "validation_cutoff": val.cutoff,
        "validation_users": len(val.users),
        "validation_users_hash": digest(val.users),
        "validation_candidate_hashes": manifest["validation"],
        "inputs": provenance,
        "seed": settings["seed"],
        "max_retries": settings["max_retries"],
        "prompt_hash": digest([TASK, LIST_TASK]),
    }
    if any(selection.get(key) != value for key, value in expected.items()):
        raise ValueError("Frozen April selection does not match the current run")

    metrics = []
    for name, field in (("E33", "point_budget"), ("E31", "list_budget"), ("E34", "fusion_budget")):
        record = read_json(out / "validation" / f"{name}.json")
        predictions = record["predictions"]
        budget = selection[field]
        if (
            set(predictions) != set(val.users)
            or record["metrics"]["users"] != len(val.users)
            or any(
                len(predictions[u]) != budget or set(predictions[u]) != set(pools["S2"][u][:budget])
                for u in val.users
            )
        ):
            raise ValueError(f"{name}: saved validation predictions do not match frozen candidates")
        metrics.append(
            dict(phase="validation", method=name, experiment_id=name, **record["metrics"])
        )
    results.metrics.extend(metrics)
    return selection


def schedule(out, args, settings, specs, log, check_time, data, manifest):
    val, dev, val_sources, dev_sources, cohorts, encoder_scores, input_provenance = data
    vp, dp = PromptData(val), PromptData(dev)
    pilot = subset(val, val.users[: settings["pilot_users"]])
    val100, dev100 = val_sources["S2"], dev_sources["S2"]
    retries = settings["max_retries"]
    results = Results(out)
    cache = Cache(out / "inference.sqlite3")
    benchmark_path = out / "benchmark.json"
    benchmark = read_json(benchmark_path) if benchmark_path.exists() else {}
    candidate_rows = coverage(val, val_sources) + coverage(dev, dev_sources)
    csv(out, "candidate_diagnostics", candidate_rows)

    def point(engine, prompts, pools, history="H2", info="I2"):
        return pointwise(
            cache,
            engine,
            prompts,
            pools,
            history,
            info,
            settings["pointwise_batch"],
            check_time,
            retries,
        )

    def listing(engine, prompts, pools, history="H2", info="I2", **kwargs):
        return listwise(cache, engine, prompts, pools, history, info, check_time, retries, **kwargs)

    try:
        selection = None
        if args.experiment in ("all", "E34") and not args.smoke_test:
            selection = resume_selection(out, settings, specs, data, manifest, results)
        if selection is None:
            # Probe both backends with real data before undertaking a full validation sweep.
            with model(specs["E33"], args, settings, log) as engine:
                probe = point(engine, vp, prefix(val100, 20, pilot.users[:3]))
                benchmark["E33"] = runtime_summary(probe, point=True)
                benchmark["E33"].update(engine.timing, model=engine.identity)
                if engine.device == "cuda":
                    benchmark["E33"]["peak_vram_bytes"] = engine.torch.cuda.max_memory_allocated()
            with model(specs["E31"], args, settings, log) as engine:
                probe = listing(engine, vp, prefix(val100, 20, pilot.users[:3]))
                benchmark["E31"] = runtime_summary(probe)
                benchmark["E31"].update(engine.timing, model=engine.identity)
                if engine.device == "cuda":
                    benchmark["E31"]["peak_vram_bytes"] = engine.torch.cuda.max_memory_allocated()
            if not benchmark["E33"]["throughput"] or not benchmark["E31"]["throughput"]:
                raise RuntimeError(
                    "Mandatory real model preflight did not produce inference timings"
                )
            if benchmark["E33"]["fallback_rate"] == 1:
                raise RuntimeError("Mandatory reranker preflight returned no finite scores")
            estimate = (
                50 * (len(val.users) + len(dev.users)) / benchmark["E33"]["throughput"]
                + (
                    len(val.users)
                    + len(dev.users)
                    + 3 * len(pilot.users)
                    + 8 * settings["diagnostic_users"]
                )
                / benchmark["E31"]["throughput"]
            )
            benchmark["projected_seconds"] = estimate
            if benchmark_path.exists():
                benchmark = read_json(benchmark_path)
                estimate = benchmark["projected_seconds"]
            else:
                atomic_json(benchmark_path, benchmark)
            log.info(
                "Measured preflight projects %.2f inference hours (before checkpoints and analysis)",
                estimate / 3600,
            )
            if args.smoke_test:
                atomic_json(out / "smoke_model_outputs.json", probe)
                return
            if getattr(args, "resume_check", False):
                log.info(
                    "Reference startup verified: %s validation users, %s development users, "
                    "%s inference cache hits and %s misses",
                    len(val.users),
                    len(dev.users),
                    cache.hits,
                    cache.misses,
                )
                return
            if args.experiment in ("E31", "E33"):
                chosen = args.experiment
                k = 20 if chosen == "E31" else 50
                with model(specs[chosen], args, settings, log) as engine:
                    request = prefix(val100, k, pilot.users)
                    if chosen == "E31":
                        raw = listing(engine, vp, request)
                        ranks = list_ranks(raw)
                    else:
                        raw = point(engine, vp, request)
                        ranks = point_ranks(request, raw)
                    results.add(pilot, chosen, ranks, request, "pilot")
                return

            compact_plan = estimate > settings["max_total_hours"] * 3600 * 0.85
            point_max = 20 if compact_plan else 50
            pilot_rows = []
            with model(specs["E33"], args, settings, log) as engine:
                pilot_pool = prefix(val100, 20, pilot.users)
                histories = ("H2",) if compact_plan else ("H2", "H1", "H3")
                for h in histories:
                    outputs = point(engine, vp, pilot_pool, h)
                    pilot_rows.append(
                        {
                            "method": "E33",
                            "k": 20,
                            "history": h,
                            "ndcg_at_10": quality(
                                pilot, pilot_pool, point_ranks(pilot_pool, outputs)
                            ),
                        }
                    )
                ph = max(pilot_rows, key=lambda row: row["ndcg_at_10"])["history"]
                val_points = point(engine, vp, prefix(val100, point_max), ph)
            grid = []
            for k in (20, 50) if point_max == 50 else (20,):
                vpools = prefix(val100, k)
                for method in ("minmax", "rank", "rrf"):
                    for alpha in ALPHAS:
                        grid.append(
                            {
                                "k": k,
                                "fusion_method": method,
                                "alpha": alpha,
                                "label": f"{k}/{method}/{alpha}",
                                "ndcg_at_10": quality(
                                    val, vpools, point_ranks(vpools, val_points, alpha, method)
                                ),
                            }
                        )
            winner = max(grid, key=lambda row: (row["ndcg_at_10"], -row["alpha"], -row["k"]))
            point_k = max(
                (r for r in grid if r["alpha"] == 1), key=lambda row: (row["ndcg_at_10"], -row["k"])
            )["k"]
            with model(specs["E31"], args, settings, log) as engine:
                list_options = (
                    ((20, "H2"),)
                    if compact_plan
                    else ((20, "H2"), (20, "H1"), (20, "H3"), (50, "H2"))
                )
                for k, h in list_options:
                    pool = prefix(val100, k, pilot.users)
                    outputs = listing(engine, vp, pool, h)
                    pilot_rows.append(
                        {
                            "method": "E31",
                            "k": k,
                            "history": h,
                            "ndcg_at_10": quality(pilot, pool, list_ranks(outputs)),
                        }
                    )
                list_choice = max(
                    (r for r in pilot_rows if r["method"] == "E31"),
                    key=lambda row: row["ndcg_at_10"],
                )
                lk, lh = list_choice["k"], list_choice["history"]
                val_list = listing(engine, vp, prefix(val100, lk), lh)
            list_grid = []
            list_val_pool = prefix(val100, lk)
            for method in ("rank", "rrf-5", "rrf-10", "rrf-20", "rrf"):
                for weight in ALPHAS:
                    list_grid.append(
                        {
                            "k": lk,
                            "fusion_method": method,
                            "alpha": weight,
                            "label": f"list/{method}/{weight}",
                            "ndcg_at_10": quality(
                                val,
                                list_val_pool,
                                fuse_listwise(list_val_pool, val_list, weight, method),
                            ),
                        }
                    )
            list_fusion = max(list_grid, key=lambda row: (row["ndcg_at_10"], -row["alpha"]))
            csv(out, "fusion_validation", grid + list_grid)
            csv(out, "validation_pilot", pilot_rows)
            results.add(
                val,
                "E33",
                point_ranks(prefix(val100, point_k), val_points),
                prefix(val100, point_k),
                "validation",
            )
            results.add(val, "E31", list_ranks(val_list), prefix(val100, lk), "validation")
            results.add(
                val,
                "E34",
                point_ranks(
                    prefix(val100, winner["k"]),
                    val_points,
                    winner["alpha"],
                    winner["fusion_method"],
                ),
                prefix(val100, winner["k"]),
                "validation",
            )
            selection = {
                "models": {name: specs[name] for name in ("E31", "E33")},
                "source": "S2",
                "validation_cutoff": val.cutoff,
                "validation_users": len(val.users),
                "validation_users_hash": digest(val.users),
                "pilot_users": len(pilot.users),
                "seed": settings["seed"],
                "validation_candidate_hashes": manifest["validation"],
                "inputs": input_provenance,
                "point_budget": point_k,
                "list_budget": lk,
                "fusion_budget": winner["k"],
                "alpha": winner["alpha"],
                "fusion_method": winner["fusion_method"],
                "point_history": ph,
                "list_history": lh,
                "point_instruction": TASK,
                "list_prompt": LIST_TASK,
                "prompt_hash": digest([TASK, LIST_TASK]),
                "information": "I2",
                "max_retries": retries,
                "compact_plan": compact_plan,
                "fallback": "original order for invalid listwise response or any missing point score",
                "criterion": "April nDCG@10 All; ties prefer smaller alpha and K in fusion",
                "listwise_secondary_fusion": list_fusion,
            }
            target = out / "selection_provenance.json"
            if target.exists() and read_json(target) != selection:
                raise ValueError(
                    "Frozen April selection differs. Use a new run-id for changed settings."
                )
            atomic_json(target, selection)
            for artifact, content in (
                ("selected_models", selection["models"]),
                (
                    "selected_prompts",
                    {
                        "point": TASK,
                        "listwise": LIST_TASK,
                        "point_history": ph,
                        "listwise_history": lh,
                    },
                ),
                ("selected_candidate_sources", {"primary": "S2", "encoder": "S6"}),
                ("selected_candidate_budgets", {"E31": lk, "E33": point_k, "E34": winner["k"]}),
                ("selected_fusion_weights", {"pointwise": winner, "listwise": list_fusion}),
                (
                    "selected_fallback_policy",
                    {"policy": selection["fallback"], "max_retries": retries},
                ),
            ):
                atomic_json(out / f"{artifact}.json", content)
        else:
            log.info("Reusing the completed April validation and frozen selection")
        point_k, lk = selection["point_budget"], selection["list_budget"]
        ph, lh = selection["point_history"], selection["list_history"]
        winner = {
            "k": selection["fusion_budget"],
            "alpha": selection["alpha"],
            "fusion_method": selection["fusion_method"],
        }
        list_fusion = selection["listwise_secondary_fusion"]
        if getattr(args, "resume_check", False):
            probe_pool = prefix(dev100, max(point_k, winner["k"]), dev.users[:3])
            with model(specs["E33"], args, settings, log) as engine:
                probe = point(engine, dp, probe_pool, ph)
            summary = runtime_summary(probe, point=True)
            if summary["fallback"]:
                raise RuntimeError("June E33 resume check encountered invalid scores")
            log.info(
                "Frozen validation verified. June E33 probe: %s usable pairs", summary["entries"]
            )
            return
        if args.experiment == "E34":
            return

        diagnostic = subset(val, val.users[: settings["diagnostic_users"]])
        diagnostic_pool = prefix(val100, 20, diagnostic.users)
        with model(specs["E33"], args, settings, log) as engine:
            diagnostic_points = point(engine, vp, diagnostic_pool, ph)
            dev_points = point(engine, dp, prefix(dev100, max(point_k, winner["k"])), ph)
            transfer = subset(dev, dev.users[: settings["diagnostic_users"]])
            transfer_pool = prefix(dev_sources["S6"], winner["k"], transfer.users)
            transfer_points = point(engine, dp, transfer_pool, ph)
        with model(specs["E31"], args, settings, log) as engine:
            dev_list_pool = prefix(dev100, lk)
            dev_list = listing(engine, dp, dev_list_pool, lh)
            base = listing(engine, vp, diagnostic_pool, lh)
            diagnostics_output = {"correct": base}
            for mode in ("reverse", 42, 123):
                diagnostics_output[str(mode)] = listing(engine, vp, diagnostic_pool, lh, mode=mode)
            ordered = sorted(diagnostic.users, key=lambda uid: (len(val.history.get(uid, {})), uid))
            swapped = dict(zip(ordered, ordered[1:] + ordered[:1], strict=True))
            diagnostics_output["no-history"] = listing(
                engine, vp, diagnostic_pool, lh, owners=dict.fromkeys(diagnostic.users)
            )
            diagnostics_output["swapped"] = listing(engine, vp, diagnostic_pool, lh, owners=swapped)
            for info in ("I1", "I3"):
                diagnostics_output[info] = listing(engine, vp, diagnostic_pool, lh, info)
        diagnostic_rows = []
        for label, outputs in diagnostics_output.items():
            summary = results.add(
                diagnostic, label, list_ranks(outputs), diagnostic_pool, "diagnostics"
            )
            for row in order_diagnostics(base, outputs):
                diagnostic_rows.append(
                    dict(
                        row,
                        experiment=label,
                        ndcg_at_10=summary["ndcg_at_10"],
                        new_recall=summary["new_recall_at_10"],
                        repeat_recall=summary["repeat_recall_at_10"],
                    )
                )
        csv(out, "position_personalization", diagnostic_rows)
        atomic_json(out / "diagnostic_raw_outputs.json", diagnostics_output)
        point_diagnostic = point_ranks(diagnostic_pool, diagnostic_points)
        results.add(
            diagnostic, "pointwise-matched", point_diagnostic, diagnostic_pool, "diagnostics"
        )
        for info in ("I1", "I2", "I3"):
            information_control = controls(diagnostic, vp, diagnostic_pool, lh, info)["R02"]
            results.add(
                diagnostic, f"R02-{info}", information_control, diagnostic_pool, "diagnostics"
            )

        kf, alpha, normalization = winner["k"], winner["alpha"], winner["fusion_method"]
        point_pool, fusion_pool = prefix(dev100, point_k), prefix(dev100, kf)
        e31, e33 = list_ranks(dev_list), point_ranks(point_pool, dev_points)
        e34 = point_ranks(fusion_pool, dev_points, alpha, normalization)
        methods = {
            "E31": (e31, dev_list_pool),
            "E33": (e33, point_pool),
            "E34": (e34, fusion_pool),
            "E33-matched-fusion-pool": (point_ranks(fusion_pool, dev_points), fusion_pool),
            "E34-listwise": (
                fuse_listwise(
                    dev_list_pool, dev_list, list_fusion["alpha"], list_fusion["fusion_method"]
                ),
                dev_list_pool,
            ),
        }
        for name, pool, h in (
            ("list", dev_list_pool, lh),
            ("point", point_pool, ph),
            ("fusion", fusion_pool, ph),
        ):
            for label, ranks in controls(dev, dp, pool, h, "I2").items():
                methods[f"{label}-{name}"] = (ranks, pool)
        encoder_index = {item: i for i, item in enumerate(dev.items)}
        encoder_pool = {
            uid: Pool(
                sorted(pool, key=lambda item: -encoder_scores[j, encoder_index[item]]),
                sorted((encoder_scores[j, encoder_index[item]] for item in pool), reverse=True),
            )
            for j, (uid, pool) in enumerate(fusion_pool.items())
        }
        methods["encoder-fixed"] = (encoder_pool, fusion_pool)
        methods["encoder-plus-ranker-fixed"] = (
            point_ranks(encoder_pool, dev_points, alpha, normalization),
            fusion_pool,
        )
        methods["encoder-native"] = (dev_sources["S6"], dev_sources["S6"])
        methods["classical-native"] = (dev100, dev100)
        results.add(transfer, "encoder-native", transfer_pool, transfer_pool, "transfer")
        results.add(
            transfer,
            "encoder-native-plus-ranker",
            point_ranks(transfer_pool, transfer_points, alpha, normalization),
            transfer_pool,
            "transfer",
        )
        for name, (ranks, pool) in methods.items():
            results.add(dev, name, ranks, pool, "development")
            if name in ("E31", "E33", "E34"):
                for cohort, users in cohorts.items():
                    if cohort != MAIN:
                        results.add(
                            subset(dev, users),
                            name,
                            {u: ranks[u] for u in users},
                            {u: pool[u] for u in users},
                            cohort,
                        )
        frames = {name: results.frames["development", name] for name in methods}
        paired = []
        for control, treatment in (
            ("R00-fusion", "E34"),
            ("R00-list", "E31"),
            ("R00-point", "E33"),
            ("R02-list", "E31"),
            ("R02-point", "E33"),
            ("R02-fusion", "E34"),
            ("E33-matched-fusion-pool", "E34"),
            ("E31", "E34-listwise"),
            ("R00-list", "E34-listwise"),
            ("E31", "E34"),
            ("encoder-fixed", "encoder-plus-ranker-fixed"),
        ):
            intervals = compare(control, treatment, frames[control], frames[treatment], MAIN)
            left_pool, right_pool = methods[control][1], methods[treatment][1]
            matched = all(set(left_pool[u]) == set(right_pool[u]) for u in dev.users)
            paired += [dict(row, matched_candidates=matched) for row in intervals]
        csv(out, "bootstrap", paired)
        subgroup_rows = []
        features = Features(dev.users, dev.items, dev.events, dev.cutoff)
        for group, definitions in user_groups(features).items():
            for label, mask in definitions.items():
                if mask.any():
                    for method in ("R00-fusion", "E31", "E33", "E34"):
                        part = frames[method].iloc[np.flatnonzero(mask)]
                        subgroup_rows.append(
                            {
                                "group": group,
                                "label": label,
                                "method": method,
                                "users": len(part),
                                "relevant": int(part.relevant_count.sum()),
                                "ndcg": part.ndcg_at_10.mean(),
                            }
                        )
        subgroup_rows.extend(retrieval_subgroups(dev, methods, dev100, dev_list))
        csv(out, "subgroups", subgroup_rows)
        atomic_json(
            out / "failure_analysis.json",
            cases(dev, frames, fusion_pool, dev_points, dev_list, e34, dp),
        )
        write_records(out / "development_listwise_outputs.json", dev_list)
        atomic_json(
            out / "personal_verification.json",
            verification(dev, dp, dev_list_pool, dev_list, fusion_pool, dev_points, e34, selection),
        )
        runtime = {
            "E33": runtime_summary(dev_points, True),
            "E31": runtime_summary(dev_list),
            "benchmark": benchmark,
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "corrupt_entries": cache.corrupt,
            "ram_working_set_bytes": psutil.Process().memory_info()._asdict(),
        }
        atomic_json(out / "runtime.json", runtime)
        csv(out, "stage6_results", results.metrics)
        finish(out, args, settings, specs, log, check_time, dev, cache)
    finally:
        cache.close()


def verify_development(out, dev):
    results = pd.read_csv(out / "stage6_results.csv")
    methods = results.loc[results.phase.eq("development")].set_index("method")
    for name in ("E31", "E33", "E34"):
        record = read_json(out / "development" / f"{name}.json")
        if (
            methods.loc[name, "users"] != len(dev.users)
            or record["metrics"]["users"] != len(dev.users)
            or set(record["predictions"]) != set(dev.users)
        ):
            raise ValueError(f"{name}: incomplete development checkpoint")
    for name in (
        "bootstrap.csv",
        "subgroups.csv",
        "runtime.json",
        "personal_verification.json",
        "failure_analysis.json",
        "development_listwise_outputs.json",
        "position_personalization.csv",
        "diagnostic_raw_outputs.json",
    ):
        if not (out / name).is_file():
            raise FileNotFoundError(f"Incomplete development checkpoint: {name}")


def finish(out, args, settings, specs, log, check_time, dev, cache):
    target = out / "replication.json"
    replication = read_json(target) if target.is_file() else {}
    if "metrics" not in replication:
        deadline = perf_counter() + 180

        def replication_time():
            check_time()
            if perf_counter() >= deadline:
                raise BudgetExhausted("Three-minute replication budget reached")

        try:
            replication_time()
            replication = replicate(
                dev, cache, specs["replication"], args, settings, log, replication_time
            )
        except Exception as error:  # noqa: BLE001 - supplementary replication cannot block reports
            log.warning("Replication did not complete: %s", error)
            replication = {"status": "skipped", "reason": str(error)}
        atomic_json(target, replication)
    summary = {k: v for k, v in replication.items() if k != "outputs"}
    atomic(
        out / "stage6_replication_report.md",
        lambda p: p.write_text(
            "# Ограниченная репликация LLMRank\n\n" + str(summary) + "\n", encoding="utf-8"
        ),
    )
    publish(out)
    from .stage6_tracking import update

    update(out)
    atomic_json(out / "status.json", {"status": "complete", "optional": {"E32": specs["E32"]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all", "E31", "E33", "E34"), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--run-id", default="stage6-reference")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage6.json")
    modes = parser.add_mutually_exclusive_group()
    for flag in (
        "checks",
        "smoke-test",
        "offline-smoke",
        "prepare-candidates",
        "report-only",
        "resume-check",
    ):
        modes.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    settings = read_json(args.config)
    specs = read_json(ROOT / "configs/stage6_models.json")
    if not (
        2
        <= settings["diagnostic_users"]
        <= settings["pilot_users"]
        <= settings["validation_users"]
        <= 1000
        and settings["max_total_hours"] > 0
        and settings["pointwise_batch"] > 0
        and 1 <= settings["replication_users"] <= 500
        and 0 <= settings["max_retries"] <= 1
    ):
        parser.error("Invalid experiment budget or cohort sizes")
    out = ROOT / "experiments/stage6" / safe_id(args.run_id)
    out.mkdir(parents=True, exist_ok=True)
    logger = configure_log(out / "logs")
    with run_lock(out / "run.lock"):
        if args.report_only:
            publish(out)
            return 0
        started = perf_counter()

        def check_time():
            if perf_counter() - started >= settings["max_total_hours"] * 3600:
                raise BudgetExhausted("Session time limit reached; resume with the same command")

        try:
            if not (args.prepare_candidates or args.offline_smoke):
                environment(out, args, settings, specs, logger)
            if args.checks:
                return 0
            kind = "smoke" if args.offline_smoke or args.smoke_test else "reference"
            request = {
                "kind": kind,
                "experiment": args.experiment,
                "settings": settings,
                "manifest": specs,
                "code": {
                    p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("stage6*.py"))
                },
            }
            request_path = out / "request.json"
            if request_path.exists():
                previous = read_json(request_path)
                if not args.resume or not resume_request(previous, request):
                    raise ValueError("Use --resume with identical settings or select a new run-id")
                if previous != request:
                    atomic_json(out / "request-before-windows-fix.json", previous)
                    logger.info("Resuming with the Windows checkpoint and padding fixes")
            atomic_json(request_path, request)
            atomic_json(
                out / "provenance.json",
                {
                    "request": request,
                    "command": sys.argv,
                    "git_commit": git_output("rev-parse", "HEAD"),
                    "git_dirty": bool(git_output("status", "--porcelain")),
                },
            )
            if (
                args.resume
                and args.experiment == "all"
                and not (
                    args.prepare_candidates
                    or args.resume_check
                    or args.smoke_test
                    or args.offline_smoke
                )
                and (out / "stage6_results.csv").is_file()
            ):
                dev = frozen_slice(STAGE4, MAIN)
                verify_development(out, dev)
                logger.info("Reusing completed June predictions; finalizing Stage 6")
                cache = Cache(out / "inference.sqlite3")
                try:
                    finish(out, args, settings, specs, logger, check_time, dev, cache)
                finally:
                    cache.close()
                return 0
            smoke = args.offline_smoke or args.smoke_test
            dataset = prepare(out, 3 if smoke else settings["validation_users"], smoke)
            val, dev, val_sources, dev_sources = dataset[:4]
            manifest = {
                "validation": freeze(out / "candidates/validation", val, val_sources),
                "development": freeze(out / "candidates/development", dev, dev_sources),
            }
            atomic_json(out / "candidate_manifest.json", manifest)
            if args.prepare_candidates or args.offline_smoke:
                csv(
                    out,
                    "candidate_diagnostics",
                    coverage(val, val_sources) + coverage(dev, dev_sources),
                )
                return 0
            schedule(out, args, settings, specs, logger, check_time, dataset, manifest)
            return 0
        except BudgetExhausted as error:
            logger.warning("%s", error)
            atomic_json(out / "status.json", {"status": "paused", "reason": str(error)})
            return 3
        except NativeWorkerExit as error:
            logger.warning("%s", error)
            atomic_json(out / "status.json", {"status": "paused", "reason": str(error)})
            return 1114 if os.name == "nt" else 3
        except Exception as error:
            logger.exception("Stage 6 failed")
            atomic_json(out / "status.json", {"status": "failed", "reason": str(error)})
            return 2


def supervise_windows():
    if os.name != "nt" or os.environ.get("FAR_TRANS_STAGE6_CHILD"):
        return main()
    environment = {**os.environ, "FAR_TRANS_STAGE6_CHILD": "1"}
    environment.setdefault("PYTHONHASHSEED", "0")
    environment.setdefault("PYTHONMALLOC", "malloc")
    command = [sys.executable, "-X", "faulthandler", "-m", "src.stage6", *sys.argv[1:]]
    for attempt in range(3):
        status = subprocess.run(command, env=environment, check=False).returncode
        if status & 0xFFFFFFFF not in (1114, 0x40000015, 0xC0000005, 0xC0000374, 0xC0000409):
            return status
        if attempt < 2:
            print("Stage 6: restarting after a native Windows error.", file=sys.stderr)
            if "--resume" not in command:
                command.append("--resume")
    return 2


if __name__ == "__main__":
    sys.exit(supervise_windows())
