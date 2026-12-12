"""Prepare frozen splits and run the original FAR-Trans baselines."""

import argparse
import csv
import json
import os
import subprocess
import sys
import traceback
import warnings
from datetime import UTC, datetime
from math import isclose
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from .stage0_data import (
    REPO,
    ROOT,
    STARTER,
    TEACHER_LLM,
    dataset_dir,
    digest,
    file_hash,
    load_frozen,
    load_module,
    load_split,
    read_json,
    source_hashes,
    starter,
)
from .stage0_eval import evaluate

CONFIG = ROOT / "configs/stage0.json"
SPLITS = ROOT / "artifacts/splits"
METHODS = {
    "popularity": "B01_popularity",
    "cbf": "B02_cbf",
    "latest_buy": "B03_latest_buy",
    "latest_buy_or_sell": "B04_latest_buy_or_sell",
    "one_hot": "control_one_hot",
    "original_text_cbf": "control_original_text_tfidf",
}


def original_protocol(cutoff, end, users, assets, hashes):
    return {
        "teaching_defaults_not_official_grading_protocol": True,
        "cutoff": cutoff,
        "end_exclusive": end,
        "users": users,
        "cohort_selection": "warm",
        "eligible_assets": sorted(assets),
        "exclude_seen": False,
        "candidate_count": 50,
        "k": 10,
        "empty_truth_policy": "zero in primary mean; nonempty mean also reported",
        "initial_positions": "excluded",
        "duplicate_policy": "exact full rows only",
        "profile_use": "display only in classical baselines",
        "asset_feature_fields": [
            "assetCategory",
            "assetSubCategory",
            "sector",
            "industry",
            "marketID",
        ],
        "source_sha256": hashes,
    }


def freeze(config, data, hashes):
    assets, profiles, history, truth, end, _, _ = data
    for pid, spec in config["protocols"].items():
        users = starter.select_users(profiles, history, "warm", spec["size"], None)
        if len(users) != spec["size"]:
            raise ValueError(f"{pid}: insufficient warm users")
        original = original_protocol(config["cutoff"], end, users, assets, hashes)
        for key, value in (
            ("users_sha256", digest(users)),
            ("starter_protocol_hash", digest(original)),
        ):
            if key in spec and value != spec[key]:
                raise ValueError(f"{pid}: recovered {key} {value} differs from source {spec[key]}")
        labels = {uid: sorted(truth.get(uid, ())) for uid in users}
        protocol = dict(
            original,
            protocol_id=pid,
            protocol_source=spec["source"],
            selection_seed=42,
            sampling="first N warm profiles ordered by (SHA256('42:' + customerID), customerID)",
            eligibility="asset metadata before cutoff and positive close price before cutoff",
            horizon_days=config["horizon_days"],
            label_interval="[cutoff, end_exclusive)",
            repeat_allowed=True,
            users_count=len(users),
            active_users=sum(map(bool, labels.values())),
            eligible_assets_count=len(assets),
            users_sha256=digest(users),
            ground_truth_sha256=digest(labels),
            starter_protocol_hash=digest(original),
            verified_reference={
                key: spec[key] for key in ("users_sha256", "starter_protocol_hash") if key in spec
            },
        )
        protocol["protocol_hash"] = digest(protocol)
        out = SPLITS / pid
        out.mkdir(parents=True, exist_ok=True)
        if (out / "protocol.json").exists() and read_json(out / "protocol.json") != protocol:
            raise ValueError(f"Refusing to overwrite a different frozen protocol: {out}")
        starter.json_file(out / "protocol.json", protocol)
        starter.json_file(out / "ground_truth.json", labels)
        (out / "users.txt").write_text("\n".join(users) + "\n", encoding="utf-8")
        print(pid, len(users), protocol["active_users"], len(assets), protocol["protocol_hash"])
    cohorts = {
        pid: read_json(SPLITS / pid / "protocol.json")["users"] for pid in config["protocols"]
    }
    overlap = [
        {
            "left": p,
            "right": q,
            "intersection": len(set(left) & set(right)),
            "left_is_prefix": left == right[: len(left)],
        }
        for p, left in cohorts.items()
        for q, right in cohorts.items()
    ]
    import pandas as pd

    pd.DataFrame(overlap).to_csv(SPLITS / "overlap.csv", index=False)


def generate_classical(protocol, assets, history, events, pool_hash, data_path, output, replay):
    start = perf_counter()
    users = protocol["users"]
    if not replay:
        command = [
            sys.executable,
            "-B",
            str(STARTER),
            "run",
            "--data-dir",
            str(data_path),
            "--output-dir",
            str(output),
            "--cutoff",
            protocol["cutoff"],
            "--horizon-days",
            str(protocol["horizon_days"]),
            "--max-users",
            str(len(users)),
            "--candidate-count",
            "100",
        ]
        child_env = dict(os.environ)
        child_env.setdefault("PYTHONHASHSEED", "0")
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, encoding="utf-8", env=child_env
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(".log").write_text(result.stdout + result.stderr, encoding="utf-8")
        result.check_returncode()
    runtime = None if replay else perf_counter() - start
    start = perf_counter()
    observed = read_json(output / "protocol.json")
    candidate_count = observed["candidate_count"]
    original = original_protocol(
        protocol["cutoff"], protocol["end_exclusive"], users, assets, protocol["source_sha256"]
    )
    original["candidate_count"] = candidate_count
    if observed != dict(original, protocol_hash=digest(original)):
        raise ValueError(f"Original outputs do not match {protocol['protocol_id']}")
    with (output / "contexts.jsonl").open(encoding="utf-8") as file:
        contexts = {row["user_id"]: row for row in map(json.loads, file)}
    if list(contexts) != users:
        raise ValueError("Starter contexts do not match the ordered evaluation cohort")
    predictions = {}
    with (output / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            ranking = predictions.setdefault(row["method"], {}).setdefault(row["user_id"], [])
            if int(row["rank"]) != len(ranking) + 1:
                raise ValueError("Invalid rank sequence in starter predictions")
            ranking.append(row["ISIN"])
    candidate50 = [
        (uid, [item["id"] for item in contexts[uid]["candidate_assets"][:50]]) for uid in users
    ]
    if pool_hash and digest(candidate50) != pool_hash:
        warnings.warn(
            f"Ivan ordered CBF top-50 hash differs: {digest(candidate50)} (reference {pool_hash})",
            stacklevel=2,
        )
    pop = starter.popularity_scores(history, assets)
    recent_long = starter.recency_rankings(contexts, pop, events, k=min(100, len(assets)))
    popular = starter.order(pop)[:100]
    pools = {
        "popularity": dict.fromkeys(users, popular),
        "cbf": {uid: [item["id"] for item in contexts[uid]["candidate_assets"]] for uid in users},
        **{
            method: {uid: recent_long[uid][method] for uid in users}
            for method in ("latest_buy", "latest_buy_or_sell")
        },
    }
    diagnostics = perf_counter() - start
    for method, candidates in pools.items():
        rankings = predictions[method]
        if any(candidates[uid][:10] != rankings[uid] for uid in users):
            raise ValueError("Deeper candidate retrieval changed the original top 10")
        yield method, rankings, candidates, 0.0, runtime, diagnostics


def generate_controls(users, assets, history):
    # Load original portable functions without invoking the colleagues' MPS entry points.
    prior = sys.path.copy()
    sys.path.insert(0, str(TEACHER_LLM))
    try:
        hw3 = load_module("far_trans_vladislav_hw3", REPO / "Vladislav/session3/run_experiments.py")
    finally:
        sys.path[:] = prior
    hw2 = hw3.hw2
    ids = sorted(assets)
    pop = starter.popularity_scores(history, assets)
    start = perf_counter()
    rows = [hw2.feature_values(assets[i]) for i in ids]
    unique = list(dict.fromkeys(rows))
    index = {row: i for i, row in enumerate(unique)}
    asset_rows = [index[row] for row in rows]
    asset_index = dict(zip(ids, asset_rows, strict=True))
    history_indices = [[asset_index[i] for i in sorted(history[uid])] for uid in users]
    vectors = hw2.one_hot_matrix(unique)
    prep = perf_counter() - start
    start = perf_counter()
    scores = hw2.centroid_scores(vectors, history_indices)[:, asset_rows]
    ranking = {uid: hw2.top10(ids, row, pop) for uid, row in zip(users, scores, strict=True)}
    yield "one_hot", ranking, None, prep, perf_counter() - start, 0.0
    start = perf_counter()
    original = hw3.teacher.tfidf({i: hw3.teacher.source_text(assets[i]) for i in ids})
    prep = perf_counter() - start
    start = perf_counter()
    ranking, _ = hw3.reference_control(
        SimpleNamespace(assets=assets, history=history, popularity=pop), users, original
    )
    yield "original_text_cbf", ranking, None, prep, perf_counter() - start, 0.0


def git_output(*args):
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args], text=True, encoding="utf-8", errors="replace"
    ).strip()


def run_baselines(config, data, hashes, selected, batch, data_path, load_time, replay):
    assets, _, history, truth, _, excluded, events = data
    run_root = ROOT / "experiments/stage0" / batch
    if Path(batch).name != batch or run_root.resolve().parent != run_root.parent:
        raise ValueError("Run ID must be a single path component")
    git_state = {
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status_porcelain": git_output("status", "--porcelain"),
    }
    run_root.mkdir(parents=True, exist_ok=False)
    command = subprocess.list2cmdline(["uv", "run", "python", "-m", "src.stage0", *sys.argv[1:]])
    rows = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            protocols = {pid: load_frozen(SPLITS / pid, data, hashes) for pid in selected}
            prepared = {}
            source_outputs = {}
            for pid in selected:
                protocol = protocols[pid]
                captured.clear()
                output = replay.get(pid) or run_root / "starter_outputs" / pid
                source_outputs[pid] = output
                classical = list(
                    generate_classical(
                        protocol,
                        assets,
                        history,
                        events,
                        config["protocols"][pid].get("candidate_pools_sha256"),
                        data_path,
                        output,
                        pid in replay,
                    )
                )
                prepared[pid] = [(classical, [str(item.message) for item in captured])]
            main_id = config["main_protocol"]
            if main_id in selected:
                captured.clear()
                controls = list(generate_controls(protocols[main_id]["users"], assets, history))
                prepared[main_id].append((controls, [str(item.message) for item in captured]))

            import pandas as pd

            for pid, protocol in protocols.items():
                users = protocol["users"]
                starter_metrics = read_json(source_outputs[pid] / "metrics.json")["methods"]
                for generator, run_warnings in prepared[pid]:
                    for method, predictions, pools, prep, elapsed, diagnostic in generator:
                        classical = method in tuple(METHODS)[:4]
                        status = (
                            "re_evaluated_starter_output"
                            if classical and pid in replay
                            else "fresh_run"
                        )
                        started = perf_counter()
                        per_user, metrics = evaluate(
                            predictions, users, assets, history, truth, pools
                        )
                        if classical:
                            for key in ("ndcg_at_10", "ndcg_at_10_nonempty"):
                                value, expected = metrics[key], starter_metrics[method][key]
                                if value != expected and (
                                    value is None
                                    or expected is None
                                    or not isclose(value, expected, abs_tol=1e-14)
                                ):
                                    raise ValueError(f"{pid}/{method}: {key} differs from starter")
                        out = run_root / METHODS[method] / pid
                        out.mkdir(parents=True, exist_ok=False)
                        pd.DataFrame(
                            [
                                (u, r, i)
                                for u, ids in predictions.items()
                                for r, i in enumerate(ids, 1)
                            ],
                            columns=["user_id", "rank", "ISIN"],
                        ).to_parquet(out / "predictions.parquet", index=False)
                        per_user.to_parquet(out / "per_user_metrics.parquet", index=False)
                        starter.json_file(out / "protocol.json", protocol)
                        starter.json_file(out / "metrics.json", metrics)
                        metadata = dict(
                            git_state,
                            experiment_id=METHODS[method],
                            run_id=batch,
                            model_name=method,
                            dataset_version=digest(hashes),
                            source_sha256=hashes,
                            starter_source_sha256=file_hash(STARTER),
                            protocol_id=pid,
                            protocol_hash=protocol["protocol_hash"],
                            cutoff=protocol["cutoff"],
                            horizon_days=protocol["horizon_days"],
                            evaluation_users_file="protocol.json#users",
                            seed=42,
                            run_command=command,
                            data_dir=str(data_path),
                            excluded_rows=excluded,
                            status=status,
                            hyperparameters={
                                "top_k": 10,
                                "candidate_count": 50,
                                "exclude_seen": False,
                            },
                            preprocessing_seconds=None if classical else prep,
                            shared_data_loading_seconds=load_time,
                            training_seconds=0,
                            recommendation_generation_seconds=None if classical else elapsed,
                            shared_starter_cli_seconds=elapsed if classical else None,
                            starter_output_dir=str(source_outputs[pid]) if classical else None,
                            generation_timing_scope=(
                                "shared starter CLI end-to-end including I/O"
                                if classical
                                else method
                            ),
                            python_hash_seed=(
                                os.environ.get("PYTHONHASHSEED", "0")
                                if classical and pid not in replay
                                else None
                            ),
                            candidate_diagnostics_seconds=diagnostic,
                            diagnostic_candidate_pool_size=min(map(len, pools.values()))
                            if pools
                            else 10,
                            evaluation_and_artifact_seconds=perf_counter() - started,
                            warnings=run_warnings,
                            errors=[],
                        )
                        starter.json_file(out / "config.json", metadata)
                        (out / "run.log").write_text(
                            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                        )
                        rows.append(
                            dict(
                                method=method,
                                protocol=pid,
                                run_id=batch,
                                status=status,
                                runtime_seconds=elapsed,
                                artifact_dir=out.relative_to(ROOT).as_posix(),
                                **metrics,
                            )
                        )
                        print(pid, method, f"{metrics['ndcg_at_10']:.8f}", flush=True)
        except Exception:
            (run_root / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
    results = ROOT / "results"
    pd.DataFrame(rows).to_csv(run_root / "experiment_results.csv", index=False)
    for filename, records in (
        ("baseline_results.csv", [r for r in rows if r["method"] in tuple(METHODS)[:4]]),
        ("experiment_results.csv", rows),
    ):
        target = results / filename
        frame = pd.DataFrame(records)
        if target.exists():
            frame = pd.concat([pd.read_csv(target), frame], ignore_index=True)
        frame.to_csv(target, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "baselines", "eda"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--protocol")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--starter-output",
        action="append",
        default=[],
        metavar="PROTOCOL=DIR",
        help="Re-evaluate an existing original starter CLI output",
    )
    args = parser.parse_args()
    config = read_json(args.config)
    if args.protocol and args.protocol not in config["protocols"]:
        parser.error(f"unknown protocol {args.protocol!r}")
    replay = {}
    for entry in args.starter_output:
        pid, separator, directory = entry.partition("=")
        if not separator or not directory or pid not in config["protocols"] or pid in replay:
            parser.error(f"invalid or repeated --starter-output {entry!r}")
        replay[pid] = (ROOT / directory).resolve()
    path = dataset_dir(args.data_dir)
    start = perf_counter()
    data = load_split(
        path, config["cutoff"], config["horizon_days"], with_events=args.command == "baselines"
    )
    hashes = source_hashes(path)
    if args.command == "prepare":
        freeze(config, data, hashes)
    elif args.command == "baselines":
        batch = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        run_baselines(
            config,
            data,
            hashes,
            [args.protocol] if args.protocol else config["protocols"],
            batch,
            path,
            perf_counter() - start,
            replay,
        )
    else:
        from .stage0_eda import run_eda

        protocol = load_frozen(SPLITS / config["main_protocol"], data, hashes)
        run_eda(path, data, protocol, config["future_slices"])


if __name__ == "__main__":
    main()
