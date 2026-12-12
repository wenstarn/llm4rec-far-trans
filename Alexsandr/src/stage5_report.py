"""Research evaluation and reports for completed Stage 5 checkpoints."""

import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostError, CatBoostRanker, Pool

from .stage0_data import ROOT, digest, read_json
from .stage0_eval import from_rank_rows
from .stage1 import MAIN
from .stage1_analysis import bootstrap, user_groups
from .stage2 import atomic_json
from .stage2_analysis import DISCOUNT, evaluate_cf
from .stage4_analysis import controls, diagnostics
from .stage4_ranker import prediction_frame, score_model
from .stage4_store import atomic, checked, commit, parquet_batches
from .stage5_features import FEATURES, popularity, ranking
from .stage5_text import (
    candidate_lists,
    dev_semantics,
    replication_rankings,
    source_modules,
    tfidf_matrix,
)

METRICS = ("ndcg_at_10", "new_recall_at_10", "repeat_recall_at_10")
STAGE0 = ROOT / "experiments/stage0/stage0-reference-1"
STANDALONE = {
    "MeanSim": "mean",
    "MaxSim": "max",
    "RecentSim": "latest",
    "TimeWeightedMeanSim": "decay60",
    "LLM-Rec MeanSim": "rec_mean",
    "LLM-Rec MaxSim": "rec_max",
}
REPORTED = {
    "Ivan MeanSim": 0.0344,
    "Ivan MaxSim": 0.0341,
    "Vladislav One-hot": 0.0387,
    "Vladislav Qwen": 0.0366,
    "Vladislav original_text_cbf": 0.0464,
    "Vladislav llmrec_encoder": 0.0470,
}


def write_csv(path, frame):
    atomic(path, lambda p: frame.to_csv(p, index=False))


def standalone(out, data, arrays, text, provenance, smoke, ivan_data):
    path = out / "replications"
    names = (
        "standalone.npz",
        "standalone_ranks.npz",
        "ivan_ranks.npz",
        "semantic_diagnostics.json",
    )
    if not checked(path, provenance, names):
        provider = dev_semantics(data, arrays)
        started = perf_counter()
        columns = [FEATURES.index(f"llm__{col}") for col in STANDALONE.values()]
        values = np.stack([provider.user(user)[:, columns] for user in data.users])
        outputs = {label: values[:, :, k] for k, label in enumerate(STANDALONE)}
        pop = popularity(data)
        ranks = {label: ranking(score, pop)[:, :100] for label, score in outputs.items()}
        teacher, _ = source_modules()
        if not smoke:
            candidates = candidate_lists(STAGE0 / "starter_outputs/dev_ivan_500/contexts.jsonl")
            repl, ivan = replication_rankings(data, arrays, text, candidates, ivan_data)
            ranks.update(repl)
        else:
            ivan = {}
        for file, payload in zip(names, (outputs, ranks, ivan)):
            atomic(path / file, lambda p, arrays=payload: np.savez_compressed(p, **arrays))
        catalogue = np.asarray(data.items)
        neighbors, stats = {}, {}
        originals = tfidf_matrix(teacher, data.items, text["dev_original"])
        norm = np.linalg.norm(originals, axis=1, keepdims=True)
        originals = np.divide(originals, norm, where=norm != 0, out=np.zeros_like(originals))
        matrices = {
            "TF-IDF": originals,
            "Qwen": arrays["development_original"],
            "LLM-Rec": arrays["development_generated"],
        }
        category = np.array([data.assets[i]["assetCategory"] for i in catalogue])
        sector = np.array([data.assets[i]["sector"] for i in catalogue])
        upper = np.triu(np.ones((len(catalogue), len(catalogue)), bool), 1)
        for label, vectors in matrices.items():
            sim = vectors @ vectors.T
            within = upper & (category[:, None] == category)
            same_sector = upper & (sector[:, None] == sector)
            quantiles = {}
            for name, mask in (
                ("all", upper),
                ("within_category", within),
                ("between_category", upper & ~within),
                ("within_sector", same_sector),
                ("between_sector", upper & ~same_sector),
            ):
                quantiles[name] = (
                    np.quantile(sim[mask], [0, 0.05, 0.5, 0.95, 1]).tolist() if mask.any() else []
                )
            stats[label] = {
                "quantiles": quantiles,
                "finite": bool(np.isfinite(vectors).all()),
                "norm_range": [
                    float(np.linalg.norm(vectors, axis=1).min()),
                    float(np.linalg.norm(vectors, axis=1).max()),
                ],
                "duplicate_vectors": len(vectors) - len(np.unique(vectors, axis=0)),
                "near_duplicate_pairs": int((sim[upper] >= 0.999).sum()),
            }
            np.fill_diagonal(sim, -np.inf)
            chosen = np.random.default_rng(42).choice(
                len(catalogue), size=min(len(catalogue), 10), replace=False
            )
            neighbors[label] = {
                catalogue[i]: [
                    {"ISIN": catalogue[j], "similarity": float(sim[i, j])}
                    for j in np.argsort(-sim[i], kind="stable")[:5]
                ]
                for i in chosen
            }
        atomic_json(
            path / names[-1],
            {
                "statistics": stats,
                "neighbors": neighbors,
                "metadata": {
                    i: data.assets[i]
                    for i in sorted(
                        {
                            j
                            for mapping in neighbors.values()
                            for key, rows in mapping.items()
                            for j in [key, *(r["ISIN"] for r in rows)]
                        }
                    )
                },
                "runtime": perf_counter() - started,
            },
        )
        commit(path, provenance, names)
    outputs = []
    for name in names[:3]:
        with np.load(path / name, allow_pickle=False) as archive:
            outputs.append(dict(archive))
    return outputs


def bootstrap_table(frames, configs):
    pairs = [("E25", f"E{i}") for i in range(26, 31)]
    pairs.extend((f"E{i}-control", f"E{i}-control-llm") for i in (22, 23))
    pairs.extend((("E25-refit", "E30-refit"), ("E30", "E30-shuffled"), ("E30", "E30-4b")))
    pairs.extend((f"E25-seed-{seed}", f"E30-seed-{seed}") for seed in (123, 2026))
    pairs.extend(("E30", name) for name in frames if name.startswith("E30-without-"))
    tuned = configs.get("tuned", {})
    if tuned:
        pairs.append((tuned["E25"], tuned["E30"]))
        pairs.append((tuned["E25"], tuned[configs["intermediate"]]))
    result = []
    for control, treatment in dict.fromkeys(pairs):
        if control not in frames or treatment not in frames:
            continue
        a, b = frames[control], frames[treatment]
        if not a.user_id.equals(b.user_id):
            raise ValueError("Bootstrap population order mismatch")
        for metric in METRICS:
            for denominator, mask in [
                ("all users", np.ones(len(a), dtype=bool)),
                *(
                    [
                        (
                            "relevant users",
                            a[
                                "new_relevant" if metric.startswith("new") else "repeated_relevant"
                            ].gt(0),
                        )
                    ]
                    if metric != "ndcg_at_10"
                    else []
                ),
            ]:
                if not mask.sum():
                    continue
                ac = a.loc[mask, metric].to_numpy()
                delta = b.loc[mask, metric].to_numpy() - ac
                result.append(
                    dict(
                        control=control,
                        treatment=treatment,
                        metric=metric,
                        denominator=denominator,
                        primary=(control, treatment, metric) == ("E25", "E30", "ndcg_at_10"),
                        relative=delta.mean() / ac.mean() if ac.mean() else None,
                        **bootstrap(delta),
                    )
                )
    return result


def numeric_sample(source, columns, labels_only=False, seed=42):
    path, record = source
    picked = []
    rng = np.random.default_rng(seed)
    users = rng.permutation(len(record["users"]))
    group_set = set(users[: min(40, len(users))])
    for frame in parquet_batches(path, record, ["group", "item", "target", *columns]):
        groups = (
            np.unique(frame.loc[frame.target.eq(1), "group"])[0:3]
            if labels_only
            else list(group_set)
        )
        chosen = frame.loc[frame.group.isin(groups)]
        if len(chosen):
            picked.append(chosen)
        if labels_only and sum(map(len, picked)) >= 12000:
            break
    return pd.concat(picked, ignore_index=True)


def significance(out, name, evaluation, validation, focus, logger):
    path = out / "models" / name
    model = CatBoostRanker().load_model(path / "model.cbm")
    cols = model.feature_names_
    sample = numeric_sample(evaluation, cols).sample(frac=1, random_state=42).head(1200)
    if focus:
        extra = []
        for batch in parquet_batches(*evaluation, ["group", "item", "target", *cols]):
            mask = batch.group.isin(focus)
            extra.append(batch.loc[mask])
        sample = pd.concat([sample, *extra], ignore_index=True).drop_duplicates(["group", "item"])
    val = numeric_sample(validation, cols, labels_only=True)
    train_pool = Pool(val[cols], label=val.target, group_id=val.group)
    shap_pool = Pool(sample[cols])
    configurations = {
        "PredictionValuesChange": None,
        "LossFunctionChange": train_pool,
        "ShapValues": shap_pool,
    }
    importance, warnings = {}, {}
    for kind, pool in configurations.items():
        try:
            values = model.get_feature_importance(data=pool, type=kind, thread_count=4)
        except CatBoostError as exc:
            warnings[kind] = str(exc)
            logger.warning("%s importance %s failed: %s", name, kind, exc)
            continue
        if kind == "ShapValues":
            shap = pd.DataFrame(values, columns=[*cols, "expected_value"])
            shaped = pd.concat([sample[["group", "item"]].reset_index(drop=True), shap], axis=1)
            atomic(path / "shap.parquet", shaped.to_parquet)
            atomic(path / "shap_inputs.parquet", sample.to_parquet)
            importance["mean_abs_shap"] = dict(zip(cols, np.abs(values[:, :-1]).mean(axis=0)))
        else:
            importance[kind] = dict(zip(cols, values.tolist(), strict=True))
    return {"importance": importance, "warnings": warnings}


def item_subgroups(data, source):
    def missing(asset, field):
        return str(asset.get(field, "")).strip().casefold() in {"", "not_available", "none", "nan"}

    assets = [data.assets[i] for i in data.items]
    sector = np.array([missing(asset, "sector") for asset in assets])
    industry = np.array([missing(asset, "industry") for asset in assets])
    minima = np.array(
        [missing(asset, "assetName") and missing(asset, "assetShortName") for asset in assets]
    )
    pop = popularity(data)
    support = np.concatenate(
        [
            frame["cf__support_count"].to_numpy()
            for frame in parquet_batches(*source, ["cf__support_count"])
        ]
    ).reshape(len(data.users), len(data.items))
    return {
        "metadata": {
            "complete sector and industry": ~sector & ~industry,
            "no sector": sector,
            "no industry": industry,
            "minimal": minima,
        },
        "buyers": {
            "0": pop == 0,
            "1–5": (pop > 0) & (pop <= 5),
            "6–20": (pop > 5) & (pop <= 20),
            ">20": pop > 20,
        },
        "CF support": {
            "none": support == 0,
            "weak 1–3": (support > 0) & (support <= 3),
            "strong 4+": support > 3,
        },
    }


def subgroup_table(data, source, orders, frames, features):
    rows = []
    item_axis = item_subgroups(data, source)
    index = {i: j for j, i in enumerate(data.items)}
    user_axes = user_groups(features)
    for name in ("E25", "E26", "E27", "E28", "E29", "E30", "E25-refit", "E30-refit"):
        if name not in frames:
            continue
        frame = frames[name]
        for axis, buckets in user_axes.items():
            for label, mask in buckets.items():
                sample = frame.loc[mask]
                if len(sample):
                    rows.append(
                        dict(
                            method=name,
                            axis=axis,
                            group=label,
                            n=len(sample),
                            n_active=int(sample.active.sum()),
                            **sample[list(METRICS)].mean().to_dict(),
                        )
                    )
        for axis, buckets in item_axis.items():
            for label, mask in buckets.items():
                buckets_truth = {}
                for u, user in enumerate(data.users):
                    item_mask = mask[u] if mask.ndim == 2 else mask
                    buckets_truth[user] = {
                        i for i in data.truth.get(user, ()) if item_mask[index[i]]
                    }
                view, metrics = evaluate_cf(
                    orders[name],
                    data.users,
                    data.items,
                    data.history,
                    buckets_truth,
                )
                rows.append(
                    dict(
                        method=name,
                        axis=axis,
                        group=label,
                        n=len(view),
                        n_active=int(view.active.sum()),
                        **{k: metrics[k] for k in METRICS},
                    )
                )
    return rows


def failure_cases(data, orders, frames, arrays, sources, out):
    if not {"E25", "E30"} <= orders.keys():
        return {}, []
    a, b = orders["E25"], orders["E30"]
    delta = (frames["E30"].ndcg_at_10 - frames["E25"].ndcg_at_10).to_numpy()
    pos = {i: j for j, i in enumerate(data.items)}
    catalogue = np.array(data.items)
    pop = popularity(data)
    ev = [
        (
            a[k],
            b[k],
            {pos[i] for i in data.truth.get(u, ())},
            {pos[i] for i in data.history.get(u, ())},
        )
        for k, u in enumerate(data.users)
    ]

    def better(i, subset):
        before, after, relevant, history = ev[i]
        chosen = (
            relevant
            if subset == "all"
            else relevant & history
            if subset == "repeat"
            else relevant - history
        )
        return any(
            np.flatnonzero(after == x).min(initial=101)
            < np.flatnonzero(before == x).min(initial=101)
            for x in chosen
        )

    def winner(predicate, candidates):
        return next((int(i) for i in candidates if predicate(i)), None)

    wins = [i for i in np.argsort(-delta, kind="stable") if delta[i] > 0]
    losses = [i for i in np.argsort(delta, kind="stable") if delta[i] < 0]
    choices = {
        "новый релевантный актив": winner(lambda i: better(i, "new"), wins),
        "повторная покупка": winner(lambda i: better(i, "repeat"), wins),
        "короткая история": winner(lambda i: 1 <= len(ev[i][3]) <= 3, wins),
        "низкая поддержка": winner(
            lambda i: any(pop[x] <= 5 and x in b[i, :10] and x not in a[i, :10] for x in ev[i][2]),
            wins,
        ),
        "потерянная повторная покупка": winner(
            lambda i: bool((set(a[i, :10]) & ev[i][2] & ev[i][3]) - set(b[i, :10])),
            losses,
        ),
        "нерелевантное добавление": winner(
            lambda i: bool(set(b[i, :10]) - set(a[i, :10]) - ev[i][2]), losses
        ),
        "неизменный Top-10": winner(
            lambda i: np.array_equal(a[i, :10], b[i, :10]), np.flatnonzero(frames["E25"].active)
        ),
    }
    for arm, control, label in (
        ("E28", "E26", "выше nDCG с временной агрегацией"),
        ("E29", "E26", "выше nDCG с generated text"),
        ("E30-without-self", "E30", "выше nDCG при удалении self-excluded группы"),
    ):
        if arm in frames and control in frames:
            diff = (frames[arm].ndcg_at_10 - frames[control].ndcg_at_10).to_numpy()
            choices[label] = int(diff.argmax()) if diff.max() > 0 else None
    provider = dev_semantics(data, arrays)
    full_scores = {
        name: np.load(out / "models" / name / "scores.npy", mmap_mode="r")
        for name in ("E25", "E30")
    }
    groups = {i for i in choices.values() if i is not None}
    columns = ["behavior__latest_buy_score", "content__tfidf_mean", "cf__E13_raw", *FEATURES]
    sample = {}
    for batch in parquet_batches(*sources, ["group", "item", *columns]):
        for group, rows in batch.loc[batch.group.isin(groups)].groupby("group"):
            sample[group] = rows.set_index("item")
    result = {}
    for label, row in choices.items():
        if row is None:
            result[label] = None
            continue
        uid = data.users[row]
        relevant = sorted(data.truth.get(uid, ()))
        old, new = catalogue[a[row, :10]].tolist(), catalogue[b[row, :10]].tolist()
        items = sorted(set(old) | set(new) | set(relevant))
        buy = sorted({i for _, i in provider.history(uid, "buy")})
        pairs = provider.views[0][1]
        details = {}
        for item in items:
            j = pos[item]
            stats = sample[row].loc[j]
            details[item] = {
                "metadata": data.assets[item],
                "similarity_to_buys": dict(zip(catalogue[buy], pairs[buy, j].tolist())),
                "features": {k: float(v) if np.isfinite(v) else None for k, v in stats.items()},
                "e25_score": float(full_scores["E25"][row, j]),
                "e30_score": float(full_scores["E30"][row, j]),
            }

        def contributions(order, relevant=relevant):
            hits = [j for j, item in enumerate(order, 1) if item in relevant]
            gain = sum(1 / np.log2(j + 1) for j in hits)
            ideal = DISCOUNT[min(10, len(relevant))]
            return {
                "ranks": hits,
                "dcg": float(gain),
                "idcg": float(ideal),
                "ndcg": float(gain / ideal) if ideal else 0.0,
            }

        result[label] = {
            "case": digest(["stage5-case", uid])[:16],
            "cutoff": data.cutoff,
            "truth": relevant,
            "buys": [e for e in data.events.get(uid, ()) if e[2] == "Buy" and e[0] < data.cutoff],
            "e25": old,
            "e30": new,
            "e25_ndcg": contributions(old),
            "e30_ndcg": contributions(new),
            "delta_ndcg": float(delta[row]),
            "items": details,
            "positions": {
                i: {
                    "E25": next((j for j, idx in enumerate(a[row], 1) if idx == pos[i]), None),
                    "E30": next((j for j, idx in enumerate(b[row], 1) if idx == pos[i]), None),
                }
                for i in relevant
            },
        }
    return result, sorted(groups)


def analyze(
    out,
    args,
    data,
    cohorts,
    arrays,
    text,
    sources,
    baseline,
    reference,
    archived,
    records,
    stage4,
    config,
    budget,
    logger,
):
    started = perf_counter()
    configs = read_json(out / "stage5_best_configs.json")
    provenance = read_json(out / "provenance.json")["run_key"]
    directory = out / "analysis"
    results = (
        "stage5_results.csv",
        "bootstrap.csv",
        "subgroups.csv",
        "candidates.csv",
        "importance.json",
        "failure_analysis.json",
        "replications.csv",
        "technical.json",
    )
    key = digest(
        [
            provenance,
            configs["optional_4b"],
            {name: record["files"] for name, record in records.items()},
        ]
    )
    complete = directory / "complete.json"
    if complete.exists() and read_json(complete)["key"] != key:
        complete.unlink()
    if checked(directory, key, results):
        return
    stage5_source = sources["main"]["development"]
    scores, semantic, ivan = standalone(
        out, data, arrays, text, provenance, args.smoke_test, cohorts["dev_ivan_500"]
    )
    references, features = controls(data)
    catalogue = {item: i for i, item in enumerate(data.items)}
    for label, folder in (
        ("Latest Buy", "B03_latest_buy"),
        ("Latest Buy or Sell", "B04_latest_buy_or_sell"),
        ("One-hot", "control_one_hot"),
    ):
        predictions = from_rank_rows(
            pd.read_parquet(STAGE0 / folder / MAIN / "predictions.parquet")
        )
        references[label] = np.array([[catalogue[i] for i in predictions[u]] for u in data.users])
    orders = {**references, **semantic}
    for name in archived:
        ranks = np.load(reference / "models" / name / "top100.npy", allow_pickle=False)
        if len(ranks) == len(data.users):
            orders[f"Stage 4 {name}"] = ranks
    dependencies = {}
    for name, record in records.items():
        budget()
        path = out / "models" / name
        source = sources[record["source_mode"]]["development"]
        prediction_key = digest([record["files"]["model.cbm"], source[1]["key"]])
        files = ("scores.npy", "top100.npy", "predictions.parquet")
        metadata = checked(path, prediction_key, files, marker="development.json")
        if not metadata:
            before = perf_counter()
            model = CatBoostRanker().load_model(path / "model.cbm")
            raw, ranks = score_model(model, *source, popularity(data), stage4["threads"])
            atomic(path / files[0], lambda p, values=raw: np.save(p, values, allow_pickle=False))
            atomic(
                path / files[1],
                lambda p, order=ranks: np.save(p, order.astype(np.int16), allow_pickle=False),
            )
            atomic(path / files[2], prediction_frame(data, ranks).to_parquet)
            metadata = commit(
                path,
                prediction_key,
                files,
                marker="development.json",
                seconds=perf_counter() - before,
            )
        dependencies[name] = metadata
        orders[name] = np.load(path / files[1], allow_pickle=False)

    rows, frames, candidates, replications = [], {}, [], []
    positions = {u: n for n, u in enumerate(data.users)}
    for name, ranks in orders.items():
        if ranks.shape[0] != len(data.users):
            raise ValueError(f"{name}: unexpected development user mapping")
        for pid, cohort in cohorts.items():
            if not set(cohort.users) <= positions.keys():
                if args.smoke_test:
                    continue
                raise ValueError(f"{pid}: not a nested development cohort")
            order = ranks[[positions[u] for u in cohort.users]]
            frame, summary = evaluate_cf(
                order, cohort.users, data.items, data.history, cohort.truth
            )
            rows.append(
                dict(
                    method=name,
                    protocol=pid,
                    stage="stage5",
                    run_id=out.name,
                    catalog_coverage=float(np.unique(order[:, :10]).size / len(data.items)),
                    **summary,
                )
            )
            if pid == MAIN:
                frames[name] = frame
                candidates += diagnostics(order, data, name)
                path = (
                    out / ("models" if name in records else "replications") / name.replace(" ", "_")
                )
                atomic(path / "per_user_metrics.parquet", frame.to_parquet)
                if name not in records:
                    atomic(path / "predictions.parquet", prediction_frame(data, ranks).to_parquet)
                if name in REPORTED:
                    replications.append(
                        {
                            "method": name,
                            "protocol": pid,
                            "candidates": "full catalog",
                            "reported": REPORTED[name],
                            "reproduced": summary["ndcg_at_10"],
                            "delta": summary["ndcg_at_10"] - REPORTED[name],
                        }
                    )
    for name, ranks in ivan.items():
        cohort = cohorts["dev_ivan_500"]
        frame, summary = evaluate_cf(ranks, cohort.users, data.items, data.history, cohort.truth)
        reported = REPORTED.get(name)
        replications.append(
            {
                "method": name,
                "protocol": "dev_ivan_500",
                "candidates": "full catalog" if reported is None else "CBF Top-50",
                "reported": reported,
                "reproduced": summary["ndcg_at_10"],
                "delta": None if reported is None else summary["ndcg_at_10"] - reported,
            }
        )
        path = out / "replications" / name.replace(" ", "_")
        atomic(path / "per_user_metrics.parquet", frame.to_parquet)
        atomic(path / "predictions.parquet", prediction_frame(cohort, ranks).to_parquet)
    if not args.smoke_test:
        selected = frames[f"Stage 4 {archived[0]}"].ndcg_at_10
        actual = frames["E25"].ndcg_at_10
        if abs(actual.mean() - selected.mean()) > config["development_reproduction_tolerance"]:
            raise ValueError(
                "E25 differs materially from frozen Stage 4 development; inspect GPU and rows"
            )
    cases, focus = failure_cases(data, orders, frames, arrays, stage5_source, out)
    importance = {}
    for name in ("E25", "E30"):
        if name in records:
            importance[name] = significance(
                out, name, stage5_source, sources["main"]["val"], focus, logger
            )
    for label, case in cases.items():
        if case is None:
            continue
        uid_pos = next(
            i for i in focus if digest(["stage5-case", data.users[i]])[:16] == case["case"]
        )
        for arm in importance:
            path = out / "models" / arm / "shap.parquet"
            if path.exists():
                shap = pd.read_parquet(path)
                shap = shap.loc[shap.group.eq(uid_pos)].set_index("item")
                for isin, row in case["items"].items():
                    if catalogue[isin] in shap.index:
                        values = shap.loc[catalogue[isin]].drop("group")
                        top = values.abs().nlargest(12).index
                        row[f"{arm}_shap"] = values[top].to_dict()
    main_standalone = [r for r in rows if r["protocol"] == MAIN and r["method"] in STANDALONE]
    best_standalone = max(main_standalone, key=lambda row: row["ndcg_at_10"])["method"]
    atomic(
        out / "replications/catalog_mapping.json",
        lambda p: p.write_text(
            json.dumps(
                {
                    "users": data.users,
                    "items": data.items,
                    "cutoff": data.cutoff,
                    "descriptive_best_standalone": best_standalone,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        ),
    )
    diagnostic_columns = [
        "behavior__historical_unique_buyers",
        "behavior__has_historical_buy",
        "behavior__latest_buy_score",
        "cf__E07_raw",
        "cf__E09_raw",
        "cf__E13_raw",
        "content__tfidf_mean",
        "content__assetCategory_share",
        *[f"llm__{col}" for col in ("mean", "max", "decay60", "mean_ex", "max_ex", "rec_mean")],
    ]
    control_sample = numeric_sample(stage5_source, diagnostic_columns)
    corr = control_sample[diagnostic_columns].corr()
    write_csv(directory / "semantic_correlations.csv", corr.rename_axis("feature").reset_index())
    write_csv(
        directory / "semantic_statistics.csv",
        control_sample[diagnostic_columns].describe().T.reset_index(),
    )
    for name, rows_out in (
        (results[0], rows),
        (results[1], bootstrap_table(frames, configs)),
        (results[2], subgroup_table(data, baseline["development"], orders, frames, features)),
        (results[3], candidates),
        (results[6], replications),
    ):
        write_csv(
            directory / name, pd.DataFrame(rows_out) if rows_out else pd.DataFrame({"method": []})
        )
    atomic_json(directory / results[4], importance)
    atomic_json(directory / results[5], cases)
    tech = {
        "profiles_seconds": read_json(out / "replications/semantic_diagnostics.json")["runtime"],
        "total_analysis_seconds": perf_counter() - started,
        "models": {
            name: {k: record[k] for k in ("seconds", "pool_seconds", "trees", "memory", "attempts")}
            for name, record in records.items()
        },
        "resumed": configs["resumed"],
        "optional": configs["optional_4b"],
        "semantic_seconds": {
            str(path.relative_to(out)): rec["semantic_seconds"]
            for source in sources.values()
            for path, rec in [
                *source["train"],
                source["val"],
                source["development"],
                *([source["refit"]] if source["refit"] else []),
            ]
        },
        "scoring_seconds": {name: row["seconds"] for name, row in dependencies.items()},
        "standalone_one_fraction": float(np.mean(np.isclose(scores["MaxSim"], 1.0, atol=1e-5))),
        "validation_reproduction": records["E25"].get("validation", {}).get("ndcg_at_10"),
    }
    atomic_json(directory / results[7], tech)
    commit(directory, key, results)


def md_table(frame, count=35):
    if frame.empty:
        return "Нет результатов для этого набора."
    frame = frame.head(count)
    header = "| " + " | ".join(frame.columns) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = [
            f"{value:.4f}"
            if isinstance(value, float) and np.isfinite(value)
            else "—"
            if pd.isna(value)
            else str(value).replace("|", r"\|")
            for value in row
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def charts(out, main, paired, candidates, subgroups, importance, technical):
    path = out / "plots"
    path.mkdir(exist_ok=True)

    def bars(frame, columns, file, title, *, group="method", horizontal=False):
        if frame.empty:
            return
        ax = frame.set_index(group)[columns].plot(
            kind="barh" if horizontal else "bar",
            figsize=(10, 5),
            title=title,
            color=["#326075", "#c47746", "#708d5d"][: len(columns)],
        )
        if not horizontal:
            ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="x" if horizontal else "y", alpha=0.2)
        ax.figure.tight_layout()
        atomic(path / (file + ".png"), lambda p: ax.figure.savefig(p, dpi=145))
        plt.close(ax.figure)

    def methods(*names):
        return main[main.method.isin(names)].copy()

    core = methods(*(f"E{i}" for i in range(25, 31)))
    bars(core, ["ndcg_at_10"], "main", "Июньский nDCG@10 · E25–E30")
    bars(core, list(METRICS[1:]), "new_repeat", "Новые и повторные покупки")
    bars(methods(*STANDALONE), ["ndcg_at_10"], "standalone", "Сравнение агрегаций и описаний")
    bars(
        main[main.method.str.startswith("Same-information")],
        ["ndcg_at_10"],
        "text_controls",
        "Текст × представление",
        horizontal=True,
    )
    bars(
        methods("E22-control", "E22-control-llm", "E23-control", "E23-control-llm", "E25", "E30"),
        ["ndcg_at_10"],
        "content_controls",
        "Семантика и классический контент",
        horizontal=True,
    )
    bars(
        methods("E25", "E30", "E25-refit", "E30-refit"), ["ndcg_at_10"], "refit", "До и после refit"
    )
    previous = []
    for stage in range(1, 5):
        old = pd.read_csv(ROOT / f"results/stage{stage}_results.csv")
        protocol = "protocol" if "protocol" in old else "protocol_id"
        subset = old.loc[old[protocol].eq(MAIN)]
        if len(subset) and "ndcg_at_10" in subset:
            previous.append({"method": f"Stage {stage}", "ndcg_at_10": subset.ndcg_at_10.max()})
    bars(
        pd.concat([pd.DataFrame(previous), methods("Popularity", "E25", "E30")], ignore_index=True),
        ["ndcg_at_10"],
        "stage_comparison",
        "Предыдущие этапы и Stage 5",
    )
    for axis in ("unique_buys", "recency", "CF support", "metadata"):
        view = subgroups.loc[subgroups.axis.eq(axis) & subgroups.method.isin(["E25", "E30"])]
        if len(view):
            view = view.pivot(index="group", columns="method", values="ndcg_at_10").reset_index()
            bars(
                view,
                [name for name in ("E25", "E30") if name in view],
                "subgroup_" + axis.lower().replace(" ", "_"),
                axis,
                group="group",
            )
    if "E30-4b" in main.method.values:
        bars(methods("E30", "E30-4b"), ["ndcg_at_10"], "embedding_models", "Qwen 0.6B и 4B")
    selected = candidates[
        candidates.method.isin(["E06a", "EASE Personalized Fallback", "E25", "E30"])
    ]
    if len(selected):
        series = selected.pivot(index="k", columns="method", values="recall").reset_index()
        bars(
            series,
            [c for c in series if c != "k"],
            "candidate_recall",
            "Candidate Recall@K",
            group="k",
        )
    if "metric" in paired:
        view = paired.loc[paired.metric.eq("ndcg_at_10")].copy().head(18)
        if len(view):
            fig, ax = plt.subplots(figsize=(11, 6))
            y = np.arange(len(view))
            ax.errorbar(
                view.delta,
                y,
                xerr=[
                    (view.delta - view.low).clip(lower=0),
                    (view.high - view.delta).clip(lower=0),
                ],
                fmt="o",
            )
            ax.set_yticks(y, labels=view.treatment + " / " + view.control)
            ax.axvline(0, color="gray")
            ax.set_title("Парный bootstrap · 95% интервалы для ΔnDCG")
            fig.tight_layout()
            atomic(path / "bootstrap.png", lambda p: fig.savefig(p, dpi=145))
            plt.close(fig)
    for model, result in importance.items():
        shap = pd.Series(result["importance"].get("mean_abs_shap", {}), dtype=float)
        if shap.empty:
            continue
        groups = shap.groupby(shap.index.str.split("__").str[0]).sum().rename("SHAP")
        bars(
            groups.rename_axis("group").reset_index(),
            ["SHAP"],
            f"shap_groups_{model}",
            "Сумма средних |SHAP| по группам",
            group="group",
        )
        top = shap[shap.index.str.startswith("llm__")].nlargest(20).sort_values().rename("SHAP")
        bars(
            top.rename_axis("feature").reset_index(),
            ["SHAP"],
            f"shap_llm_{model}",
            "Semantic features · средний |SHAP|",
            group="feature",
            horizontal=True,
        )
        model_path = out / "models" / model
        if len(top) and (model_path / "shap_inputs.parquet").exists():
            feature = top.idxmax()
            inputs = pd.read_parquet(model_path / "shap_inputs.parquet")
            outputs = pd.read_parquet(model_path / "shap.parquet")
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(inputs[feature], outputs[feature], s=6, alpha=0.25)
            ax.set(xlabel=feature, ylabel="SHAP", title=f"Зависимость SHAP · {model}")
            fig.tight_layout()
            atomic(
                path / f"dependence_{model}.png", lambda p, figure=fig: figure.savefig(p, dpi=145)
            )
            plt.close(fig)
    runtime = pd.DataFrame(
        [
            ("Признаки", sum(technical["semantic_seconds"].values())),
            ("CatBoost", sum(run["seconds"] for run in technical["models"].values())),
            ("Scoring", sum(technical["scoring_seconds"].values())),
            ("Оценка", technical["total_analysis_seconds"]),
        ],
        columns=["stage", "seconds"],
    )
    bars(runtime, ["seconds"], "runtime", "Время по этапам, с", group="stage")
    raw = out / "replications/standalone.npz"
    if raw.exists():
        fig, ax = plt.subplots(figsize=(8, 5))
        with np.load(raw, allow_pickle=False) as archive:
            for name in ("MeanSim", "MaxSim", "TimeWeightedMeanSim"):
                values = archive[name]
                ax.hist(
                    values[np.isfinite(values)], bins=60, histtype="step", density=True, label=name
                )
        ax.legend()
        ax.set(xlabel="Cosine", ylabel="Плотность", title="Распределение semantic scores")
        fig.tight_layout()
        atomic(path / "similarity.png", lambda p: fig.savefig(p, dpi=145))
        plt.close(fig)


def report_write(out, name, text):
    atomic(out / name, lambda p: p.write_text(text.strip() + "\n", encoding="utf-8"))


def render(out):
    directory = out / "analysis"
    complete = read_json(directory / "complete.json")
    if not checked(directory, complete["key"], tuple(complete["files"])):
        raise ValueError("Missing or corrupt analysis checkpoint")
    results = pd.read_csv(directory / "stage5_results.csv")
    main = results.loc[results.protocol.eq(MAIN)].copy()
    paired = pd.read_csv(directory / "bootstrap.csv")
    subgroups = pd.read_csv(directory / "subgroups.csv")
    pools = pd.read_csv(directory / "candidates.csv")
    replication = pd.read_csv(directory / "replications.csv")
    tech = read_json(directory / "technical.json")
    checks = ROOT / "results/stage5_checks.md"
    if checks.exists():
        report_write(out, "stage5_checks.md", checks.read_text(encoding="utf-8"))
    importance = read_json(directory / "importance.json")
    cases = read_json(directory / "failure_analysis.json")
    meta = read_json(out / "provenance.json")
    model_info = read_json(out / "text/stage5_embedding_manifest.json")
    smoke = meta["smoke"]
    core_cols = ["method", "ndcg_at_10", "ndcg_at_10_nonempty", *METRICS[1:]]
    main_ids = [
        "Popularity",
        "CBF",
        "Latest Buy",
        "Latest Buy or Sell",
        "One-hot",
        "Original-text TF-IDF",
        "E06a",
        "E19",
        "EASE Personalized Fallback",
        "MeanSim",
        "LLM-Rec MeanSim",
        "E30-4b",
        *(f"E{i}" for i in range(25, 31)),
    ]
    main_view = main.loc[
        main.method.isin(main_ids) | main.method.str.startswith("Stage 4"), core_cols
    ]
    comparison = paired.loc[paired.metric.eq("ndcg_at_10")] if "metric" in paired else paired
    primary = comparison.loc[comparison.primary] if "primary" in comparison else comparison
    verdict = "Основное сравнение ещё не выполнено."
    if len(primary) and not smoke:
        row = primary.iloc[0]
        interval = (
            "Интервал лежит выше нуля."
            if row.low > 0
            else "Интервал лежит ниже нуля."
            if row.high < 0
            else "Интервал включает ноль."
        )
        verdict = (
            f"Добавление семантических признаков изменило nDCG@10 на {row.delta:+.5f} "
            f"в сравнении E30 с E25 (95% ДИ [{row.low:+.5f}, {row.high:+.5f}]). {interval}"
        )
    if smoke:
        verdict = "Уменьшенная техническая проверка с синтетическими векторами."
    candidate_view = pools.loc[
        pools.method.isin(
            [
                "E06a",
                "EASE Personalized Fallback",
                "E25",
                "E30",
                *STANDALONE,
            ]
        )
        | pools.method.str.startswith("Stage 4")
    ]
    report_write(
        out,
        "stage5_llm_encoder.md",
        f"""
# FAR-Trans · Stage 5

{verdict}

## Исследовательский вопрос

Проверяем, дополняет ли семантика Qwen признаки поведeния, CF, контекста, классического контента
и финансов в задаче ранжирования покупок активов. Основное сравнение — E30 и E25 до refit с одной
политикой CatBoost. Популяция — июньская development-когорта. Целевая метрика — nDCG@10 по всем
пользователям. Повторные покупки входят в ground truth. Пользователю с пустым ground truth
присваивается ноль. Апрель выбирает промежуточную конфигурацию, гиперпараметры и длину refit.

## Модели и данные

Устройство: {meta["environment"]["device_name"]}, режим inference: {meta["environment"]["device"]}.
Основная модель: {model_info["models"]["embedding"]["repo"]} @
`{model_info["models"]["embedding"]["revision"]}`, 1024 измерения, last-token pooling, L2 FP32.
Генератор: {model_info["models"]["generator"]["repo"]} @
`{model_info["models"]["generator"]["revision"]}`, greedy decoding.
Исходный текст повторяет Stage 4 TF-IDF: имя, категория, подкатегория, сектор, индустрия, рынок.
В манифесте сохранены точные prompts, ответы, параметры и источник каждой строки текста.

## Воспроизведение

{md_table(replication)}

[Протоколы коллег](stage5_replication_report.md)

## Основные результаты

{md_table(main_view)}

## Парные сравнения

{md_table(comparison, 40)}

Полные интервалы nDCG, New Recall и Repeat Recall сохранены в [bootstrap.csv](analysis/bootstrap.csv).
В bootstrap 10 000 парных выборок пользователей с seed 42. New и Repeat Recall приведены для всех
пользователей и отдельно для пользователей с соответствующими покупками.

## Абляции, подгруппы и важность

[Анализ семантики](stage5_semantic_analysis.md) содержит результаты удаления групп, подгруппы,
описательную важность CatBoost и диагностику похожести. [Разбор ошибок](stage5_failure_analysis.md)
содержит конкретные покупки, ранги, ручной расчёт nDCG и выбранные SHAP contributions.

## Candidate Coverage

{md_table(candidate_view, 60)}

Для Stage 6 сохранены Top-100, полные scores моделей и соответствие порядков пользователей
и активов в [catalog_mapping.json](replications/catalog_mapping.json).

## Интерпретация

{verdict if not smoke else "Метрики этого запуска предназначены для проверки пайплайна."}
Устойчивость оценивается по парным строкам дополнительных seeds, refit и E22/E23 в таблице сравнений.
Изменения New Recall и Repeat Recall сопоставляются с их отдельными интервалами.
Результаты для подгрупп описательны. Повторное использование июня, число активных пользователей,
разреженность, историческая неполнота metadata, возможное влияние pretraining, ошибки генерации,
GPU-недетерминизм и множественные сравнения ограничивают интерпретацию.

## Технические результаты

Сохранено обучений CatBoost: {len(tech["models"])}. Использовано готовых моделей при возобновлении:
{len(tech["resumed"])}. Опциональный эксперимент: {tech["optional"]}.
Лог: [progress.log](logs/progress.log). Ресурсы и время: [technical.json](analysis/technical.json).
Статистика inference: [stage5_embedding_manifest.json](text/stage5_embedding_manifest.json).
Идентичность Stage 4 строк, меток и исходных признаков проверяется для каждого батча.
Технические проверки перед запуском: [stage5_checks.md](stage5_checks.md).
""",
    )
    ablation = main.loc[
        main.method.str.match(r"E30-(?:without|shuffled)")
        | main.method.isin([f"E{i}" for i in range(25, 31)]),
        core_cols,
    ]
    groups = []
    for model, detail in importance.items():
        for kind, values in detail["importance"].items():
            for feature, value in sorted(values.items(), key=lambda row: -abs(row[1]))[:30]:
                groups.append(
                    {"model": model, "importance": kind, "feature": feature, "value": value}
                )
    write_csv(directory / "feature_importance_top30.csv", pd.DataFrame(groups))
    focus = subgroups.loc[
        subgroups.axis.isin(["unique_buys", "recency", "buyers", "metadata", "CF support"])
        & subgroups.method.isin(["E25", "E30"])
    ]
    report_write(
        out,
        "stage5_semantic_analysis.md",
        f"""
# Анализ семантики

## Абляции

{md_table(ablation)}

Контроль с перестановкой сохраняет число признаков и распределение норм. Соответствие текста
и ISIN переставляется с seed 42 для каждого каталога. Доля пар с MaxSim ≈ 1:
{tech["standalone_one_fraction"]:.4f}.

## Подгруппы

{md_table(focus, 80)}

## Важность

[Top-30 признаков](analysis/feature_importance_top30.csv) · [Все значения важности](analysis/importance.json)

## Диагностика

[Корреляции](analysis/semantic_correlations.csv) · [Распределения признаков](analysis/semantic_statistics.csv)
· [Соседи и косинусные расстояния](replications/semantic_diagnostics.json) · [Графики](plots)
""",
    )
    found = [
        f"- {label} · `{case['case']}`, ΔnDCG {case['delta_ndcg']:+.4f}"
        if case
        else f"- {label} · пример по заданному условию не найден"
        for label, case in cases.items()
    ]
    example = next((case for case in cases.values() if case and case["truth"]), None)
    manual = ""
    if example is not None:
        item = next(i for i, row in example["items"].items() if row["similarity_to_buys"])
        similarities = example["items"][item]["similarity_to_buys"]
        manual = (
            f"Срез {example['cutoff']}, пользователь `{example['case']}`, актив `{item}`. "
            f"MeanSim = {sum(similarities.values()):.6f} / {len(similarities)} "
            f"= {np.mean(list(similarities.values())):.6f}. "
            f"Для E25 DCG / IDCG = {example['e25_ndcg']['dcg']:.6f} / "
            f"{example['e25_ndcg']['idcg']:.6f} = {example['e25_ndcg']['ndcg']:.6f}. "
            f"Для E30 DCG / IDCG = {example['e30_ndcg']['dcg']:.6f} / "
            f"{example['e30_ndcg']['idcg']:.6f} = {example['e30_ndcg']['ndcg']:.6f}.\n\n"
            f"- E25: {', '.join(example['e25'])}\n"
            f"- E30: {', '.join(example['e30'])}\n"
            f"- Ground truth: {', '.join(example['truth'])}\n"
        )
        atomic_json(out / "personal_verification.json", example)
    report_write(
        out,
        "stage5_failure_analysis.md",
        "\n".join(
            [
                "# Анализ ошибок",
                "",
                *found,
                "",
                "## Пример для ручной проверки",
                "",
                manual,
                "[История, metadata, similarities, scores и SHAP](analysis/failure_analysis.json)",
                "",
                (
                    "Для проверки generated descriptions сохранены исходные факты, фактические ответы "
                    "и fallback. Автоматический фильтр проверяет сохранение значений и дополнительные слова. "
                    "Логические ошибки описаний требуют ручного просмотра."
                ),
            ]
        ),
    )
    report_write(
        out,
        "stage5_replication_report.md",
        f"""
# Воспроизведение коллег

{md_table(replication)}

Иван: 500 пользователей и исходный порядок CBF Top-50 из Stage 0. До пяти последних уникальных
Buy ISIN. MeanSim коллеги использует нормализованный centroid. При равенстве округлённых оценок
сохраняется порядок CBF. Full catalog использует то же семантическое представление.

Владислав: исходные четыре поля для One-hot и Qwen. Для оригинального LLM-Rec используется
prompt из преподавательского кода, исходная Qwen3-1.7B, два TF-IDF представления и 160 токенов.
Числа коллег в таблице округлены до опубликованной точности. Код коллег использовал Apple MPS.
Здесь совпадают протоколы и ревизии, возможны вычислительные расхождения между платформами.
""",
    )
    charts(out, main, paired, pools, subgroups, importance, tech)
    tracking = ROOT / "results/experiment_results.csv"
    if not smoke:
        results["status"] = "complete"
        write_csv(out / "stage5_results.csv", results)
        with pd.option_context("mode.copy_on_write", True):
            previous = pd.read_csv(tracking, low_memory=False)
            prior = previous.loc[~(previous.stage.eq("stage5") & previous.run_id.eq(out.name))]
            write_csv(tracking, pd.concat([prior, results], ignore_index=True))
