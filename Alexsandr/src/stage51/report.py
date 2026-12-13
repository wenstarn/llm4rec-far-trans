"""Evaluate the fixed June cohort and publish Stage 5.1 research artifacts."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from .. import stage4_ranker
from ..stage0_data import ROOT, digest, file_hash, read_json
from ..stage1 import MAIN
from ..stage1_analysis import bootstrap, user_groups
from ..stage1_features import Features
from ..stage2 import atomic_json
from ..stage2_analysis import evaluate_cf
from ..stage4 import run_lock
from ..stage4_analysis import diagnostics
from ..stage4_ranker import prediction_frame, score_model
from ..stage4_store import atomic, checked, commit
from ..stage5 import frozen_slice, frozen_source
from ..stage5_features import SemanticFeatures, popularity, ranking, unit_vectors
from ..stage5_report import item_subgroups, md_table, write_csv
from ..stage5_text import source_modules
from .audit import REFERENCE
from .ranker import overlay_batches
from .text import facts

METRICS = ("ndcg_at_10", "new_recall_at_10", "repeat_recall_at_10")
PAIRS = (
    ("E29-old-fallback", "E29-fixed"),
    ("E30-old", "E30-fixed"),
    ("E25", "E29-fixed"),
    ("E25", "E30-fixed"),
    ("E29-template", "E29-fixed"),
    ("E30-fixed-shuffled", "E30-fixed"),
    ("E29-original-tfidf", "E29-generated-tfidf"),
    ("Original TF-IDF", "Generated TF-IDF"),
    ("Original Qwen", "Generated Qwen"),
    ("Template TF-IDF", "Generated TF-IDF"),
    ("Template Qwen", "Generated Qwen"),
)


def save_text(path, value):
    atomic(path, lambda tmp: tmp.write_text(value, encoding="utf-8"))


def paired_results(frames):
    rows = []
    for control, treatment in PAIRS:
        if control not in frames or treatment not in frames:
            continue
        a, b = frames[control], frames[treatment]
        if not a.user_id.equals(b.user_id) or len(a) != 2000:
            raise ValueError(f"{control} vs {treatment}: unmatched June cohort")
        for metric in METRICS:
            old = a[metric].to_numpy()
            delta = b[metric].to_numpy() - old
            rows.append(
                dict(
                    control=control,
                    treatment=treatment,
                    metric=metric,
                    relative=float(delta.mean() / old.mean()) if old.mean() else None,
                    improved=int(np.sum(delta > 1e-12)),
                    degraded=int(np.sum(delta < -1e-12)),
                    unchanged=int(np.sum(np.abs(delta) <= 1e-12)),
                    **bootstrap(delta),
                )
            )
    return pd.DataFrame(rows)


def generation_quality(out, generation):
    rows = generation["rows"]
    table = []
    for name in ("old", "fixed"):
        selected = rows if name == "fixed" else [row["legacy"] for row in rows]
        attempts = [a for row in selected for a in row["attempts"]]
        fallbacks = sum(r["fallback"] for r in selected)
        copies = sum(
            not r["fallback"] and r["description"] == s["source"]
            for r, s in zip(selected, rows, strict=True)
        )
        table.append(
            {
                "version": name,
                "texts": len(rows),
                "accepted": len(rows) - fallbacks,
                "rejected_attempts": sum(bool(a.get("reasons", True)) for a in attempts),
                "retries": len(attempts) - len(rows),
                "fallback": fallbacks,
                "fallback_rate": fallbacks / len(rows),
                "accepted_exact_source_copies": copies,
                "nontrivial": len(rows) - fallbacks - copies,
                "mean_input_tokens": np.mean([a["input_tokens"] for a in attempts])
                if name == "fixed"
                else None,
                "mean_output_tokens": np.mean([a["output_tokens"] for a in attempts])
                if name == "fixed"
                else None,
                "wall_inference_seconds": (
                    sum(a["seconds"] for a in attempts)
                    if name == "fixed"
                    else generation.get("legacy_generation_seconds")
                ),
                "warnings": sum(
                    bool(a.get("warnings", {}).get("novel_content_words")) for a in attempts
                ),
            }
        )
    ranked = sorted(rows, key=lambda row: digest(row["source"]))
    stratified = [
        row
        for selector in (
            lambda r: r["fallback"],
            lambda r: (
                not r["fallback"]
                and any(a["warnings"]["novel_content_words"] for a in r["attempts"])
            ),
            lambda r: not r["fallback"],
        )
        for row in [candidate for candidate in ranked if selector(candidate)][:16]
    ]
    audit = {row["source"]: row for row in [*stratified, *ranked]}
    atomic_json(out / "generation/manual_audit.json", list(audit.values())[:40])
    frame = pd.DataFrame(table)
    write_csv(out / "generation/quality.csv", frame)
    save_text(
        out / "stage51_description_quality.md",
        (
            "# Качество описаний Stage 5.1\n\n" + md_table(frame) + "\n\n"
            "Точные копии среди принятых ответов посчитаны отдельно. Каждый fallback сохраняет "
            "исходный JSON. Детерминированный контроль хранится отдельно в каждой строке аудита. "
            "Исторические счётчики токенов отсутствуют. Время новой генерации суммирует "
            "записанное пропорциональное время батчей по первому запросу и retry.\n\n"
            "Автоматическая проверка ограничена правилами сохранения фактов. "
            "Материалы для ручного просмотра находятся в generation/manual_audit.json.\n"
        ),
    )
    return frame


def predict(out, name, result, dev, threads):
    path = out / "models" / name
    source_path, record = result["development"]
    key = digest([result["fit"]["files"]["model.cbm"], record["key"]])
    files = ("scores.npy", "top100.npy", "predictions.parquet")
    saved = checked(path, key, files, marker="development.json")
    if not saved:
        started = perf_counter()
        model = CatBoostRanker().load_model(path / "model.cbm")
        previous = stage4_ranker.parquet_batches
        try:
            stage4_ranker.parquet_batches = overlay_batches
            raw, ranks = score_model(model, Path(source_path), record, popularity(dev), threads)
        finally:
            stage4_ranker.parquet_batches = previous
        atomic(path / files[0], lambda p: np.save(p, raw, allow_pickle=False))
        atomic(path / files[1], lambda p: np.save(p, ranks.astype(np.int16), allow_pickle=False))
        atomic(path / files[2], prediction_frame(dev, ranks).to_parquet)
        commit(path, key, files, marker="development.json", seconds=perf_counter() - started)
    return np.load(path / files[1], allow_pickle=False)


def geometry(out, dev, arrays, source):
    items = np.asarray(dev.items)
    pop = popularity(dev)
    category = np.asarray([facts(s).get("category", "") for s in source])
    same = category[:, None] == category[None, :]
    both_known = (category[:, None] != "") & (category[None, :] != "")
    diagonal = np.eye(len(items), dtype=bool)
    baseline = unit_vectors(arrays["original"])
    providers, views, summary = {}, {}, []
    for view in ("original", "template", "generated"):
        unit = unit_vectors(arrays[view])
        sim = unit @ unit.T
        without_self = np.where(diagonal, -np.inf, sim)
        ranks = ranking(without_self, pop)[:, :10]
        views[view] = (sim, ranks, (baseline * unit).sum(axis=1))
        providers[view] = SemanticFeatures(
            dev.items, dev.events, dev.cutoff, unit, unit, pop, arrays["fallback"]
        )
    detail = {}
    original_sim, original_neighbors, _ = views["original"]
    for view, (sim, neighbors, cosine) in views.items():
        overlap = [len(set(a) & set(b)) / 10 for a, b in zip(original_neighbors, neighbors)]
        quality = (category[neighbors] == category[:, None]).mean(axis=1)
        baseline_quality = (category[original_neighbors] == category[:, None]).mean(axis=1)
        table = pd.DataFrame(
            {
                "ISIN": items,
                "item_cosine": cosine,
                "neighbor_overlap_at_10": overlap,
                "same_category_at_10": quality,
                "delta_same_category_at_10": quality - baseline_quality,
                "original_neighbors": [" ".join(row) for row in items[original_neighbors]],
                "neighbors": [" ".join(row) for row in items[neighbors]],
            }
        )
        write_csv(out / f"analysis/geometry-{view}.csv", table)
        measure = ("mean", "max", "decay60")
        shifts = {key: [] for key in measure}
        for user in dev.users:
            provider = providers[view]
            history = provider.history(user, "buy")
            if not history:
                continue
            old = providers["original"].aggregate(
                history, providers["original"].views[1], compact=True
            )
            new = provider.aggregate(history, provider.views[1], compact=True)
            for key in measure:
                shifts[key].append(float(np.nanmean(np.abs(new[key] - old[key]))))
        summary.append(
            dict(
                view=view,
                cosine_mean=float(np.mean(cosine)),
                cosine_p05=float(np.quantile(cosine, 0.05)),
                cosine_median=float(np.median(cosine)),
                cosine_p95=float(np.quantile(cosine, 0.95)),
                overlap_at_10=float(np.mean(overlap)),
                within_category=float(sim[same & both_known & ~diagonal].mean()),
                between_category=float(sim[~same & both_known].mean()),
                **{f"mean_abs_shift_{key}": float(np.mean(value)) for key, value in shifts.items()},
            )
        )
        missing = [
            i for i, text in enumerate(source) if not {"sector", "industry"} <= facts(text).keys()
        ]
        examples = {
            "category_gain": int(np.argmax(quality - baseline_quality)),
            "category_loss": int(np.argmin(quality - baseline_quality)),
            "stable": int(np.argmax(cosine)),
        }
        if missing:
            examples["missing_metadata"] = max(missing, key=lambda i: 1 - overlap[i])
        detail[view] = {
            label: {
                **table.iloc[i].to_dict(),
                "metadata": source[i],
                "original_neighbor_cosines": original_sim[i, original_neighbors[i]].tolist(),
                "neighbor_cosines": sim[i, neighbors[i]].tolist(),
            }
            for label, i in examples.items()
            if (label != "category_gain" or quality[i] > baseline_quality[i])
            and (label != "category_loss" or quality[i] < baseline_quality[i])
        }
    atomic_json(out / "analysis/geometry_examples.json", detail)
    frame = pd.DataFrame(summary)
    write_csv(out / "analysis/geometry.csv", frame)
    return frame, providers


def subgroups(data, base, orders, frames, fallback):
    items = {item: i for i, item in enumerate(data.items)}
    history = Features(data.users, data.items, data.events, data.cutoff)
    axes = item_subgroups(data, base)
    axes["description"] = {"accepted": ~fallback, "fallback": fallback}
    repeat = np.zeros((len(data.users), len(data.items)), dtype=bool)
    for index, user in enumerate(data.users):
        repeat[index, [items[i] for i in data.history.get(user, ())]] = True
    axes["purchase"] = {"new": ~repeat, "repeat": repeat}
    rows = []
    for method in ("E29-fixed", "E30-fixed"):
        for axis, buckets in user_groups(history).items():
            for label, mask in buckets.items():
                frame = frames[method].loc[mask]
                if len(frame):
                    rows.append(
                        dict(
                            method=method,
                            axis=axis,
                            group=label,
                            users=len(frame),
                            active_users=int(frame.active.sum()),
                            relevant=int((frame.new_relevant + frame.repeated_relevant).sum()),
                            **frame[list(METRICS)].mean().to_dict(),
                        )
                    )
        for axis, buckets in axes.items():
            for label, mask in buckets.items():
                truth = {
                    u: {
                        i
                        for i in data.truth.get(u, ())
                        if (mask[j] if mask.ndim == 2 else mask)[items[i]]
                    }
                    for j, u in enumerate(data.users)
                }
                frame, metrics = evaluate_cf(
                    orders[method], data.users, data.items, data.history, truth
                )
                rows.append(
                    dict(
                        method=method,
                        axis=axis,
                        group=label,
                        users=len(frame),
                        active_users=int(frame.active.sum()),
                        relevant=sum(map(len, truth.values())),
                        **{k: metrics[k] for k in METRICS},
                    )
                )
    return pd.DataFrame(rows)


def failure_cases(out, dev, orders, frames, documents, providers):
    by_item = {item: i for i, item in enumerate(dev.items)}
    cases = {}
    old, new = "E29-old-fallback", "E29-fixed"
    comparisons = [
        ("improved_new", old, new, "new_recall_at_10", "positive"),
        ("improved_repeat", old, new, "repeat_recall_at_10", "positive"),
        ("degraded", old, new, "ndcg_at_10", "negative"),
        ("unchanged", old, new, "ndcg_at_10", "same"),
        ("template_better", new, "E29-template", "ndcg_at_10", "positive"),
        ("generated_better", "E29-template", new, "ndcg_at_10", "positive"),
        ("fallback", old, new, "ndcg_at_10", "fallback"),
        ("unverified_claim_rejected", old, new, "ndcg_at_10", "rejection"),
    ]
    for label, control, treatment, metric, direction in comparisons:
        cases[label] = None
        if control not in frames or treatment not in frames:
            continue
        a, b = frames[control], frames[treatment]
        delta = (b[metric] - a[metric]).to_numpy()
        candidates = np.argsort(-np.abs(delta), kind="stable")
        for j in candidates:
            user = dev.users[j]
            truth = dev.truth.get(user, set())
            if not truth:
                continue
            target = set(truth)
            if metric == "new_recall_at_10":
                target -= dev.history.get(user, {}).keys()
            if metric == "repeat_recall_at_10":
                target &= dev.history.get(user, {}).keys()
            if direction == "positive":
                target &= {dev.items[i] for i in orders[treatment][j, :10]}
                target -= {dev.items[i] for i in orders[control][j, :10]}
            if direction == "fallback":
                target = {i for i in target if documents[by_item[i]]["fallback"]}
            if direction == "rejection":
                target = {
                    i
                    for i in target
                    if any(
                        reason.startswith(("unsupported", "contradictory", "unverified"))
                        for attempt in documents[by_item[i]]["attempts"]
                        for reason in attempt["reasons"]
                    )
                }
            qualifies = {
                "positive": delta[j] > 0,
                "negative": delta[j] < 0,
                "same": delta[j] == 0
                and np.array_equal(orders[control][j, :10], orders[treatment][j, :10]),
                "fallback": True,
                "rejection": True,
            }
            if not target or not qualifies[direction]:
                continue

            def top(method, cutoff, user_index=j):
                return [dev.items[i] for i in orders[method][user_index, :cutoff]]

            entries = {}
            for item in sorted(target):
                i = by_item[item]
                doc = documents[i]
                similarities = {}
                for view, provider in providers.items():
                    similarities[view] = {
                        prev: float(provider.views[1][1][i, by_item[prev]])
                        for prev in sorted(dev.history.get(user, {}))
                    }
                entries[item] = {
                    "source": doc["source"],
                    "old": doc["legacy"]["description"],
                    "new": doc["description"],
                    "template": doc["template"],
                    "fallback": doc["fallback"],
                    "validation": doc["attempts"],
                    "similarities": similarities,
                    "old_rank": next(
                        (p for p, x in enumerate(top(control, 100), 1) if x == item), None
                    ),
                    "new_rank": next(
                        (p for p, x in enumerate(top(treatment, 100), 1) if x == item), None
                    ),
                }
            cases[label] = {
                "user": digest(["stage51", user])[:16],
                "history": dev.history.get(user, {}),
                "events": dev.events.get(user, ()),
                "truth": sorted(truth),
                "control": control,
                "treatment": treatment,
                "old_top10": top(control, 10),
                "new_top10": top(treatment, 10),
                "delta_ndcg": float(b.ndcg_at_10.iloc[j] - a.ndcg_at_10.iloc[j]),
                "items": entries,
            }
            break
    atomic_json(out / "analysis/failure_cases.json", cases)
    return cases


def analyze(out, *, force=False):
    started = perf_counter()
    configs = read_json(out / "stage51_best_configs.json")
    provenance = read_json(out / "provenance.json")
    outputs = (
        "stage51_llm_rec_fix.md",
        "stage51_description_quality.md",
        "stage51_results.csv",
        "generation/quality.csv",
        "generation/manual_audit.json",
        "analysis/bootstrap.csv",
        "analysis/candidate_coverage.csv",
        "analysis/subgroups.csv",
        "analysis/geometry.csv",
        "analysis/geometry-original.csv",
        "analysis/geometry-template.csv",
        "analysis/geometry-generated.csv",
        "analysis/geometry_examples.json",
        "analysis/failure_cases.json",
        "analysis/historical_baselines.csv",
        "analysis/catalog_mapping.json",
        "analysis/technical.json",
    )
    report_key = digest(
        [
            provenance["run_key"],
            {
                name: (entry["fit"]["files"], entry["development"][1]["key"])
                for name, entry in configs["arms"].items()
            },
        ]
    )
    marker = "analysis_complete.json"
    if not force:
        try:
            if checked(out, report_key, outputs, marker=marker):
                print("Stage 5.1 reports verified from checkpoint", flush=True)
                return
        except RuntimeError:
            # A primary-only run can be extended with the remaining comparisons.
            pass
    (out / "analysis").mkdir(parents=True, exist_ok=True)
    reference = Path(provenance["stage4_reference"])
    dev = frozen_slice(reference, MAIN)
    base = frozen_source(reference / "features" / dev.cutoff / "evaluation", dev)
    generation = read_json(out / "generation/descriptions.json")
    quality = generation_quality(out, generation)
    legacy = read_json(REFERENCE / "text/stage5_embedding_manifest.json")
    source = [row["text"] for row in legacy["mapping"]["development"]]
    by_text = {row["source"]: row for row in generation["rows"]}
    documents = [by_text[text] for text in source]
    with np.load(out / "representations/development/vectors.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    embedding_manifest = read_json(out / "representations/manifest.json")
    old_rep = Path(embedding_manifest["original_archive"])
    if file_hash(old_rep) != embedding_manifest["original_sha256"]:
        raise ValueError("Archived original-text embeddings are damaged")
    with np.load(old_rep, allow_pickle=False) as old_vectors:
        arrays["original"] = old_vectors["development_original"]
    if not np.array_equal(arrays["items"], dev.items):
        raise ValueError("Development representations are not aligned to the frozen catalogue")
    orders = {}
    archived = {"E25": "E25", "E29-old-fallback": "E29", "E30-old": "E30"}
    for label, name in archived.items():
        path = REFERENCE / "models" / name
        prediction = read_json(path / "development.json")
        if not checked(path, prediction["key"], tuple(prediction["files"]), marker="development.json"):
            raise ValueError(f"{name}: archived development scores failed integrity verification")
        base_marker = read_json(
            REFERENCE / "semantic_features/main/development/evaluation/complete.json"
        )
        fit = read_json(path / "fit.json")
        if prediction["key"] != digest([fit["files"]["model.cbm"], base_marker["key"]]):
            raise ValueError(f"{name}: development provenance differs")
        orders[label] = np.load(path / "top100.npy", allow_pickle=False)
    stage4_path = reference / "models" / configs["stage4_selected"]
    orders["Stage 4 selected"] = np.load(stage4_path / "top100.npy", allow_pickle=False)
    feature = Features(dev.users, dev.items, dev.events, dev.cutoff)
    config = read_json(ROOT / "configs/stage1_selected.json")
    scores, _, ties = feature.score(config)
    orders["E06a"] = feature.rank(config, scores, ties)[:, :100]
    for name, result in configs["arms"].items():
        orders[name] = predict(out, name, result, dev, configs["stage4"]["threads"])
    _, colleague = source_modules()
    positions = {item: i for i, item in enumerate(dev.items)}
    histories = [[positions[i] for i in sorted(dev.history.get(user, {}))] for user in dev.users]
    for view in ("original", "template", "generated"):
        for encoder, suffix in (("TF-IDF", "-tfidf"), ("Qwen", "")):
            scores = colleague.centroid_scores(arrays[view + suffix], histories)
            orders[f"{view.title()} {encoder}"] = ranking(scores, popularity(dev))[:, :100]
    atomic_json(
        out / "analysis/catalog_mapping.json",
        {
            "items": dev.items,
            "users": dev.users,
            "protocol": dev.protocol["protocol_hash"],
        },
    )
    frames, rows, coverage = {}, [], []
    for name, ranks in orders.items():
        if ranks.shape != (2000, 100):
            raise ValueError(f"{name}: unexpected June top-100 shape")
        frame, metrics = evaluate_cf(ranks, dev.users, dev.items, dev.history, dev.truth)
        frames[name] = frame
        rows.append(
            dict(
                method=name,
                protocol=MAIN,
                stage="stage51",
                run_id=out.name,
                status="complete",
                **metrics,
            )
        )
        coverage.extend(diagnostics(ranks, dev, name, budgets=(20, 50, 100)))
        path = (
            out / ("models" if name in configs["arms"] else "comparisons") / name.replace(" ", "_")
        )
        atomic(path / "per_user_metrics.parquet", frame.to_parquet)
        if name not in configs["arms"]:
            atomic(
                path / "top100.npy",
                lambda p, order=ranks: np.save(p, order.astype(np.int16), allow_pickle=False),
            )
    results = pd.DataFrame(rows)
    write_csv(out / "stage51_results.csv", results)
    paired = paired_results(frames)
    write_csv(out / "analysis/bootstrap.csv", paired)
    write_csv(out / "analysis/candidate_coverage.csv", pd.DataFrame(coverage))
    write_csv(
        out / "analysis/subgroups.csv", subgroups(dev, base, orders, frames, arrays["fallback"])
    )
    semantic, providers = geometry(out, dev, arrays, source)
    cases = failure_cases(out, dev, orders, frames, documents, providers)
    old_results = pd.read_csv(REFERENCE / "stage5_results.csv")
    old_results = old_results[
        old_results.protocol.eq(MAIN)
        & old_results.method.isin(
            [
                "EASE Personalized Fallback",
                "Stage 4 " + configs["stage4_selected"],
                "Stage 4 " + read_json(reference / "selection.json")["primary"],
                "E25",
                "E26",
                "E27",
                "E28",
                "E29",
                "E30",
                "E30-without-content",
                "E30-shuffled",
            ]
        )
    ]
    stage4_results = pd.read_csv(ROOT / "results/stage4_results.csv", low_memory=False)
    exploratory = stage4_results[stage4_results.protocol.eq(MAIN)].nlargest(1, "ndcg_at_10")
    write_csv(out / "analysis/historical_baselines.csv", pd.concat([old_results, exploratory]))
    embedding = embedding_manifest["cache"]
    fit_seconds = {name: entry["fit"].get("seconds") for name, entry in configs["arms"].items()}
    atomic_json(
        out / "analysis/technical.json",
        {
            "fit_seconds": fit_seconds,
            "completed": len(configs["arms"]),
            "resumed": configs["resumed"],
            "optional_skipped": configs["skipped"],
            "failed": 0,
            "generation": generation["cache"],
            "embedding": embedding,
            "semantic_seconds": configs["semantic_seconds"],
            "analysis_seconds": perf_counter() - started,
            "reused": [provenance["stage4_reference"], provenance["stage5_reference"]],
            "frozen_counts": provenance["frozen_counts"],
        },
    )
    plot_columns = [
        "method",
        "ndcg_at_10",
        "ndcg_at_10_nonempty",
        "new_recall_at_10",
        "repeat_recall_at_10",
    ]
    representation = results[results.method.str.endswith(("TF-IDF", "Qwen"))]
    comparisons = paired[paired.metric.eq("ndcg_at_10")]
    comparisons = comparisons[
        [
            "control",
            "treatment",
            "delta",
            "relative",
            "low",
            "high",
            "improved",
            "degraded",
            "unchanged",
        ]
    ]
    conclusion = []
    for row in comparisons.itertuples():
        interval = (
            "интервал включает ноль"
            if row.low <= 0 <= row.high
            else "интервал лежит выше нуля"
            if row.low > 0
            else "интервал лежит ниже нуля"
        )
        conclusion.append(
            f"- {row.treatment} относительно {row.control}: Δ {row.delta:+.6f}, {interval}."
        )
    save_text(
        out / "stage51_llm_rec_fix.md",
        (
            "# FAR-Trans · Stage 5.1\n\n"
            "Протокол dev_vladislav_2000, июнь 2021. Обучение использует те же 929 226 строк, "
            "6 110 групп и 12 726 положительных строк, что Stage 5. "
            "Гиперпараметры взяты из сохранённых моделей, early stopping использует апрель.\n\n"
            "## Причина fallback\n\n"
            "Повторные ответы Stage 5 сохраняли JSON, который запрещал валидатор. "
            "Таблица отклонений и исходные ответы в root_cause/stage51_root_cause.md.\n\n"
            "## Генерация\n\n" + md_table(quality) + "\n\n"
            "## Представления\n\n"
            + md_table(representation[plot_columns])
            + "\n\n"
            + md_table(semantic)
            + "\n\n"
            "Совпадение категорий соседей характеризует геометрию эмбеддингов. "
            "Релевантность будущих покупок проверяется отдельной оценкой ranking.\n\n"
            "## Ранжирование\n\n"
            + md_table(results[~results.index.isin(representation.index)][plot_columns])
            + "\n\n## Парные сравнения\n\n"
            + md_table(comparisons)
            + "\n\n"
            "10 000 парных bootstrap-выборок с seed 42. Интервалы номинальные, "
            "множественные сравнения требуют осторожной интерпретации.\n\n"
            "## Выводы по июньской когорте\n\n" + "\n".join(conclusion) + "\n\n"
            "Для решения об использовании в Stage 6 нужны устойчивые эффекты относительно "
            "исходных описаний, шаблона и перестановки. Эти данные относятся к development.\n\n"
            "## Диагностика и артефакты\n\n"
            f"Обучено конфигураций: {len(configs['arms'])}. Переиспользовано checkpoints: "
            f"{len(configs['resumed'])}. Дополнительные seeds и refit пропущены. "
            f"Найдено примеров для {sum(v is not None for v in cases.values())} из {len(cases)} сценариев. "
            "Пустой пример в failure_cases.json означает отсутствие случая по заданному условию. "
            "Отчёты по подгруппам, покрытию, времени и provenance сохранены в analysis. "
            "Полные scores, Top-100 и метрики пользователей сохранены в models. "
            "Результаты локальных тестов и smoke находятся в results/stage51_checks.md.\n"
        ),
    )
    tracking = ROOT / "results/experiment_results.csv"
    with run_lock(ROOT / "results/stage51_tracking.lock"):
        prior = pd.read_csv(tracking, low_memory=False)
        new_rows = results[results.method.isin(configs["arms"])]
        replace = (
            prior.stage.eq("stage51")
            & prior.run_id.eq(out.name)
            & prior.method.isin(new_rows.method)
        )
        write_csv(tracking, pd.concat([prior.loc[~replace], new_rows], ignore_index=True))
    commit(out, report_key, outputs, marker=marker, seconds=perf_counter() - started)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
