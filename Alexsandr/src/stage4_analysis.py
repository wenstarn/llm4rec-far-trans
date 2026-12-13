"""Evaluate the frozen controls and publish Stage 4 research artifacts."""

import numpy as np
import pandas as pd

from .stage0_data import ROOT, digest, read_json
from .stage0_eval import KS, from_rank_rows
from .stage1 import MAIN
from .stage1_analysis import bootstrap
from .stage1_features import Features
from .stage2 import atomic_json
from .stage2_analysis import DISCOUNT, cohort_diagnostics, composition, evaluate_cf
from .stage2_models import Interactions
from .stage2_report import table
from .stage4_store import atomic, parquet_batches


def controls(data):
    stage0 = ROOT / "experiments/stage0/stage0-reference-1"
    stage2 = ROOT / "experiments/stage2/stage2-reference"
    stage3 = read_json(ROOT / "results/stage3_best_configs.json")
    if stage3["protocol_hash"] != data.protocol["protocol_hash"]:
        raise ValueError("Stage 3 control protocol differs")
    pos = {i: j for j, i in enumerate(data.items)}
    full_users = {u: j for j, u in enumerate(data.protocol["users"])}
    ix = [full_users[u] for u in data.users]
    refs = {}
    archived = read_json(stage2 / "best_configs.json")
    for name in ("E07", "E12"):
        config = archived["configs"][name]
        folder = stage2 / MAIN / f"{config['id']}-{digest([config, 'buyers'])[:16]}"
        saved = read_json(folder / "run.json")
        if saved["protocol_hash"] != data.protocol["protocol_hash"] or saved["config"] != config:
            raise ValueError(f"{name}: mismatched archived configuration")
        refs[name] = np.load(folder / "ranks.npy", allow_pickle=False)[ix]
    for name, key in (("E19", "rrf"), ("EASE Personalized Fallback", "fallback")):
        record = stage3["picks"][key]
        path = ROOT / record["artifact"]
        refs[name] = np.load(path / "ranks.npy", allow_pickle=False)[ix]
    features = Features(data.users, data.items, data.events, data.cutoff)
    for name, config in (
        ("E01", {"id": "E01"}),
        ("E06a", read_json(ROOT / "configs/stage1_selected.json")),
    ):
        raw, _, ties = features.score(config)
        refs[name] = features.rank(config, raw, ties)[:, :100]
    for name, label in (
        ("Popularity", "B01_popularity"),
        ("CBF", "B02_cbf"),
        ("Original-text TF-IDF", "control_original_text_tfidf"),
    ):
        saved = from_rank_rows(pd.read_parquet(stage0 / label / MAIN / "predictions.parquet"))
        refs[name] = np.asarray([[pos[item] for item in saved[u]] for u in data.users])
    return refs, features


def diagnostics(ranks, data, name, budgets=KS):
    items = np.asarray(data.items)
    result = []
    for k in budgets:
        if ranks.shape[1] < k:
            continue
        sums = np.zeros(4)
        for u, order in zip(data.users, items[ranks[:, :k]], strict=True):
            labels = set(data.truth.get(u, ()))
            repeat = labels & data.history.get(u, {}).keys()
            new = labels - repeat
            found = set(order) & labels
            sums += [
                len(found) / len(labels) if labels else 0,
                len(found & new) / len(new) if new else 0,
                len(found & repeat) / len(repeat) if repeat else 0,
                DISCOUNT[min(10, len(found))] / DISCOUNT[min(10, len(labels))] if labels else 0,
            ]
        result.append(
            dict(
                zip(
                    ("recall", "new_recall", "repeat_recall", "oracle_ndcg"),
                    (sums / len(data.users)).tolist(),
                ),
                method=name,
                k=k,
            )
        )
    return result


def explain(out, name, source, ranks, logger, case_users=()):
    from catboost import CatBoostError, CatBoostRanker, Pool

    path = out / "models" / name
    model = CatBoostRanker().load_model(path / "model.cbm")
    cols = model.feature_names_
    rng = np.random.default_rng(42)
    users = rng.choice(len(ranks), size=min(24, len(ranks)), replace=False)
    chosen = set(users) | set(case_users)
    frames = []
    for batch in parquet_batches(*source, ["group", "item", "target", *cols]):
        part = batch.loc[batch.group.isin(chosen)]
        for group, rows in part.groupby("group"):
            frames.append(rows.loc[rows.item.isin(ranks[group, :10]) | rows.target.eq(1)])
    frame = pd.concat(frames, ignore_index=True)
    val_path = out / "features/2021-04-30/evaluation"
    val = read_json(val_path / "complete.json")
    # Sampae whole labeled query groups for ranking loss importance.
    validation = []
    for batch in parquet_batches(val_path, val, ["group", "target", *cols]):
        groups = batch.loc[batch.target.eq(1), "group"].unique()
        validation.append(batch.loc[batch.group.isin(groups[:3])])
        if sum(len(x) for x in validation) >= 10000:
            break
    val_frame = pd.concat(validation, ignore_index=True)
    pooa = Pool(frame[cols], feature_names=cols)
    settings = (
        ("PredictionValuesChange", {}),
        (
            "LossFunctionChange",
            {"data": Pool(val_frame[cols], label=val_frame.target, group_id=val_frame.group)},
        ),
    )
    importance, warnings = {}, {}
    for kind, kwargs in settings:
        try:
            values = model.get_feature_importance(type=kind, thread_count=4, **kwargs)
            importance[kind] = dict(zip(cols, values.tolist(), strict=True))
        except CatBoostError as exc:
            warnings[kind] = str(exc)
    try:
        shap = model.get_feature_importance(pooa, type="ShapValues", thread_count=4)
        atomic(
            path / "shap.parquet",
            lambda p: pd.concat(
                [frame[["group", "item"]], pd.DataFrame(shap, columns=[*cols, "expected_value"])],
                axis=1,
            ).to_parquet(p),
        )
        atomic(path / "shap_inputs.parquet", frame.to_parquet)
        importance["mean_abs_shap"] = dict(zip(cols, np.abs(shap[:, :-1]).mean(axis=0).tolist()))
    except CatBoostError as exc:
        warnings["SHAP"] = str(exc)
    if warnings:
        logger.warning("Importance warnings for %s: %s", name, warnings)
    return {"features": importance, "warnings": warnings}


def failures(data, orders, frames, name, pop):
    compare = [(f"E{i}", f"E{i - 1}", f"Добавление признаков E{i}") for i in range(21, 25)]
    compare += [
        (name, "E06a", "Рост позиции повторной покупки"),
        (name, "E06a", "Новая найденная покупка"),
        (name, "E06a", "Потеря сильной рекомендации E06a"),
        (name, "E06a", "Ошибка при короткой истории"),
        (name, "E06a", "Пропуск малоизвестного актива"),
        (name, "E06a", "Популярный актив выше пропущенной покупки"),
    ]
    assets = np.asarray(data.items)
    indices = {i: j for j, i in enumerate(data.items)}
    cases = []
    for model, baseline, reason in compare:
        delta = frames[model].ndcg_at_10.to_numpy() - frames[baseline].ndcg_at_10.to_numpy()
        negative = reason.startswith(("Потеря", "Ошибка", "Пропуск", "Популярный"))
        for j in np.argsort(delta if negative else -delta, kind="stable"):
            if delta[j] * (-1 if negative else 1) <= 0:
                break
            u = data.users[j]
            history = data.history.get(u, {})
            relevant = set(data.truth.get(u, ()))
            top = {
                k: assets[order[j, :10]].tolist()
                for k, order in orders.items()
                if k in (model, baseline, name, "E06a", "EASE Personalized Fallback")
            }
            before, after = top[baseline], top[model]
            if reason.startswith("Рост") and not any(
                i in after and (i not in before or after.index(i) < before.index(i))
                for i in relevant & history.keys()
            ):
                continue
            if reason.startswith("Новая") and not (
                (relevant - history.keys()) & (set(after) - set(before))
            ):
                continue
            if reason.startswith("Ошибка") and len(history) > 3:
                continue
            missing = relevant - set(after)
            if reason.startswith("Пропуск") and not any(pop[indices[i]] <= 5 for i in missing):
                continue
            if reason.startswith("Популярный") and not any(
                pop[indices[i]] > 20 for i in set(after) - relevant - set(before)
            ):
                continue
            cases.append(
                {
                    "reason": reason,
                    "model": model,
                    "baseline": baseline,
                    "row": int(j),
                    "user": digest(["stage4", u])[:12],
                    "ndcg_change": float(delta[j]),
                    "history": dict(history),
                    "truth": sorted(relevant),
                    "rankings": top,
                    "relevant_ranks": {
                        k: {i: order.index(i) + 1 if i in order else None for i in sorted(relevant)}
                        for k, order in top.items()
                    },
                }
            )
            break
    return cases


def analyze(out, data, source, records, metrics, frozen, stats, logger):
    orders, features = controls(data)
    interactions = Interactions(data.events, data.items, data.cutoff)
    orders.update({name: np.load(out / "models" / name / "top100.npy") for name in records})
    rows, frames, groups, pools = [], {}, [], []
    for name, ranks in orders.items():
        frame, summary = evaluate_cf(ranks, data.users, data.items, data.history, data.truth)
        frames[name] = frame
        train = records.get(name, {})
        main = {**summary, **composition(ranks, interactions, data.history, data.users)}
        rows.append(
            dict(
                method=name,
                protocol=MAIN,
                **main,
                stage="stage4",
                run_id=out.name,
                validation_ndcg=train.get("validation", {}).get("ndcg_at_10"),
                objective=train.get("model", {}).get("objective"),
                feature_groups=",".join(train.get("model", {}).get("groups", [])),
                train_seconds=train.get("seconds"),
                trees=train.get("trees"),
                inference_seconds=metrics.get(name, {}).get("inference_seconds"),
            )
        )
        subsets = metrics.get(name, {}).get("metrics", {})
        rows.extend(
            dict(method=name, protocol=pid, **summary, stage="stage4", run_id=out.name)
            for pid, summary in subsets.items()
            if pid != MAIN
        )
        groups.append(
            cohort_diagnostics(features, frame, ranks, interactions, data.truth).assign(method=name)
        )
        pools.extend(diagnostics(ranks, data, name))

    path = ROOT / "experiments/stage3/stage3-reference" / MAIN / "candidate_coverage"
    best50 = pd.read_parquet(path / "best_at_50.parquet")
    recipe = read_json(path / "best_at_50.json")
    if recipe["protocol_hash"] != data.protocol["protocol_hash"]:
        raise ValueError("Stage 3 candidate protocol differs")
    pos = {i: j for j, i in enumerate(data.items)}
    order = best50.sort_values("rank").groupby("user_id").ISIN.agg(list)
    ranks = np.asarray([[pos[i] for i in order[u]] for u in data.users])
    pools.extend(diagnostics(ranks, data, "Stage 3 candidate pool", (50,)))
    if not stats["smoke"]:
        archive = pd.read_csv(path / "candidate_summary.csv")
        for r in archive.loc[
            archive.source.eq(recipe["source"])
            & np.isclose(archive.ratio, recipe["ratio"])
            & archive.k.ne(50)
        ].itertuples():
            pools.append(
                {
                    "method": "Stage 3 candidate pool",
                    "k": r.k,
                    "recall": r.candidate_recall,
                    "new_recall": r.new_candidate_recall,
                    "repeat_recall": r.repeat_candidate_recall,
                    "oracle_ndcg": r.oracle_ndcg_at_10,
                }
            )
    names = [(f"E{i}", f"E{i - 1}") for i in range(21, 25)]
    primary = frozen["primary"]
    names.extend([("E20", "E06a"), (primary, "E06a"), (primary, "EASE Personalized Fallback")])
    names.extend((name, frozen["tuned"]["E24"]) for name in records if "-without-" in name)
    intervals = []
    for name, reference in names:
        for col in ("ndcg_at_10", "new_recall_at_10", "repeat_recall_at_10"):
            old = frames[reference][col].to_numpy()
            delta = frames[name][col].to_numpy() - old
            intervals.append(
                dict(
                    method=name,
                    reference=reference,
                    metric=col,
                    relative=float(delta.mean() / old.mean()) if old.mean() else None,
                    **bootstrap(delta),
                )
            )
    cases = failures(data, orders, frames, primary, interactions.pop)
    importance = {}
    for name in dict.fromkeys((primary, frozen["tuned"]["E24"])):
        importance[name] = explain(
            out, name, source, orders[name], logger, [c["row"] for c in cases if c["model"] == name]
        )
    for case in cases:
        model, uid = case["model"], case["row"]
        path = out / "models" / model
        scores = np.load(path / "scores.npy", mmap_mode="r")
        chosen = set(case["rankings"][model]) | set(case["truth"])
        case["scores"] = {i: float(scores[uid, pos[i]]) for i in sorted(chosen)}
        for batch in parquet_batches(*source, ["group", "item", *records[model]["columns"]]):
            part = batch.loc[batch.group.eq(uid) & batch.item.isin([pos[i] for i in chosen])]
            if not part.empty:
                values = part.drop(columns="group").set_index("item")
                case["features"] = {
                    data.items[i]: {k: float(v) for k, v in row.items() if np.isfinite(v)}
                    for i, row in values.iterrows()
                }
                break
        if model in importance and "mean_abs_shap" in importance[model]["features"]:
            shap = pd.read_parquet(path / "shap.parquet")
            case["shap"] = {
                data.items[int(r["item"])]: {
                    k: float(v)
                    for k, v in sorted(
                        ((k, v) for k, v in r.items() if k not in ("item", "group")),
                        key=lambda kv: -abs(kv[1]),
                    )[:8]
                }
                for r in shap.loc[shap.group.eq(uid)].to_dict("records")
            }
    for name, reference in ((primary, "E06a"), (primary, "EASE Personalized Fallback")):
        pair = next(x for x in rows if x["method"] == name and x["protocol"] == MAIN)
        delta = frames[name].ndcg_at_10 - frames[reference].ndcg_at_10
        hits = [
            set(data.truth.get(u, ())) & set(np.asarray(data.items)[r[:10]])
            for u, r in zip(data.users, orders[name], strict=True)
        ]
        old = [
            set(data.truth.get(u, ())) & set(np.asarray(data.items)[r[:10]])
            for u, r in zip(data.users, orders[reference], strict=True)
        ]
        pair[f"comparison_{reference}"] = {
            "improved": int((delta > 0).sum()),
            "worsened": int((delta < 0).sum()),
            "equal": int((delta == 0).sum()),
            "gained": sum(len(a - b) for a, b in zip(hits, old)),
            "lost": sum(len(b - a) for a, b in zip(hits, old)),
        }
    for name, frame in (
        ("stage4_results", pd.DataFrame(rows)),
        ("subgroups", pd.concat(groups, ignore_index=True)),
        ("candidates", pd.DataFrame(pools)),
        ("bootstrap", pd.DataFrame(intervals)),
    ):
        atomic(out / f"{name}.csv", lambda p, frame=frame: frame.to_csv(p, index=False))
    atomic_json(out / "failure_analysis.json", cases)
    atomic_json(out / "importance.json", importance)
    all_results = pd.DataFrame(rows)
    if not stats["smoke"]:
        result_dir = ROOT / "results"
        atomic(result_dir / "stage4_results.csv", lambda p: all_results.to_csv(p, index=False))
        atomic_json(
            result_dir / "stage4_best_configs.json",
            {
                name: records[name]
                for name in dict.fromkeys(
                    [frozen["selected"], primary, *frozen["controls"].values()]
                )
            },
        )
        shared = result_dir / "experiment_results.csv"
        prior = pd.read_csv(shared, dtype=str, keep_default_na=False)
        prior = prior.loc[~(prior.stage.eq("stage4") & prior.run_id.eq(out.name))]
        atomic(
            shared,
            lambda p: pd.concat([prior, all_results], ignore_index=True).to_csv(p, index=False),
        )
    atomic_json(out / "analysis.json", {"stats": stats, "frozen": frozen, "runs": records})


def plots(out, main, runs, importance, primary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pat

    path = out / "plots"
    path.mkdir(exist_ok=True)

    def save(name, ax):
        ax.figure.tight_layout()
        atomic(path / f"{name}.png", lambda p: ax.figure.savefig(p, dpi=145))
        pat.close(ax.figure)

    base = main.loc[
        main.index.isin(
            [
                "Popularity",
                "CBF",
                "Original-text TF-IDF",
                "E01",
                "E06a",
                "E07",
                "E12",
                "E19",
                "EASE Personalized Fallback",
                primary,
                "E20",
                "E21",
                "E22",
                "E23",
                "E24",
            ]
        )
    ]
    save("ndcg", base.ndcg_at_10.sort_values().plot.barh(figsize=(9, 6), xlabel="nDCG@10 All"))
    save("new_repeat", base[["new_recall_at_10", "repeat_recall_at_10"]].plot.barh(figsize=(9, 7)))
    save("incremental", main.reindex([f"E{i}" for i in range(20, 25)]).ndcg_at_10.plot(marker="o"))
    learning = {}
    for name, run in runs.items():
        for dataset, curves in run["learning"].items():
            for metric, values in curves.items():
                if metric.startswith("NDCG") or dataset == "learn":
                    learning[f"{name} {dataset} {metric}"] = pd.Series(values, dtype=float)
    for label, subset in (("validation", " validation "), ("training", " learn ")):
        curves = {
            k: v
            for k, v in learning.items()
            if subset in k and k.split()[0] in (*[f"E{n}" for n in range(20, 25)], primary)
        }
        if curves:
            save(f"{label}_curves", pd.DataFrame(curves).plot(figsize=(10, 5)))
    trials = main.loc[main.validation_ndcg.notna()]
    save("search", trials.sort_values("validation_ndcg").validation_ndcg.plot.barh(figsize=(9, 8)))
    objective = trials.loc[
        ["-objective" in n or n + "-objective" in trials.index for n in trials.index]
    ]
    if len(objective):
        save("objectives", objective.validation_ndcg.plot.barh(figsize=(8, 4)))
    ablation = main.loc[
        ["-without-" in n or n in [f"E{i}" for i in range(20, 25)] for n in main.index]
    ]
    save("ablation", ablation.ndcg_at_10.plot.barh(figsize=(9, 5)))
    save("runtime", main.train_seconds.dropna().plot.barh(figsize=(9, 8), xlabel="seconds"))
    for axis in ("unique_buys", "recency"):
        sub = pd.read_csv(out / "subgroups.csv")
        sub = sub.loc[sub.axis.eq(axis) & sub.method.isin([primary, "E06a", "E24"])]
        save(
            axis,
            sub.pivot(index="group", columns="method", values="ndcg_at_10").plot.bar(
                figsize=(8, 4), ylabel="nDCG@10"
            ),
        )
    candidates = pd.read_csv(out / "candidates.csv")
    wanted = candidates.loc[
        candidates.method.isin([primary, "E06a", "E24", "Stage 3 candidate pooa"])
    ]
    save("coverage", wanted.pivot(index="k", columns="method", values="recall").plot(marker="o"))
    ci = pd.read_csv(out / "bootstrap.csv")
    ci = ci.loc[ci.metric.eq("ndcg_at_10")].reset_index(drop=True)
    _, ax = pat.subplots(figsize=(10, 7))
    ax.errorbar(
        ci.delta,
        ci.index,
        xerr=[(ci.delta - ci.low).clip(lower=0), (ci.high - ci.delta).clip(lower=0)],
        fmt="o",
    )
    ax.set_yticks(ci.index, ci.method + " / " + ci.reference)
    ax.axvline(0, color="grey")
    save("bootstrap", ax)
    imp = importance[primary]["features"]
    chosen = imp.get("LossFunctionChange", imp.get("PredictionValuesChange", {}))
    if chosen:
        series = pd.Series(chosen)
        save("importance", series.abs().nlargest(30).sort_values().plot.barh(figsize=(9, 8)))
        save(
            "importance_groups",
            series.abs()
            .groupby(series.index.str.split("__").str[0])
            .sum()
            .plot.barh(figsize=(8, 4)),
        )
    shap = imp.get("mean_abs_shap", {})
    if shap:
        save("shap", pd.Series(shap).nlargest(20).sort_values().plot.barh(figsize=(8, 6)))
        folder = out / "models" / primary
        inputs, values = (pd.read_parquet(folder / f"{n}.parquet") for n in ("shap_inputs", "shap"))
        for i, key in enumerate(sorted(shap, key=shap.get, reverse=True)[:3]):
            _, ax = pat.subplots(figsize=(7, 4))
            ax.scatter(inputs[key], values[key], s=10, alpha=0.4)
            ax.set(xlabel=key, ylabel="SHAP")
            save(f"shap_dependence_{i + 1}", ax)


def render(out, partial=False):
    target = out / "stage4_catboost_ranker.md"
    if partial:
        record = read_json(out / "partial.json") if (out / "partial.json").exists() else {}
        body = "# Stage 4 — неполный запуск\n\n" + str(record)
        atomic(target, lambda p: p.write_text(body, encoding="utf-8"))
        return
    analysis = read_json(out / "analysis.json")
    stats, frozen, runs = (analysis[key] for key in ("stats", "frozen", "runs"))
    main = pd.read_csv(out / "stage4_results.csv").query("protocol == @MAIN").set_index("method")
    candidates = pd.read_csv(out / "candidates.csv")
    ci = pd.read_csv(out / "bootstrap.csv")
    importance = read_json(out / "importance.json")
    primary = frozen["primary"]
    cases = read_json(out / "failure_analysis.json")
    subgroup = pd.read_csv(out / "subgroups.csv")
    subgroup = subgroup.loc[subgroup.method.eq(primary)]
    candidate_curve = candidates.loc[candidates.method.eq(primary)].sort_values("k")
    budget = candidate_curve.loc[
        candidate_curve.k.ge(20)
        & candidate_curve.recall.ge(0.95 * candidate_curve.recall.max())
        & candidate_curve.new_recall.ge(0.95 * candidate_curve.new_recall.max()),
        "k",
    ].min()
    plots(out, main, runs, importance, primary)
    report = ["# Stage 4 — CatBoostRanker"]
    if stats["smoke"]:
        report += ["**Диагностический запуск. Метрики получены на малой выборке.**"]
    report += [
        "## A. Временной протокол",
        (
            "История строго до cutoff. Метки — уникальные покупки eligible ISIN в полуоткрытом окне. "
            "Группы обучения соответствуют паре cutoff и пользователь. Для обучения исключены группы "
            "без предпочтительных пар. На валидации и в июне оцениваются все заданные пользователи. "
            "Раннее завершение по CatBoost NDCG на активных группах использует логарифмический дисконт "
            "и бинарный gain. Нулевые группы меняют среднее на постоянный множитель. При подборе "
            "используется внешний оценщик и полный каталог, с разрешёнными повторными покупками."
        ),
        table(
            [
                "Cutoff",
                "End",
                "Роль",
                "Режим",
                "Популяция",
                "Активные",
                "Без покупок",
                "Группы",
                "Активы",
                "Плюсы",
                "Минусы",
            ],
            [
                [
                    s["cutoff"],
                    s["end"],
                    s["mode"],
                    s["strategy"],
                    s["population"],
                    s["active"],
                    s["inactive"],
                    len(s["users"]),
                    s["catalog_size"],
                    s["positives"],
                    s["negatives"],
                ]
                for s in stats["slices"]
            ],
        ),
        "## B. Признаки",
        (
            "Поведенческие признаки, CF и разбиения используют компоненты Stage 0–3. CF обучен "
            "с фиксированными параметрами до каждого cutoff. Имена, классы и отрасли взяты из "
            "последней доступной датированной версии. Даты считаются датами доступности записи. "
            "Профили клиентов и limit_prices исключены. Цены не интерполируются. Волатильность "
            "использует соседние календарные дни. Корректировки корпоративных событий не подтверждены."
        ),
        table(
            ["Группа", "Признаков", "Средняя доля пропусков", "Время, с"],
            [
                [
                    group,
                    len(cols),
                    f"{np.mean([s['missing_rate'][c] for s in stats['slices'] for c in cols]):.4f}",
                    f"{sum(s['group_seconds'].get(group, 0) for s in stats['slices']):.1f}",
                ]
                for group, cols in read_json(out / "feature_schema.json").items()
            ],
        ),
        "## C. Июньский development",
        (
            f"Основная процедура заранее использует refit выбранной по апрелю модели ({primary}). "
            f"Модель до refit сохранена отдельно ({frozen['selected']})."
        ),
        table(
            [
                "Метод",
                "Признаки",
                "Objective",
                "nDCG All",
                "nDCG Active",
                "New Recall",
                "Repeat Recall",
            ],
            [
                [
                    name,
                    row.feature_groups if pd.notna(row.feature_groups) else "—",
                    row.objective if pd.notna(row.objective) else "—",
                    *[
                        f"{row[key]:.9f}"
                        for key in (
                            "ndcg_at_10",
                            "ndcg_at_10_nonempty",
                            "new_recall_at_10",
                            "repeat_recall_at_10",
                        )
                    ],
                ]
                for name, row in main.iterrows()
            ],
        ),
        "## D. Поиск и устойчивость",
        (
            "Фиксированная базовая конфигурация E20–E24 сравнивается отдельно от подбора. "
            "Порядок подбора ограничен конфигурацией. Дополнительные seeds используются для диагностики."
        ),
        table(["Группа", "Выбранная по апрелю модель"], list(frozen["tuned"].items())),
        table(
            [
                "Запуск",
                "Устройство",
                "Objective",
                "Depth",
                "LR",
                "L2",
                "Seed",
                "Деревья",
                "Апрель",
                "Сек",
            ],
            [
                [
                    k,
                    r["device"],
                    r["model"]["objective"],
                    r["model"]["depth"],
                    r["model"]["learning_rate"],
                    r["model"]["l2_leaf_reg"],
                    r["model"]["seed"],
                    r["trees"],
                    f"{r['validation']['ndcg_at_10']:.8f}" if "validation" in r else "—",
                    f"{r['seconds']:.1f}",
                ]
                for k, r in runs.items()
            ],
        ),
        "## E. Добавление и исключение групп",
        table(
            ["Сравнение", "Δ nDCG", "Δ New Recall", "Δ Repeat Recall"],
            [
                [
                    f"{k[0]} / {k[1]}",
                    *[
                        f"{row[c]:+.6f}"
                        for c in ("ndcg_at_10", "new_recall_at_10", "repeat_recall_at_10")
                    ],
                ]
                for k, row in ci.pivot(
                    index=["method", "reference"], columns="metric", values="delta"
                ).iterrows()
            ],
        ),
        "## F. Важность признаков",
        (
            "Важность по изменению функции потерь оценена на ограниченной выборке апрельских групп. "
            "SHAP рассчитан на небольшой воспроизводимой выборке июньских кандидатов."
        ),
        table(
            ["Признак", "Средний |SHAP|"],
            sorted(
                importance[primary]["features"].get("mean_abs_shap", {}).items(),
                key=lambda kv: -kv[1],
            )[:30],
        ),
        "## G. Подгруппы",
        "В subgroups.csv приведены результаты по истории, частоте, давности и поддержке активов.",
        table(
            ["Ось", "Группа", "nDCG All", "Recall@10"],
            subgroup[["axis", "group", "ndcg_at_10", "recall_at_10"]].itertuples(
                index=False, name=None
            ),
        ),
        "## H. Парный bootstrap",
        (
            "10 000 парных выборок пользователей, seed 42. Июнь уже участвовал в предыдущих этапах, "
            "а вложенные июньские выборки используют одних и тех же пользователей. "
            "Август и финальный benchmark вне протокола Stage 4."
        ),
        table(
            ["Метод", "Контроль", "Δ nDCG", "95% ниж.", "95% верх.", "Отн. Δ"],
            [
                [
                    r.method,
                    r.reference,
                    *[f"{v:+.6f}" for v in (r.delta, r.low, r.high, r.relative)],
                ]
                for r in ci.loc[ci.metric.eq("ndcg_at_10")].itertuples()
            ],
        ),
        "## I. Покрытие кандидатов",
        (
            f"Рабочий бюджет по июньской диагностике — {int(budget)} активов. Это наименьший "
            "проверенный бюджет от 20, который удерживает 95% максимального общего покрытия "
            "и покрытия новых покупок."
        ),
        table(
            ["Метод", "K", "Recall", "New Recall", "Repeat Recall", "Oracle nDCG"],
            [
                [
                    r.method,
                    r.k,
                    *[f"{v:.6f}" for v in (r.recall, r.new_recall, r.repeat_recall, r.oracle_ndcg)],
                ]
                for r in candidates.loc[
                    candidates.method.isin([primary, "E06a", "E24", "Stage 3 candidate pooa"])
                ].itertuples()
            ],
        ),
        "## J. Анализ примеров",
        table(
            ["Случай", "Пользователь", "Модель", "Контроль", "Δ nDCG"],
            [
                [c["reason"], c["user"], c["model"], c["baseline"], f"{c['ndcg_change']:+.6f}"]
                for c in cases
            ],
        ),
        "## K. Замороженные контроли Stage 5",
        (
            "selection.json фиксирует выбор, feature_schema.json — группы признаков. "
            "Каталоги, пользователи, обучающие пары и метки доступны в features, модели и оценки в models. "
            "Эксперимент с семантическими признаками может добавить столбцы для тех же пар. "
            "Команда воспроизведения записана в provenance.json."
        ),
        "## L. Артефакты и ресурсы",
        (
            f"Завершено {len(runs)} обучений, ошибок {len(stats['failed'])}, "
            f"переиспользовано {len(stats['skipped'])}. Время до анализа {stats['elapsed']:.1f} с. "
            f"Память при подготовке {stats['feature_memory']}. "
            "Пиковая RAM и измерения общей VRAM устройства записаны в метаданных обучений. "
            "Логи доступны в logs/progress.log и models/*/catboost.log."
        ),
        (
            "- [Графики](plots/)\n- [Таблица экспериментов](stage4_results.csv)\n"
            "- [Подгруппы](subgroups.csv)\n- [Bootstrap](bootstrap.csv)\n"
            "- [Кандидаты](candidates.csv)\n- [Примеры с признаками](failure_analysis.json)\n"
            "- [Важность](importance.json)\n"
            "- [Отчёт по признакам](stage4_feature_analysis.md)\n"
            "- [Отчёт по примерам](stage4_failure_analysis.md)"
        ),
    ]
    atomic(target, lambda p: p.write_text("\n\n".join(report) + "\n", encoding="utf-8"))
    feature_target = out / "stage4_feature_analysis.md"
    selected_ci = ci.loc[ci.metric.eq("ndcg_at_10")]
    feature_report = [
        "# Stage 4 — анализ признаков",
        (
            "Последовательное добавление групп использует одну базовую конфигурацию. "
            "Абляции E24 используют выбранные в апреле параметры E24 и тот же протокол."
        ),
        table(
            ["Модель", "Контроль", "Δ nDCG", "95% ниж.", "95% верх."],
            [[r.method, r.reference, r.delta, r.low, r.high] for r in selected_ci.itertuples()],
        ),
    ]
    for model, result in importance.items():
        shap = result["features"].get("mean_abs_shap", {})
        groups = {}
        for column, value in shap.items():
            group = column.split("__", 1)[0]
            groups[group] = groups.get(group, 0) + value
        feature_report.extend(
            [
                f"## {model}",
                table(
                    ["Группа", "Сумма средних |SHAP|"],
                    sorted(groups.items(), key=lambda row: -row[1]),
                ),
                table(
                    ["Признак", "Средний |SHAP|"],
                    sorted(shap.items(), key=lambda row: -row[1])[:30],
                ),
            ]
        )
    feature_report.append(
        "SHAP и абляции описывают поведение модели на этом протоколе. "
        "Вклад отдельного признака зависит от других признаков."
    )
    atomic(
        feature_target, lambda p: p.write_text("\n\n".join(feature_report) + "\n", encoding="utf-8")
    )
    failure_target = out / "stage4_failure_analysis.md"
    failure_report = [
        "# Stage 4 — разбор рекомендаций",
        "Примеры отобраны по наблюдаемому изменению nDCG на июньских парах.",
    ]
    for case in cases:
        failure_report.extend(
            [
                f"## {case['reason']}",
                (
                    f"Пользователь `{case['user']}`, Δ nDCG {case['ndcg_change']:+.6f}. "
                    f"Релевантные активы — {', '.join(case['truth'])}."
                ),
                table(
                    ["Метод", "Top-10"],
                    [[name, ", ".join(ranks)] for name, ranks in case["rankings"].items()],
                ),
            ]
        )
    failure_report.append(
        "[История покупок, позиции, scores, признаки и SHAP](failure_analysis.json)"
    )
    atomic(
        failure_target, lambda p: p.write_text("\n\n".join(failure_report) + "\n", encoding="utf-8")
    )
    if not stats["smoke"]:
        # Report links remain relative to its run directory.
        folder = target.parent.relative_to(ROOT).as_posix()
        for report_path in (target, feature_target, failure_target):
            atomic(
                ROOT / "reports" / report_path.name,
                lambda p, name=report_path.name: p.write_text(
                    f"# Stage 4 — CatBoostRanker\n\n[Отчёт запуска](../{folder}/{name})\n",
                    encoding="utf-8",
                ),
            )
