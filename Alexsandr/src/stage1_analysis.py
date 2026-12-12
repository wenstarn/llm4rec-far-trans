"""Stage 1 cohort diagnostics, paired bootstrap, cases, and reproducible reports."""

import numpy as np
import pandas as pd

from .stage0_data import ROOT, digest, read_json, starter
from .stage0_eval import evaluate
from .stage1 import FAMILIES, MAIN, SEED, top_dict


def bootstrap(delta):
    rng = np.random.default_rng(SEED)
    values = np.concatenate(
        [delta[rng.integers(len(delta), size=(100, len(delta)))].mean(axis=1) for _ in range(100)]
    )
    low, high = np.percentile(values, [2.5, 97.5])
    return {"delta": float(delta.mean()), "low": float(low), "high": float(high), "n": len(delta)}


def user_groups(f):
    unique = (f.buy_count > 0).sum(axis=1)
    count = f.buy_count.sum(axis=1)
    last = np.min(np.nan_to_num(f.last_buy, nan=np.inf), axis=1)
    sell = (f.sell_count > 0).any(axis=1)
    return {
        "unique_buys": {
            "0": unique == 0,
            "1–3": (unique >= 1) & (unique <= 3),
            "4–10": (unique >= 4) & (unique <= 10),
            ">10": unique > 10,
        },
        "buy_events": {
            "0": count == 0,
            "1": count == 1,
            "2–5": (count >= 2) & (count <= 5),
            ">5": count > 5,
        },
        "recency": {
            "≤7": last <= 7,
            "8–30": (last > 7) & (last <= 30),
            "31–90": (last > 30) & (last <= 90),
            "91–180": (last > 90) & (last <= 180),
            ">180": (last > 180) & np.isfinite(last),
            "missing": ~np.isfinite(last),
        },
        "sell_history": {"without_sell": ~sell, "with_sell": sell},
        "sell_by_length": {
            "short_without_sell": (unique <= 3) & ~sell,
            "short_with_sell": (unique <= 3) & sell,
            "long_without_sell": (unique > 3) & ~sell,
            "long_with_sell": (unique > 3) & sell,
        },
    }


def labels_for(run, mask):
    f = run.features
    index = {i: ix for ix, i in enumerate(f.items)}
    return {
        u: {i for i in run.truth.get(u, ()) if mask[j, index[i]]} for j, u in enumerate(f.users)
    }


def case_record(run, u, old, new, ranks, scores, components, tag, delta, comparison=None):
    f = run.features
    uid = f.users[u]
    items = sorted(set(old) | set(new) | run.truth.get(uid, set()))
    index = {isin: i for i, isin in enumerate(f.items)}
    rank = {f.items[i]: r for r, i in enumerate(ranks[u], 1)}
    positions = {}
    for isin in items:
        i = index[isin]
        values = {k: float(a[u, i] if a.ndim == 2 else a[i]) for k, a in components.items()}
        age = f.last_buy[u, i]
        positions[isin] = dict(
            values,
            score=float(scores[u, i]),
            rank=rank[isin],
            buy_count=int(f.buy_count[u, i]),
            days_since_last_buy=float(age) if np.isfinite(age) else None,
        )
    truth = set(run.truth.get(uid, ()))
    old_hits = {i: p for p, i in enumerate(old, 1) if i in truth}
    new_hits = {i: p for p, i in enumerate(new, 1) if i in truth}
    return {
        "case": tag,
        "user_id": digest(["stage1-case", uid])[:16],
        "events": sorted(f._legacy_events.get(uid, [])),
        "truth": sorted(truth),
        "baseline": old,
        "model": new,
        "delta_ndcg": float(delta),
        "scores": positions,
        "comparison": comparison,
        "observation": f"Позиции релевантных ISIN в E01 {old_hits}, в модели {new_hits}.",
    }


def analyze(run, winners):
    f = run.features
    out = run.out / "analysis"
    out.mkdir(exist_ok=True)
    groups = user_groups(f)
    seen_buy, seen_sell = f.buy_count > 0, f.sell_count > 0
    masks = {
        "repeat": seen_buy,
        "new": ~seen_buy,
        "buy_sell": seen_buy & seen_sell,
        "buy_only": seen_buy & ~seen_sell,
        "sell_only": ~seen_buy & seen_sell,
        "last_sell": seen_sell & (~seen_buy | (f.last_sell < f.last_buy)),
    }
    truth = {key: labels_for(run, mask) for key, mask in masks.items()}
    subgroup, split, composition, cases, intervals = [], [], [], [], {}
    for family, config in winners.items():
        artifact = run.out / run.lookup[digest(config)]["artifact"]
        per = pd.read_parquet(artifact / "per_user_metrics.parquet")
        assert list(per.user_id) == list(f.users)
        scores, components, ties = f.score(config)
        ranks = f.rank(config, scores, ties)
        top = ranks[:, :10]
        pred = top_dict(f.users, f.items, top)
        np.savez_compressed(artifact / "scores.npz", scores=scores, **components)
        starter.json_file(artifact / "mappings.json", {"users": f.users, "items": f.items})
        if family == "E01":
            base, old_pred = per.ndcg_at_10.to_numpy(), pred
        delta = per.ndcg_at_10.to_numpy() - base
        if family in ("E03", "E04", "E05", "E06"):
            intervals[family] = bootstrap(delta)
        for axis, labels in groups.items():
            for group, mask in labels.items():
                sample = per.loc[mask]
                subgroup.append(
                    {
                        "family": family,
                        "axis": axis,
                        "group": group,
                        "n": len(sample),
                        "active": int(sample.active.sum()),
                        "ndcg": sample.ndcg_at_10.mean(),
                        "ndcg_active": sample.loc[sample.active, "ndcg_at_10"].mean(),
                        "recall": sample.recall_at_10.mean(),
                        "delta": delta[mask].mean() if mask.any() else None,
                    }
                )
        for category, relevant in truth.items():
            if category not in ("repeat", "new") and family not in ("E01", "E05"):
                continue
            p, summary = evaluate(pred, f.users, f.items, run.history, relevant)
            has_type = masks[category].any(axis=1)
            split.append(
                dict(
                    family=family,
                    category=category,
                    pairs=int(p.relevant_count.sum()),
                    users_with_history_category=int(has_type.sum()),
                    recommended_pairs=int(np.take_along_axis(masks[category], top, axis=1).sum()),
                    **{k: v for k, v in summary.items() if "candidate" not in k},
                )
            )
        distinct = np.unique(top).size
        composition.append(
            {
                "family": family,
                "repeat_share": np.take_along_axis(seen_buy, top, 1).mean(),
                "new_share": np.take_along_axis(~seen_buy, top, 1).mean(),
                "sell_only_share": np.take_along_axis(masks["sell_only"], top, 1).mean(),
                "unique_items": distinct,
                "catalog_coverage": distinct / len(f.items),
                "mean_historical_buyers": f.global_pop[top].mean(),
            }
        )
        if family in ("E01", "E02"):
            continue
        examples = {
            "improvement": (delta, delta > 0),
            "deterioration": (-delta, delta < 0),
            "unchanged_active": (base, (delta == 0) & per.active.to_numpy()),
        }
        comparisons = {}
        if family in ("E03", "E04"):
            examples["frequency_helped"] = (
                delta,
                (delta > 0)
                & np.array(
                    [
                        bool(truth["repeat"][uid] & (set(pred[uid]) - set(old_pred[uid])))
                        for uid in f.users
                    ]
                ),
            )
            fresher_lost = []
            for j, uid in enumerate(f.users):
                lost = (run.truth.get(uid, set()) & set(old_pred[uid])) - set(pred[uid])
                old_rank = old_pred[uid]
                new_rank = pred[uid]
                fresher_lost.append(
                    any(
                        f.last_buy[j, f.items.index(i)] < f.last_buy[j, f.items.index(new_rank[p])]
                        for i in lost
                        for p in (old_rank.index(i),)
                    )
                )
            examples["fresher_hit_displaced"] = (-delta, (delta < 0) & fresher_lost)
        if family == "E05":
            control = dict(config, alpha=0)
            cs, _, ct = f.score(control)
            ablation = top_dict(f.users, f.items, f.rank(control, cs, ct)[:, :10])
            nonzero = max(
                (r for r in run.records if r["family"] == "E05" and r["config"]["alpha"] != 0),
                key=lambda r: r["metrics"]["ndcg_at_10"],
            )
            nc = nonzero["config"]
            ns, components_nz, nt = f.score(nc)
            nz_ranks = f.rank(nc, ns, nt)
            nz_pred = top_dict(f.users, f.items, nz_ranks[:, :10])
            nz_metrics = pd.read_parquet(run.out / nonzero["artifact"] / "per_user_metrics.parquet")
            nz_values = nz_metrics.ndcg_at_10.to_numpy()
            nz_delta = nz_values - np.array(
                [starter.ndcg10(ablation[u], run.truth.get(u, set())) for u in f.users]
            )
            diagnostics = []
            for axis in ("unique_buys", "sell_history", "sell_by_length"):
                for group, mask in groups[axis].items():
                    if mask.any():
                        diagnostics.append(
                            {
                                "axis": axis,
                                "group": group,
                                "users": int(mask.sum()),
                                "active": int(nz_metrics.active.to_numpy()[mask].sum()),
                                "delta_vs_alpha_zero": float(nz_delta[mask].mean()),
                            }
                        )
            pd.DataFrame(diagnostics).to_csv(out / "sell_ablation.csv", index=False)
            starter.json_file(out / "sell_ablation_config.json", nc)
            for tag, differences in (("sell_helped", nz_delta), ("sell_hurt", -nz_delta)):
                if not (differences > 0).any():
                    cases.append({"family": family, "case": tag, "found": False})
                    continue
                j = int(np.argmax(differences))
                uid = f.users[j]
                comparison = {
                    "top10": ablation[uid],
                    "delta_ndcg": float(nz_delta[j]),
                    "config": nc,
                }
                cases.append(
                    dict(
                        family=family,
                        **case_record(
                            run,
                            j,
                            old_pred[uid],
                            nz_pred[uid],
                            nz_ranks,
                            ns,
                            components_nz,
                            tag,
                            nz_values[j] - base[j],
                            comparison,
                        ),
                    )
                )
        if family == "E06":
            control = config["personal"]
            cs, _, ct = f.score(control)
            ablation = top_dict(f.users, f.items, f.rank(control, cs, ct)[:, :10])
            helped, hurt = [], []
            for uid in f.users:
                before, after = set(ablation[uid]), set(pred[uid])
                helped.append(bool(truth["new"][uid] & (after - before)))
                hurt.append(bool(truth["repeat"][uid] & (before - after)))
            control_delta = per.ndcg_at_10.to_numpy() - np.array(
                [starter.ndcg10(ablation[u], run.truth.get(u, set())) for u in f.users]
            )
            examples["popularity_new_hit"] = (control_delta, np.array(helped))
            examples["popularity_repeat_displaced"] = (-control_delta, np.array(hurt))
            comparisons = {
                key: (ablation, control_delta)
                for key in ("popularity_new_hit", "popularity_repeat_displaced")
            }
            if not any(hurt):
                fusion = max(
                    (
                        r
                        for r in run.records
                        if r["config"]["id"] == "E06b" and r["config"]["beta"] > 0
                    ),
                    key=lambda r: r["metrics"]["ndcg_at_10"],
                )["config"]
                fs, fc, ft = f.score(fusion)
                fr = f.rank(fusion, fs, ft)
                fp = top_dict(f.users, f.items, fr[:, :10])
                displaced = [
                    truth["repeat"][uid] & (set(ablation[uid]) - set(fp[uid])) for uid in f.users
                ]
                if any(displaced):
                    fusion_ndcg = np.array(
                        [starter.ndcg10(fp[uid], run.truth.get(uid, set())) for uid in f.users]
                    )
                    lift = fusion_ndcg - (per.ndcg_at_10.to_numpy() - control_delta)
                    j = int(np.argmin(np.where(list(map(bool, displaced)), lift, np.inf)))
                    uid = f.users[j]
                    case = case_record(
                        run,
                        j,
                        old_pred[uid],
                        fp[uid],
                        fr,
                        fs,
                        fc,
                        "fusion_repeat_displaced",
                        fusion_ndcg[j] - base[j],
                        {"top10": ablation[uid], "delta_ndcg": float(lift[j]), "config": fusion},
                    )
                    case["displaced_relevant"] = sorted(displaced[j])
                    cases.append(dict(family=family, **case))
        for tag, (values, eligible) in examples.items():
            if not np.any(eligible):
                cases.append({"family": family, "case": tag, "found": False})
                continue
            j = int(np.argmax(np.where(eligible, values, -np.inf)))
            uid = f.users[j]
            comp = comparisons.get(tag)
            comparison = (
                {"top10": comp[0][uid], "delta_ndcg": float(comp[1][j])}
                if comp is not None
                else None
            )
            cases.append(
                dict(
                    family=family,
                    **case_record(
                        run,
                        j,
                        old_pred[uid],
                        pred[uid],
                        ranks,
                        scores,
                        components,
                        tag,
                        delta[j],
                        comparison,
                    ),
                )
            )
    for name, rows in (
        ("subgroups", subgroup),
        ("truth_parts", split),
        ("composition", composition),
    ):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    starter.json_file(out / "bootstrap.json", intervals)
    starter.json_file(out / "failure_cases.json", cases)
    feature_example = f.pair_features([f.users[0]], [f.items[0]], winners.values())
    starter.json_file(
        out / "feature_schema.json",
        {
            "columns": {k: str(v) for k, v in feature_example.dtypes.items()},
            "missing": "NaN for absent ages and intervals, zero counts, false flags",
            "sell_tau": 30,
            "popularity_tau": 30,
            "same_day": "No Sell ordering inferred for a day with both Buy and Sell",
        },
    )


def plots(out, rows, best, analysis):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    colors = "#315c82"

    def save(name, ylabel, xlabel=None):
        plt.ylabel(ylabel)
        if xlabel:
            plt.xlabel(xlabel)
        plt.grid(axis="y", alpha=0.2)
        plt.tight_layout()
        plt.savefig(figures / f"{name}.png", dpi=150)
        plt.close()

    metric = "nDCG@10 All"
    plt.bar(list(best), [r["metrics"]["ndcg_at_10"] for r in best.values()], color=colors)
    save("01_families", metric)

    def series(name, key, kinds, label):
        plt.figure()
        for kind in kinds:
            points = [r for r in rows if r["config"]["id"] == kind]
            if key == "beta":
                variants = {(r["config"]["measure"], r["config"]["window"]) for r in points}
            elif key == "window":
                variants = {(r["config"]["measure"], None) for r in points}
            else:
                variants = {None}
            for variant in sorted(variants, key=str):
                subset = (
                    points
                    if variant is None
                    else [
                        r
                        for r in points
                        if r["config"]["measure"] == variant[0]
                        and (key == "window" or r["config"]["window"] == variant[1])
                    ]
                )
                xy = [(r["config"][key], r["metrics"]["ndcg_at_10"]) for r in subset]
                if key == "window":
                    xy = [
                        (["7", "14", "30", "60", "90", "180", "вся"].index(str(x or "вся")), y)
                        for x, y in xy
                    ]
                    plt.xticks(range(7), ["7", "14", "30", "60", "90", "180", "вся"])
                x, y = zip(*sorted(xy), strict=True)
                plt.scatter(
                    x,
                    y,
                    label=kind
                    if variant is None
                    else f"{kind} {variant[0]}"
                    + (f" {variant[1] or 'all'}" if key == "beta" else ""),
                )
        plt.legend()
        save(name, metric, label)

    series("02_tau", "tau", ("E04b", "E04c"), "τ, дней")
    series("03_alpha", "alpha", ("E05a", "E05b"), "α")
    series("04_beta", "beta", ("E06b",), "β")
    series("05_popularity_window", "window", ("E06a",), "Окно, дней")
    groups = pd.read_csv(analysis / "subgroups.csv")
    length = groups.loc[groups.axis.eq("unique_buys") & groups.n.gt(0)]
    length.pivot(index="group", columns="family", values="ndcg").plot.bar(rot=0)
    save("06_history_length", metric, "Уникальные исторические покупки")
    parts = pd.read_csv(analysis / "truth_parts.csv")
    parts.loc[parts.category.isin(["new", "repeat"])].pivot(
        index="family", columns="category", values="recall_at_10"
    ).plot.bar(rot=0)
    save("07_new_repeat", "Recall@10 All")
    intervals = read_json(analysis / "bootstrap.json")
    center = np.array([v["delta"] for v in intervals.values()])
    bounds = np.array([[v["low"], v["high"]] for v in intervals.values()]).T
    plt.errorbar(center, list(intervals), xerr=np.abs(bounds - center), fmt="o", color=colors)
    plt.axvline(0, color="grey", linestyle="--")
    plt.xlabel("Δ nDCG@10 All")
    save("08_bootstrap", "Модель")


def report(out):
    out = out.resolve()
    best = read_json(out / "best_configs.json")
    winner_rows = best["winner_rows"]
    main = out / MAIN
    rows = read_json(main / "runs.json")
    analysis = main / "analysis"
    stats = pd.read_csv(out / "stage1_results.csv")
    timing = read_json(out / "timing.json")
    plots(out, rows, winner_rows, analysis)
    prefix = "../" + out.relative_to(ROOT).as_posix()
    selected = best["selected"]
    picked = winner_rows[selected]
    lines = [
        "# FAR-Trans Stage 1 — давность и частота покупок",
        "",
        (
            f"На июньской dev-выборке лидирует **{selected}** с nDCG@10 All "
            f"**{picked['metrics']['ndcg_at_10']:.4f}**. "
            f"Точный хеш протокола `{best['protocol_hash']}`."
        ),
        "",
        "## Реализация",
        "",
        (
            "Использованы табличный загрузчик, валидация замороженных выборок, правила очистки "
            "и evaluator Stage 0. E01 и E02 воспроизведены совместимым векторным ранжированием. "
            "Top‑10 и все агрегаты на трёх июньских подвыборках совпали с сохранёнными B03/B04. "
            "Для новых вариантов сортировка идёт по убыванию score, затем по числу уникальных "
            "покупателей и лексикографически по ISIN. E03c добавляет давность перед популярностью. "
            "В E05 отрицательные оценки идут после нулевых. E06a использует популярность только "
            "при нуле персонального score. E06b нормализует оба сигнала по eligible каталогу."
        ),
        "",
        (
            "E01/E02 используют обратную давность `1/(1+d)` для raw score. E03 считает Buy "
            "за всю историю или окно. E04 сравнивает `exp(-d/τ)` для последней покупки, "
            "сумму по покупкам и последнее затухание, умноженное на `log1p(count)`. "
            "E05 добавляет к сумме Buy затухающие Sell с весом α. E06 сравнивает "
            "оконную популярность при нулевом персональном score и взвешенную сумму "
            "min–max компонентов с весом β."
        ),
        "",
        (
            "Код находится в `src/stage1.py`, `src/stage1_features.py`, "
            "`src/stage1_analysis.py` и общем адаптере `src/stage0_data.py`. "
            "Синтетические проверки добавлены в `tests/test_stage1.py`."
        ),
        "",
        "## Основная таблица",
        "",
        "| ID | Параметры | nDCG All | nDCG Active | Recall All | MRR All | Δ от E01 | Время, с |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in winner_rows.items():
        m = row["metrics"]
        config = {k: v for k, v in row["config"].items() if k != "id"}
        gain = row["gains"]["ndcg_at_10"]["relative"]
        lines.append(
            f"| {key} | `{row['config']['id']} {config}` | {m['ndcg_at_10']:.4f} | "
            f"{m['ndcg_at_10_nonempty']:.4f} | {m['recall_at_10']:.4f} | "
            f"{m['mrr_at_10']:.4f} | {gain:+.2%} | {row['runtime']:.3f} |"
        )
    lines += [
        "",
        (
            f"[Полная таблица]({prefix}/stage1_results.csv). Время в таблице включает "
            "scoring, ranking и evaluation. Загрузка и вычисление признаков записаны отдельно."
        ),
        "",
        "## Гиперпараметры и устойчивость",
        "",
    ]
    for kind in ("E03a", "E03b", "E03c", "E04a", "E04b", "E04c", "E05a", "E05b", "E06a", "E06b"):
        candidates = [r for r in rows if r["config"]["id"] == kind]
        winner = max(candidates, key=lambda r: r["metrics"]["ndcg_at_10"])
        lines.append(f"- `{winner['config']}` → {winner['metrics']['ndcg_at_10']:.4f}.")
    global_row = next(
        r
        for r in rows
        if r["config"]["id"] == "E06a"
        and r["config"]["measure"] == "buyers"
        and r["config"]["window"] is None
    )
    most_recent = winner_rows["E06"]
    new_pop_gain = most_recent["metrics"]["ndcg_at_10"] - global_row["metrics"]["ndcg_at_10"]
    e06b = [r for r in rows if r["config"]["id"] == "E06b"]
    best_fusion = max(e06b, key=lambda r: r["metrics"]["ndcg_at_10"])
    best_sell = max(
        (r for r in rows if r["config"]["id"].startswith("E05") and r["config"]["alpha"] != 0),
        key=lambda r: r["metrics"]["ndcg_at_10"],
    )
    base_score = winner_rows["E01"]["metrics"]["ndcg_at_10"]
    frequency_score = winner_rows["E03"]["metrics"]["ndcg_at_10"]
    decay_score = winner_rows["E04"]["metrics"]["ndcg_at_10"]
    lines += [
        "",
        (
            f"Давность дала {base_score:.4f}, лучшая модель частоты {frequency_score:.4f}, "
            f"а сумма затухающих покупок {decay_score:.4f}. Лучшее насыщение частоты "
            "уступило сумме на июньском development. E04a измерен при одном τ. "
            "Затухание одной последней покупки монотонно, а расхождения с E01 "
            "возникают из-за порядка равных оценок."
        ),
        (
            f"Лучший ненулевой Sell-вес α={best_sell['config']['alpha']:g} дал "
            f"{best_sell['metrics']['ndcg_at_10']:.4f}. Максимум E05 достигнут при α=0. "
            "Раздельную сетку τ для покупок и продаж не запускали."
        ),
        (
            f"Глобальный fallback E06a по уникальным покупателям дал "
            f"{global_row['metrics']['ndcg_at_10']:.4f}. Прирост лучшего fallback над ним "
            f"составил {new_pop_gain:+.6f}. Для смешивания лучший β="
            f"{best_fusion['config']['beta']:g}. В проверенной сетке "
            "популярность принесла пользу при заполнении позиций с нулевым score."
        ),
        "",
        "| Протокол | E01 | E02 | E03 | E04 | E05 | E06 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pid, slab in stats.groupby("protocol_id", sort=False):
        if pid == MAIN:
            vals = [r["metrics"]["ndcg_at_10"] for r in winner_rows.values()]
        else:
            vals = [float(slab.loc[slab.family.eq(k)].iloc[0].ndcg_at_10) for k in FAMILIES]
        lines.append(f"| {pid} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    lines += [
        "",
        (
            "В таблице параметры перенесены с июня. Для E04 на исторических срезах "
            "дополнительно измерена полная сетка τ. Выборки 100 и 500 вложены в 2000."
        ),
        "",
    ]
    for pid, slab in stats.loc[stats.protocol_id.str.match(r"^\d")].groupby("protocol_id"):
        e04 = slab.loc[slab.experiment_id.isin(("E04b", "E04c"))]
        top = e04.loc[e04.ndcg_at_10.idxmax()]
        lines.append(f"- {pid}. Лучший E04 — `{top.hyperparameters}`, nDCG {top.ndcg_at_10:.4f}.")
    lines += [
        "",
        "## Подгруппы и состав рекомендаций",
        "",
        "| Группа | Users / Active | E01 nDCG | E05 nDCG | Лидер nDCG |",
        "|---|---:|---:|---:|---:|",
    ]
    groups = pd.read_csv(analysis / "subgroups.csv")
    for (axis, grp), frame in groups.loc[groups.n.gt(0)].groupby(["axis", "group"], sort=False):
        g = frame.set_index("family")
        lines.append(
            f"| {axis} · {grp} | {g.loc['E01', 'n']} / {g.loc['E01', 'active']} | "
            f"{g.loc['E01', 'ndcg']:.4f} | {g.loc['E05', 'ndcg']:.4f} | "
            f"{g.loc[selected, 'ndcg']:.4f} |"
        )
    lines += [
        "",
        "| Модель | Repeat Recall | New Recall | Repeat nDCG | New nDCG |",
        "|---|---:|---:|---:|---:|",
    ]
    parts = pd.read_csv(analysis / "truth_parts.csv")
    for k in FAMILIES:
        p = parts.loc[parts.family.eq(k)].set_index("category")
        lines.append(
            f"| {k} | "
            + " | ".join(
                f"{p.loc[cat, col]:.4f}"
                for col in ("recall_at_10", "ndcg_at_10")
                for cat in ("repeat", "new")
            )
            + " |"
        )
    lines += [
        "",
        (
            "Обе части используют исходный Top‑10 и отдельный ideal DCG. В показанных "
            "строках знаменатель 2000 для каждой части. В CSV также есть агрегаты по "
            "пользователям с непустой частью truth, числа пар, HitRate и категории Sell."
        ),
        "",
        (
            f"[Подгруппы]({prefix}/{MAIN}/analysis/subgroups.csv) · "
            f"[Части truth]({prefix}/{MAIN}/analysis/truth_parts.csv) · "
            f"[Состав рекомендаций]({prefix}/{MAIN}/analysis/composition.csv)"
        ),
        "",
        "## Paired bootstrap",
        "",
        "| Модель | Среднее Δ nDCG | Относительный прирост | Exploratory 95% CI |",
        "|---|---:|---:|---:|",
    ]
    for k, v in read_json(analysis / "bootstrap.json").items():
        gain = winner_rows[k]["gains"]["ndcg_at_10"]["relative"]
        lines.append(
            f"| {k} | {v['delta']:+.6f} | {gain:+.2%} | [{v['low']:+.6f}; {v['high']:+.6f}] |"
        )
    lines += [
        "",
        (
            "10 000 парных реплик по всем 2000 пользователям, percentile CI, seed 42. "
            "Интервалы exploratory, поскольку параметры подбирались на этой же выборке."
        ),
        "",
        "## Реальные ошибки и улучшения",
        "",
        (
            "[Разбор примеров](stage1_failure_analysis.md) содержит изменения попаданий и "
            "ссылку на транзакции, списки и компоненты score."
        ),
        "",
        "## Признаки и следующий этап",
        "",
        (
            "Метод `Features.pair_features` вычисляет частоты, давность, интервалы "
            "повторных покупок, Sell, популярность и оценки моделей для заданных пар. "
            "Даты и интервалы без наблюдений представлены NaN. При совпадении дня Buy и Sell "
            "порядок внутри дня неизвестен. Для CatBoostRanker признаки можно рассчитывать "
            "отдельно до каждой отсечки и присоединять к группам кандидатов по пользователю."
        ),
        "",
        (
            "Для следующего этапа стоит проверить сигнал пользователей со сходной "
            "историей покупок для новых ISIN. Отдельная оценка new-truth позволяет измерить "
            "этот вклад при сохранении сильного повторного baseline."
        ),
        "",
        "## Воспроизведение",
        "",
        f"- `{picked['config']}`.",
        f"- [Predictions]({prefix}/{MAIN}/{picked['artifact']}/predictions.parquet).",
        f"- [Per-user metrics]({prefix}/{MAIN}/{picked['artifact']}/per_user_metrics.parquet).",
        "- `uv run python -X faulthandler -m src.stage1 --checks`.",
        "- `uv run python -m src.stage1 --config configs/stage1_selected.json`.",
        "",
        "## Графики",
        "",
    ]
    sell_ablation = analysis / "sell_ablation.csv"
    if sell_ablation.exists():
        lines.extend(
            [
                "## Вклад продаж",
                "",
                f"Абляция лучшего ненулевого Sell-веса `{best_sell['config']}` относительно α=0.",
                "",
                "| Группа | Users / Active | Δ nDCG All |",
                "|---|---:|---:|",
            ]
        )
        for row in pd.read_csv(sell_ablation).itertuples():
            lines.append(
                f"| {row.group} | {row.users} / {row.active} | {row.delta_vs_alpha_zero:+.6f} |"
            )
        lines += ["", f"[Абляция Sell]({prefix}/{MAIN}/analysis/sell_ablation.csv).", ""]
    descriptions = {
        "01": "Лучшие конфигурации семейств на июньском development.",
        "02": "Проверенные τ для суммы затухающих покупок и для насыщения частоты.",
        "03": "Положительные и отрицательные веса Sell при общем τ.",
        "04": "Компромисс между персональным сигналом и популярностью при проверенных β.",
        "05": "Оконный fallback с отдельными рядами для покупателей и Buy-событий.",
        "06": "Различия по числу уникальных купленных ISIN при нулях у неактивных.",
        "07": "Recall на двух частях одного и того же исходного рейтинга.",
        "08": "Парные интервалы вокруг изменений относительно E01.",
    }
    for file in sorted((out / "figures").glob("*.png")):
        lines += [
            f"![{descriptions[file.name[:2]]}]({prefix}/figures/{file.name})",
            "",
            descriptions[file.name[:2]],
            "",
        ]
    lines += [
        "## Технические проверки",
        "",
        (
            f"Сохранено {timing['configurations']} оценок конфигураций на протоколах. "
            f"Время запуска {timing['seconds']:.1f} с. "
            f"На основном протоколе проверено {len(rows)} конфигураций. "
            "Срезы и списки пользователей Stage 0 сохранены. Августовский holdout "
            "в запуск не входил."
        ),
    ]
    checks = ROOT / "results/stage1_checks.md"
    if checks.exists():
        lines.extend(["", checks.read_text(encoding="utf-8-sig").strip()])
    (ROOT / "reports/stage1_recency_frequency.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    case_lines = [
        "# FAR-Trans Stage 1 — разбор ошибок",
        "",
        f"[Транзакции, truth, score и Top‑10]({prefix}/{MAIN}/analysis/failure_cases.json).",
        "",
        (
            "В строках с абляцией Δ показывает сравнение с соответствующей "
            "персональной моделью без Sell или с отключённой популярностью."
        ),
        "",
    ]
    for case in read_json(analysis / "failure_cases.json"):
        label = f"**{case['family']} · {case['case']}**"
        if case.get("found") is False:
            case_lines.append(f"- {label}. Подходящий пример не найден.")
        else:
            comp = case["comparison"]
            extra = f" Δ к абляции {comp['delta_ndcg']:+.4f}." if comp else ""
            if comp and "config" in comp:
                extra += f" Диагностический вариант `{comp['config']}`."
            case_lines.append(
                f"- {label}, пользователь `{case['user_id']}`. "
                f"Δ к E01 {case['delta_ndcg']:+.4f}.{extra} {case['observation']}"
            )
    (ROOT / "reports/stage1_failure_analysis.md").write_text(
        "\n".join(case_lines) + "\n", encoding="utf-8"
    )
