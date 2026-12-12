"""Generate the Stage 3 Russian report and plots from checkpointed measurements."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .stage0_data import ROOT, read_json
from .stage1 import MAIN
from .stage2_report import table

NDCG = "ndcg_at_10"
NEW = "new_recall_at_10"
REPEAT = "repeat_recall_at_10"
METRICS = (NDCG, "ndcg_at_10_nonempty", NEW, REPEAT)


def fmt(value):
    return "—" if value is None or pd.isna(value) else f"{value:.6f}"


def graphs(folder, rows, selected, controls, candidates, historical, intervals, ablation):
    folder.mkdir(exist_ok=True)
    records = [
        (label, m)
        for label, m in controls.items()
        if label in ("Popularity", "CBF", "Original-text TF-IDF", "E01", "E06a", "E07", "E12")
    ]
    records.extend(
        (k, row["metrics"])
        for k, row in selected.items()
        if k in {"E14", "E15", "E16", "E17", "E18", "E19", "fallback", "history"}
    )

    def save(fig, ax, name, title, xlabel="", ylabel=""):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.22)
        fig.tight_layout()
        fig.savefig(folder / f"{name}.png", dpi=150)
        plt.close(fig)

    def bar(name, title, data, metric=NDCG):
        if not len(data):
            return
        fig, ax = plt.subplots(figsize=(9, max(3.2, 0.37 * len(data))))
        ax.barh([n for n, _ in data], [v for _, v in data], color="#32658b")
        ax.invert_yaxis()
        save(fig, ax, name, title, metric)

    def line(name, title, frame, group, x, y, xlabel):
        if frame.empty:
            return
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for label, group_rows in frame.groupby(group):
            ordered = group_rows.groupby(x, as_index=False)[y].max().sort_values(x)
            ax.plot(ordered[x], ordered[y], marker="o", markersize=3, label=str(label))
        ax.legend(fontsize=8, loc="best")
        save(fig, ax, name, title, xlabel, y)

    bar("01_leaders", "Контроли и лидеры E14–E19", [(k, m[NDCG]) for k, m in records])
    pairs = [
        r
        for r in rows
        if r["config"]["experiment"]
        in ("E14a", "E14b", "E15a", "E15b", "E15c", "E15d", "E16", "E17")
    ]
    pair_frame = pd.DataFrame(
        [
            dict(
                family=r["config"]["experiment"],
                weight=1 - r["config"]["weights"]["E06a"],
                mode=r["config"]["normalization"] + "/" + r["config"]["support"],
                **r["metrics"],
            )
            for r in pairs
        ]
    )
    if not pair_frame.empty:
        raw = pair_frame[pair_frame["mode"].eq("minmax/fixed")]
        line("02_weight_ndcg", "Парные гибриды с min-max", raw, "family", "weight", NDCG, "Вес CF")
        subset = raw.loc[raw.family.isin(["E14a", "E15d", "E16", "E17"])]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
        for ax, metric in zip(axes, (NEW, REPEAT), strict=True):
            for family, group in subset.groupby("family"):
                group = group.sort_values("weight")
                ax.plot(group.weight, group[metric], label=family)
            ax.set(xlabel="Вес CF", ylabel=metric)
            ax.legend()
        save(fig, axes[0], "03_weight_recall", "Новые покупки", "Вес CF", NEW)
        mixed = pair_frame.query("0 < weight < 1")
        norm = mixed.groupby(["family", "mode"])[NDCG].max().unstack()
        ax = norm.plot.bar(figsize=(10, 4.5), rot=0)
        save(ax.figure, ax, "04_normalization", "Максимум nDCG в каждом режиме", "", NDCG)
    bar(
        "05_fusion",
        "Weighted fusion и RRF",
        [(k, selected[k]["metrics"][NDCG]) for k in ("weighted", "multi", "rrf") if k in selected],
    )
    rrf = pd.DataFrame(
        [
            dict(k=r["config"]["k"], support=r["config"]["support"], **r["metrics"])
            for r in rows
            if r["config"]["normalization"] == "rrf"
        ]
    )
    line("06_rrf_k", "RRF по k и типу входного ранга", rrf, "support", "k", NDCG, "k")
    fallbacks = {}
    for row in rows:
        c = row["config"]
        if c.get("method") == "personalized":
            label = "+".join(c["weights"]) + (" / hard" if c["soft"] is None else " / soft")
            fallbacks[label] = max(fallbacks.get(label, 0), row["metrics"][NDCG])
    if fallbacks:
        bar(
            "07_fallback",
            "Персонализированный fallback",
            [("E06a", controls["E06a"][NDCG]), *sorted(fallbacks.items())],
        )
    if not candidates.empty:
        pool50 = candidates.query("k == 50")
        bar(
            "08_candidate_coverage",
            "Candidate Recall при K=50",
            [
                (f"{r.source} / {r.ratio:g}", r.candidate_recall)
                for r in pool50.itertuples()
                if r.ratio != 0
            ],
            "Candidate Recall",
        )
    if not historical.empty:
        line(
            "09_historical",
            "Устойчивость на исторических срезах",
            historical,
            "selection",
            "cutoff",
            NDCG,
            "Cutoff",
        )
    if not intervals.empty:
        ci = intervals.query("control == 'E06a' and metric == @NDCG").drop_duplicates("selection")
        ci = ci.loc[
            ci.selection.isin(["E14", "E15", "E16", "E17", "E18", "E19", "fallback", "history"])
        ]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.errorbar(ci.delta, ci.selection, xerr=[ci.delta - ci.low, ci.high - ci.delta], fmt="o")
        ax.axvline(0, color="gray", linewidth=1)
        save(fig, ax, "10_bootstrap", "Парные bootstrap-интервалы 95%", "Δ nDCG к E06a")
    if not ablation.empty:
        bar(
            "11_ablation",
            "Абляция многокомпонентного гибрида",
            list(zip(ablation.comparison, ablation[NDCG])),
            NDCG,
        )
    if records:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        scatter = pd.DataFrame([r["metrics"] for r in rows])
        ax.scatter(scatter[NEW], scatter[REPEAT], s=10, alpha=0.25, label="конфигурации")
        for label in ("E06a", "weighted", "rrf", "fallback", "new_truth", "history"):
            metrics = controls.get(label)
            if label in selected:
                metrics = selected[label]["metrics"]
            if metrics:
                ax.scatter(metrics[NEW], metrics[REPEAT], label=label)
        ax.legend()
        save(fig, ax, "12_recall_tradeoff", "Компромисс новых и повторных покупок", NEW, REPEAT)


def optional_csv(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def report(out):
    out = Path(out).resolve()
    main = out / MAIN
    catalog = read_json(out / "best_configs.json")
    selected = catalog["picks"]
    controls = read_json(main / "controls.json")
    baselines = pd.read_csv(ROOT / "experiments/stage0/stage0-reference-1/experiment_results.csv")
    names = {
        "popularity": "Popularity",
        "cbf": "CBF",
        "original_text_cbf": "Original-text TF-IDF",
    }
    baseline = baselines.loc[
        baselines.protocol.eq(MAIN) & baselines.run_id.eq("stage0-reference-1")
    ]
    for row in baseline.to_dict("records"):
        if row["method"] in names:
            controls[names[row["method"]]] = row
    if "Original-text TF-IDF" not in controls:
        match = baseline.loc[baseline.method.str.contains("tfidf", case=False)]
        if len(match):
            controls["Original-text TF-IDF"] = match.iloc[0].to_dict()
    rows = [read_json(p) for p in sorted(main.glob("*/*/run.json"))]
    coverage = optional_csv(main / "candidate_coverage/candidate_summary.csv")
    intervals = optional_csv(main / "bootstrap.csv")
    ablation = optional_csv(main / "ablation.csv")
    replay = []
    for sibling in [out, *(path for path in out.parent.iterdir() if path != out)]:
        req = sibling / "request.json"
        if not req.exists():
            continue
        fixed = read_json(req).get("best_configs")
        if sibling != out and (not fixed or Path(fixed).resolve() != out / "best_configs.json"):
            continue
        for path in sibling.glob("*/best_configs.json"):
            pid = path.parent.name
            if pid == MAIN:
                continue
            picks = read_json(path)["picks"]
            known = read_json(path.parent / "controls.json")
            for key in ("E01", "E06a", "weighted", "rrf", "fallback", "history"):
                m = known.get(key) if key in known else picks.get(key, {}).get("metrics")
                if m is not None:
                    replay.append(dict(cutoff=pid, selection=key, **m))
    stability = pd.DataFrame(replay).drop_duplicates()
    historical = stability.loc[stability.cutoff.str.startswith("20")] if replay else stability
    graphs(out / "plots", rows, selected, controls, coverage, historical, intervals, ablation)

    header = (
        "ID",
        "Метод",
        "Компоненты и веса",
        "Нормализация",
        "nDCG All",
        "nDCG Active",
        "New Recall",
        "Repeat Recall",
    )
    summary = []
    for k in ("Popularity", "CBF", "Original-text TF-IDF", "E01", "E06a", "E07", "E12"):
        if k in controls:
            summary.append((k, "контроль", "—", "—", *(fmt(controls[k].get(m)) for m in METRICS)))
    for k, row in selected.items():
        c = row["config"]
        description = ", ".join(f"{n}={w:.6g}" for n, w in c["weights"].items())
        extra = c.get("adaptive") or (
            f"k={c['k']}"
            if "k" in c
            else (f"soft={c['soft']}" if c.get("method") and c["soft"] is not None else "")
        )
        if extra:
            description += f" ({extra})"
        summary.append(
            (
                k,
                c["experiment"],
                description,
                f"{c['normalization']} / {c['support']}",
                *(fmt(row["metrics"][m]) for m in METRICS),
            )
        )
    relative = Path("..") / out.relative_to(ROOT)
    link = relative.as_posix()
    best = selected.get("overall")
    baseline_ndcg = controls["E06a"][NDCG]
    statements = []
    if best:
        delta = best["metrics"][NDCG] - baseline_ndcg
        statements.append(
            f"Лидер development среди проверенных конфигураций — {best['config']['experiment']}, "
            f"nDCG@10 {fmt(best['metrics'][NDCG])}, Δ к E06a {delta:+.6f}."
        )
    for k in ("E14", "E15", "E16", "E17", "E18", "E19", "multi", "fallback", "history"):
        if k in selected:
            row = selected[k]
            gains = row["ndcg_gains"]
            m = row["metrics"]
            statements.append(
                f"- {k} ({row['config']['experiment']}) — Δ nDCG к E06a "
                f"{gains['E06a']['absolute']:+.6f} ({gains['E06a']['relative']:+.2%}), "
                f"к E01 {gains['E01']['absolute']:+.6f}. "
                f"New Recall {fmt(m[NEW])}, Repeat Recall {fmt(m[REPEAT])}."
            )
    blended = [
        r
        for r in rows
        if r["config"]["experiment"].startswith(("E14", "E15", "E16", "E17"))
        and "method" not in r["config"]
        and 0 < r["config"]["weights"].get("E06a", 0) < 1
    ]
    for label, rows_for_mode in (
        ("min-max с raw support", [r for r in blended if r["config"]["normalization"] == "minmax"]),
        (
            "rank с raw support",
            [
                r
                for r in blended
                if r["config"]["normalization"] == "rank" and r["config"]["support"] == "fixed"
            ],
        ),
        ("rank по полным standalone", [r for r in blended if r["config"]["support"] == "full"]),
        ("Sequential fallback", [r for r in rows if r["config"]["experiment"] == "E17_fallback"]),
        (
            "добавление Association Rules",
            [
                r
                for r in rows
                if r["config"]["experiment"] in ("E18_H7", "E18_H8")
                and any(k.startswith("E11") and w > 0 for k, w in r["config"]["weights"].items())
            ],
        ),
    ):
        if rows_for_mode:
            row = max(rows_for_mode, key=lambda r: r["metrics"][NDCG])
            statements.append(
                f"- Лучший результат для «{label}» — "
                f"{fmt(row['metrics'][NDCG])}, "
                f"Δ к E06a {row['ndcg_gains']['E06a']['absolute']:+.6f}."
            )
    if "new_truth" in selected:
        row = selected["new_truth"]
        m = row["metrics"]
        statements.append(
            f"- Максимум New Recall {fmt(m[NEW])} получен при nDCG {fmt(m[NDCG])} "
            f"и Repeat Recall {fmt(m[REPEAT])}. У E06a эти показатели равны "
            f"{fmt(controls['E06a'][NEW])}, {fmt(baseline_ndcg)} и "
            f"{fmt(controls['E06a'][REPEAT])} соответственно."
        )
    lines = [
        "# FAR-Trans — Stage 3. Hybrid Scoring",
        "",
        "## A. Реализация",
        "",
        (
            "Stage 3 использует срезы и evaluator Stage 0, признаки и bootstrap Stage 1, "
            "сохранённые модели и метрики Stage 2. Отрицательные поддерживаемые scores сохраняются. "
            "Raw fusion применяет единый recent popularity fallback к парам без полезного сигнала. "
            "Полные standalone-ранги включают исходный fallback каждого источника. "
            "Для raw rank применяются средние ранги при равных значениях. Постоянные строки "
            "обнуляются при нормализации, а hard fallback сохраняет наблюдаемый CF support."
        ),
        "",
        f"Протокол `{catalog['protocol_hash']}`. Dataset `{catalog['dataset_version']}`.",
        "",
        "## B. Основные результаты",
        "",
        table(header, summary),
        "",
        (
            f"[Все конфигурации]({link}/stage3_results.csv) · "
            f"[Источники и хеши]({link}/{MAIN}/sources.json) · "
            f"[Нормализации]({link}/{MAIN}/normalization.json) · [Графики]({link}/plots)"
        ),
        "",
        "## C. Fusion и подгруппы",
        "",
        *[item for entry in statements for item in (entry, "")],
        "",
        (
            f"[Состав рекомендаций]({link}/{MAIN}/composition.json) · "
            f"[Подгруппы]({link}/{MAIN}/subgroups.csv)"
        ),
        "",
        "## D. Candidate coverage",
        "",
    ]
    if not coverage.empty:
        top = coverage.query("k == 50").sort_values("candidate_recall", ascending=False)
        pool = read_json(main / "candidate_coverage/best_at_50.json")
        delta = (
            pool["candidate_recall"] - top.loc[top.source.eq("E06a"), "candidate_recall"].iloc[0]
        )
        lines.extend(
            [
                (
                    f"Лучший пул K=50 использует {pool['source']} с долей E06a {pool['ratio']:.0%}. "
                    f"Δ Candidate Recall к E06a {delta:+.6f}."
                ),
                "",
                table(
                    ("Источник", "Доля E06a", "K", "Recall", "New", "Repeat", "Oracle nDCG"),
                    [
                        (
                            r.source,
                            f"{r.ratio:.0%}",
                            r.pool_size,
                            *(
                                fmt(x)
                                for x in (
                                    r.candidate_recall,
                                    r.new_candidate_recall,
                                    r.repeat_candidate_recall,
                                    r.oracle_ndcg_at_10,
                                )
                            ),
                        )
                        for r in top.itertuples()
                    ],
                ),
                "",
                (
                    f"[Все бюджеты, добавленные и потерянные hits]({link}/{MAIN}/"
                    "candidate_coverage/candidate_summary.csv)"
                ),
            ]
        )
    else:
        lines.append("Для этого запуска таблица candidate coverage отсутствует.")
    lines.extend(["", "## E. Историческая устойчивость и вложенные выборки", ""])
    if replay:
        keys = ["E01", "E06a", "weighted", "rrf", "fallback", "history"]
        pivot = stability.pivot_table(
            index="cutoff", columns="selection", values=NDCG, aggfunc="first"
        )
        lines.append(
            table(
                ("Протокол", *keys),
                [(pid, *(fmt(row.get(k)) for k in keys)) for pid, row in pivot.iterrows()],
            )
        )
        if not historical.empty:
            past = historical.pivot_table(
                index="cutoff", columns="selection", values=NDCG, aggfunc="first"
            )
            counts = {
                k: int((past[k] > past["E06a"]).sum())
                for k in ("weighted", "rrf", "fallback")
                if k in past and "E06a" in past
            }
            lines.extend(
                [
                    "",
                    "Выигрыши у E06a на исторических срезах — "
                    + ", ".join(f"{k} {n}/{len(past)}" for k, n in counts.items())
                    + ".",
                ]
            )
    else:
        lines.append("Оценка зафиксированных конфигураций на дополнительных срезах ожидается.")
    lines.extend(["", "## F. Парный bootstrap", ""])
    if not intervals.empty:
        ci = intervals.query("control == 'E06a' and metric == @NDCG")
        lines.append(
            table(
                ("Выбор", "Δ nDCG", "2,5%", "97,5%"),
                [(r.selection, fmt(r.delta), fmt(r.low), fmt(r.high)) for r in ci.itertuples()],
            )
        )
        lines.extend(
            [
                "",
                (
                    "10 000 парных реплик по пользователям, seed 42. Интервалы exploratory, "
                    "поскольку гиперпараметры выбирались на той же выборке. Вложенные выборки "
                    "пересекаются."
                ),
                "",
                f"[Все метрики и контроли]({link}/{MAIN}/bootstrap.csv)",
            ]
        )
    lines.extend(["", "## G. Абляции", ""])
    if not ablation.empty:
        lines.append(
            table(
                ("Вариант", "Δ nDCG", "Δ New", "Δ Repeat", "Δ Candidate Recall@50"),
                [
                    (
                        r.comparison,
                        *(
                            fmt(getattr(r, "delta_" + col))
                            for col in (NDCG, NEW, REPEAT, "candidate_recall_at_50")
                        ),
                    )
                    for r in ablation.itertuples()
                ],
            )
        )
    lines.extend(
        [
            "",
            "## H. Разбор ошибок",
            "",
            (
                "[Примеры с позициями, компонентами и фактическими labels]"
                "(stage3_failure_analysis.md)"
            ),
            "",
            "## I. Точные конфигурации",
            "",
            (
                f"[JSON с весами и путями к predictions и per-user metrics]"
                f"({link}/best_configs.json)"
            ),
            "",
            "## J. Следующий этап",
            "",
            (
                "Интерфейс `src.stage3_features.hybrid_pair_features` выдаёт raw и нормированные "
                "сигналы, support, согласие рангов и признаки фиксированных гибридов. "
                "Для исторического обучения следует использовать независимые признаки "
                "источников и заранее заданные веса или веса, полученные out-of-fold "
                "из предшествующих данных. Июньские выбранные веса предназначены для оценки."
            ),
            "",
            (
                "Сохраняйте E06a как основной контроль. EASE hard fallback и support-aware RRF "
                "служат дополнительными июньскими контролями при сравнении с обучаемым ranker. "
                "Для первых опытов с признаками приоритетны recency и seen-item, EASE support и raw, "
                "E07 и E12. E08 полезен для покрытия пула K=50. Оцените избыточность близких "
                "Item2Item-вариантов и сигналов ассоциативных правил по ablation на будущем ranker. "
                "Потенциальная роль ranker — сохранить высокие позиции повторных покупок и выбирать "
                "CF-источник для остальных активов с учётом support и давности истории."
            ),
            "",
            "## K. Артефакты и воспроизведение",
            "",
            (
                f"Сохранено {len(rows)} июньских оценок, включая абляции. "
                "Каждая оценка содержит checkpoint, Top-10 и per-user metrics. "
                "Для лидеров дополнительно записан Top-100."
            ),
            "",
            "[Команды PowerShell и resume](../README.md#stage-3-hybrid-scoring)",
            "",
            "[Проверки, ограничения и время выполнения](../results/stage3_checks.md)",
            "",
        ]
    )
    reports = ROOT / "reports"
    (reports / "stage3_hybrid_scoring.md").write_text("\n".join(lines), encoding="utf-8")
    examples = read_json(main / "failure_analysis.json")
    failure = ["# FAR-Trans — Stage 3. Разбор ошибок", ""]
    for label, example in examples.items():
        failure.extend([f"## {label}", ""])
        if example is None:
            failure.extend(["В проверенном сравнении подходящий случай отсутствует.", ""])
            continue
        positions = [(x["ISIN"], x["E06a"], x["hybrid"]) for x in example["relevant_ranks"]]
        failure.extend(
            [
                (
                    f"Пользователь `{example['user']}`, Δ nDCG к E06a "
                    f"{example['delta_vs_e06a']:+.6f}."
                ),
                "",
                table(("Релевантный ISIN", "Ранг E06a", "Ранг гибрида"), positions),
                "",
                "E06a Top-10 — " + ", ".join(example["e06a_top10"]),
                "",
                "Hybrid Top-10 — " + ", ".join(example["hybrid_top10"]),
                "",
            ]
        )
    failure.append(f"[История покупок, настройки и scores]({link}/{MAIN}/failure_analysis.json)")
    (reports / "stage3_failure_analysis.md").write_text("\n".join(failure) + "\n", encoding="utf-8")
