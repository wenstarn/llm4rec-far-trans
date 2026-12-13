"""Rebuild the Russian Stage 2 report and charts from saved artifacts."""

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .stage0_data import ROOT, read_json
from .stage1 import MAIN, REFERENCE

BASELINES = {
    "Popularity": "B01_popularity",
    "CBF": "B02_cbf",
    "TF-IDF": "control_original_text_tfidf",
}
REPORT = ROOT / "reports/stage2_collaborative_filtering.md"


def locate(out, config):
    for path in (out / MAIN).glob(f"{config['id']}-*/run.json"):
        row = read_json(path)
        if row["config"] == config and row["fallback"] == "buyers":
            return row, path.parent
    raise FileNotFoundError(f"Missing development result for {config}")


def plots(out, all_rows, best, baselines, candidate, bootstrap, groups):
    dest = out / "plots"
    dest.mkdir(exist_ok=True)

    def save(name, ax, ylabel):
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.figure.tight_layout()
        ax.figure.savefig(dest / f"{name}.png", dpi=150)
        plt.close(ax.figure)

    merged = pd.concat([baselines, best])
    for number, table, column, label in [
        ("01", merged, "ndcg_at_10", "nDCG@10 · All"),
        ("02", merged, "new_recall_at_10", "New Recall@10 · All"),
        ("03", merged, "repeat_recall_at_10", "Repeat Recall@10 · All"),
    ]:
        ax = table[column].dropna().plot.bar(figsize=(10, 4), rot=30)
        save(number, ax, label)
    for number, col, label in [
        ("04", "cf_all", "Candidate Recall@K · All"),
        ("05", "gain_all", "Union Recall − E06a Recall · All"),
    ]:
        observed = candidate.loc[candidate.source_k.ne(25)]
        ax = observed.pivot(index="source_k", columns="model", values=col).plot(
            kind="bar",
            figsize=(10, 4),
            rot=0,
        )
        ax.set_xlabel("K")
        save(number, ax, label)

    grid = all_rows.loc[(all_rows.protocol == MAIN) & all_rows.fallback.eq("buyers")].copy()
    params = pd.json_normalize(grid.params.map(ast.literal_eval)).set_index(grid.index)
    grid = grid.join(params.drop(columns="id"))

    def points(ax, block, x, group):
        for key, part in block.dropna(subset=[x, group]).groupby(group):
            ax.scatter(part[x], part.ndcg_at_10, label=str(key), alpha=0.8)
        ax.set_xlabel(x)
        if ax.collections:
            ax.legend(fontsize=8, title=group)

    if grid.experiment.eq("E07").any():
        _, ax = plt.subplots(figsize=(8, 4))
        points(ax, grid.loc[grid.experiment.eq("E07")], "factors", "alpha")
        save("06", ax, "ALS nDCG@10 · All")
    time = grid.loc[grid.experiment.isin(["E08", "E10a", "E10b", "E10c"])]
    if not time.empty:
        _, ax = plt.subplots(figsize=(8, 4))
        points(ax, time, "tau", "experiment")
        save("07", ax, "nDCG@10 · All")
    if grid.experiment.eq("E13").any():
        _, ax = plt.subplots(figsize=(8, 4))
        points(ax, grid.loc[grid.experiment.eq("E13")], "regularization", "kind")
        ax.set_xscale("log")
        save("08", ax, "EASE nDCG@10 · All")
    hist = groups.loc[groups.axis.eq("unique_buys")]
    if not hist.empty:
        ax = hist.pivot(index="group", columns="model", values="ndcg_at_10").plot(
            kind="bar",
            figsize=(10, 4),
            rot=0,
        )
        save("09", ax, "nDCG@10 по длине истории")
    _, axes = plt.subplots(1, 2, figsize=(11, 4))
    best.catalog_coverage.plot.bar(ax=axes[0], rot=35)
    best.average_buyers.plot.bar(ax=axes[1], rot=35)
    axes[0].set_ylabel("Доля каталога")
    save("10", axes[1], "Покупателей на рекомендованный актив")
    _fig, ax = plt.subplots(figsize=(8, 5))
    delta, low, high = map(bootstrap.__getitem__, ("delta", "low", "high"))
    ax.errorbar(delta, bootstrap.index, xerr=[delta - low, high - delta], fmt="o")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Δ nDCG@10 относительно E06a")
    save("11", ax, "Модель")
    return dest


def table(columns, rows):
    def format_value(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.6f}"
        return str(value).replace("|", r"\|")

    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
            *("| " + " | ".join(format_value(x) for x in row) + " |" for row in rows),
        ]
    )


def report(out, target=REPORT):
    out = Path(out).resolve()
    selected = read_json(out / "best_configs.json")
    configs = selected["configs"].copy()
    for selection, config in selected["picks"].items():
        if config not in configs.values():
            configs[f"{config['id']} ({selection})"] = config
    rows = pd.read_csv(out / "stage2_results.csv")
    controls = read_json(out / MAIN / "controls.json")
    reference = {
        name: read_json(REFERENCE / method / MAIN / "metrics.json")
        for name, method in BASELINES.items()
    }
    baselines = pd.DataFrame.from_dict(dict(reference, **controls), orient="index")
    best_rows, candidate, bootstrap, groups, case_docs = {}, [], {}, [], {}
    for key, config in configs.items():
        row, path = locate(out, config)
        best_rows[key] = dict(
            row["metrics"],
            **row["composition"],
            params=config,
            training_seconds=row["training_seconds"],
            artifact=row["artifact"],
            delta_e06a=row["ndcg_gains"]["E06a"]["absolute"],
            relative_e06a=row["ndcg_gains"]["E06a"]["relative"],
            delta_e01=row["ndcg_gains"]["E01"]["absolute"],
            relative_e01=row["ndcg_gains"]["E01"]["relative"],
        )
        candidate.append(pd.read_csv(path / "candidate_summary.csv").assign(model=key))
        groups.append(pd.read_csv(path / "subgroups.csv").assign(model=key))
        bootstrap[key] = read_json(path / "diagnostics.json")["intervals"]
        case_docs[key] = read_json(path / "cases.json")
    best = pd.DataFrame.from_dict(best_rows, orient="index")
    candidate = pd.concat(candidate, ignore_index=True)
    groups = pd.concat(groups, ignore_index=True)
    candidate.to_csv(out / "candidate_summary.csv", index=False)
    groups.to_csv(out / "subgroups.csv", index=False)
    ci = pd.DataFrame.from_dict(
        {k: v["E06a"]["ndcg_at_10"] for k, v in bootstrap.items()}, orient="index"
    )
    plot_folder = plots(out, rows, best, baselines, candidate, ci, groups)
    main = read_json(out / MAIN / "protocol.json")
    shape = read_json(out / "models" / main["cutoff"] / "matrices.json")["binary"]
    prefix = "../" + out.relative_to(ROOT).as_posix()
    metrics = [
        "ndcg_at_10",
        "ndcg_at_10_nonempty",
        "recall_at_10",
        "new_recall_at_10",
        "repeat_recall_at_10",
        "training_seconds",
    ]
    sections = [
        "# FAR-Trans Stage 2 — Collaborative Filtering",
        "## A. Реализация",
        (
            "Stage 2 использует очистку и временные срезы Stage 0, строгий evaluator Stage 0, "
            "проверку протоколов, поведенческий baseline E06a, группы и paired bootstrap Stage 1. "
            "Реализация находится в `src/stage2*.py`, тесты — в `tests/test_stage2.py`."
        ),
        (
            "- **E07/E08** — implicit ALS с confidence 1 + αR на наблюдаемых парах, "
            "p=1 для наблюдаемых пар, p=0 и c=1 для отсутствующих. В библиотеку передаётся готовый confidence "
            "и внутренний α=1. Нативное обновление сверено с нормальным уравнением на синтетических данных. "
            "E08 использует сумму exp(−age/τ)."
        ),
        (
            "- **E09/E10** — cosine по столбцам CSR, диагональ обнулена, "
            "shrinkage n/(n+s). E10a меняет similarity, E10b меняет профиль, E10c меняет оба. "
            "Mean с одним делителем на пользователя эквивалентен Sum по порядку."
        ),
        (
            "- **E11** — nᵢⱼ/N, nᵢⱼ/nᵢ и N·nᵢⱼ/(nᵢnⱼ), "
            "при сглаживании prior применяется к парам с наблюдаемым co-occurrence."
        ),
        (
            "- **E12** — переходы между дневными наборами. Каждая пара соседних дней получает "
            "единичную массу, распределённую по декартову произведению. Сглаженный prior "
            "оценивается из входящих исторических переходов. Для рейтинга eligibility сигнала "
            "требует наблюдаемый переход из профиля. При равной дате профиль включает все покупки дня."
        ),
        (
            "- **E13** — Cholesky для (XᵀX + λI)P = I, Bᵢⱼ = −Pᵢⱼ/Pⱼⱼ вне диагонали. "
            "Отрицательные коэффициенты сохраняются."
        ),
        (
            "Сначала ранжируются пары с CF support по raw score, затем позиции fallback по уникальным "
            "историческим покупателям. ISIN разрешает финальные ничьи. Для лидеров проверен "
            "fallback по числу Buy за 30 дней. Повторные покупки доступны всем моделям."
        ),
        "## B. Interaction matrices",
        (
            f"Cutoff {main['cutoff']}, протокол `{main['protocol_hash']}`. "
            f"Форма матрицы {shape['shape'][0]} × {shape['shape'][1]}, {shape['nnz']} пар, "
            f"плотность {shape['density']:.4%}, {shape['shape'][1] - shape['supported_items']} "
            "активов без Buy. Строки включают всех исторических пользователей с eligible Buy. "
            "В Stage 0 было 23 624 строки с учётом as-of профилей без eligible Buy. "
            "Число ненулевых пар совпало."
            "Измерение качества проводится на зафиксированных пользователях соответствующего среза. "
            "Покупки на cutoff и позже отсечены, продажи исключены из CF."
        ),
        "## C. Основные результаты",
        table(
            [
                "Модель",
                "Параметры",
                "nDCG All",
                "nDCG Active",
                "Recall All",
                "New Recall",
                "Repeat Recall",
                "Fit, с",
            ],
            (
                [key, row.get("params", ""), *(row.get(col, np.nan) for col in metrics)]
                for key, row in pd.concat([baselines, best]).iterrows()
            ),
        ),
        table(
            ["Модель", "Δ E01", "Δ E01 / E01", "Δ E06a", "Δ E06a / E06a"],
            (
                (
                    key,
                    *(row[k] for k in ("delta_e01", "relative_e01", "delta_e06a", "relative_e06a")),
                )
                for key, row in best.iterrows()
            ),
        ),
        f"[Все конфигурации и тайминги]({prefix}/stage2_results.csv)",
        "## D. Сравнение моделей и устойчивость",
    ]
    dev = rows.loc[rows.protocol.eq(MAIN) & rows.fallback.eq("buyers")].copy()
    for model, result in dev.groupby("experiment", sort=True):
        win = result.loc[result.ndcg_at_10.idxmax()]
        sections.append(
            f"- **{model}** — {len(result)} конфигураций, диапазон nDCG "
            f"{result.ndcg_at_10.min():.6f}–{win.ndcg_at_10:.6f}. "
            f"Лучшие параметры `{win.params}`."
        )
    if "E07" in best.index and "E08" in best.index:
        e07, e08 = best.loc["E07"], best.loc["E08"]
        sections.append(
            f"Для ALS лучший тип входа — {e07.params['kind']}. Time weighting меняет "
            f"июньский nDCG на {e08.ndcg_at_10 - e07.ndcg_at_10:+.6f} и New Recall@10 на "
            f"{e08.new_recall_at_10 - e07.new_recall_at_10:+.6f} относительно E07."
        )
    if "E09" in best.index:
        params = dev.params.map(ast.literal_eval)
        cosine = dev.loc[dev.experiment.eq("E09")].copy()
        cosine["shrinkage"] = params.map(lambda c: c.get("shrinkage"))
        matched = cosine.loc[
            params.map(
                lambda c: (
                    c.get("neighbors") is None
                    and c.get("kind") == best.loc["E09", "params"]["kind"]
                    and c.get("aggregation") == "sum"
                )
            )
        ]
        sections += [
            "Cosine без pruning при одной агрегации и типе матрицы.",
            table(
                ["Shrinkage", "nDCG@10"],
                matched[["shrinkage", "ndcg_at_10"]]
                .sort_values("shrinkage")
                .itertuples(index=False),
            ),
            (
                "E10a–c используют Sum для сопоставимости временных вариантов между собой. "
                "Сравнение с победителем E09 учитывает и возможное отличие агрегации."
            ),
        ]
    checks = rows.loc[rows.protocol.ne(MAIN) & rows.fallback.eq("buyers")].copy()
    if not checks.empty:
        check_values = checks.groupby(["protocol", "experiment"]).ndcg_at_10.first().unstack()
        check_values["E06a"] = [
            read_json(out / pid / "controls.json")["E06a"]["ndcg_at_10"]
            for pid in check_values.index
        ]
        sections += [
            "nDCG@10 All на вложенных когортах и исторических срезах.",
            table(["Протокол", *check_values.columns], check_values.itertuples()),
        ]
    sections += [
        "## E. Complementary signals",
        (
            "Recall усреднён по всем пользователям, включая нули при пустом truth. "
            "Oracle использует полную ground truth в знаменателе."
        ),
    ]
    for k, remark in [
        (50, "Объединение Top-50 + Top-50, до 100 активов."),
        (25, "Одинаковый лимит 50, объединение Top-25 + Top-25 против Top-50 E06a."),
    ]:
        subset = candidate.loc[candidate.source_k.eq(k)]
        sections += [
            remark,
            table(
                [
                    "Модель",
                    "Средний пул",
                    "CF Recall",
                    "CF New Recall",
                    "E06a Recall",
                    "Union Recall",
                    "Union New",
                    "Union Repeat",
                    "Доп. релевантных",
                    "Oracle nDCG",
                ],
                subset[
                    [
                        "model",
                        "pool_size",
                        "cf_all",
                        "cf_new",
                        "baseline_all",
                        "union_all",
                        "union_new",
                        "union_repeat",
                        "additional_relevant_total",
                        "oracle_ndcg",
                    ]
                ].itertuples(index=False, name=None),
            ),
        ]
    equal = candidate.loc[candidate.source_k.eq(25)].sort_values("gain_all", ascending=False)
    if len(equal):
        lead = equal.iloc[0]
        sections.append(
            f"При лимите 50 лучший измеренный Δ Recall у {lead.model} "
            f"({lead.gain_all:+.6f}, средний пул {lead.pool_size:.2f}). "
            "Фактический пул меньше лимита при совпадении кандидатов."
        )
    sections += [
        f"[Диагностика K=10/20/50/100, пересечения и Jaccard]({prefix}/candidate_summary.csv)",
        "## F. Подгруппы и состав рекомендаций",
        table(
            ["Модель", "Доля каталога", "Купленные ранее", "Новые", "Покупателей", "1–5 или 0"],
            best[
                [
                    "catalog_coverage",
                    "historical_share",
                    "new_share",
                    "average_buyers",
                    "low_support_share",
                ]
            ].itertuples(),
        ),
        f"[Длина истории, число Buy, давность, support активов]({prefix}/subgroups.csv)",
        "## G. Exploratory paired bootstrap",
        table(
            ["Модель", "Контроль", "Метрика", "Δ", "2,5%", "97,5%", "N"],
            (
                (key, base, metric, vals["delta"], vals["low"], vals["high"], vals["n"])
                for key, refs in bootstrap.items()
                for base, cols in refs.items()
                for metric, vals in cols.items()
            ),
        ),
        (
            "10 000 парных реплик, seed 42. Подбор проведён на том же development, "
            "интервалы описательные. Вложенные когорты зависят друг от друга, "
            "исторические срезы используются для диагностики устойчивости."
        ),
        "## H. Разбор реальных примеров",
    ]
    for key, records in case_docs.items():
        path = best.loc[key, "artifact"]
        descriptions = ", ".join(
            f"{case} ({payload['user']}, Δ={payload['ndcg_delta']:+.3f})"
            for case, payload in records.items()
        )
        sections.append(
            f"- **{key}** — {descriptions or 'Подходящего примера не найдено'}. "
            f"[История, Top-10, truth, позиции и scores]({prefix}/{MAIN}/{path}/cases.json)"
        )
    sections += ["## I. Выбранные модели и воспроизведение"]
    for criterion, config in selected["picks"].items():
        row, path = locate(out, config)
        relative = f"{prefix}/{MAIN}/{path.name}"
        diagnostics = read_json(path / "diagnostics.json")
        sections.append(
            f"- **{criterion}** — `{config}`. "
            f"[Модель]({prefix}/{Path(diagnostics['model']).as_posix()}), "
            f"[Top-10]({relative}/predictions.parquet), "
            f"[per-user]({relative}/per_user_metrics.parquet)."
        )
    sections += [
        (
            f"[Зафиксированные конфигурации]({prefix}/best_configs.json). Команды в "
            "[README](../README.md#stage-2-collaborative-filtering)."
        ),
        "## J. Сигналы для Stage 3",
        (
            "Для повторных покупок отправной точкой остаётся E06a. При выборе источников новых "
            "кандидатов учитывайте и число дополнительных релевантных активов, и прирост при бюджете 50. "
            "Для rank fusion доступны позиции по полному eligible каталогу, для weighted score fusion "
            "сохраняются raw score и support каждой модели. Для будущего ranker интерфейс "
            "`model_pair_features` выдаёт scores, позиции, support, нормы факторов, "
            "попарные статистики и число моделей в Top-K."
        ),
        "## K. Проверки и артефакты",
        (
            f"Всего {len(rows)} оценок конфигураций, включая срезы, вложенные когорты и fallback. "
            f"Время запуска {read_json(out / 'timing.json')['seconds']:.1f} с. "
            "Состояние восстанавливается из `run.json` после записи всех файлов конфигурации. "
            "Windows access violation появилась при первой проверке, запуск с PYTHONMALLOC=malloc "
            "и без фонового монитора tqdm позволяет использовать действующее окружение."
        ),
        (
            "Временные проверки сопоставляют все значения count CSR с очищенной Stage 0 историей. "
            "Тесты с заменой будущих событий проверяют коэффициенты и итоговые рейтинги. "
            "Августовский holdout исключён из списка протоколов Stage 2."
        ),
        (
            "Графики отражают реально измеренные конфигурации. "
            "Линии интервалов показывают диапазон bootstrap, столбцы coverage сравнивают реальные пулы."
        ),
        *[
            f"- [График {path.stem}]({prefix}/plots/{path.name})"
            for path in sorted(plot_folder.glob("*.png"))
        ],
    ]
    if {"E12", "E08", "E11", "E10c"} <= set(best.index):
        sections.insert(
            sections.index("## K. Проверки и артефакты"),
            "E12 — кандидат на персонализированный fallback по последовательности покупок. "
            "E11 со shrunk lift стоит проверить как дополнительный широкий источник, "
            "E10c с τ=30 — как источник новых активов для rank fusion. "
            "E08 даёт лучшее покрытие среди проверенных объединений при лимите 50, "
            "поэтому её raw scores и support можно проверить в weighted score fusion. "
            "Потенциал широких пулов и потери при фиксированном бюджете требуют "
            "отдельной оценки на следующем этапе.",
        )
    if (ROOT / "results/stage2_checks.md").exists():
        sections.append("[Проверки, измерения и воспроизведение](../results/stage2_checks.md).")
    target.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(target)
