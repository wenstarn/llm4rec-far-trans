"""Stage 6 metrics, paired comparisons, and report artifacts."""

import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

from .stage0_data import ROOT, digest, read_json
from .stage1_analysis import bootstrap
from .stage2 import atomic_json
from .stage2_analysis import evaluate_cf
from .stage4_analysis import diagnostics
from .stage4_store import atomic
from .stage6_core import permute


def evaluate(data, ranks, pools):
    if set(ranks) != set(data.users) or set(pools) != set(data.users):
        raise ValueError("Method does not cover the fixed set of users")
    if any(len(ranks[u]) != len(pools[u]) or set(ranks[u]) != set(pools[u]) for u in data.users):
        raise ValueError("Method altered a frozen candidate pool")
    positions = {item: i for i, item in enumerate(data.items)}
    arrays = np.array([[positions[i] for i in ranks[u]] for u in data.users])
    frame, metrics = evaluate_cf(arrays, data.users, data.items, data.history, data.truth)
    metrics["catalog_coverage"] = len({i for rank in ranks.values() for i in rank[:10]}) / len(
        positions
    )
    return frame, metrics


def coverage(data, sources):
    rows = []
    pos = {item: i for i, item in enumerate(data.items)}
    for source, pools in sources.items():
        ranks = np.array([[pos[i] for i in pools[u]] for u in data.users])
        original = evaluate(data, pools, pools)[1]["ndcg_at_10"]
        for row in diagnostics(ranks, data, source):
            k = row["k"]
            primary = sources["S2"]
            rows.append(
                dict(
                    row,
                    cutoff=data.cutoff,
                    original_ndcg=original,
                    oracle_headroom=row["oracle_ndcg"] - original,
                    overlap_with_s2=float(
                        np.mean(
                            [len(set(pools[u][:k]) & set(primary[u][:k])) / k for u in data.users]
                        )
                    ),
                )
            )
    return rows


def controls(data, prompts, pools, variant, info):
    texts = [" ".join(prompts.assets[i].values()) for i in data.items]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    vectors = vectorizer.fit_transform(texts)
    pos = {item: n for n, item in enumerate(data.items)}
    result = {key: {} for key in ("R00", "R01", "R02", "R03", "R04", "R05")}
    for uid, pool in pools.items():
        view = prompts.history(uid, variant, "I1")
        records = view.get("assets", []) if isinstance(view, dict) else view
        profile = " ".join(" ".join(record.values()) for record in records)
        ages = {item: prompts.behavior(uid, item)["days_since_buy"] for item in pool}
        recency = {
            item: math.exp(-age / 30) if age is not None else 0 for item, age in ages.items()
        }
        semantic = {}
        for item, sim in zip(
            pool,
            (vectors[[pos[i] for i in pool]] @ vectorizer.transform([profile]).T).toarray().ravel(),
            strict=True,
        ):
            buys = prompts.behavior(uid, item)["buys"]
            semantic[item] = (
                sim
                if info == "I1"
                else (
                    pool.score(item)
                    if info == "I3"
                    else recency[item]
                    + 0.1 * math.log1p(buys)
                    + 0.25 * sim
                    + 0.01 * math.log1p(prompts.pop[item])
                )
            )
        relevant = data.truth.get(uid, ())
        result["R00"][uid] = result["R04"][uid] = list(pool)
        result["R01"][uid] = sorted(pool, key=lambda i: -recency[i])
        result["R02"][uid] = sorted(pool, key=lambda i: -semantic[i])
        result["R03"][uid] = permute(pool, uid, 42)
        result["R05"][uid] = sorted(pool, key=lambda i: i not in relevant)
    return result


def compare(control, treatment, left, right, population):
    rows = []
    for metric in ("ndcg_at_10", "new_recall_at_10", "repeat_recall_at_10"):
        a = left.set_index("user_id")[metric]
        b = right.set_index("user_id")[metric]
        if set(a.index) != set(b.index):
            raise ValueError("Paired metrics have different populations")
        diff = (b.reindex(a.index) - a).to_numpy()
        rows.append(
            dict(
                control=control,
                treatment=treatment,
                metric=metric,
                population=population,
                relative_delta=float(diff.mean() / a.mean()) if a.mean() else None,
                improved_users=int((diff > 0).sum()),
                degraded_users=int((diff < 0).sum()),
                unchanged_users=int((diff == 0).sum()),
                **bootstrap(diff),
            )
        )
    return rows


def order_diagnostics(base, modified):
    rows = []
    for uid, other in modified.items():
        original, final = base[uid]["ranking"], other["ranking"]
        by_item = {item: j for j, item in enumerate(final)}
        observed = [by_item[i] for i in original]
        positions = [by_item[i] for i in other["input_order"]]
        rows.append(
            {
                "user_id": uid,
                "kendall": float(kendalltau(range(len(observed)), observed).statistic),
                "spearman": float(spearmanr(range(len(observed)), observed).statistic),
                "top10_overlap": len(set(original[:10]) & set(final[:10])) / 10,
                "mean_displacement": float(np.mean(np.abs(np.arange(len(observed)) - observed))),
                "input_output_spearman": float(
                    spearmanr(range(len(positions)), positions).statistic
                ),
                "identity": final == other["input_order"],
                "fallback": other["fallback"],
                "base_fallback": base[uid]["fallback"],
            }
        )
    return rows


class Results:
    def __init__(self, path):
        self.path = path
        self.metrics = []
        self.frames = {}

    def add(self, data, name, ranks, pools, phase, *, method=None):
        frame, metrics = evaluate(data, ranks, pools)
        self.frames[(phase, name)] = frame
        self.metrics.append(dict(phase=phase, method=name, experiment_id=method or name, **metrics))
        folder = self.path / phase
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / f"{name}.json", {"predictions": ranks, "metrics": metrics})
        atomic(folder / f"{name}-per-user.parquet", frame.to_parquet)
        return metrics


def retrieval_subgroups(data, methods, original, listwise):
    support = Counter(item for history in data.history.values() for item in history)
    buckets = {
        "0": {item for item in data.items if support[item] == 0},
        "1–5": {item for item in data.items if 1 <= support[item] <= 5},
        "6–20": {item for item in data.items if 6 <= support[item] <= 20},
        ">20": {item for item in data.items if support[item] > 20},
    }
    relevant = {u: data.truth.get(u, set()) for u in data.users}
    groups = {
        ("item_buyers", label): {u: relevant[u] & bucket for u in data.users}
        for label, bucket in buckets.items()
    }
    for label, start, end in (("1–10", 0, 10), ("11–20", 10, 20), ("21–50", 20, 50)):
        groups["candidate_position", label] = {
            u: relevant[u] & set(original[u][start:end]) for u in data.users
        }
    groups["candidate_position", "missing"] = {
        u: relevant[u] - set(original[u][:50]) for u in data.users
    }
    groups["purchase_type", "new"] = {
        u: relevant[u] - data.history.get(u, {}).keys() for u in data.users
    }
    groups["purchase_type", "repeat"] = {
        u: relevant[u] & data.history.get(u, {}).keys() for u in data.users
    }
    for (group, label), targets in groups.items():
        for name in ("R00-fusion", "E31", "E33", "E34"):
            ranks = methods[name][0]
            yield {
                "group": group,
                "label": label,
                "method": name,
                "users": sum(bool(items) for items in targets.values()),
                "relevant": sum(map(len, targets.values())),
                "recall_at_10": float(
                    np.mean(
                        [
                            len(items & set(ranks[u][:10])) / len(items) if items else 0
                            for u, items in targets.items()
                        ]
                    )
                ),
            }
    for label, users in (
        ("valid", [u for u, r in listwise.items() if not (r["fallback"] or r["repaired"])]),
        ("repaired", [u for u, r in listwise.items() if r["repaired"]]),
        ("fallback", [u for u, r in listwise.items() if r["fallback"]]),
    ):
        yield {
            "group": "output_validity",
            "label": label,
            "method": "E31",
            "users": len(users),
            "relevant": sum(len(relevant[u]) for u in users),
        }


def verification(data, prompts, pools, list_output, point_pool, scores, fusion, settings):
    from .stage6_core import normalize

    uid = next(
        (u for u in data.users if data.truth.get(u) and not list_output[u]["fallback"]),
        next((u for u in data.users if data.truth.get(u)), data.users[0]),
    )
    truth = sorted(data.truth.get(uid, ()))
    output = list_output[uid]
    gain = [
        1 / math.log2(pos + 2) if item in truth else 0
        for pos, item in enumerate(output["ranking"][:10])
    ]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(truth))))
    pool = point_pool[uid]
    examples = []
    if all(i in scores[uid] and "score" in scores[uid][i] for i in pool):
        norm = settings["fusion_method"]
        original = normalize([pool.score(i) for i in pool], norm)
        relevance = normalize([scores[uid][i]["score"] for i in pool], norm)
        for i, item in enumerate(pool[:4]):
            alpha = settings["alpha"]
            if norm == "rrf":
                from scipy.stats import rankdata

                r1 = rankdata([-pool.score(j) for j in pool])[i]
                r2 = rankdata([-scores[uid][j]["score"] for j in pool])[i]
                value = (1 - alpha) / (60 + r1) + alpha / (60 + r2)
                examples.append(
                    {
                        "ISIN": item,
                        "classical_rank": r1,
                        "llm_rank": r2,
                        "alpha": alpha,
                        "fused": value,
                    }
                )
            else:
                value = (1 - alpha) * original[i] + alpha * relevance[i]
                examples.append(
                    {
                        "ISIN": item,
                        "normalized_classical": original[i],
                        "normalized_llm": relevance[i],
                        "alpha": alpha,
                        "fused": value,
                    }
                )
    return {
        "user": digest(uid)[:12],
        "cutoff": data.cutoff,
        "ground_truth": truth,
        "history": prompts.history(uid, settings["list_history"]),
        "original": pools[uid],
        "original_scores": pools[uid].scores,
        "llm_output": output,
        "fused_ranking": fusion[uid],
        "dcg_terms": gain,
        "dcg": sum(gain),
        "idcg": ideal,
        "ndcg": sum(gain) / ideal if ideal else 0,
        "fusion_examples": examples,
    }


def publish(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def table(frame):
        labels = frame.columns.tolist()
        rows = frame.itertuples(index=False, name=None)
        return "\n".join(
            [
                "| " + " | ".join(labels) + " |",
                "| " + " | ".join("---" for _ in labels) + " |",
                *(
                    "| "
                    + " | ".join(
                        "—"
                        if pd.isna(value)
                        else f"{value:.4f}"
                        if isinstance(value, float)
                        else str(value)
                        for value in row
                    )
                    + " |"
                    for row in rows
                ),
            ]
        )

    metrics = pd.read_csv(out / "stage6_results.csv")
    main = metrics.loc[metrics.phase.eq("development")]
    previous = pd.concat(
        [
            pd.read_csv(ROOT / path)
            for path in (
                "results/stage4_results.csv",
                "experiments/stage5/stage5-reference/stage5_results.csv",
                "experiments/stage51/stage51-reference/stage51_results.csv",
            )
        ],
        ignore_index=True,
    )
    desired = [
        "Popularity",
        "CBF",
        "E01",
        "E02",
        "E06a",
        "EASE Personalized Fallback",
        "E24-coarse-0",
        "E25",
        "E30",
        "E29-generated-tfidf",
        "E30-fixed-no-content",
    ]
    baseline = previous.loc[
        previous.protocol.eq("dev_vladislav_2000") & previous.method.isin(desired)
    ].drop_duplicates("method")
    teacher = pd.read_csv(ROOT / "results/baseline_results.csv")
    teacher = teacher.loc[teacher.protocol.eq("dev_vladislav_2000")].drop_duplicates("method")
    teacher = teacher.assign(
        method=teacher.method.map(
            {
                "popularity": "Popularity",
                "cbf": "CBF",
                "latest_buy": "Latest Buy",
                "latest_buy_or_sell": "Latest Buy or Sell",
            }
        )
    )
    baseline = pd.concat(
        [teacher, baseline.loc[~baseline.method.isin(("Popularity", "CBF", "E01"))]],
        ignore_index=True,
    )
    candidates = pd.read_csv(out / "candidate_diagnostics.csv")
    paired = pd.read_csv(out / "bootstrap.csv")
    selection = (out / "selection_provenance.json").read_text(encoding="utf-8")
    settings = read_json(out / "selection_provenance.json")
    grid = pd.read_csv(out / "fusion_validation.csv")
    position = pd.read_csv(out / "position_personalization.csv")
    subgroup = pd.read_csv(out / "subgroups.csv")
    position_summary = position.groupby("experiment").mean(numeric_only=True).reset_index()
    runtime = read_json(out / "runtime.json")
    inference = pd.DataFrame(
        [
            {
                "method": name,
                "ndcg_at_10": main.loc[main.method.eq(name), "ndcg_at_10"].iloc[0],
                **runtime[name],
            }
            for name in ("E31", "E33")
        ]
    )
    headroom = []
    scores = main.set_index("method").ndcg_at_10
    for mode, control, label in (
        ("E31", "R00-list", "list_budget"),
        ("E33", "R00-point", "point_budget"),
        ("E34", "R00-fusion", "fusion_budget"),
    ):
        row = candidates.loc[
            candidates.cutoff.eq("2021-06-01")
            & candidates.method.eq("S2")
            & candidates.k.eq(settings[label])
        ]
        if len(row):
            ceiling = float(row.oracle_headroom.iloc[0])
            gain = scores[mode] - scores[control]
            headroom.append(
                {"method": mode, "delta": gain, "fraction": gain / ceiling if ceiling else np.nan}
            )
    headroom_frame = pd.DataFrame(headroom)
    cols = [
        "method",
        "ndcg_at_10",
        "ndcg_at_10_nonempty",
        "new_recall_at_10",
        "repeat_recall_at_10",
    ]
    report = [
        "# FAR-Trans · Stage 6",
        (
            "Вмешательство — zero-shot переупорядочение фиксированного пула до 100 активов. "
            "Основное сравнение — выбранная в апреле E34 и исходный S2 на июньских 2000 "
            "пользователях. Целевая метрика — nDCG@10 по всей когорте."
        ),
        "## Покрытие кандидатов и oracle",
        table(
            candidates[
                [
                    "cutoff",
                    "method",
                    "k",
                    "recall",
                    "oracle_ndcg",
                    "original_ndcg",
                    "oracle_headroom",
                ]
            ]
        ),
        (
            "Oracle использует полную релевантную выдачу для IDCG. Он задаёт верхнюю границу "
            "качества внутри заданного пула."
        ),
        "## Конфигурация, зафиксированная до июньского LLM inference",
        "```json\n" + selection.strip() + "\n```",
        "## Результаты",
        table(pd.concat([baseline[cols], main[cols]], ignore_index=True)),
        "## Парные сравнения",
        table(
            paired[
                [
                    "control",
                    "treatment",
                    "matched_candidates",
                    "metric",
                    "delta",
                    "relative_delta",
                    "low",
                    "high",
                ]
            ]
        ),
        "## Доля реализованного oracle headroom",
        table(headroom_frame) if len(headroom_frame) else "Для текущего среза нет оценки.",
        "## Входной порядок и персонализация",
        table(position_summary),
        (
            "Перестановки сохраняют ID и набор кандидатов. Для истории другого клиента "
            "пересчитаны персональные признаки внутри того же пула. В контроле без истории "
            "пул остаётся персонализированным за счёт retrieval."
        ),
        "## Encoder + Ranker",
        table(
            metrics.loc[
                metrics.method.str.startswith(("encoder-", "classical-native")), ["phase", *cols]
            ]
        ),
        "## Затраты inference",
        table(
            inference[
                [
                    "method",
                    "ndcg_at_10",
                    "inference_seconds",
                    "input_tokens",
                    "generated_tokens",
                    "fallback_rate",
                ]
            ]
        ),
        "## Технические артефакты",
        (
            "[Апрельская сетка fusion](fusion_validation.csv) · [Ресурсы и замеры](runtime.json) · "
            "[Пример ручной проверки](personal_verification.json) · "
            "[Перестановки и персонализация](position_personalization.csv) · "
            "[Репликация](stage6_replication_report.md) · [Подгруппы](subgroups.csv)"
        ),
        "## Ограничения",
        (
            "Июньская выборка уже использовалась для разработки и содержит 234 активных пользователя. "
            "Сравнения множественные. На выводы влияют отсечение кандидатов, качество датированных "
            "метаданных, возможное попадание более поздних сведений в pretraining, входной порядок, "
            "доступная VRAM, fallback и ограниченный перебор prompts. Метрики описывают "
            "ранжирование будущих покупок."
        ),
    ]
    primary = paired.loc[
        (paired.treatment.eq("E34"))
        & (paired.control.eq("R00-fusion"))
        & (paired.metric.eq("ndcg_at_10"))
    ]
    if len(primary):
        p = primary.iloc[0]
        report.extend(
            [
                "## Вывод",
                (
                    f"Изменение E34 к исходному S2 составило {p.delta:+.5f} "
                    f"(95% ДИ [{p.low:+.5f}, {p.high:+.5f}]). "
                    "Решение о fine-tuning зависит от доступного oracle headroom, "
                    "устойчивости результатов и затрат на inference."
                ),
            ]
        )
    target = out / "stage6_report.md"
    atomic(target, lambda p: p.write_text("\n\n".join(report) + "\n", encoding="utf-8"))
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    for name, frame, x, y in (
        ("stage6_ndcg", main, "method", "ndcg_at_10"),
        ("stage0_to_stage6", pd.concat([baseline, main]), "method", "ndcg_at_10"),
        (
            "candidate_recall",
            candidates.assign(label=candidates.method + "-" + candidates.k.astype(str)),
            "label",
            "recall",
        ),
        (
            "oracle_ndcg",
            candidates.assign(label=candidates.method + "-" + candidates.k.astype(str)),
            "label",
            "oracle_ndcg",
        ),
        ("fusion_weights", grid, "label", "ndcg_at_10"),
        ("realized_headroom", headroom_frame, "method", "fraction"),
        ("pointwise_listwise", inference, "method", "ndcg_at_10"),
        ("position_bias", position_summary, "experiment", "input_output_spearman"),
        (
            "personalization",
            position_summary.loc[
                position_summary.experiment.isin(("correct", "no-history", "swapped"))
            ],
            "experiment",
            "ndcg_at_10",
        ),
        (
            "encoder_ranker",
            metrics.loc[metrics.method.str.startswith("encoder-")],
            "method",
            "ndcg_at_10",
        ),
        (
            "history_length",
            subgroup.loc[subgroup.group.eq("unique_buys")].assign(
                label=lambda data: data.method + " " + data.label
            ),
            "label",
            "ndcg",
        ),
        (
            "recency",
            subgroup.loc[subgroup.group.eq("recency")].assign(
                label=lambda data: data.method + " " + data.label
            ),
            "label",
            "ndcg",
        ),
        ("fallback", inference, "method", "fallback_rate"),
    ):
        if len(frame):
            ax = frame.plot.bar(x=x, y=y, figsize=(max(8, len(frame) * 0.27), 5), legend=False)
            ax.set_ylabel(y)
            ax.figure.tight_layout()
            ax.figure.savefig(plots / f"{name}.png", dpi=125)
            plt.close(ax.figure)
    for name, frame, keys in (
        ("new_repeat", main, ["new_recall_at_10", "repeat_recall_at_10"]),
        ("token_usage", inference, ["input_tokens", "generated_tokens"]),
    ):
        ax = frame.plot.bar(x="method", y=keys, figsize=(10, 5))
        ax.figure.tight_layout()
        ax.figure.savefig(plots / f"{name}.png", dpi=125)
        plt.close(ax.figure)
    intervals = paired.loc[paired.metric.eq("ndcg_at_10")].copy()
    intervals["label"] = intervals.treatment + " / " + intervals.control
    errors = np.maximum(0, [intervals.delta - intervals.low, intervals.high - intervals.delta])
    ax = intervals.plot.barh(x="label", y="delta", legend=False, figsize=(9, 6), xerr=errors)
    ax.set_xlabel("Δ nDCG@10 · 95% CI")
    ax.figure.tight_layout()
    ax.figure.savefig(plots / "paired_bootstrap.png", dpi=125)
    plt.close(ax.figure)
    ax = inference.plot.scatter(x="inference_seconds", y="ndcg_at_10")
    for row in inference.itertuples():
        ax.annotate(row.method, (row.inference_seconds, row.ndcg_at_10))
    ax.figure.tight_layout()
    ax.figure.savefig(plots / "runtime_ndcg.png", dpi=125)
    plt.close(ax.figure)


def cases(data, frames, pools, point, listwise, fused, prompts):
    by_delta = frames["E34"].set_index("user_id").ndcg_at_10 - (
        frames["R00-fusion"].set_index("user_id").ndcg_at_10
    )
    examples = defaultdict(list)
    for uid in data.users:
        delta = float(by_delta[uid])
        labels = data.truth.get(uid, set())
        original = pools[uid]
        recent = min(
            (i for i in original[:10] if i in labels),
            key=lambda i: prompts.behavior(uid, i)["days_since_buy"] or math.inf,
            default=None,
        )
        flags = {
            "improved": delta > 0,
            "degraded": delta < 0,
            "fallback": listwise[uid]["fallback"],
            "missed_candidates": bool(labels - set(original)),
            "new_relevant_promoted": bool(
                (set(fused[uid][:10]) - set(original[:10]))
                & labels - data.history.get(uid, {}).keys()
            ),
            "repeat_relevant_promoted": bool(
                (set(fused[uid][:10]) - set(original[:10]))
                & labels
                & data.history.get(uid, {}).keys()
            ),
            "relevant_demoted": recent is not None and recent not in fused[uid][:10],
            "identity": list(original) == fused[uid] and bool(labels),
        }
        for kind, occurred in flags.items():
            if occurred and len(examples[kind]) < 3:
                examples[kind].append(
                    {
                        "user": digest(uid)[:12],
                        "cutoff": data.cutoff,
                        "ground_truth": sorted(labels),
                        "delta_ndcg": delta,
                        "original": list(original),
                        "original_scores": original.scores,
                        "final": fused[uid],
                        "listwise": listwise[uid],
                        "pointwise": point[uid],
                        "history": prompts.history(uid),
                        "candidate_metadata": {i: prompts.assets[i] for i in original},
                    }
                )
    return {key: examples[key] for key in flags}
