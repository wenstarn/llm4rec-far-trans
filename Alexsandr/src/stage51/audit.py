"""Reproduce the legacy rejections and run a bounded real generation smoke."""

import json
from collections import Counter
from time import perf_counter

from ..stage0_data import ROOT, digest, read_json
from ..stage2 import atomic_json
from ..stage4_store import atomic
from ..stage5_models import GLUE, MODELS, valid_description, words
from .text import Generator, descriptions, facts

REFERENCE = ROOT / "experiments/stage5/stage5-reference"


def legacy_rows(manifest):
    rows = {}
    for catalogue in manifest["mapping"].values():
        for item in catalogue:
            row = item["description"]
            if rows.setdefault(item["text"], row) != row:
                raise ValueError("Inconsistent legacy description for the same source")
    return rows


def frozen_baselines(out, stage4_selected, stage4_refit):
    import pandas as pd

    from ..stage1 import MAIN

    methods = [
        "EASE Personalized Fallback",
        f"Stage 4 {stage4_selected}",
        f"Stage 4 {stage4_refit}",
        "E25",
        "E26",
        "E27",
        "E28",
        "E29",
        "E30",
        "E30-without-content",
        "E30-shuffled",
    ]
    stage5 = pd.read_csv(REFERENCE / "stage5_results.csv", float_precision="round_trip")
    june = stage5.loc[stage5.protocol.eq(MAIN) & stage5.method.isin(methods)].set_index("method")
    stage4 = pd.read_csv(ROOT / "results/stage4_results.csv", float_precision="round_trip")
    best = stage4[stage4.protocol.eq(MAIN)].nlargest(1, "ndcg_at_10").iloc[0]
    comparison = pd.read_csv(REFERENCE / "analysis/bootstrap.csv", float_precision="round_trip")
    paired = comparison.loc[
        comparison.control.eq("E25")
        & comparison.treatment.eq("E30")
        & comparison.metric.eq("ndcg_at_10")
        & comparison.denominator.eq("all users")
    ].iloc[0]
    atomic_json(
        out / "historical_baselines.json",
        {
            "ndcg_at_10": june.loc[methods, "ndcg_at_10"].to_dict(),
            "best_observed_stage4": {"method": best["method"], "ndcg_at_10": best["ndcg_at_10"]},
            "E30_vs_E25": {key: float(paired[key]) for key in ("delta", "relative", "low", "high")},
        },
    )


def legacy_reasons(source, attempt):
    text = attempt["raw"]
    values = {value.casefold() for value in facts(source).values()}
    return [
        reason
        for reason, check in (
            ("no_eos", not attempt["complete"]),
            ("empty", not text),
            ("over_40_words", len(text.split()) > 40),
            ("forbidden_delimiter", any(char in text for char in "{}<>")),
            ("missing_literal_value", any(value not in text.casefold() for value in values)),
            ("token_outside_allowlist", bool(words(text) - GLUE - words(" ".join(values)))),
            ("no_known_facts", not values),
        )
        if check
    ]


def root_cause(out, rows):
    out.mkdir(parents=True, exist_ok=True)
    stats = [Counter(), Counter()]
    evidence = []
    examples = [{}, {}]
    distinct_prose = []
    copies = Counter()
    json_objects = Counter()
    for source, row in rows.items():
        attempts = []
        for index, attempt in enumerate(row["attempts"]):
            raw = attempt["raw"]
            reasons = legacy_reasons(source, attempt)
            if bool(reasons) == valid_description(source, raw, attempt["complete"]):
                raise ValueError("Legacy diagnostic differs from legacy validation")
            for reason in reasons:
                examples[index].setdefault(reason, raw)
            stats[index].update(reasons)
            copies[index] += raw == source
            try:
                json_objects[index] += isinstance(json.loads(raw), dict)
            except json.JSONDecodeError:
                pass
            attempts.append(dict(attempt, parsed=raw, reasons=reasons))
        record = {
            "source": source,
            "attempts": attempts,
            "final": row["description"],
            "fallback": row["fallback"],
        }
        evidence.append(record)
        if not attempts[0]["raw"].startswith("{"):
            distinct_prose.append(record)
    examples_list = distinct_prose[:6] + [e for e in evidence if e not in distinct_prose][:6]
    atomic_json(out / "legacy_attempts.json", evidence)
    atomic_json(out / "examples.json", examples_list)
    lines = [
        "# Stage 5.1 — диагностика 100% fallback",
        "",
        f"Проверено {len(rows)} уникальных source texts во всех шести замороженных срезах.",
        (
            "Формат JSON конфликтовал с запретом фигурных скобок в валидаторе. "
            "Повторная инструкция усиливала требование дословного сохранения и оставляла JSON во входе."
        ),
        (
            "Сохранённый raw уже прошёл декодирование со скрытием специальных токенов. "
            "Отдельного разбора прозы не было. Логи не содержат исходных token IDs или EOS по позициям."
        ),
        "",
        "| Попытка | Точное совпадение с входом | Разбираемый JSON object |",
        "|---|---:|---:|",
        *[f"| {i + 1} | {copies[i]} | {json_objects[i]} |" for i in range(2)],
        "",
        "Причины пересекаются. Доли вычислены от числа уникальных текстов.",
        "",
        "| Попытка | Причина | Count | Share | Пример |",
        "|---|---|---:|---:|---|",
    ]
    for index, counts in enumerate(stats):
        for reason, count in counts.most_common():
            example = examples[index][reason][:165].replace("|", "¦").replace("\n", " ")
            lines.append(
                f"| {index + 1} | {reason} | {count} | {count / len(rows):.1%} | {example} |"
            )
    lines += [
        "",
        (
            "Отсутствие EOS совместимо с обрезанием. Почти все первые ответы и все повторы "
            "проваливались по формату независимо от EOS. Пропущенное буквальное значение и "
            "выход за словарь сами по себе не доказывают добавление фактов."
        ),
        "",
        "## Сравнение с реализацией Владислава",
        "",
        "| Компонент | Vladislav session3 | Controlled Stage 5 |",
        "|---|---|---|",
        "| Model | Qwen3-1.7B, 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | Та же ревизия |",
        "| Поля | Те же шесть полей teacher source_text | Те же поля |",
        "| Prompt | Краткий teacher p_para, unknown stays unknown | Verbatim values, omit unknown |",
        "| Chat template | Qwen, thinking=false, left padding | То же |",
        "| Generation | Greedy, MPS BF16 | Greedy, CUDA BF16, SDPA |",
        "| Лимит | 160 | 64 |",
        (
            "| Parsing | Срез после общей ширины входа до первого EOS, skip special | "
            "Срез после общей ширины, skip special, проверка наличия EOS |"
        ),
        (
            "| Validation | От 1 до 40 слов | EOS, длина, фигурные скобки, "
            "буквальное наличие всех известных значений и словарь |"
        ),
        "| Fallback | Исходный текст при ошибке | Один retry, затем исходный текст |",
        "",
        (
            "Исходники сравнения находятся в "
            "`Vladislav/session3/run_reference.py` и `shared/far-trans-llm/encoder.py`."
        ),
        "",
        "## Сохранённые примеры",
        "",
    ]
    for record in examples_list:
        lines += ["```json", json.dumps(record, ensure_ascii=False, indent=2), "```", ""]
    atomic(
        out / "stage51_root_cause.md",
        lambda path: path.write_text("\n".join(lines), encoding="utf-8"),
    )


def sample(rows, count):
    ordered = sorted(rows, key=digest)
    by_name = sorted(ordered, key=lambda source: len(facts(source).get("name", "")))
    selected = [by_name[0], by_name[-1]]
    for field in ("sector", "industry"):
        selected.extend(source for source in ordered if field not in facts(source))
        selected = selected[: 6 if field == "sector" else 10]
    categories = {}
    for source in ordered:
        categories.setdefault(facts(source).get("category"), source)
    selected += list(categories.values())
    selected += [source for source in ordered if len(facts(source)) == 6][:4]
    return list(dict.fromkeys([*selected, *ordered]))[:count]


def smoke(out, cache, generator, rows, budget, count):
    started = perf_counter()
    sources = sample(rows, count)
    generated, stats = descriptions(cache, generator, sources, budget)
    records = [
        dict(
            row,
            source_text=source,
            old=rows[source],
            old_rejections=[legacy_reasons(source, a) for a in rows[source]["attempts"]],
        )
        for source, row in zip(sources, generated, strict=True)
    ]
    accepted = sum(not r["fallback"] for r in records)
    result = dict(
        stats,
        accepted=accepted,
        fallbacks=len(records) - accepted,
        elapsed=perf_counter() - started,
        records=records,
    )
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "smoke.json", result)
    return result


def main():
    import sys

    import torch

    from ..stage4 import run_lock

    out = ROOT / "experiments/stage51/stage51-smoke"
    cache = ROOT / "artifacts/stage51"
    cache.mkdir(parents=True, exist_ok=True)
    rows = legacy_rows(read_json(REFERENCE / "text/stage5_embedding_manifest.json"))
    root_cause(out / "root_cause", rows)
    generator = Generator(
        read_json(MODELS)["generator"], "cuda" if torch.cuda.is_available() else "cpu", True, True
    )
    try:
        with run_lock(cache / "cache.lock"):
            result = smoke(
                out / "resume" if "--resume-check" in sys.argv else out,
                cache,
                generator,
                rows,
                lambda: None,
                24,
            )
        print({key: value for key, value in result.items() if key != "records"})
    finally:
        generator.close()


if __name__ == "__main__":
    main()
