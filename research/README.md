# Официальный benchmark · Stage 6.5

**Финал команды** — [E29-generated-tfidf](../final/README.md), mean nDCG@10 **0.5321461468978652**. Наблюдаемый максимум у E24-coarse-0, **0.539921711636902**. Официальное сравнение служит проверкой ранее сделанного выбора.

| Задача | Материалы |
|---|---|
| Быстро понять выводы | [Итоговый отчёт](final_benchmark_report.md) · [Все 33 набора](master_results.csv) |
| Проверить эффект переписывания | [31 пара, строки 1–3](statistics/all_pairwise_comparisons.csv) · [Методика](statistics/methodology.md) · [План](statistics/statistical_analysis_plan.json) |
| Разобрать результат конкретной модели | [JSON evaluator](evaluations/) · [Сводка метрик](stage655_comparison.csv) · [Определения](analysis/metric_definitions.md) · [Ресурсы](analysis/efficiency/runtime_comparison.csv) |
| Изучить ограничения ранжирования | [Пулы](analysis/candidate_analysis/candidate_recall.csv) · [Верхняя граница](analysis/candidate_analysis/oracle_ceiling.csv) · [Разборы ошибок](analysis/failure_analysis/) · [Обезличенные случаи](analysis/failure_analysis/case_studies.md) |
| Подготовить статью и защиту | [Материалы статьи](paper_evidence.md) · [47 утверждений](research_claims.csv) · [Рисунки](figure_index.md) · [Чек-лист на момент валидации](submission_readiness.md) |
| Вернуться к разработке | [История экспериментов Александра](../Alexsandr/experiments/README.md) · [Работа Ивана](../Ivan/session3/) · [Работа Владислава](../Vladislav/session3/) |

## Два разных сравнения

| Пара | Δ nDCG@10 | 95% ДИ | p Холма |
|---|---:|---|---:|
| E29-generated минус E29-original | +0.002457 | [−0.002836, +0.007797] | 1.000000 |
| E29-generated минус Latest Buy | +0.030414 | [+0.017347, +0.043672] | 0.000145 |

Первая строка проверяет замену текста при раздельном обучении двух ранжировщиков. Вторая сравнивает целые системы. Выигрыш над Latest Buy статистически поддержан. Вклад переписывания остаётся неопределённым.

![Распределение парной разности E29](statistics/figures/02_e29.png)

## Источники и границы архива

- [6.5.1 · протокол](audit/official_protocol.md) · [контроль утечек](audit/leakage_audit.md) · [6.5.2 · базовые методы](stage652_report.md) · [6.5.3 · воспроизведение E29](stage653_report.md).
- [6.5.4A · CF, гибриды и LTR](stage654a_report.md) · [6.5.4B · семантика](stage654b_report.md) · [6.5.4C · переранжирование](stage654c_report.md).
- [6.5.5 · метрики и ошибки](stage655_report.md) · [6.5.6 · статистика](stage656_report.md) · [6.5.7 · проверка согласованности](stage657_report.md).

В [матрице утверждений](research_claims.csv) пути отсчитываются от корня репозитория. В [общей таблице](master_results.csv) поле `evaluator_json` ведёт к доступным оценкам. Для ссылок на пакет v2 в CSV, включая `official_score_source`, замените первый из двух одноимённых каталогов на `shared`. `source_artifact` и `evaluated_csv` сохраняют исходные пути и SHA из локальных запусков. Для шести референсов основные значения взяты из [пакета преподавателя](../shared/FAR_Trans_GSB_FKN_Final_433_v2/reference_metrics/result.json). Файл финала хранится в [final/](../final/), остальные индивидуальные выдачи команды остаются локальными.

Ссылки на исключённые артефакты отмечены как локальные. [Манифест командной копии](run_manifest.json) фиксирует контрольные суммы файлов и хеш исходного манифеста 6.5.7. Старые отчёты описывают состояние на дату соответствующей проверки. Для компактного режима используйте [текущие инструкции](../final/README.md).

Для проверки целостности запустите `python research/verify.py` из корня проекта. Достаточно Python 3.11 без пакетов машинного обучения и без датасета. Команда проверяет файлы по зафиксированному списку и выводит пути отсутствующих или изменённых материалов.
