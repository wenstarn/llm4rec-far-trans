# VibeCoding Team 7

Members: Ivan, Vladislav, Alexsandr.

## FAR-Trans · результаты команды

**E29-generated-tfidf** получил **0.5321461468978652** по mean nDCG@10 на 433 покупателях. В сравнении с Latest Buy выигрыш составил 0.030414. При замене исходных описаний на сгенерированные внутри E29 выигрыш 0.002457 статистически не подтверждён. Наибольшее наблюдаемое среднее у E24-coarse-0 (0.539922). Выбор финала сделан по июньскому срезу.

| Что посмотреть | С чего начать |
|---|---|
| Как менялись модели Александра | [Путеводитель по этапам 0–6](Alexsandr/experiments/README.md) и [1 321 запись экспериментов](Alexsandr/results/README.md) |
| Какой результат у каждого метода | [Итоговый отчёт](research/final_benchmark_report.md) и [33 набора предсказаний](research/master_results.csv) |
| Какие выводы подтверждены | [Графики, ошибки, 31 сравнение и 47 утверждений](research/README.md) |
| Как проверить результат | [Инструкция для E29](final/README.md), [файл для сдачи](final/predictions.csv) и [ответ evaluator](final/evaluation.json) |

Для чтения отчётов достаточно GitHub. Повторный запуск требует [исходных данных FAR-Trans](https://researchdata.gla.ac.uk/1658/) в `shared/data/FAR-Trans/`. Исторические кэши, пользовательские срезы и промежуточные расчёты хранятся локально. Ниже сохранены исходные гипотезы участников.

## Research hypotheses

Based on [Vladislav's Session 1 report](Vladislav/session1/session1_neklyudov_vladislav_report.pdf):

- **Vladislav:** Frozen Qwen3 embeddings improve nDCG@10 over one-hot metadata for users with 1–3 distinct previously purchased assets, keeping the cosine ranker fixed.
- **Ivan:** LLM reranking based on individual past purchases improves nDCG@10 over the original candidate ranking, potentially preserving interests lost through embedding averaging.
- **Alexsandr:** One-hot metadata can remain competitive with LLM embeddings due to coarse asset categories and the concentration of purchases in popular assets.

## Project structure

- `shared/` — instructor's starter, LLM baselines and documentation from [RecSys-LLMs](https://github.com/dryjins/RecSys-LLMs). [Version and license](shared/UPSTREAM.md).
- [Официальный пакет v2](shared/FAR_Trans_GSB_FKN_Final_433_v2/) — протокол, список 433 пользователей, evaluator и референсные результаты.
- `shared/data/FAR-Trans/` — local [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/), excluded from Git.
- `Ivan/`, `Vladislav/`, `Alexsandr/` — individual session folders (`session1/`, `session2/`, etc.).
