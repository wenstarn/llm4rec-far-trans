# Аудит репозитория

| Источник | Что используется или проверено |
|---|---|
| `README.md`, `shared/UPSTREAM.md`, `shared/far-trans/README.md`, `shared/far-trans/instructions` | Структура команды, происхождение преподавательского кода и правила учебной оценки. Файл финального протокола с замороженными пользователями и датами в рабочей копии не найден. |
| `shared/far-trans/starter.py`, `test_starter.py`, `extensions.py` | Исходные as-of загрузка, eligibility, SHA-256 sampling, четыре baseline, проверка top-10, бинарный nDCG и агрегаты. `shared/project/far-trans/starter.py` имеет тот же SHA-256. |
| `shared/far-trans-llm/data_adapter.py`, `encoder.py`, `ranker.py`, `runtime.py` | Адаптер повторно использует starter. Encoder строит TF-IDF из исходных метаданных и LLM-парафразов, Ranker работает с упорядоченным пулом CBF, runtime обслуживает локальный inference и кеш. |
| `Ivan/session2/run_embeddings.py`, `embedding_reranker.py`, `experiments/` | MaxSim и MeanSim. Qwen3-Embedding-0.6B, ревизия `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, пул 50 CBF, до 5 последних уникальных покупок. Сохранены агрегаты на 100 пользователях. |
| `Ivan/session3/run.py`, `README.md`, `results/`, transcript | Размер 500, вызов общего loader, упорядоченный SHA-256 списка, хеш пула и результаты семи методов. LLMRank использует Qwen3-1.7B `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, 15 исторических Buy-событий и fallback на CBF. |
| `Vladislav/session2/run_embeddings.py`, `table_results.csv` | Контроль One-hot и парный Qwen3 Encoder используют четыре поля, по одному голосу на уникальный исторический ISIN и tie-break по исторической популярности, затем ISIN. Таблица в session2 относится к 100 пользователям. |
| `Vladislav/session3/run_experiments.py`, `run_reference.py`, transcript | Warm-2000 и его префикс warm-100, протокол в формате starter и SHA-256 в стенограмме. Original-text TF-IDF использует функцию преподавателя. LLM-Rec-inspired запускает генерацию парафразов закреплённой ревизией Qwen3-1.7B, комбинирует текстовые представления. |

В рабочих деревьях преподавателя и коллег проверены README, код, таблицы и стенограммы запусков.
Отдельные исполняемые ноутбуки, полные файлы predictions/per-user по LLM и выгрузки
embedding-cache не найдены. Стенограммы содержат агрегаты, хеши и фрагменты логов.
`AGENTS.md` в дереве не обнаружен. `shared/project/` уже был untracked при начале этапа.

Свои компоненты находятся в `src/stage0_data.py`, `src/stage0_eval.py`, `src/stage0_eda.py`
и `src/stage0.py`. Они добавляют проверку схемы, фиксацию выборок и provenance, EDA, строгую
проверку охвата и рангов, дополнительные метрики и локальный трекинг.

Для LLM-Rec нужен полный кеш генерации с совпадающими исходными текстами, параметрами и
ревизией либо исходные predictions с подтверждённым хешем протокола. Для Qwen3 Encoder нужен
кеш четырёхпольных embeddings или локальный снапшот закреплённой ревизии и совместимый запуск.
Исходный embedding-код коллег ориентирован на macOS/MPS, а runner Ивана использует `fcntl`.
Контрольные One-hot и TF-IDF запускаются через исходные переносимые функции.
