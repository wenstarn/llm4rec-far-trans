# FAR-Trans · эксперименты Александра

[Этапы 0–6](experiments/README.md) · [Официальная оценка](../research/README.md) · [Воспроизведение E29](../final/README.md)

Ниже приведены команды исходных экспериментов. Каталоги запусков создаются локально. Для просмотра результатов обучение не требуется.

## Stage 0

Персональный uv-проект Александра. Stage 0 включает аудит, фиксацию трёх выборок,
EDA, валидацию и оценку рекомендаций, четыре преподавательских baseline и два
контрольных метода Владислава.

## Запуск Stage 0

Из корня репозитория в PowerShell:

```powershell
Set-Location .\Alexsandr
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.cache/python"
$env:UV_NO_SYNC = '1'  # Для уже настроенной .venv, включая её опциональные пакеты
$env:PYTHONDONTWRITEBYTECODE = '1'
uv run python -m src.stage0 prepare
uv run python -m src.stage0 eda
uv run python -m src.stage0 baselines
uv run pytest -q
uv run ruff check .
```

Для одной когорты добавьте `--protocol dev_vladislav_2000`. Для новой папки
с заданным именем добавьте `--run-id имя`. Базовая директория данных —
`../shared/data/FAR-Trans`. Переопределение — `--data-dir` или `FAR_TRANS_DATA_DIR`.
Параметры находятся в [configs/stage0.json](configs/stage0.json).
Baseline запускает исходный CLI в отдельном процессе с `PYTHONHASHSEED=0` по
умолчанию, чтобы зафиксировать порядок обхода множества токенов в CBF. Этот
параметр не меняет SHA-256 sampling. Для сохранённого вывода
этого CLI можно передать `--starter-output dev_vladislav_2000=artifacts/starter_reference_2000`
вместе с `--protocol dev_vladislav_2000`. Такой результат маркируется как повторная
оценка, без приписывания времени исходному запуску.

- [Аудит репозитория](experiments/review/stage0/repository_audit.md)
- [EDA и словарь данных](experiments/review/stage0/eda_report.md)
- [Протокол и проверки временных ограничений](experiments/review/stage0/evaluation_protocol.md)
- [Воспроизведение baseline](experiments/review/stage0/baseline_reproduction.md)

Списки, eligibility и ground truth записываются в `artifacts/splits`. Таблицы EDA
и изображения — в `artifacts/eda`. `experiments/stage0` хранит отдельные запуски с
predictions и per-user metrics в Parquet. Сводные CSV находятся в `results`.

## Настройка окружения

Требования: Windows x64, Python 3.11.9 (uv загружает автоматически), uv 0.13.1,
достаточно места для CUDA wheel (около 2.6 GiB загрузки плюс распаковка).
Для GPU нужен совместимый NVIDIA Driver. Системный CUDA Toolkit не требуется.

Установка uv официальным способом в PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Из корня репозитория (все дальнейшие команды выполняются в Alexsandr):

```powershell
Set-Location .\Alexsandr
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.cache/python"
uv sync --locked
uv run python --version
uv run python -c "import sys; print(sys.executable)"
uv run python scripts/check_environment.py
uv run pytest -q
uv run ruff check .
```

Переменную UV_PYTHON_INSTALL_DIR задавайте в каждой новой PowerShell-сессии:
она сохраняет управляемый Python внутри персональной директории. Кеш uv также
локальный. Ручная активация .venv не нужна. Не задавайте UV_PROJECT_ENVIRONMENT
на чужое окружение: скрипт проверяет фактическую изоляцию.

Основные зависимости устанавливаются всегда; группа dev устанавливается по
умолчанию. Для только классических вычислений: `uv sync --locked --no-dev`.
Опциональная группа llm:

```powershell
uv sync --locked --group llm
uv run --group llm python scripts/check_environment.py --require-llm
uv run --group llm pytest -q
uv run --group llm ruff check .
```

Указывайте `--group llm` при дальнейших запусках LLM-кода: обычный `uv run`
может удалить пакеты опциональной группы при синхронизации. Зависимости всех
групп зафиксированы в uv.lock. Сборка из исходников запрещена `no-build = true`.
PyTorch 2.11.0 CUDA 12.8 использует отдельный explicit index, остальные пакеты — PyPI.
Версии torch и transformers согласованы с преподавательским requirements.txt.
Старые MPS-инструкции коллег относятся к macOS; здесь проверяется Windows/CUDA.
NumPy выбран resolver для Python 3.11, версия коллег 2.5.5 не навязывается.
PEFT, TRL, bitsandbytes не добавлены. Модели не скачиваются.

Для альтернативного расположения существующего датасета задайте папку с
transactions.csv, asset_information.csv, customer_information.csv, close_prices.csv:

```powershell
$env:FAR_TRANS_DATA_DIR = 'D:\Данные проекта\FAR-Trans'
uv run python scripts/check_environment.py
```

Абсолютный путь здесь лишь пример настройки. В коде абсолютных путей нет.
Относительное значение переменной считается от Alexsandr. Проверка среды ищет данные
в ../shared/data/FAR-Trans, ../data и ../data/FAR-Trans. Без данных она получает SKIP;
неверный явно заданный путь получает FAIL. Это проверка доступности файлов,
не EDA и не проверка содержимого датасета.

PASS означает выполненную успешную проверку, FAIL — ошибку, SKIP — проверка
не выполнялась. Любой FAIL приводит к ненулевому exit code. NVIDIA и CatBoost
GPU проверяются явно; автоматического переключения на CPU нет. implicit
использует CPU ALS; GPU ALS не требуется. Для CUDA выполняется матричное
умножение с синхронизацией и сравнением с CPU. LLM-импорты не загружают модели.

Структура: src/, scripts/, tests/, configs/, notebooks/, experiments/, results/.
Результаты коротких проверок сохраняются в results/ и могут версионироваться.
Кеши, окружение, локальные данные, секреты и веса исключены из Git; крупные
артефакты следует хранить в игнорируемых data/, weights/ или .cache/.

Справочные источники:
- https://docs.astral.sh/uv/guides/integration/pytorch/
- https://pytorch.org/get-started/locally/
- https://pypi.org/project/implicit/ (готовый cp311 Windows wheel)

В исходном запуске песочница блокировала сеть и стандартный каталог uv.
Установка выполнена с разрешённым расширенным доступом; локальные cache-dir и
UV_PYTHON_INSTALL_DIR устраняют запись в общий кеш. Временные ошибки rename
Windows uv успешно обработал повторными попытками.


При проверке Python 3.11.17 импорт seaborn завершился TypeError в
inspect.cleandoc. Окружение пересоздано на Python 3.11.9, версия закреплена
через uv python pin; зависимости сохранены из того же uv.lock. Ошибка не
подавляется, добавлен smoke test импортов всех основных зависимостей.

Дополнительная диагностика выявила нестабильность после CPU ALS с двумя
латентными факторами (ошибки последующих импортов matplotlib/PyTorch).
Smoke-проверка изменена на 16 факторов; это только синтетический тест окружения.
Переход на Python 3.11.9 сам по себе не доказывает устранение причины.

Финальная проверка ALS использует CPU direct solver `use_cg=False`, 16 факторов,
3 итерации. На этой конфигурации полный LLM check и 8 smoke tests прошли без
предупреждений. Ранее наблюдалась нестабильность при CG на крошечной матрице;
это рабочее ограничение smoke-проверки, точная причина нативных ошибок не установлена.

## Stage 1. Давность, частота и популярность

Запуск из `Alexsandr` в существующей `.venv`:

```powershell
$env:UV_NO_SYNC = '1'
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.cache/python"
$env:PYTHONHASHSEED = '0'
$env:PYTHONMALLOC = 'malloc'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'

uv run python -X faulthandler -m src.stage1 --checks
uv run python -m src.stage1 --protocol dev_vladislav_2000 --experiment E04
uv run python -m src.stage1 --protocol dev_ivan_500 --best-configs
uv run python -m src.stage1 --config configs/stage1_selected.json
uv run pytest -q
uv run ruff check .
```

`--checks` добавляет вложенные июньские выборки и пять исторических срезов из
Stage 0. Для запуска только основного июньского перебора используйте
`--experiment all`. `--experiment E04` повторяет зафиксированную сетку семейства,
`--best-configs` повторяет лучшие июньские конфигурации с выбранным протоколом.
`--config` принимает один JSON с параметрами модели. После прогона путь для
`--reevaluate` берётся из строки нужной конфигурации в CSV и указывает на каталог,
содержащий `predictions.parquet`, `candidates.parquet` и `run.json`.

```powershell
$run = 'experiments/stage1/stage1-reference-5'
$best = Get-Content "$run/best_configs.json" -Raw | ConvertFrom-Json
$winner = $best.winner_rows.($best.selected).artifact
uv run python -m src.stage1 --reevaluate "$run/dev_vladislav_2000/$winner"
uv run python -m src.stage1 --report $run
```

Отчёты и артефакты:

- [Результаты исследования](experiments/review/stage1/stage1_recency_frequency.md)
- [Разбор изменений рейтинга](experiments/review/stage1/stage1_failure_analysis.md)
- [Полная таблица измерений](results/stage1_results.csv)
- [Зафиксированные гиперпараметры](results/stage1_best_configs.json)

В каталоге выбранного запуска сохранены протоколы, Top‑10, Top‑100, per-user
метрики, настройки и раздельные замеры времени. Для лучших представителей
июньского перебора сохранены dense score, компоненты и mapping. Полный каталог
упорядочивается внутри `Features.rank`. На первом месте используется большее
значение score. У fallback при равном нулевом score следующий ключ — выбранная
популярность, затем число исторических уникальных покупателей и ISIN.
`--report --refresh-analysis` пересчитывает июньские диагностические таблицы
из исходных транзакций и сохранённых per-user метрик.
## Stage 2. Collaborative Filtering

Команды PowerShell для текущего uv-окружения:

```powershell
Set-Location '.\Alexsandr'
$env:UV_NO_SYNC = '1'
$env:PYTHONHASHSEED = '0'
$env:PYTHONMALLOC = 'malloc'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'

uv run pytest -q
uv run ruff check .
uv run python -X faulthandler -m src.stage2 --checks --matrices --run-id cf-matrices
uv run python -X faulthandler -m src.stage2 --experiment E07 --run-id cf-als
uv run python -X faulthandler -m src.stage2 --experiment all --cohorts --historical --run-id cf-reproduction
uv run python -X faulthandler -m src.stage2 --resume --run-id cf-reproduction
uv run python -m src.stage2 --report experiments/stage2/cf-reproduction
```

По умолчанию поиск использует `dev_vladislav_2000`. Параметр `--cohorts` добавляет
две вложенные выборки, `--historical` добавляет пять зафиксированных срезов.
Август отсутствует среди поддерживаемых срезов. Для прямого запуска параметров
одной модели передайте `--config путь.json` в формате объекта семейства из
`best_configs.json`. Для оценки зафиксированных параметров передайте
`--best-configs experiments/stage2/stage2-reference/best_configs.json`.
При этом поиск гиперпараметров пропускается. Для повторной оценки передайте
`--protocol <ID> --reevaluate <директория с run.json и predictions.parquet>`.
Для нового запуска задайте свободный `--run-id`. Для продолжения существующего
передайте его же с `--resume`.

Данные читаются из `../shared/data/FAR-Trans`. Пути для артефактов и моделей
начинаются с `experiments/stage2/<run-id>`. У каждого cutoff свой `mapping.json`.
Каталоги `models/<cutoff>/<digest>` содержат веса, конфигурацию и provenance.
Каталоги с результатами содержат Top-10, per-user metrics и метрики конфигурации.
Для июньских финалистов дополнительно сохранены Top-100, raw scores и support,
bootstrap, разбор случаев и диагностика candidate union. Raw score и позиция
доступны через `src.stage2_features.model_pair_features` для заданных user–ISIN.

- [Отчёт Stage 2](experiments/review/stage2/stage2_collaborative_filtering.md)
- [Все оценки](results/stage2_results.csv)
- [Фиксация параметров](experiments/review/stage2/best_configs.json)

## Stage 3 Hybrid Scoring

Из корня репозитория в PowerShell:

```powershell
Set-Location .\Alexsandr
$env:UV_NO_SYNC = '1'
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.cache/python"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONMALLOC = 'malloc'
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

uv run python -X faulthandler -m src.stage3 --checks --run-id stage3-local-checks
uv run python -X faulthandler -m src.stage3 --benchmark --run-id stage3-local-benchmark
uv run python -X faulthandler -m src.stage3 --experiment E14 --run-id stage3-local-e14
uv run python -X faulthandler -m src.stage3 --experiment all --run-id stage3-local
uv run python -X faulthandler -m src.stage3 --best-configs experiments/stage3/stage3-local/best_configs.json --cohorts --historical --run-id stage3-local-validation
uv run python -m src.stage3 --report experiments/stage3/stage3-local
```

Для продолжения прерванного запуска используйте его исходный `--run-id`:

```powershell
uv run python -X faulthandler -m src.stage3 --resume --run-id stage3-local
uv run python -X faulthandler -m src.stage3 --resume --run-id stage3-local-validation
```

`--experiment E14` можно заменить на E15, E16, E17, E18, E19, `fallback`
или `history`. Для E18, E19 и `history` CLI строит необходимые июньские парные контроли.
Запуск одной конфигурации принимает JSON с рецептом или с полем `config` из `run.json`:

```powershell
$best = Get-Content -Raw results/stage3_best_configs.json | ConvertFrom-Json
$config = Join-Path $PWD (Join-Path $best.picks.overall.artifact 'run.json')
uv run python -X faulthandler -m src.stage3 --config $config --run-id stage3-local-one
uv run python -X faulthandler -m src.stage3 --best-configs results/stage3_best_configs.json --experiment coverage --run-id stage3-local-coverage
uv run python -X faulthandler -m src.stage3 --best-configs results/stage3_best_configs.json --experiment ablation --run-id stage3-local-ablation
```

Запуск записывает `request.json`, provenance источников, протокол и отдельный `run.json`
после записи Top-10, Top-100 indices и per-user metrics. `--resume` сверяет fingerprint
конфигурации и протокола и повторно использует готовые checkpoints. Для восстановления
сохранённого рейтинга у финалиста достаточно `top100.parquet`, его рецепта и `sources.json`.
В `experiments/stage3/stage3-reference` лежат июньский поиск и диагностики, в
`experiments/stage3/stage3-validation` — фиксированная проверка двух вложенных и пяти
исторических когорт. Сводные таблицы лежат в `results` и в каталогах запусков.

- [Основной отчёт](experiments/review/stage3/stage3_hybrid_scoring.md)
- [Разбор ошибок](experiments/review/stage3/stage3_failure_analysis.md)
- [Проверки Stage 3](experiments/review/stage3/stage3_checks.md)
- [Схема признаков для пар user–ISIN](configs/stage3_feature_schema.json)

## Stage 4. CatBoostRanker

Из корня репозитория запустите в PowerShell весь этап одной командой `uv run`:

```powershell
Set-Location .\Alexsandr
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:PYTHONMALLOC = 'malloc'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = Join-Path $PWD '.venv\Lib\site-packages'
$stage4Python = Join-Path $PWD '.cache\python\cpython-3.11.17-windows-x86_64-none\python.exe'
uv run --no-project --python $stage4Python python -X faulthandler -m src.stage4 --experiment all --device auto --run-id stage4-reference --resume
```

Повторите ту же команду после прерывания. Блокировки предотвращают два одновременных
запуска с одним ID. Контрольные точки проверяют SHA-256 входных срезов, батчей,
моделей и результатов оценки. Windows access violation возникала в этой установке
Python 3.11.9 при обработке данных в длинном процессе. Команда использует уже
установленный Python 3.11.17 с пакетами существующей `.venv` и системным allocator.
Загрузка срезов и обучение изолированы в отдельных процессах.

Конфигурация [Stage 4](configs/stage4.json) задаёт максимум 27 обучений,
400 деревьев на конфигурацию и 10 часов на фазу поиска за запуск. При нехватке
ресурсов для полного train применяется фиксированная выборка отрицательных пар.
Валидация и июньский development используют весь eligible каталог. Апрель выбирает
objective, параметры, число деревьев и итоговый рецепт. Основная модель обучается
заново с апрельскими группами и выбранным числом деревьев. Обе версии оцениваются
в июне. Август не входит в список срезов Stage 4.

Лог `experiments/stage4/stage4-reference/logs/progress.log`. Отчёт
`experiments/stage4/stage4-reference/stage4_catboost_ranker.md`. Конфигурации,
модели CBM, Top-10, Top-100, scores и per-user metrics хранятся в папке того же
запуска. Для восстановления отчёта из готовых результатов используйте:

```powershell
$env:PYTHONMALLOC = 'default'
uv run --no-project --python $stage4Python python -m src.stage4 --report-only --run-id stage4-reference
```

Диагностика доступна с `--checks` и `--smoke-test`; у них отдельные ID по
умолчанию. `--prepare-features` готовит исторические батчи до начала поиска. Код
признаков принимает только историю, датированные метаданные и цены. Для matched
control схема, обучающие пары и метки сохраняются вместе с mapping каждого cutoff.

[Результаты проверок и ориентиры ресурсов Stage 4](experiments/review/stage4/stage4_checks.md).

## Stage 5 — LLM Encoder Features

Одна команда PowerShell из корня репозитория запускает reference-эксперимент
в существующей `.venv`. На первом запуске Hugging Face скачает около 5,3 ГБ
в стандартный кеш или в каталог, заданный `HF_HOME`.

```powershell
Set-Location '.\Alexsandr'; $env:PYTHONHASHSEED='0'; $env:PYTHONMALLOC='malloc'; $env:PYTHONDONTWRITEBYTECODE='1'; uv run --no-sync python -X faulthandler -m src.stage5 --experiment all --device auto --run-id stage5-reference --resume
```

Для возобновления повторите ту же команду с тем же `run-id`. `PYTHONMALLOC=malloc`
сохраняет обход нативных сбоев Windows, проверенный в Stage 4. Stage 5 читает
архивные модели и выборки Stage 4 и сохраняет расширенные батчи в собственной
директории. Для каждого батча проверяются исходные строки и значения признаков.

Основное сравнение — фиксированные E25 и E30 до refit. E25 использует полный
набор E24. Поиск параметров использует апрельский validation. Июнь используется
для оценки, августовский holdout остаётся закрыт. Запланированы 34 обучения
CatBoost, включая E25–E30, matched controls, поиск, seeds, refit и абляции.
Флаг `--embedding-4b` добавляет 35-е обучение и загрузку около 8,1 ГБ при
отсутствии весов. Его результат хранится вместе с результатом фиксированной
модели E30 на 0.6B.

- [Настройки эксперимента](configs/stage5.json)
- [Ревизии и параметры обязательных моделей](configs/stage5_models.json)
- [Проверки и оценка ресурсов](experiments/review/stage5/stage5_checks.md)
- Прогресс — `experiments/stage5/stage5-reference/logs/progress.log`
- Итоговый отчёт — `experiments/stage5/stage5-reference/stage5_llm_encoder.md`
- Predictions, CBM, метрики, графики и checkpoints — `experiments/stage5/stage5-reference`

Диагностика из `Alexsandr`: `uv run --no-sync python -m src.stage5 --checks`.
Флаги `--smoke-test`, `--prepare-embeddings`, `--prepare-features`,
`--experiment E30` и `--report-only --run-id stage5-reference` доступны через
тот же модуль. Smoke использует замороженную уменьшенную выборку. Если модели
есть в локальном кеше, он дополнительно запускает короткую реальную проверку;
учебные CatBoost-модели smoke используют синтетические векторы. При обычном
reference-запуске используется только реальный Qwen inference.

## Stage 6 · LLM Reranker

Один запуск готовит фиксированные пулы, выполняет реальный inference, выбирает
настройки на апрельской когорте и оценивает их на июньских 2 000 пользователях.
Основной пул строит сохранённая модель E24-coarse-0 до refit. В апрельскую
выборку входят первые 500 warm users по хешу Stage 0, а в pilot — её первые 100.

```powershell
Set-Location '.\Alexsandr'; $env:PYTHONHASHSEED='0'; $env:PYTHONMALLOC='malloc'; $env:PYTHONDONTWRITEBYTECODE='1'; uv run --no-sync python -X faulthandler -m src.stage6 --experiment all --device auto --run-id stage6-reference --resume
```

Этот же запуск скачивает отсутствующие веса согласно [манифесту](configs/stage6_models.json).
На RTX 4080 Laptop ожидается около 9,3 ГБ загрузок для E31 и E33 при пустом
кеше этих двух моделей. E32 пропускается из-за объёма BF16 весов и отсутствия
проверенного Windows-бэкенда 4-bit. Репликация LLMRank ограничена 30 из исходных 500
пользователей и использует сохранённый Qwen3-1.7B. Вариант E31 с K=50 просит
только Top-10 и дополняет хвост исходным порядком.

Бюджет одной сессии — 6 часов. `benchmark.json` сохраняет первичный замер.
При прогнозе выше 85% бюджета применяется компактная сетка с K=20 для обоих
ранжировщиков. Размер основной когорты остаётся 2 000. Повторите ту же команду
после паузы или прерывания. SQLite фиксирует pointwise батчи и каждый завершённый
listwise запрос в транзакции. `PYTHONMALLOC=malloc` и перезапуск worker при native
Windows сбое повторяют политику Stage 5.

- [Настройки](configs/stage6.json)
- Прогресс — `experiments/stage6/stage6-reference/logs/progress.log`
- Отчёт — `experiments/stage6/stage6-reference/stage6_report.md`
- Кеш и checkpoint — `experiments/stage6/stage6-reference/inference.sqlite3`
- Проверка одного примера — `experiments/stage6/stage6-reference/personal_verification.json`

После native Windows сбоя в Python 3.11.9 можно продолжить из корня репозитория
в Git Bash с уже установленным Python 3.11.17. Пакеты берутся из текущей
`.venv`, а `--run-id` сохраняет прежний checkpoint.

```bash
PYTHONPATH="$(cygpath -aw "$PWD/Alexsandr/.venv/Lib/site-packages")" PYTHONHASHSEED=0 PYTHONMALLOC=default PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --directory ./Alexsandr --no-project --python ./.cache/python/cpython-3.11.17-windows-x86_64-none/python.exe python -X faulthandler -m src.stage6 --experiment all --device auto --run-id stage6-reference --resume
```

Флаги `--checks`, `--prepare-candidates`, `--offline-smoke`, `--smoke-test` и
`--report-only` доступны через тот же модуль. Диагностическим запускам задавайте
отдельный `--run-id`. `--experiment E31` и `--experiment E33` выполняют
апрельский pilot, `--experiment E34` выполняет апрельский подбор fusion.
Для проверки именно существующей контрольной точки можно добавить
`--resume-check` к команде с её `--run-id`. Если апрельский подбор завершён,
проверка загрузит зафиксированные параметры и оценит E33 на трёх июньских
пользователях. До завершения подбора она проверяет первые три апрельских
запроса каждого ранжировщика.
