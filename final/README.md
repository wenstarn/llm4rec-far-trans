# E29 · проверка и воспроизведение

Единственный файл для сдачи — [predictions.csv](predictions.csv), **E29-generated-tfidf**, 4 330 строк данных и один заголовок. Официальное среднее nDCG@10 равно **0.5321461468978652**. [Результат evaluator](evaluation.json) · [Результат контроля](matched_control_evaluation.json) · [Сравнение](comparison.csv) · [Настройки](run_config.json) · [Архивные измерения](runtime.json)

## Что входит в комплект

- Два сохранённых CatBoost PairLogit 1.2.10, [generated](models/E29-generated-tfidf/) и [original](models/E29-original-tfidf/), 76 и 58 деревьев. Для каждого сохранены веса, параметры и история обучения. Пути в метаданных приведены относительно репозитория, хеши этих JSON обновлены. Байты моделей сохранены.
- [Пять исторических окон](windows.json) содержат нужные для сверки поля манифестов Stage 4 и хеши исходников. Пользовательские срезы и обучающие матрицы остаются локальными.
- [719 описаний](descriptions.json) привязаны к SHA-256 исходных текстов as-of для 785 активов. Qwen/Qwen3-1.7B, ревизия `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. При отклонении использовался один повтор, далее исходный текст. За всю историю кэша 231 отклонённая попытка, 52 возврата к оригиналу для 73 активов, 0 возвратов Top-10. Режим `--bundle` прекращает работу при расхождении ключей, настроек или хешей. Модель Qwen и CUDA для этого режима не нужны.
- [Официальный пакет v2](../shared/FAR_Trans_GSB_FKN_Final_433_v2/) находится в `shared/FAR_Trans_GSB_FKN_Final_433_v2/`. Команда `--bundle` по умолчанию использует его протокол, список пользователей, starter и evaluator.

**Level B подтверждён для компактного комплекта.** В изолированной копии на CPU обе выдачи E29 побайтово совпали с исходными CSV. Использованы сохранённые веса CatBoost и 719 описаний. GPU и новые вызовы LLM не требуются. Полное переобучение (Level C) не выполнялось.

Проверка проходила в существующем окружении Windows с Python 3.11.9. Чистую установку зависимостей по инструкции ниже отдельно не проверяли. Время в `runtime.json` относится к [архивному запуску](../research/stage653_report.md).

## Проверить комплект без датасета

Из корня клона в PowerShell. Нужны Git, Python 3.11 и uv. Зависимости зафиксированы в [uv.lock](../Alexsandr/uv.lock). Для отдельного окружения используется `.venv-bundle`. Команды ниже выполняются в одной сессии.

```powershell
$repo = (Get-Location).Path
Set-Location (Join-Path $repo 'Alexsandr')
$env:UV_PROJECT_ENVIRONMENT = (Join-Path $repo 'Alexsandr/.venv-bundle')
uv sync --frozen --group dev
$python = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts/python.exe'
& $python -B -m pytest -q tests/test_official_bundle.py
Set-Location $repo
```

Тесты проверяют официальный roster, структуру и хеш предсказаний, загрузку обеих моделей, привязку к окнам и отказ при повреждении кэша. Файлы пакета v2 и записи контрольных сумм чувствительны к переводу строк.

## Повторить расчёт на CPU

Распакуйте [FAR-Trans](https://researchdata.gla.ac.uk/1658/) в `shared/data/FAR-Trans/`. Нужны неизменённые `transactions.csv`, `asset_information.csv`, `customer_information.csv` и `close_prices.csv`. Данные не входят в Git. Из корня клона с окружением предыдущего раздела выполните следующие команды.

```powershell
$env:PYTHONHASHSEED = '0'
$env:PYTHONMALLOC = 'malloc'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
Push-Location (Join-Path $repo 'Alexsandr')
try {
    & $python -B -X faulthandler -m src.official_final --bundle
    if ($LASTEXITCODE -ne 0) { throw 'Ошибка запуска E29' }
} finally {
    Pop-Location
}
foreach ($name in 'evaluation.json','matched_control_evaluation.json') {
    $expected = Get-Content -Raw "final/$name" | ConvertFrom-Json
    $actual = Get-Content -Raw "outputs/bundle_replay/$name" | ConvertFrom-Json
    if ($actual.predictions_sha256 -ne $expected.predictions_sha256) {
        throw "Расхождение SHA-256 для $name"
    }
    $actual.metrics
}
```

[Адаптер](../Alexsandr/src/official_final.py) заново строит признаки, обучает восемь CF-компонентов, использует сохранённые описания и веса CatBoost, формирует два CSV и вызывает официальный evaluator. Путь вывода по умолчанию — `outputs/bundle_replay/`. Повторный запуск в этот каталог перезапишет результаты повтора. Для отдельного запуска укажите новый `--output-dir`. Возможны численные различия между платформами. Без `--bundle` используется исходный режим с локальными архивами и генератором.

Ожидаемый SHA-256 основного файла — `03f08d4e4334347b54088418802a9b8fc49ccbb8c549ae44175813ae012cbdb9`. Поле `git_commit` архивного запуска относится к историческому окружению и не идентифицирует будущий коммит сдачи.
