# Pipe Matcher MVP — подбор и ранжирование аналогов труб

MVP-сервис для подбора и ранжирования топ-K позиций каталога труб по текстовому запросу (с нормализацией, парсингом атрибутов, предупреждениями по несовпадениям и выгрузкой JSON). Финальная модель — **`lgbm_ranker_v2`** (сохранена в артефакте `artifacts/lgbm_ranker_v1.joblib` для совместимости путей).

## Структура проекта

```text
Project_2/
├── api/
│   └── main.py              # FastAPI сервис (/health, /match, /batch_match)
├── ui/
│   └── app.py               # Gradio веб-интерфейс
├── scripts/
│   ├── train.py             # Обучение и сохранение модели
│   ├── evaluate.py          # Оценка метрик, латентности и детерминизма
│   └── mvp_cli.py           # Консольный запуск MVP
├── src/
│   ├── normalize.py         # Нормализация текста
│   ├── parser.py            # Парсинг геометрии, типа, класса и покрытия
│   ├── compare.py           # Сравнение пары запрос/кандидат и предупреждения
│   ├── features.py          # Построение признаков пары
│   └── predict.py           # PipeMatcherBundle (загрузка артефактов и инференс)
├── artifacts/
│   ├── catalog_v1.parquet
│   ├── lgbm_ranker_v1.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── splits_v1.json
│   ├── train_val_ground_truth.json
│   ├── test_ground_truth.json
│   └── eval_report.json
└── docs/
    └── training_report.md   # Отчёт по обучению и валидации
```

## Окружение и установка

Требования: Windows/Linux, Python **3.12.3**, CPU (проверено на AMD Ryzen 7 7730U, 16 GB RAM).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install pandas numpy scikit-learn lightgbm joblib pyarrow fastapi uvicorn gradio
```

## Запуск приложения

### 1. Консольный MVP (CLI)

```powershell
python -m scripts.mvp_cli "труба бесшовная 219х8 гост 8732-78 в-09г2с гост 8731-74"
```

### 2. REST API (FastAPI)

Если порт `8000` занят или заблокирован системой (`WinError 10013`), используйте свободный порт, например `8010`:

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8010 --reload
```

- Swagger UI: `http://127.0.0.1:8010/docs`
- Проверка здоровья: `GET http://127.0.0.1:8010/health`
- Подбор по запросу: `POST http://127.0.0.1:8010/match`

Пример запроса из PowerShell:

```powershell
Invoke-RestMethod -Uri "[http://127.0.0.1:8010/match](http://127.0.0.1:8010/match)" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"труба бесшовная 219х8 гост 8732-78 в-09г2с гост 8731-74","top_k":5}' |
  ConvertTo-Json -Depth 5
```

### 3. Веб-интерфейс (Gradio)

```powershell
python -m ui.app
```

По умолчанию открывается на `http://127.0.0.1:7860`.

## Обучение и оценка модели

### 1. Обучение

```powershell
python -m scripts.train
```

Скрипт обучает `LGBMRanker` (`lambdarank`, 23 признака пары) на сплите `SHA-256 % 10` (`train: 372`, `val: 37`, `test: 112` из 578 записей каталога) и обновляет артефакты в `artifacts/`.

### 2. Оценка и замер задержки

```powershell
python -m scripts.evaluate
```

Контрольные метрики финальной модели `lgbm_ranker_v2`:

- **Val (`n=37`):** `Hit@1 = 54.1%`, `Hit@5 = 89.2%`
- **Test (`n=112`):** `Hit@1 = 51.8% (58/112)`, `Hit@5 = 89.3% (100/112)`
- **Latency (100 запросов):** `100/100 <= 2s`, `p50 = 0.035s`, `max = 0.085s`, `deterministic = True`

## Примечания

- Файлы `splits_v1.json`, `train_val_ground_truth.json`, `test_ground_truth.json` и `eval_report.json` нужны для воспроизводимой оценки и отчёта; для инференса требуются `catalog_v1.parquet`, `lgbm_ranker_v1.joblib` и `tfidf_vectorizer.joblib`.
- Исходные таблицы (`2022год_НГП.xlsx`, `2023год_НГП.xlsx`) и локальные артефакты при необходимости добавьте в `.gitignore`, если не планируете хранить их в репозитории.
