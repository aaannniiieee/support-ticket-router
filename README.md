# Support ticket router — жизненный цикл ML-модели

Сервис по тексту обращения в поддержку велопроката определяет очередь: `payment` (оплата), `breakdown` (поломка),
`booking` (бронь), `account` (аккаунт), `other` (другое). Возвращает категорию, уверенность, версию модели и `request_id`.

- **Пользователь:** оператор первой линии поддержки. Ошибку маршрутизации он может исправить вручную, поэтому
  важнее стабильная доля верных ответов, чем идеальная точность на каждом обращении.
- **Путь:** **В** — scikit-learn на CPU, все локально и бесплатно. Платный API, GPU и облако не нужны.
- **Данные:** синтетические, генерируются кодом (`pipeline/datagen.py`, seed 42). Персональных данных нет.
- **Паспорт проекта:** [`project_passport.md`](project_passport.md). **Разбор ошибок:** [`artifacts/error_analysis.md`](artifacts/error_analysis.md).

## Архитектура

```
configs/v*.json ─┐
configs/data.json┤  prepare ─► train ─► evaluate ─► validate ─► publish ─► artifacts/models/<v>/ + champion.json
eval/eval_v1.jsonl┘                │          │            │  (gate)     │
                                   └──────────┴────────────┴─────────────┴─► MLflow (runs, Registry: champion / previous)
                                                                                         │
                                         FastAPI (app/) ◄── MODEL_VERSION или champion ◄─┘ ─► logs/requests.jsonl ─► scripts/monitor.py
Airflow DAG (dags/) запускает те же шаги; CI (GitHub Actions) — pipeline, тесты, Docker, smoke, откат, Airflow.
```

| Папка | Что внутри |
|---|---|
| `app/` | FastAPI (`main.py`), адаптер модели и проверка ввода (`model.py`), нормализация текста (`text.py`), настройки из env |
| `pipeline/` | шаги `prepare`, `train`, `evaluate`, `validate` (quality gate), `publish`, `rollback`, `run` (все шаги) |
| `configs/` | версии модели `v1`–`v4`, параметры данных, порог gate, пороги мониторинга |
| `eval/` | eval-набор `eval_v1.jsonl` (20 случаев) и рубрика |
| `dags/` | Airflow DAG `ticket_router_pipeline` |
| `tests/` | API, модель, quality gate, безопасность (41 тест) |
| `scripts/` | smoke-тест, симуляция трафика, мониторинг, экспорт MLflow, скриншоты |
| `artifacts/` | доказательства: результаты прогонов, логи сервиса, мониторинг, Airflow, скриншоты, экспорт MLflow |

## Требования к компьютеру

Python 3.12, 2 ГБ RAM, ~1 ГБ на диске (MLflow — основная часть). Docker — только для проверки контейнера.
Airflow 3.4 работает на Linux/macOS/WSL; на Windows без WSL его можно проверить через CI (см. ниже).

## Установка

```bash
git clone https://github.com/aaannniiieee/ml-lifecycle-project.git && cd ml-lifecycle-project
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env
```

Скачивать ничего не нужно: данные генерируются шагом `prepare`, модель обучается за секунды.

## Pipeline и eval

```bash
python -m pipeline.run --version v1   # baseline: выпускается, становится champion
python -m pipeline.run --version v2   # кандидат: заблокирован (хуже champion), код выхода 1
python -m pipeline.run --version v3   # плохая версия: заблокирована порогом, код выхода 1
python -m pipeline.run --version v4   # улучшенный кандидат: выпускается, champion = v4, previous = v1
```

Шаги по отдельности: `python -m pipeline.prepare`, `python -m pipeline.train --version v4`,
`python -m pipeline.evaluate --version v4`, `python -m pipeline.validate --version v4`, `python -m pipeline.publish --version v4`.

Результаты: `artifacts/pipeline_runs/<версия>/` (`metrics.json`, `gate.json`, `predictions.jsonl`, `confusion_matrix.csv`, `errors.md`).
Повторный запуск с теми же входами дает ту же модель (тот же sha256), `publish` отвечает «уже выпущена, без изменений».

## MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Experiment `support-ticket-router`, модель в Registry `support-ticket-router` с алиасами `champion` и `previous`.
Экспорт runs и Registry в JSON: `python scripts/export_mlflow.py` → `artifacts/mlflow/mlflow_export.json`.

## Тесты

```bash
pytest
```

## Сервис

```bash
uvicorn app.main:app --port 8000                 # отдает champion
MODEL_VERSION=v1 uvicorn app.main:app --port 8000   # конкретная версия (откат без пересборки)
```

```bash
curl localhost:8000/health
curl localhost:8000/version
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "Списали деньги дважды за поездку"}'
```

Ответ:

```json
{"request_id": "5f0c…", "label": "payment", "confidence": 0.97, "model_version": "v4", "registry_version": 3, "run_id": "5e71ef93…"}
```

Ошибки ввода — `422` с полем `error`: `empty_text`, `no_letters`, `text_too_long` (модель не вызывается), `invalid_request` (неверная схема).

Smoke-тест: `python scripts/smoke_test.py --url http://localhost:8000 --expect-version v4`.

## Docker

```bash
python -m pipeline.run --version v1 && python -m pipeline.run --version v4   # модели попадают в образ
docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t ticket-router:v4 .
docker run -d -p 8000:8000 --name svc ticket-router:v4
python scripts/smoke_test.py --url http://localhost:8000 --expect-version v4
docker run -d -p 8001:8000 -e MODEL_VERSION=v1 --name svc_v1 ticket-router:v4    # откат
python scripts/smoke_test.py --url http://localhost:8001 --expect-version v1
```

## Откат

- **Сервис:** перезапуск с `MODEL_VERSION=<предыдущая версия>` и повторный smoke-тест.
- **Registry и версия по умолчанию:** `python -m pipeline.rollback` (на `previous`) или `python -m pipeline.rollback --to v1`.
  Меняет алиасы `champion`/`previous` и `artifacts/models/champion.json`, пишет запись в `artifacts/service/release_history.jsonl`.

## Airflow

```bash
export AIRFLOW_HOME=$PWD/.airflow AIRFLOW__CORE__DAGS_FOLDER=$PWD/dags AIRFLOW__CORE__LOAD_EXAMPLES=False
export PIPELINE_PYTHON=$PWD/.venv/bin/python PROJECT_DIR=$PWD
pip install "apache-airflow==3.4.1" --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.4.1/constraints-3.12.txt   # в отдельном venv
airflow standalone
airflow dags trigger ticket_router_pipeline --conf '{"version": "v4"}'
```

DAG `ticket_router_pipeline`: `prepare >> train >> evaluate >> validate >> publish`, параметр `version`, ручной запуск.
В CI DAG запускается трижды (успех v4, блокировка v3, повтор v4); логи, состояния задач и скриншоты — в `artifacts/airflow/`.

## CI

`.github/workflows/ci.yml`, два job'а:
1. **pipeline-tests-docker:** pipeline v1 → v2 (обязана быть заблокирована) → v3 (обязана быть заблокирована) → v4 → повтор v4;
   pytest; мониторинг на симулированном трафике; `docker build`; smoke-тест v4; откат на v1 и повторный smoke-тест.
2. **airflow:** Airflow standalone, три запуска DAG, проверка состояний задач, скриншоты UI.

Без платного API, ключей, GPU и скачивания больших моделей.

## Логи и мониторинг

Каждый запрос — строка JSON в `logs/requests.jsonl` (и в stdout): `ts`, `request_id`, `path`, `status`, `latency_ms`,
`model_version`, `run_id`, `label`, `confidence`, `text_len`, `text_sha256`, `error`. **Сам текст обращения не логируется.**

```bash
python scripts/simulate_traffic.py -n 200                 # обычный трафик (in-process)
python scripts/simulate_traffic.py -n 200 --mode drift    # дрейф: английский, мусор, другие темы
python scripts/monitor.py --log logs/requests.jsonl --out artifacts/monitoring/summary.json
```

Пороги — `configs/monitoring.json`. Примеры: `artifacts/monitoring/summary_normal.json` (OK) и `summary_drift.json` (ALERT).

## Типичные сбои

| Симптом | Причина | Решение |
|---|---|---|
| `RuntimeError: нет .../champion.json` при старте сервиса | не выпущена ни одна версия | `python -m pipeline.run --version v4` или задать `MODEL_VERSION` |
| `validate ... BLOCKED`, код выхода 1 | версия не прошла quality gate | это ожидаемое поведение; причина в `artifacts/pipeline_runs/<v>/gate.json` |
| `publish ... уже выпущена с другой моделью` | изменили конфиг, не меняя имя версии | завести новую версию `configs/vN.json` |
| `UntrustedTypesFoundException` в MLflow | своя функция в sklearn-пайплайне | добавить ее в `skops_trusted_types` в `pipeline/train.py` |
| Airflow не стартует на Windows | Airflow не поддерживает Windows | WSL или CI job `airflow` |

## Ограничения

- Данные синтетические и шаблонные: holdout почти идеален, реальное качество оценивает только eval_v1 (20 случаев, одна ошибка ≈ 0.05 macro-F1).
- Обращения с несколькими темами (b02) маршрутизируются по самому «громкому» слову.
- Только русский язык и транслит; английский текст получает низкую уверенность (видно в мониторинге дрейфа).
- Код написан с помощью ИИ-ассистента (Claude Code); постановка задачи, eval-набор, порог и выбор версии описаны и обоснованы в паспорте.
