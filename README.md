# Support ticket router - жизненный цикл ML-модели

Сервис по тексту обращения в поддержку велопроката определяет очередь: `payment` (оплата), `breakdown` (поломка),
`booking` (бронь), `account` (аккаунт), `other` (другое). Возвращает категорию, уверенность, признак ручной проверки,
версию модели и `request_id`.

- Пользователь: оператор первой линии поддержки. Ошибку маршрутизации он может исправить вручную, а обращения
  с низкой уверенностью (`needs_review: true`) разбирает сам.
- Путь: В - scikit-learn на CPU, все локально и бесплатно.
- Данные: синтетические, генерируются кодом (`pipeline/datagen.py`, seed 42). Персональных данных нет.
- Паспорт проекта: [`project_passport.md`](project_passport.md). Разбор ошибок: [`artifacts/error_analysis.md`](artifacts/error_analysis.md).

## Архитектура

1. pipeline: prepare -> train -> evaluate -> validate (quality gate) -> publish. Входы: `configs/`, `eval/eval_v1.jsonl`.
2. Каждый шаг пишет параметры, метрики и артефакты в MLflow; publish регистрирует модель в Registry (алиасы champion / previous) и кладет ее в `artifacts/models/<v>/`.
3. `scripts/collect_release.py` переносит выпущенные модели (champion и previous) в папку `release/` и результаты прогонов в `artifacts/pipeline_runs/`. Из `release/` собирается Docker-образ.
4. Сервис FastAPI (`app/`) загружает версию из `MODEL_VERSION` или champion и пишет журнал запросов, который читает `scripts/monitor.py`.
5. Airflow DAG (`dags/`) запускает те же шаги; CI в GitHub Actions прогоняет pipeline, тесты, Docker, smoke, откат и Airflow.

| Папка | Что внутри |
|---|---|
| `app/` | FastAPI (`main.py`), модель и проверка ввода (`model.py`), нормализация текста (`text.py`), настройки (`settings.py`) |
| `pipeline/` | шаги `prepare`, `train`, `evaluate`, `validate`, `publish`, `rollback`, `run` |
| `configs/` | версии модели `v1`-`v4`, данные, порог gate, пороги мониторинга |
| `eval/` | eval-набор `eval_v1.jsonl` и рубрика |
| `release/` | выпущенные модели v4 (champion) и v2 (previous) с `release.json` |
| `dags/` | Airflow DAG `ticket_router_pipeline` |
| `tests/` | API, модель, gate, pipeline, безопасность |
| `scripts/` | smoke-тест, трафик, мониторинг, сбор релиза, экспорт MLflow |
| `artifacts/` | `pipeline_runs/`, `service/`, `monitoring/`, `airflow/`, `ci/`, `mlflow/`, `screenshots/`, `error_analysis.md` |

## Требования

Python 3.12, около 1 ГБ на диске (в основном MLflow). Docker нужен только для контейнера.
Airflow 3.4 работает на Linux/macOS/WSL, на Windows без WSL его можно проверить через CI.

## Установка

```bash
git clone https://github.com/aaannniiieee/support-ticket-router.git && cd support-ticket-router
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Настройки читаются из переменных окружения, их список с значениями по умолчанию - в `.env.example`.
Секретов проекту не нужно. Данные генерируются шагом `prepare`, модель обучается за секунды.

## Pipeline и eval

```bash
python -m pipeline.run --version v1   # baseline: выпускается, champion = v1
python -m pipeline.run --version v2   # кандидат: выпускается (не хуже v1), champion = v2
python -m pipeline.run --version v3   # плохая версия: заблокирована, код выхода 1
python -m pipeline.run --version v4   # выпускается, champion = v4, previous = v2
```

Шаги по отдельности: `python -m pipeline.prepare`, `python -m pipeline.train --version v4`, `python -m pipeline.evaluate --version v4`,
`python -m pipeline.validate --version v4`, `python -m pipeline.publish --version v4`.

Все результаты прогона пишутся в `data/processed/`, `artifacts/work/`, `artifacts/models/` и `mlflow.db`, они не в git,
поэтому повторный прогон не меняет файлы репозитория. Повторный запуск уже выпущенной версии ничего не меняет в выпуске.
Чтобы обновить релиз и доказательства в репозитории: `python scripts/collect_release.py`.

## MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Experiment и модель в Registry называются `support-ticket-router`. Экспорт runs и Registry: `python scripts/export_mlflow.py`.

## Тесты

```bash
pytest
```

## Сервис

```bash
MODELS_DIR=release uvicorn app.main:app --port 8000      # модели из release/, без запуска pipeline
uvicorn app.main:app --port 8000                         # модели из artifacts/models после pipeline
MODEL_VERSION=v2 MODELS_DIR=release uvicorn app.main:app --port 8000   # конкретная версия (откат)
```

```bash
curl localhost:8000/health
curl localhost:8000/version
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "Списали деньги дважды за поездку"}'
```

Ответ:

```json
{"request_id": "c1f0...", "label": "payment", "confidence": 0.93, "needs_review": false, "model_version": "v4", "registry_version": 3, "run_id": "ca97d01be1c542da9f8ae972a8bc8d2f"}
```

`needs_review: true`, если уверенность ниже `REVIEW_THRESHOLD` (0.5). Ошибки ввода - `422` с полями `error` и `detail`:
`empty_text`, `no_letters`, `text_too_long` (модель не вызывается), `invalid_request` (неверная схема).

Smoke-тест: `python scripts/smoke_test.py --url http://localhost:8000 --expect-version v4`.

## Docker

Образ собирается из `release/`, то есть из тех же моделей, что в Registry и паспорте.

```bash
docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t ticket-router:v4 .
docker run -d -p 8000:8000 --name svc ticket-router:v4
python scripts/smoke_test.py --url http://localhost:8000 --expect-version v4
docker run -d -p 8001:8000 -e MODEL_VERSION=v2 --name svc_v2 ticket-router:v4    # откат
python scripts/smoke_test.py --url http://localhost:8001 --expect-version v2
```

## Откат

- Сервис: перезапуск с `MODEL_VERSION=<предыдущая версия>` и повторный smoke-тест.
- Registry: `python -m pipeline.rollback` (на `previous`) или `python -m pipeline.rollback --to v4`.
  Меняет алиасы `champion`/`previous`, `champion.json` и пишет запись в журнал выпусков (`artifacts/service/release_history.jsonl`).

## Airflow

```bash
export AIRFLOW_HOME=$PWD/.airflow AIRFLOW__CORE__DAGS_FOLDER=$PWD/dags AIRFLOW__CORE__LOAD_EXAMPLES=False
export PIPELINE_PYTHON=$PWD/.venv/bin/python PROJECT_DIR=$PWD
pip install "apache-airflow==3.4.1" --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.4.1/constraints-3.12.txt   # в отдельном venv
airflow standalone
airflow dags trigger ticket_router_pipeline --conf '{"version": "v4"}'
```

DAG `ticket_router_pipeline`: `prepare >> train >> evaluate >> validate >> publish`, параметр `version`, ручной запуск.
В CI DAG запускается трижды (успех v4, блокировка v3, повтор v4); логи, состояния задач и скриншоты - в `artifacts/airflow/`.

## CI

`.github/workflows/ci.yml`:
1. pipeline-tests-docker: pipeline v1, v2, v3 (обязана быть заблокирована), v4 и повтор v4; сравнение отпечатков
   предсказаний с `release/`; pytest; мониторинг; `docker build`; smoke v4; откат на previous и повторный smoke.
2. airflow: Airflow standalone, три запуска DAG, проверка состояний задач, скриншоты UI.

## Логи и мониторинг

Каждый запрос - строка JSON в `logs/requests.jsonl` и в stdout: `ts`, `request_id`, `path`, `status`, `latency_ms`,
`model_version`, `run_id`, `label`, `confidence`, `needs_review`, `text_len`, `text_sha256`, `error`. Сам текст обращения не логируется.

```bash
python scripts/simulate_traffic.py --url http://localhost:8000 -n 200               # обычный трафик через HTTP
python scripts/simulate_traffic.py --url http://localhost:8000 -n 200 --mode drift  # дрейф
python scripts/monitor.py --log logs/requests.jsonl --out artifacts/monitoring/summary.json
```

Без `--url` трафик идет в приложение внутри процесса. Пороги - `configs/monitoring.json`.

## Типичные сбои

| Симптом | Причина | Решение |
|---|---|---|
| `RuntimeError: нет .../champion.json` при старте сервиса | не выпущена ни одна версия | `MODELS_DIR=release` или запустить pipeline |
| `validate ... BLOCKED`, код выхода 1 | версия не прошла quality gate | ожидаемое поведение, причина в `artifacts/work/<v>/gate.json` |
| `publish ... уже выпущена с другой моделью` | изменили конфиг, не меняя имя версии | завести новую версию `configs/vN.json` |
| `UntrustedTypesFoundException` в MLflow | своя функция в sklearn-пайплайне | добавить ее в `skops_trusted_types` в `pipeline/train.py` |
| Airflow не стартует на Windows | Airflow не поддерживает Windows | WSL или CI job `airflow` |

## Ограничения

- Данных мало и они шаблонные: на новых формулировках (holdout по исходным фразам) macro-F1 0.46-0.59, хотя на eval 0.82-0.87.
- Обращения с несколькими темами (b02) маршрутизируются по самому «громкому» слову.
- Только русский язык и транслит; английский текст получает низкую уверенность и уходит на ручную проверку.
- Скриншоты MLflow снимались скриптом `scripts/screenshots_mlflow.py` (нужен `requirements-dev.txt`).
