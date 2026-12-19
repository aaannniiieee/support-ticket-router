# Паспорт проекта: support ticket router

## 1. Задача, пользователь, вариант, версия

| | |
|---|---|
| Задача | Текст обращения в поддержку велопроката → категория (`payment`, `breakdown`, `booking`, `account`, `other`) + уверенность |
| Пользователь | Оператор первой линии: получает обращение сразу в нужной очереди, может перекинуть его вручную |
| Вариант | **В** — scikit-learn на CPU, все локально и бесплатно |
| Версия проекта | выпуск **v4** (алиас `champion`, Registry version 2), откат на **v1** (`previous`, version 1); git-тег `submission` |
| Ограничения | только русский текст и транслит, до 1000 символов; данные синтетические; одна тема на обращение |

## 2. Репозиторий и версии

| Компонент | Версия |
|---|---|
| Репозиторий | https://github.com/aaannniiieee/ml-lifecycle-project, тег `submission` |
| Код финального прогона | commit `311f0e9` (`git_dirty=False`) — записан в тег `git_commit` каждого MLflow-run и в `release.json` |
| Окружение | Python 3.12.7, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, MLflow 3.18.2, FastAPI 0.168.3 (`requirements.txt`); Airflow 3.4.1 в отдельном окружении |
| Данные | `tickets_v1`: генератор `pipeline/datagen.py`, seed 42, 300 обращений → train 240 / holdout 60 (стратифицированно); train sha256 `63bad3bba04a…8752`, holdout `e56562dcfda7…e38e`; на Windows и Linux (CI) хеши совпадают |
| Eval | `eval/eval_v1.jsonl`, `eval_v1`, 20 случаев (9 normal, 7 boundary, 1 security, 3 invalid), sha256 `059033d92edc…1ead`; рубрика `eval/RUBRIC.md` |
| v1 (baseline) | `configs/v1.json`: без предобработки, CountVectorizer по словам, MultinomialNB α=1.0; модель sha256 `7d437061…3da` |
| v2 (кандидат) | `configs/v2.json`: TF-IDF char_wb 2–5, sublinear, LogisticRegression C=10, balanced; sha256 `39116260…79ca` |
| v3 (плохая) | `configs/v3.json`: как v1, но обучена на 5% данных (10 строк) — для демонстрации блокировки |
| v4 (выпуск) | `configs/v4.json`: v2 + предобработка `translit_v1` (`app/text.py`); sha256 `6f2ac52f…8678` |
| Промпт | не применимо (путь В); вместо него — версия предобработки и признаков в тегах `preprocessing_version`, `features_version` |

Происхождение любого результата восстанавливается по тегам MLflow-run: `git_commit`, `git_dirty`, `config_sha256`,
`data_version`, `train_sha256`, `eval_version`, `eval_sha256`, `model_sha256`, `env.*`, `command`. Те же поля — в `artifacts/models/<v>/release.json` и в ответе `GET /version`.
Повторное обучение дает побайтно ту же модель: sha256 моделей совпали в двух независимых прогонах.

## 3. Качество

**Главная метрика:** macro-F1 на eval_v1 (17 оцениваемых случаев). **Порог:** 0.80 и accuracy на обычных случаях ≥ 0.85,
все невалидные отклонены, max latency ≤ 50 мс (`configs/gate.json`).

**Обоснование порога.** Ошибка маршрутизации не опасна — оператор перекинет обращение. Но ниже 0.80 примерно каждое
пятое обращение уходит не туда, и автоматическая маршрутизация перестает экономить время. Порог зафиксирован в первом
коммите `9580148` (19.12, 21:13) — до первого сравнения v1 и v2 (21:14).

| Версия | eval macro-F1 | accuracy normal / boundary | invalid отклонено | holdout macro-F1 | Gate |
|---|---|---|---|---|---|
| v1 baseline | **0.953** | 1.00 / 0.86 | 3/3 | 0.918 | PASS |
| v2 кандидат | 0.885 | 1.00 / 0.71 | 3/3 | 1.000 | **BLOCKED**: хуже champion v1 |
| v3 плохая | 0.509 | 0.44 / 0.71 | 3/3 | 0.346 | **BLOCKED**: порог, accuracy normal, хуже champion |
| v4 выпуск | **0.953** | 1.00 / 0.86 | 3/3 | 1.000 | PASS |

**История gate.** В первом раунде правила против регрессии не было: v2 прошла порог 0.80 и была выпущена, хотя на eval хуже v1
(0.885 против 0.953). Champion откатили на v1, порог не меняли, добавили правило `max_regression_vs_champion = 0.0`
(коммит `8028a07`). Результаты и журнал выпусков первого раунда — `artifacts/pipeline_runs/v2_round1_published/`.
Финальный прогон всех версий выполнен на коде `311f0e9`.

**Разобранные ошибки** (подробно — `artifacts/error_analysis.md`):
1. **b02** «Замок не открываеться, а в приложении аренда идет и деньги капают» — ожидали `breakdown`, все версии: `payment` (0.40–0.49).
   Две темы в одном тексте, модель выбирает по слову «деньги». Уверенность ниже 0.5 — это видно в мониторинге; лечится данными со смешанными темами (`tickets_v2`).
2. **b05** «ne mogu voiti v akkaunt» — v2: `other` (0.26). Символьные n-граммы не видели латиницу. v1 ответила верно лишь случайно
   (уверенность 0.20 = 1/5, равные вероятности, `argmax` взял первый класс). Исправлено в v4 нормализацией транслита: `account` (0.97).

**Почему выпущена v4, а не v1 при равном macro-F1:** у v1 верный ответ на b05 — случайность, holdout v4 выше (1.000 против 0.918), v4 устойчива к опечаткам и латинице.

## 4. MLflow

| | |
|---|---|
| Experiment | `support-ticket-router` (id 1), tracking `sqlite:///mlflow.db` |
| Runs | v1 `b9422974fc444d45a1d2089dc620ed06` · v2 `96a80e6dcc0d48dd9ea4417e91d06e4c` (`quality_gate=blocked`) · v3 `379107119f464828a052ff768463e5e1` (`quality_gate=blocked`) · **v4 `340a8ee4b4194daba96a9a726b09114c`** |
| В каждом run | параметры всего конфига; метрики holdout, eval (macro-F1, accuracy по типам, invalid, latency), размер модели; теги версий (раздел 2) и `quality_gate`; артефакты `config/`, `data/manifest.json`, `eval/{metrics,predictions,confusion_matrix,errors,gate}`, модель с input example |
| Registry | `support-ticket-router`: version 1 ← v1 (`previous`), **version 2 ← v4 (`champion`)**; у версий теги `release`, `run_id`, `model_sha256`; v2 и v3 в Registry не попали |
| Лог запроса | `artifacts/service/request_log_sample.jsonl`: `request_id`, `model_version`, `run_id`, `label`, `confidence`, `latency_ms` |
| Подтверждение | `artifacts/mlflow/mlflow_export.json`, `artifacts/screenshots/mlflow_*.png` |

## 5. Pipeline и Airflow

| | |
|---|---|
| Шаги | `prepare` (данные + manifest) → `train` (модель + MLflow-run) → `evaluate` (метрики, ошибки) → `validate` (gate, код выхода 1 при блокировке) → `publish` (Registry, `artifacts/models/<v>/`, alias) |
| Команда | `python -m pipeline.run --version vN`, шаги — `python -m pipeline.<шаг> --version vN` |
| Только после валидации | `publish` проверяет `gate.json` (passed) и что sha256 модели не изменился после validate |
| Повтор | те же входы → та же модель (sha256 совпадает); `prepare` пишет «без изменений», `publish` — «уже выпущена»; каждый повтор — новый MLflow-run; выпущенная версия не перезаписывается другой моделью |
| DAG | `ticket_router_pipeline` (`dags/ticket_router_dag.py`), параметр `version`, `retries=1` (у `validate` 0: блокировка детерминирована) |
| Запуски | Airflow 3.4.1 standalone в CI: `1_success_v4` — success (publish выпустил v4); `2_blocked_v3` — failed: validate failed, publish `upstream_failed`; `3_rerun_v4` — success, publish «уже выпущена, без изменений». Подтверждение: `artifacts/airflow/RUNS.md`, `RUNS_CHECK.txt` (6/6 OK), `dag_runs.json`, `tasks_*.json`, логи задач `task_logs/`, скриншоты `artifacts/airflow/screenshots/` |

## 6. Сервис, Docker, тесты, CI

| | |
|---|---|
| API | `POST /predict` `{"text": str}` → `{request_id, label, confidence, model_version, registry_version, run_id}`; `GET /health`; `GET /version` (lineage) |
| Ошибки | `422`: `empty_text`, `no_letters`, `text_too_long` (модель не вызывается), `invalid_request` (схема, тело > 10 000 символов) |
| Настройки | env: `MODEL_VERSION`, `MODELS_DIR`, `LOG_PATH`, `MLFLOW_TRACKING_URI`; `.env.example`, `.env` в `.gitignore` |
| Docker | `Dockerfile` (python:3.12-slim, non-root, HEALTHCHECK), теги `ticket-router:<commit7>` и `ticket-router:v4` |
| Тесты | 41 тест: `test_api.py`, `test_model.py`, `test_quality_gate.py`, `test_security.py` |
| CI | GitHub Actions `.github/workflows/ci.yml`, зеленый прогон: https://github.com/aaannniiieee/ml-lifecycle-project/actions/runs/50546183953 — pipeline v1→v2 (блок)→v3 (блок)→v4→повтор, pytest 41/41, мониторинг, Docker build, smoke, откат; job `airflow`. Логи — `artifacts/ci/` |
| Smoke | локально: `artifacts/service/smoke_local_v4.log`, `smoke_after_registry_rollback_v1.log`, `smoke_local_rollback_env_v1.log`; в Docker (CI): образ `ticket-router:2098f2c` = `ticket-router:v4`, `artifacts/ci/docker_smoke_v4.log` (v4, registry 2), `docker_smoke_rollback_v1.log` (`MODEL_VERSION=v1`, повторный smoke пройден), `docker_build.log` |

## 7. Эксплуатация, откат, ресурсы, безопасность

| | |
|---|---|
| Метрики эксплуатации | `scripts/monitor.py`: error_rate, reject_rate, latency p50/p95/max, доля категорий, доля низкой уверенности (< 0.5) |
| Обычный трафик | 202 запроса: error_rate 0, reject 5% (пустые/длинные/без букв), p95 = 1.4 мс, low_confidence 5% → **OK** (`artifacts/monitoring/summary_normal.json`) |
| Дрейф | 200 запросов (английский, немецкий, мусор): low_confidence 70% → **ALERT** (`summary_drift.json`) |
| Сигнал качества после выпуска | доля низкой уверенности и распределение категорий — сразу; истинные метки приходят с задержкой: категория, в которую оператор перекинул обращение, — это разметка; раз в сутки считаем долю переназначений |
| Порог реакции | ALERT два окна подряд (по 200 запросов) **и** переназначений > 20% за сутки → откат |
| Откат | `python -m pipeline.rollback` (alias `champion` → `previous`) или `MODEL_VERSION=v1` + повторный smoke-тест. Выполнено: v4 → v1 → v4 в Registry (`artifacts/service/release_history.jsonl`, `rollback_registry.log`, smoke после отката), `MODEL_VERSION=v1` локально и в Docker (CI) |
| Ресурсы | обучение < 1 с, модель v4 289 КБ (v1 36 КБ), inference ~0.5 мс на eval, p95 1.4 мс через HTTP на ноутбуке; денежная стоимость 0 (CPU, без API) |
| Безопасность | ввод ≤ 1000 символов (тело ≤ 10 000), пустой/без букв отклоняется до модели; SQL/HTML/шаблонные инъекции обрабатываются как текст (`tests/test_security.py`, eval `s01`); **текст обращения не логируется** — только длина и sha256-префикс; ответ не отражает ввод; секретов в проекте нет, `.env` не коммитится; контейнер работает не от root |

## 8. Как проверить

```bash
pip install -r requirements.txt
python -m pipeline.run --version v1 && python -m pipeline.run --version v4   # выпуск
python -m pipeline.run --version v3; echo $?                                  # 1: заблокирована
pytest
uvicorn app.main:app &  python scripts/smoke_test.py --expect-version v4
```

Доказательства без запуска: `artifacts/` (прогоны, логи, мониторинг, Airflow, скриншоты) и артефакты CI.
