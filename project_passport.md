# Паспорт проекта: support ticket router

## 1. Задача, пользователь, вариант, версия

| | |
|---|---|
| Задача | текст обращения в поддержку велопроката -> категория (`payment`, `breakdown`, `booking`, `account`, `other`), уверенность и признак ручной проверки |
| Пользователь | оператор первой линии: получает обращение в нужной очереди; если `needs_review: true`, разбирает сам |
| Вариант | В: scikit-learn на CPU, все локально и бесплатно |
| Версия | выпуск v4 (Registry version 3, алиас `champion`), предыдущая v2 (version 2, `previous`); git-тег `submission` |
| Ограничения | русский текст и транслит до 1000 символов; данные синтетические; одна тема на обращение |

## 2. Репозиторий и версии

| | |
|---|---|
| Репозиторий | https://github.com/aaannniiieee/support-ticket-router, тег `submission` |
| Код прогона | commit `665dfa6`, `git_dirty=False` (тег `git_commit` в каждом MLflow-run и в `release.json`) |
| Окружение | Python 3.12.7, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, MLflow 3.18.2, FastAPI 0.168.3 (`requirements.txt`); для сервиса `requirements-serve.txt`; Airflow 3.4.1 отдельно |
| Данные | `tickets_v2`: генератор `pipeline/datagen.py`, seed 42, 300 обращений из 66 исходных фраз; holdout - 3 исходные фразы каждого класса целиком (train 229 / holdout 71, пересечений нет); train sha256 `dd434622731c...`; `configs/data.json` |
| Eval | `eval/eval_v1.jsonl`, 20 случаев (9 normal, 7 boundary, 1 security, 3 invalid), sha256 `059033d92edc...`, рубрика `eval/RUBRIC.md` |
| v1 baseline | `configs/v1.json`: слова, CountVectorizer, MultinomialNB alpha=1.0 |
| v2 кандидат | `configs/v2.json`: TF-IDF по символьным n-граммам 2-5, LogisticRegression C=10 |
| v3 плохая | `configs/v3.json`: как v1, но 5% данных (10 строк), для проверки блокировки |
| v4 выпуск | `configs/v4.json`: v2 + предобработка `translit_v1` (`app/text.py`) |
| Промпт | не применимо; вместо него теги `preprocessing_version` и `features_version` |

Для каждой версии сохраняются sha256 файла модели и `predictions_sha256` (отпечаток вероятностей на holdout и eval).
На одной машине повторное обучение дает тот же файл модели. Между окружениями файл может отличаться из-за сериализации,
поэтому воспроизводимость проверяется по `predictions_sha256`: CI переобучает модели с нуля и сравнивает отпечаток с `release/`.

## 3. Качество

Главная метрика: macro-F1 на eval_v1 (17 оцениваемых случаев). Порог выпуска (`configs/gate.json`): macro-F1 >= 0.80,
accuracy на обычных случаях >= 0.85, все невалидные отклонены, задержка <= 50 мс, кандидат не хуже текущего champion.

Обоснование порога: ошибка маршрутизации не опасна, оператор перекинет обращение. macro-F1 - среднее F1 по пяти
категориям; при 0.80 каждая очередь в среднем заполнена в основном своими обращениями, ниже оператор чаще исправляет
маршрутизацию, чем принимает ее. Порог зафиксирован в первом коммите `9580148`, до первого сравнения версий.

| Версия | eval macro-F1 | normal / boundary | invalid | holdout macro-F1 | Gate |
|---|---|---|---|---|---|
| v1 | 0.821 | 0.89 / 0.71 | 3/3 | 0.464 | PASS |
| v2 | 0.821 | 0.89 / 0.71 | 3/3 | 0.587 | PASS (не хуже v1) |
| v3 | 0.411 | 0.33 / 0.43 | 3/3 | 0.278 | BLOCKED: порог, normal, хуже champion |
| v4 | 0.871 | 0.89 / 0.86 | 3/3 | 0.587 | PASS, выпущена |

Разобранные ошибки (подробно `artifacts/error_analysis.md`):
1. b02 «Замок не открываеться, а ... деньги капают» -> `payment` вместо `breakdown` у всех версий: две темы, модель выбирает по слову «деньги».
2. b05 «ne mogu voiti v akkaunt» -> v1 и v2 отвечают наугад (0.21 и 0.27); v4 с нормализацией транслита: `account` (0.98).
3. n05 «Спасибо за сервис...» -> `payment`: фраза-благодарность целиком ушла в holdout, у v4 уверенность 0.34 и `needs_review: true`.

История данных и gate:
- `tickets_v1` делил holdout по строкам, варианты одной фразы были и в train, и в holdout, holdout macro-F1 был 0.92-1.00. В `tickets_v2` holdout делится по исходным фразам; результаты первого раунда - `artifacts/pipeline_runs/v2_round1_published/`.
- В первом раунде v2 прошла порог, но была хуже v1 - добавлено правило «не хуже champion» (коммит `8028a07`), порог не менялся.

## 4. MLflow

| | |
|---|---|
| Experiment | `support-ticket-router`, tracking `sqlite:///mlflow.db` |
| Runs | v1 `3e9ba9cb0060449ca35afdb399f56d2b`, v2 `e8c5bd30b9b84dcea588bbd7ecfdc411`, v3 `33ec02c2487d42a6a63af4f53bd6bfe2` (`quality_gate=blocked`), v4 `ca97d01be1c542da9f8ae972a8bc8d2f`; плюс повторы v4 и v1 (раздел 5) |
| В run | параметры конфига; метрики holdout, eval, latency, размер модели; теги версий кода, данных, eval, признаков, `model_sha256`, `predictions_sha256`, `quality_gate`; артефакты `config/`, `data/manifest.json`, `eval/`, модель |
| Registry | `support-ticket-router`: version 1 = v1, version 2 = v2 (`previous`), version 3 = v4 (`champion`); теги `release`, `run_id`, `model_sha256`, `predictions_sha256` |
| Лог запроса | `artifacts/service/request_log_sample.jsonl`: `request_id`, `model_version`, `run_id`, `label`, `confidence`, `needs_review`, `latency_ms` |
| Подтверждение | `artifacts/mlflow/mlflow_export.json`, `artifacts/screenshots/mlflow_*.png`, `artifacts/pipeline_runs/` |

## 5. Pipeline и Airflow

| | |
|---|---|
| Шаги | `prepare` -> `train` -> `evaluate` -> `validate` (gate, код выхода 1 при блокировке) -> `publish` |
| Команда | `python -m pipeline.run --version vN` или по шагам `python -m pipeline.<шаг> --version vN` |
| Выходы | `data/processed/`, `artifacts/work/<v>/`, `artifacts/models/` (не в git); в git попадает только то, что собирает `scripts/collect_release.py`: `release/` и `artifacts/pipeline_runs/` |
| Publish | только после `gate.json` с `passed`; выпущенная версия не перезаписывается другой моделью |
| Повтор | повтор v4 -> «уже выпущена, ничего не меняю»; повтор v1 после выпуска v4 -> заблокирован как хуже champion; champion меняется только через `publish` новой версии или `pipeline.rollback` (`artifacts/service/rerun_v4.log`, `rerun_v1.log`) |
| DAG | `ticket_router_pipeline`, параметр `version`, `retries=1` (у `validate` 0) |
| Запуски | Airflow 3.4.1 в CI: `1_success_v4` success (publish выпустил v4); `2_blocked_v3` failed: validate failed, publish `upstream_failed`; `3_rerun_v4` success, publish «уже выпущена, ничего не меняю». Подтверждение: `artifacts/airflow/RUNS.md`, `RUNS_CHECK.txt`, `task_logs/`, `screenshots/` |

## 6. Сервис, Docker, тесты, CI

| | |
|---|---|
| API | `POST /predict` `{"text": str}` -> `request_id, label, confidence, needs_review, model_version, registry_version, run_id`; `GET /health`; `GET /version` |
| Ошибки | 422 `empty_text`, `no_letters`, `text_too_long` (модель не вызывается, у каждой причины свой текст), `invalid_request` (схема, тело > 10 000 символов) |
| Настройки | переменные окружения `MODEL_VERSION`, `MODELS_DIR`, `LOG_PATH`, `REVIEW_THRESHOLD`, `MLFLOW_TRACKING_URI`; список в `.env.example` |
| Docker | образ собирается из `release/` (те же модели, что в Registry и в этом паспорте); в CI собран `ticket-router:e961739` (= `ticket-router:v4`); smoke-тест проверяет, что `/version` отдает v4 с run_id `ca97d01b...`, после отката `MODEL_VERSION=v2` - run_id `e8c5bd30...` (`artifacts/ci/docker_smoke_v4.log`, `docker_smoke_rollback_previous.log`) |
| Тесты | `tests/`: API, модель, gate, pipeline (разбиение данных, повторный publish), безопасность |
| CI | https://github.com/aaannniiieee/support-ticket-router/actions/runs/50875936989 - pipeline v1-v4 и повтор, сравнение `predictions_sha256` переобученных моделей с `release/` (совпадает для v2 и v4, `artifacts/ci/release_reproducibility.log`), pytest 49/49, мониторинг, Docker, smoke, откат; job `airflow` |

## 7. Эксплуатация, откат, ресурсы, безопасность

| | |
|---|---|
| Метрики | `scripts/monitor.py`: доля ошибок 5xx, доля отказов 422, latency p50/p95/max, доли категорий, доля `needs_review`; пороги `configs/monitoring.json` |
| Обычный трафик | 200 запросов через HTTP к uvicorn на ноутбуке: 5xx 0, отказов 5%, p95 1.25 мс, `needs_review` 20% -> OK (`artifacts/monitoring/summary_normal.json`) |
| Дрейф | 200 запросов (английский, немецкий, мусор): `needs_review` 68% -> ALERT (`summary_drift.json`) |
| Сигнал после выпуска | доля `needs_review` и распределение категорий - сразу; истинная категория приходит с задержкой: это очередь, в которую оператор перекинул обращение; доля переназначений считается раз в сутки |
| Реакция | ALERT два окна подряд и переназначений > 20% за сутки -> откат |
| Откат | `python -m pipeline.rollback` (champion -> previous) или `MODEL_VERSION=v2` и повторный smoke-тест. Выполнено: v4 -> v2 -> v4 в Registry (`artifacts/service/release_history.jsonl`, `rollback_registry.log`, `smoke_after_rollback_v2.log`), `MODEL_VERSION=v2` локально и в Docker в CI |
| Ресурсы | обучение < 1 с; модель v4 252 КБ, v1 31 КБ; предсказание около 0.4 мс в процессе; денежная стоимость 0 |
| Безопасность | длина ввода ограничена, пустой ввод и ввод без букв отклоняются до модели; SQL/HTML-инъекции обрабатываются как текст (`tests/test_security.py`, eval `s01`); текст обращения не логируется, только длина и префикс sha256; секретов нет, `.env` в `.gitignore`; контейнер не от root |

## 8. Как проверить

```bash
pip install -r requirements.txt
python -m pipeline.run --version v1 && python -m pipeline.run --version v2 && python -m pipeline.run --version v4
python -m pipeline.run --version v3; echo $?      # 1: заблокирована
pytest
MODELS_DIR=release uvicorn app.main:app           # сервис на моделях из этого паспорта
python scripts/smoke_test.py --expect-version v4 --expect-run-id ca97d01be1c542da9f8ae972a8bc8d2f
```
