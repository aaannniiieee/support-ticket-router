# Запуски DAG `ticket_router_pipeline`

Airflow 3.4.1 standalone в GitHub Actions, job `airflow`:
https://github.com/aaannniiieee/support-ticket-router/actions/runs/50875936989

Зависимости задач: `prepare >> train >> evaluate >> validate >> publish` (`dag_tasks.txt`, `dag_structure.dot`, скриншот `screenshots/airflow_dag_graph.png`).

| Запуск | Версия | Состояние | Задачи | Что показывает |
|---|---|---|---|---|
| `1_success_v4` | v4 | success | все success, publish выпустил v4 | успешный выпуск |
| `2_blocked_v3` | v3 | failed | validate failed, publish upstream_failed | quality gate блокирует версию, publish не выполняется |
| `3_rerun_v4` | v4 | success | все success, publish: «уже выпущена, ничего не меняю» | повтор с теми же входами не меняет выпуск |

- Проверка состояний: `RUNS_CHECK.txt` (6 из 6 OK), `dag_runs.json`, `tasks_*.json`.
- Логи задач: `task_logs/run_id=<запуск>/task_id=<задача>/attempt=1.log`; причина блокировки v3 - в логе `validate` запуска `2_blocked_v3`.
- Журнал выпусков внутри прогона: `release_history_airflow.jsonl`.
- Скриншоты UI: `screenshots/`.
- `retries=1` у всех задач, кроме `validate`: блокировка детерминирована, повтор дал бы тот же результат.
