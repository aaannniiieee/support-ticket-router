# Запуски DAG `ticket_router_pipeline`

Airflow 3.4.1 standalone в GitHub Actions, job `airflow`:
https://github.com/aaannniiieee/ml-lifecycle-project/actions/runs/50546183953

Зависимости задач: `prepare >> train >> evaluate >> validate >> publish` (`dag_tasks.txt`, `dag_structure.dot`, скриншот `screenshots/airflow_dag_graph.png`).

| Запуск | Версия | Состояние | Задачи | Что показывает |
|---|---|---|---|---|
| `1_success_v4` | v4 | success | все success, publish выпустил v4 | успешный выпуск |
| `2_blocked_v3` | v3 | failed | validate failed, publish **upstream_failed** | quality gate блокирует версию, publish не выполняется |
| `3_rerun_v4` | v4 | success | все success, publish: «уже выпущена, без изменений» | повтор с теми же входами не портит выпуск |

- Проверка состояний: `RUNS_CHECK.txt` (6 из 6 OK), `dag_runs.json`, `tasks_*.json`.
- Логи каждой задачи: `task_logs/run_id=<запуск>/task_id=<задача>/attempt=1.log`.
  Причина блокировки v3 — в `task_logs/run_id=2_blocked_v3/task_id=validate/attempt=1.log`.
- Журнал выпусков внутри Airflow-прогона: `release_history_airflow.jsonl`.
- Скриншоты UI: `screenshots/` (grid, graph, список запусков, каждый запуск, лог validate у v3).
- `retries=1` у всех задач, кроме `validate`: блокировка детерминирована, повтор дал бы тот же результат.
