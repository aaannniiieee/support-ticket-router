#!/usr/bin/env bash
set -uo pipefail

AF=.venv-airflow/bin/airflow
DAG=ticket_router_pipeline
OUT=artifacts/airflow
mkdir -p "$OUT"

list_runs() {
  $AF dags list-runs "$DAG" -o json 2>/dev/null || $AF dags list-runs -d "$DAG" -o json
}

run_state() {
  list_runs | python3 -c "
import sys, json
runs = [r for r in json.load(sys.stdin) if r.get('run_id') == sys.argv[1]]
print(runs[0]['state'] if runs else 'none')" "$1"
}

trigger_and_wait() {
  local run_id=$1 version=$2
  echo "=== trigger $run_id (version=$version)"
  $AF dags trigger "$DAG" --run-id "$run_id" --conf "{\"version\": \"$version\"}"
  for _ in $(seq 1 200); do
    state=$(run_state "$run_id")
    case "$state" in
      success|failed) echo "$run_id: $state"; return 0 ;;
    esac
    sleep 3
  done
  echo "$run_id: timeout"
  return 1
}

trigger_and_wait 1_success_v4 v4
trigger_and_wait 2_blocked_v3 v3
trigger_and_wait 3_rerun_v4 v4

list_runs > "$OUT/dag_runs.json"
for r in 1_success_v4 2_blocked_v3 3_rerun_v4; do
  $AF tasks states-for-dag-run "$DAG" "$r" -o json > "$OUT/tasks_$r.json"
done
$AF tasks list "$DAG" > "$OUT/dag_tasks.txt"
$AF dags show "$DAG" > "$OUT/dag_structure.dot" 2>/dev/null || true
mkdir -p "$OUT/task_logs"
cp -r "$AIRFLOW_HOME/logs/dag_id=$DAG/." "$OUT/task_logs/" 2>/dev/null || true
cp artifacts/service/release_history.jsonl "$OUT/release_history_airflow.jsonl" 2>/dev/null || true

python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
runs = {r["run_id"]: r["state"] for r in json.loads((out / "dag_runs.json").read_text())}
def tasks(run_id):
    return {t["task_id"]: t["state"] for t in json.loads((out / f"tasks_{run_id}.json").read_text())}
checks = [
    ("1_success_v4: run success", runs.get("1_success_v4") == "success"),
    ("1_success_v4: publish success", tasks("1_success_v4").get("publish") == "success"),
    ("2_blocked_v3: run failed", runs.get("2_blocked_v3") == "failed"),
    ("2_blocked_v3: validate failed", tasks("2_blocked_v3").get("validate") == "failed"),
    ("2_blocked_v3: publish not executed", tasks("2_blocked_v3").get("publish") == "upstream_failed"),
    ("3_rerun_v4: run success", runs.get("3_rerun_v4") == "success"),
]
lines = [f"[{'OK' if ok else 'FAIL'}] {name}" for name, ok in checks]
lines += ["", "tasks:"] + [f"  {r}: {tasks(r)}" for r in ("1_success_v4", "2_blocked_v3", "3_rerun_v4")]
(out / "RUNS_CHECK.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if all(ok for _, ok in checks) else 1)
PY
