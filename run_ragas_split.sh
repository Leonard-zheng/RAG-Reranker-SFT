#!/usr/bin/env bash
set -uo pipefail

MODE="${1:-serial}" # serial | parallel
TARGET="${2:-all}"  # all | before | after
API_KEY_INDEX="${3:-1}" # 1 | 2 | 3
overall_fail=0

run_one() {
  local dataset="$1"
  local metric="$2"
  echo "Running dataset=${dataset}, metric=${metric}, api_key_index=${API_KEY_INDEX}"
  python final_score_runner.py \
    --dataset "${dataset}" \
    --metric "${metric}" \
    --api-key-index "${API_KEY_INDEX}"
}

if [[ "${TARGET}" == "all" ]]; then
  tasks=(
    "before precision"
    "before recall"
    "after precision"
    "after recall"
  )
elif [[ "${TARGET}" == "before" ]]; then
  tasks=(
    "before precision"
    "before recall"
  )
elif [[ "${TARGET}" == "after" ]]; then
  tasks=(
    "after precision"
    "after recall"
  )
else
  echo "Usage: bash run_ragas_split.sh [serial|parallel] [all|before|after] [api_key_index:1|2|3]"
  exit 1
fi

if [[ "${MODE}" == "parallel" ]]; then
  pids=()
  labels=()
  for task in "${tasks[@]}"; do
    read -r ds mt <<< "${task}"
    (
      run_one "${ds}" "${mt}"
    ) &
    pids+=("$!")
    labels+=("${ds}_${mt}")
  done

  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[OK] ${labels[$i]}"
    else
      echo "[FAIL] ${labels[$i]}"
      overall_fail=1
    fi
  done
elif [[ "${MODE}" == "serial" ]]; then
  for task in "${tasks[@]}"; do
    read -r ds mt <<< "${task}"
    if run_one "${ds}" "${mt}"; then
      echo "[OK] ${ds}_${mt}"
    else
      echo "[FAIL] ${ds}_${mt}"
      overall_fail=1
    fi
  done
else
  echo "Usage: bash run_ragas_split.sh [serial|parallel] [all|before|after] [api_key_index:1|2|3]"
  exit 1
fi

echo ""
echo "Summary:"
TARGET="${TARGET}" python - <<'PY'
from pathlib import Path
import os

log_file = Path("LlamaFactory/data/ragas_scores/ragas_scores.log")
target = os.environ.get("TARGET", "all")
if target == "before":
    pairs = [("before", "precision"), ("before", "recall")]
elif target == "after":
    pairs = [("after", "precision"), ("after", "recall")]
else:
    pairs = [("before", "precision"), ("before", "recall"), ("after", "precision"), ("after", "recall")]
if not log_file.exists():
    print(f"MISSING log file: {log_file}")
    raise SystemExit(0)

lines = [line.strip() for line in log_file.open() if line.strip()]
for ds, metric in pairs:
    target = f"dataset={ds} metric={metric} "
    matched = [line for line in lines if target in line]
    if not matched:
        print(f"{ds:6s} {metric:9s} -> MISSING")
        continue
    print(f"{ds:6s} {metric:9s} -> {matched[-1]}")
PY

if [[ "${overall_fail}" -ne 0 ]]; then
  echo ""
  echo "Some tasks failed, but all tasks were attempted."
  exit 1
fi
