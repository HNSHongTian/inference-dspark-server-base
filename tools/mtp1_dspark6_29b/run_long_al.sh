#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false MKL_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}" ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
: "${OUT:?Set OUT to a new results directory, or a previous one for --resume}"
if [[ "${1:-}" == --resume ]]; then
    exec python3 "$HERE/bench_long_al.py" --out "$OUT" --resume
fi
: "${DATA:?Set DATA to a prompt JSONL, JSON or Parquet file}"
read -r -a bins <<< "${EDGES:-32 64 96 128}"
exec python3 "$HERE/bench_long_al.py" --config "${CONFIG:-bench_smoke/config.json}" \
    --data "$DATA" --out "$OUT" --edges "${bins[@]}" --limit "${LIMIT:-5}" \
    --tokens "${TOKENS:-256}" --max-len "${MAX_LEN:-131072}" \
    --batched-tokens "${BATCHED_TOKENS:-8192}" "$@"
