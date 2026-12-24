#!/usr/bin/env bash
set -euo pipefail
# Run from the vllm-default-2 repository root. Edit paths or export variables.
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-/hpfs/nlp/yangzhihao/ckpts/TeleChat4-29B/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
DRAFT="${DRAFT:-/replace/with/dspark-b7-checkpoint}"
DATA_DIR="${DATA_DIR:-/replace/with/benchmark}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OMP_PROC_BIND=false MKL_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}" ACLNN_CACHE_LIMIT="${ACLNN_CACHE_LIMIT:-100000}"
export NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
OUT="${OUT:-$PWD/bench_$(date +%Y%m%d_%H%M%S)_$$}"
echo "Results: $OUT"
if [[ "${1:-}" == --resume ]]; then
    exec python3 "$HERE/bench_mtp_dspark.py" --out "$OUT" --resume
fi
# Standard source fields: problem/question/turns => chat. prompt => raw.
# For a plain unformatted prompt use e.g. --format math500=chat:prompt.
# Edit the file paths here. Remove datasets that you do not need.
datasets=(
    --data "math500=$DATA_DIR/math500.jsonl"
    --data "gsm8k=$DATA_DIR/gsm8k.jsonl"
    --data "aime25=$DATA_DIR/aime25.jsonl"
    --data "mtbench=$DATA_DIR/mtbench.jsonl"
    --data "humaneval=$DATA_DIR/humaneval.jsonl"
)
# AgentLongBench needs sufficient context and KV memory. Run it separately.
if [[ "${LONG_ONLY:-0}" == 1 ]]; then
    datasets=(--data "agentlongbench=$DATA_DIR/agentlongbench.jsonl")
fi
exec python3 "$HERE/bench_mtp_dspark.py" --model "$MODEL" --draft "$DRAFT" \
    "${datasets[@]}" --out "$OUT" --tp 16 --memory "${MEMORY:-0.85}" \
    --max-len "${MAX_LEN:-4096}" --batched-tokens "${BATCHED_TOKENS:-4096}" \
    --tokens "${TOKENS:-128}" --batch "${BATCH:-1}" --repeat "${REPEAT:-1}" \
    --limit "${LIMIT:-5}" --thinking "${THINKING:-true}" --seed 42 \
    --extra '{"enable_cpu_binding":true,"enable_dsa_cp":false}' "$@"
