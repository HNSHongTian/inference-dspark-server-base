#!/usr/bin/env bash
set -euo pipefail
mode=${1:?choose native, dspark, hybrid or tree}
root=${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
: "${MODEL:?set MODEL}" "${DRAFT:?set DRAFT}"
export PYTHONPATH="$root/vllm:$root/vllm-ascend:${PYTHONPATH:-}"
export VLLM_USE_V2_MODEL_RUNNER=1
flags=(--enforce-eager)
case "$mode" in
 native) extra='{"enable_cpu_binding":true,"enable_dsa_cp":false}' ;;
 dspark) extra='{"enable_cpu_binding":true,"enable_dsa_cp":false,"dspark_aligned_greedy":true}' ;;
 hybrid|tree)
   extra='{"enable_cpu_binding":true,"enable_dsa_cp":false,"dspark_aligned_greedy":true,"mtp1_dspark6":{}}'
   if [[ "$mode" == tree ]]; then flags+=(--enable-tree-mtp-dspark); fi ;;
 *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
echo "mode=$mode root=$root model=$MODEL draft=$DRAFT"
exec python3 -m vllm.entrypoints.cli.main serve "$MODEL" \
 --host 127.0.0.1 --port "${PORT:-8006}" --served-model-name "xing4-$mode" \
 --tensor-parallel-size "${TP:-16}" --data-parallel-size 1 --pipeline-parallel-size 1 \
 --trust-remote-code --enable-chunked-prefill --no-enable-prefix-caching \
 --max-model-len "${MAX_LEN:-131072}" --max-num-batched-tokens "${BATCHED_TOKENS:-16384}" \
 --max-num-seqs 1 --gpu-memory-utilization "${MEMORY:-0.85}" --seed 42 \
 --speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"standard\"}" \
 --additional-config "$extra" "${flags[@]}"
