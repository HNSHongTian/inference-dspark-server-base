#!/usr/bin/env bash
set -euo pipefail
# Run in the checkout containing vllm/ and vllm-ascend/.
ROOT="${ROOT:-$PWD}"
export PYTHONPATH="$ROOT/vllm:$ROOT/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_INTRA_PCIE_ENABLE=1 HCCL_INTRA_ROCE_ENABLE=0
export VLLM_ASCEND_ENABLE_MLA_HOIST_PROJ=1 CPU_AFFINITY_CONF=2
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-12,13}"
export OMP_PROC_BIND=false VLLM_USE_V1=1 VLLM_USE_V2_MODEL_RUNNER=1
export TASK_QUEUE_ENABLE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
export ASCEND_CUSTOM_OPP_PATH=/workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64/
unset LOCAL_RANK
weight_path=/hpfs/nlp/yangzhihao/ckpts/TeleChat4-29B/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf
case "${ALIGNED:-1}" in
  1) mode=aligned; extra='{"enable_cpu_binding":true,"dspark_aligned_greedy":true}' ;;
  0) mode=native; extra='{"enable_cpu_binding":true}' ;;
  *) echo "ALIGNED must be 0 or 1" >&2; exit 2 ;;
esac
if [[ ! -f "$ROOT/vllm/vllm/__init__.py" || ! -f "$ROOT/vllm-ascend/vllm_ascend/worker/v2/spec_decode/dspark_aligned.py" ]]; then
    echo "Run from the patched repo root or specify ROOT" >&2
    exit 1
fi
log="dspark_tp2_${mode}_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup vllm serve --model "$weight_path" \
    --port "${PORT:-8006}" \
    --data-parallel-size 1 --tensor-parallel-size 2 \
    --served-model-name xing4_0 \
    --max-num-seqs 64 --max-model-len 131072 --max-num-batched-tokens 8192 \
    --trust-remote-code --gpu-memory-utilization 0.85 --enable-prefix-caching \
    --speculative-config '{"num_speculative_tokens":7,"method":"dspark","model":"/hpfs/huawei-2607/shangxt/Telecom-29B/telecom_80w_no_thinking_0910_8_8/checkpoints/checkpoint_best","draft_sample_method":"greedy","rejection_sample_method":"standard"}' \
    --compilation-config '{"cudagraph_capture_sizes":[1,3,6,9,18,36,65,129,257,384,513,1026,2049],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config "$extra" >"$log" 2>&1 &
echo "Started $mode process PID=$! log=$log"
