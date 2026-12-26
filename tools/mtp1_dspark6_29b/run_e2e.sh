#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL:?Set MODEL to the Xing4 verifier checkpoint}"
: "${DRAFT:?Set DRAFT to the B7 DSpark checkpoint}"
# This standalone test uses vLLM's own multiprocessing launcher.
if [[ "${LOCAL_RANK-}" == *,* ]]; then
    echo "Ignoring a device list in LOCAL_RANK. Set ASCEND_RT_VISIBLE_DEVICES to select NPUs." >&2
    unset LOCAL_RANK
elif [[ -n "${LOCAL_RANK+x}" && ! "${LOCAL_RANK-}" =~ ^[0-9]+$ ]]; then
    echo "LOCAL_RANK must be a single non-negative integer or unset." >&2
    exit 2
fi
OUT="${OUT:-$PWD/mtp1_dspark6_$(date +%Y%m%d_%H%M%S)_$$}"
echo "Results: $OUT"
exec "${PYTHON:-python3}" "$HERE/e2e.py" --model "$MODEL" --draft "$DRAFT" \
    --tp "${TP:-16}" --tokens "${TOKENS:-128}" --memory "${MEMORY:-0.85}" --out "$OUT" "$@"
