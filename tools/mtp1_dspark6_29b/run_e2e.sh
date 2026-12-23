#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL:?Set MODEL to the Xing4 verifier checkpoint}"
: "${DRAFT:?Set DRAFT to the B7 DSpark checkpoint}"
OUT="${OUT:-$PWD/mtp1_dspark6_$(date +%Y%m%d_%H%M%S)_$$}"
echo "Results: $OUT"
exec "${PYTHON:-python3}" "$HERE/e2e.py" --model "$MODEL" --draft "$DRAFT" \
    --tp "${TP:-16}" --tokens "${TOKENS:-128}" --memory "${MEMORY:-0.85}" --out "$OUT" "$@"
