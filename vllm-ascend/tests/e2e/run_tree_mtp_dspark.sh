#!/usr/bin/env bash
# A fresh target + linear hybrid + tree hybrid using the same prepared inputs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
SOURCE="${1:?usage: bash run_tree_mtp_dspark.sh PREPARED_BENCH NEW_OUTPUT}"
OUT="${2:?missing new output directory}"
mkdir "$OUT"
export DSPARK_REPO_ROOT="$ROOT"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONPATH="$ROOT/vllm:$ROOT/vllm-ascend:${PYTHONPATH:-}"
python3 - "$SOURCE" "$OUT/input" "${LIMIT:-2}" "${TOKENS:-128}" <<'PY'
import json, sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:3])
limit, tokens = map(int, sys.argv[3:])
cfg = json.loads((src/'config.json').read_text())
if not 8 <= tokens <= cfg['tokens'] or limit <= 0:
    raise ValueError('Expected 8 <= TOKENS <= prepared budget, LIMIT >= 1')
cfg.update(tokens=tokens, batch=1, repeat=1, respect_eos=False)
manifest = json.loads((src/'manifest.json').read_text())
dst.mkdir()
for j, ds in enumerate(manifest):
    n = 0
    with (src/f'input_{j}.jsonl').open() as f, (dst/f'input_{j}.jsonl').open('w') as out:
        for line in f:
            if len(json.loads(line)['ids']) + tokens + 7 <= cfg['max_len']:
                out.write(line)
                n += 1
                if n == limit:
                    break
    if not n:
        raise ValueError(f'No eligible prompts for {ds["name"]}')
    ds['selected'] = n
(dst/'manifest.json').write_text(json.dumps(manifest))
(dst/'config.json').write_text(json.dumps(cfg))
PY
bash "$ROOT/tools/mtp1_dspark6_29b/run_full_bench.sh" "$OUT/input" --out "$OUT/results" \
    --fresh-target --enable-tree-mtp-dspark
python3 - "$OUT/results/summary.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    reports = json.load(f)
for row in reports:
    print({k:row[k] for k in ('dataset','hybrid_AL','tree_AL','delta_AL','throughput_gain_pct',
                              'hybrid_mismatch','tree_mismatch','hybrid_vs_tree_mismatch','status')})
if not reports or any(r['status'] != 'OK' for r in reports):
    raise SystemExit('Greedy mismatch. Inspect target, hybrid and tree output files before interpreting gains.')
PY
