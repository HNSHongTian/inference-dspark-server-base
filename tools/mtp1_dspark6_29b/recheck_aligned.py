"""Repeat an existing Xing4 e2e run with strict output checks and aligned greedy enabled."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def check_verifier(name, data):
    snapshots = []
    for key in ("verifier_before", "verifier_after"):
        rows = data.get(key, [])
        if sorted(row["rank"] for row in rows) != list(range(16)):
            raise RuntimeError(f"{name}: missing TP16 evidence in {key}. Rerun with the updated probe.")
        snapshots.append({row["rank"]: row for row in rows})
    before, after = snapshots
    counts = []
    for rank in range(16):
        a, b = before[rank], after[rank]
        if any(
            r["enabled"] is not True
            or r["sampler"] != "AlignedGreedy"
            or type(r["aligned_calls"]) is not int
            or type(r["fallback_calls"]) is not int
            for r in (a, b)
        ):
            raise RuntimeError(f"{name}: invalid verifier on rank {rank}: {a} -> {b}")
        calls = b["aligned_calls"] - a["aligned_calls"]
        if calls <= 0 or b["fallback_calls"] != a["fallback_calls"]:
            raise RuntimeError(f"{name}: missing calls or native fallback on rank {rank}: {a} -> {b}")
        counts.append(calls)
    if len(set(counts)) != 1:
        raise RuntimeError(f"{name}: verifier counts differ across ranks: {counts}")
    print(f"{name}: AlignedGreedy active on 16/16 ranks, calls/rank={counts[0]}, fallback=0", flush=True)


def check(out, tokens):
    status = json.loads((out / "summary.json").read_text())
    if len(status) != 8 or any(v != "PASS" for v in status.values()):
        raise RuntimeError(f"Not all checks passed: {status}")
    target = json.loads((out / "target.json").read_text())
    if len(target["generated"]) != tokens:
        raise RuntimeError("Incomplete target output")
    for name in ("mtp", "dspark", "hybrid"):
        data = json.loads((out / f"{name}.json").read_text())
        if name != "mtp":
            check_verifier(name, data)
        if data["prompt_ids"] != target["prompt_ids"] or data["generated"] != target["generated"]:
            raise RuntimeError(f"{name}: full sequence mismatch. See {out}")
    print(f"STRICT PASS: target = MTP = DSpark = hybrid, {tokens} generated tokens", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    args = ap.parse_args()
    cfg = json.loads((args.previous / "args.json").read_text())
    extra = cfg.get("extra") or {}
    if isinstance(extra, str):
        extra = json.loads(extra)
    extra["dspark_aligned_greedy"] = True
    root = Path.cwd()
    e2e = root / "tools/mtp1_dspark6_29b/e2e.py"
    if not e2e.is_file() or not (root / "vllm-ascend/vllm_ascend/worker/v2/spec_decode/dspark_aligned.py").is_file():
        ap.error("Run from patched repository root")
    if cfg["tp"] != 16 or cfg.get("spec_tokens", 7) != 7:
        ap.error("Expected previous TP16 B7 run")
    out = Path(tempfile.mkdtemp(prefix="aligned_tp16_", dir=root)) / "results"
    print(f"Results: {out}", flush=True)
    cmd = [sys.executable, str(e2e), "--out", str(out), "--extra", json.dumps(extra), "--continue-after-dspark-diff"]
    for key in ("model", "draft", "tp", "tokens", "memory", "prompt"):
        cmd.append(f"--{key}={cfg[key]}")
    if "," in os.getenv("LOCAL_RANK", ""):
        del os.environ["LOCAL_RANK"]
    rc = subprocess.call(cmd)
    if rc:
        raise SystemExit(rc)
    check(out, cfg["tokens"])


if __name__ == "__main__":
    main()
