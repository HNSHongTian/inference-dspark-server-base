"""Launch the local Ascend V2 hybrid engine using an existing benchmark configuration."""

import argparse
import json
import os
import shlex
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("bench_smoke/config.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--name", default="xing4-hybrid")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    cfg = json.loads(args.config.read_text())
    extra = cfg.get("extra") or {}
    if isinstance(extra, str):
        extra = json.loads(extra)
    extra.update(dspark_aligned_greedy=True, mtp1_dspark6={})
    spec = {
        "method": "dspark",
        "model": cfg["draft"],
        "num_speculative_tokens": 7,
        "draft_sample_method": "greedy",
        "rejection_sample_method": "standard",
    }
    for name in ("dspark_aligned.py", "mtp1_dspark6.py"):
        p = root / "vllm-ascend/vllm_ascend/worker/v2/spec_decode" / name
        if not p.is_file():
            parser.error(f"Missing {p}. Run from patched repository root.")
    if not args.dry_run:
        draft = json.loads((Path(cfg["draft"]) / "config.json").read_text())
        if draft.get("block_size") != 7 or draft.get("sample_from_anchor") is not True:
            parser.error("Expected anchor-first B7 checkpoint")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root / "vllm"), str(root / "vllm-ascend"), os.getenv("PYTHONPATH")])
    )
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, range(cfg["tp"]))))
    if "," in os.getenv("LOCAL_RANK", ""):
        del os.environ["LOCAL_RANK"]
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        cfg["model"],
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--served-model-name",
        args.name,
        "--trust-remote-code",
        "--tensor-parallel-size",
        str(cfg["tp"]),
        "--data-parallel-size",
        "1",
        "--pipeline-parallel-size",
        "1",
        "--max-num-seqs",
        "1",
        "--max-model-len",
        str(cfg["max_len"]),
        "--max-num-batched-tokens",
        str(cfg["batched_tokens"]),
        "--gpu-memory-utilization",
        str(cfg["memory"]),
        "--seed",
        str(cfg["seed"]),
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--enforce-eager",
        "--speculative-config",
        json.dumps(spec),
        "--additional-config",
        json.dumps(extra),
    ]
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
