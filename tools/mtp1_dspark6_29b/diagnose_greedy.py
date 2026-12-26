"""Inspect a completed run and optionally replay target and DSpark with top-5 scores."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def read(root, name):
    return json.loads((root / f"{name}.json").read_text())


def compare(a, b):
    if a["prompt_ids"] != b["prompt_ids"]:
        raise ValueError("Prompt IDs differ")
    x, y = a["generated"], b["generated"]
    if len(x) != len(y) or not x or len(x) != a["tokens"] or len(y) != b["tokens"]:
        raise ValueError(f"Incomplete generation: {len(x)} vs {len(y)}")
    i = next((j for j, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), None)
    if i is None:
        return {"exact": True, "tokens": len(x)}
    result = {
        "exact": False,
        "index": i,
        "absolute_position": len(a["prompt_ids"]) + i,
        "common_prefix_tail": (a["prompt_ids"] + x[:i])[-12:],
    }
    for rec in (a, b):
        token = rec["generated"][i]
        item = {"token": token}
        if "scores" in rec:
            scores = rec["scores"][i]
            item["top"] = scores
            item["top_gap"] = scores[0][1] - scores[1][1] if len(scores) > 1 else None
            item["chosen_is_max"] = any(
                t == token and s == scores[0][1] for t, s in scores
            )
        result[rec["mode"]] = item
    return result


def replay(root, out, mode):
    from vllm import LLM, SamplingParams

    cfg = read(root, "args")
    original = read(root, "target")
    extra = cfg["extra"]
    spec = None
    if mode == "dspark":
        spec = {
            "method": "dspark",
            "model": cfg["draft"],
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
        }
    llm = LLM(
        model=cfg["model"],
        trust_remote_code=True,
        tensor_parallel_size=cfg["tp"],
        data_parallel_size=1,
        max_num_seqs=1,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=cfg["memory"],
        speculative_config=spec,
        additional_config=json.loads(extra) if isinstance(extra, str) else extra,
    )
    result = llm.generate(
        [{"prompt_token_ids": original["prompt_ids"]}],
        SamplingParams(
            temperature=0, max_tokens=cfg["tokens"], ignore_eos=True, logprobs=5
        ),
        use_tqdm=False,
    )[0]
    seq = result.outputs[0]
    if not seq.logprobs or len(seq.logprobs) != len(seq.token_ids):
        raise RuntimeError("Missing or misaligned per-token logprobs")
    scores = [
        sorted(
            [(int(t), float(v.logprob)) for t, v in row.items()], key=lambda p: -p[1]
        )
        for row in seq.logprobs
    ]
    record = {
        "mode": mode,
        "prompt_ids": list(result.prompt_token_ids),
        "tokens": cfg["tokens"],
        "generated": list(seq.token_ids),
        "scores": scores,
    }
    with (out / f"{mode}.json").open("x") as stream:
        json.dump(record, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--worker", choices=["target", "dspark"], help=argparse.SUPPRESS
    )
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.run.resolve()
    if args.worker:
        replay(root, args.out, args.worker)
        return
    original = {m: read(root, m) for m in ("target", "dspark")}
    report = {"original": compare(original["target"], original["dspark"])}
    if (root / "mtp.json").exists():
        report["mtp"] = compare(original["target"], read(root, "mtp"))
    print(json.dumps(report, indent=2), flush=True)
    if not args.replay:
        return
    repo = Path.cwd()
    if not all((repo / d).is_dir() for d in ("vllm", "vllm-ascend")):
        parser.error("Run --replay from the parent of vllm and vllm-ascend")
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None, [str(repo / "vllm"), str(repo / "vllm-ascend"), env.get("PYTHONPATH")]
        )
    )
    if "," in env.get("LOCAL_RANK", ""):
        del env["LOCAL_RANK"]
    out = Path(tempfile.mkdtemp(prefix="greedy_", dir=root))
    print("New diagnostic directory", out, flush=True)
    new = {}
    for mode in original:
        log = out / f"{mode}.log"
        print("Running", mode, log, flush=True)
        with log.open("x") as stream:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(root),
                    "--worker",
                    mode,
                    "--out",
                    str(out),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                check=True,
            )
        new[mode] = read(out, mode)
    report["replay"] = compare(new["target"], new["dspark"])
    report["reproduced_full_sequences"] = {
        m: all(original[m][key] == new[m][key] for key in ("prompt_ids", "generated"))
        for m in original
    }
    data = json.dumps(report, indent=2)
    (out / "report.json").write_text(data)
    print(data)


if __name__ == "__main__":
    main()
