"""Compare pure DSpark on identical saved prompts, each engine in a fresh process."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from bench_long_al import snapshot, stats
from bench_mtp_dspark import check_rpc, dump, read, rows


class PureWorker:
    def pure_state(self):
        import inspect

        runner = self.model_runner
        s = runner.speculator
        v = runner.rejection_sampler
        return [
            self.rank,
            type(s).__name__,
            type(v).__name__,
            s.sample_from_anchor,
            s.num_query_per_req,
            inspect.getfile(type(s)),
            getattr(v, "aligned_calls", None),
            getattr(v, "fallback_calls", None),
        ]


def run(a, cfg, out):
    import vllm
    from vllm import LLM, SamplingParams

    root = Path.cwd().resolve()
    if not Path(vllm.__file__).resolve().is_relative_to(root / "vllm"):
        raise RuntimeError(f"Unexpected vllm source: {vllm.__file__}")
    extra = dict(cfg["extra"])
    for key in ("mtp1_dspark6", "dspark_aligned_greedy"):
        extra.pop(key, None)
    aligned = a.phase == "aligned"
    if aligned:
        extra["dspark_aligned_greedy"] = True
    engine = LLM(
        model=cfg["model"],
        trust_remote_code=True,
        tensor_parallel_size=cfg["tp"],
        data_parallel_size=1,
        max_num_seqs=1,
        max_model_len=cfg["max_len"],
        max_num_batched_tokens=cfg["batched_tokens"],
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=cfg["memory"],
        seed=cfg["seed"],
        disable_log_stats=False,
        additional_config=extra,
        speculative_config={
            "method": "dspark",
            "model": cfg["draft"],
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
            "rejection_sample_method": "standard",
        },
        worker_extension_cls="check_pure_dspark.PureWorker",
    )
    state = engine.collective_rpc("pure_state")
    expected = ["AscendDSparkSpeculator", "AlignedGreedy" if aligned else "RejectionSampler", True, 7]
    if sorted(x[0] for x in state) != list(range(cfg["tp"])) or any(
        x[1:5] != expected or not Path(x[5]).resolve().is_relative_to(root / "vllm-ascend") for x in state
    ):
        raise RuntimeError(f"Check actual DSpark or verifier path: {state}")
    dump(out / (a.phase + "_workers.json"), state)
    params = SamplingParams(temperature=0, max_tokens=cfg["tokens"], ignore_eos=not cfg["respect_eos"])
    results = []
    for i, row in enumerate(rows(a.previous / f"input_{a.dataset}.jsonl")):
        if i >= a.limit:
            break
        before = snapshot(engine)
        response = engine.generate([{"prompt_token_ids": row["ids"]}], params, use_tqdm=False)[0]
        counts = [x - y for x, y in zip(snapshot(engine), before)]
        tokens = list(response.outputs[0].token_ids)
        if (
            list(response.prompt_token_ids) != row["ids"]
            or not tokens
            or (not cfg["respect_eos"] and len(tokens) != cfg["tokens"])
        ):
            raise RuntimeError(f"Unexpected input or output length at {i}")
        if any(counts) or len(tokens) > 1:
            stats(counts)
        if aligned and counts[0]:
            after = engine.collective_rpc("pure_state")
            check_rpc(*[[[x[0], x[2], x[6], x[7]] for x in snap] for snap in (state, after)], cfg["tp"])
            state = after
        results.append({"index": i, "output": tokens, "counts": counts})
        print(a.phase, i + 1, "AL", stats(counts)["AL"] if counts[0] else None, flush=True)
    dump(out / (a.phase + ".json"), results)


def summarize(out, modes):
    data = {m: read(out / (m + ".json")) for m in modes}
    ref = data[modes[0]]
    if not ref or any(len(v) != len(ref) for v in data.values()):
        raise ValueError("Empty or unmatched runs")
    report = {}
    for m, records in data.items():
        diff = [i for i, r in enumerate(records) if r["output"] != ref[i]["output"]]
        same_output_diff_counts = [
            i for i, r in enumerate(records) if r["output"] == ref[i]["output"] and r["counts"] != ref[i]["counts"]
        ]
        report[m] = {
            **stats(list(map(sum, zip(*(r["counts"] for r in records))))),
            "output_diff_vs_first": diff,
            "same_output_diff_counts": same_output_diff_counts,
        }
    dump(out / "summary.json", report)
    print(json.dumps(report, indent=2))
    if any(r["output_diff_vs_first"] for r in report.values()):
        raise SystemExit("Outputs differ. Check raw results before attributing AL changes.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path, help="Original fast AL directory containing config.json and input_0.jsonl")
    p.add_argument("--baseline", type=Path, help="Optional pre-migration checkout with both source trees")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--dataset", type=int, default=0)
    p.add_argument("--phase", choices=["before", "native", "aligned"], help=argparse.SUPPRESS)
    a = p.parse_args()
    a.previous = a.previous.resolve()
    out = a.out.resolve()
    cfg = read(a.previous / "config.json")
    if a.phase:
        return run(a, cfg, out)
    if a.limit < 1 or a.dataset < 0 or not (a.previous / f"input_{a.dataset}.jsonl").is_file():
        p.error("Check dataset index, limit and preparation directory")
    current = Path.cwd().resolve()
    roots = {"native": current, "aligned": current}
    if a.baseline:
        roots = {"before": a.baseline.resolve(), **roots}
    script = Path(__file__).resolve()
    out.mkdir(parents=True, exist_ok=False)
    dump(
        out / "settings.json",
        {
            "roots": {m: str(r) for m, r in roots.items()},
            "source": str(a.previous),
            "limit": a.limit,
            "dataset": a.dataset,
            "config": cfg,
        },
    )
    for m, root in roots.items():
        env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", PYTHONUNBUFFERED="1")
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(root / "vllm"), str(root / "vllm-ascend"), str(script.parent), env.get("PYTHONPATH")])
        )
        if "," in env.get("LOCAL_RANK", ""):
            env.pop("LOCAL_RANK")
        print(m, root, flush=True)
        with (out / (m + ".log")).open("w") as f:
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    str(a.previous),
                    "--phase",
                    m,
                    "--limit",
                    str(a.limit),
                    "--dataset",
                    str(a.dataset),
                    "--out",
                    str(out),
                ],
                cwd=root,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
    summarize(out, roots)


if __name__ == "__main__":
    main()
