"""Single-request greedy A/B probe. Run each mode in a fresh Python process."""

import argparse
import json
import os
import tempfile
from pathlib import Path


class MTPWidthProbe:
    """Read per-rank runtime evidence through named worker RPCs."""

    def xing4_mtp_metadata(self):
        runner = self.model_runner
        spec = getattr(runner, "speculator", None)
        hf = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
        buf = getattr(spec, "hidden_states", None)
        return {
            "rank": self.rank,
            "runner": type(runner).__name__,
            "speculator": type(spec).__name__,
            "model_type": getattr(hf, "model_type", None),
            "architecture": (getattr(hf, "architectures", None) or [None])[0],
            "n_predict": getattr(hf, "n_predict", None),
            "hc_mult": getattr(hf, "hc_mult", None),
            "input_width": buf.shape[-1] if buf is not None else None,
        }

    def xing4_verifier_snapshot(self):
        import inspect

        runner = self.model_runner
        sampler = getattr(runner, "rejection_sampler", None)
        cfg = getattr(runner, "vllm_config", None)
        spec = getattr(runner, "speculative_config", None)
        return {
            "rank": self.rank,
            "enabled": (getattr(cfg, "additional_config", None) or {}).get("dspark_aligned_greedy"),
            "runner_path": inspect.getfile(type(runner)),
            "sampler": type(sampler).__name__,
            "sampler_path": inspect.getfile(type(sampler)) if sampler is not None else None,
            "method": getattr(spec, "rejection_sample_method", None),
            "draft_method": getattr(spec, "draft_sample_method", None),
            "aligned_calls": getattr(sampler, "aligned_calls", None),
            "fallback_calls": getattr(sampler, "fallback_calls", None),
        }

    def xing4_draft_metadata(self):
        spec = getattr(self.model_runner, "speculator", None)
        info = {"rank": self.rank, "speculator": type(spec).__name__}
        if spec is None:
            return info
        hf = spec.draft_model_config.hf_config
        info.update(
            bonus_anchor=getattr(hf, "dspark_bonus_anchor", False),
            sample_from_anchor=spec.sample_from_anchor,
            queries=spec.num_query_per_req,
            steps=spec.num_speculative_steps,
            mask_id=spec.parallel_drafting_token_id,
            phase0=getattr(spec, "_phase0_snapshot", None),
        )
        if hasattr(spec, "mtp"):
            info.update(
                mtp=sorted(spec.mtp.draft_attn_layer_names),
                dspark=sorted(spec.draft_attn_layer_names),
                forward=getattr(spec, "_forward_snapshot", None),
                groups=getattr(spec, "_validated_cache_groups", None),
            )
        return info


def accepted(draft, target):
    return next((i for i, (d, t) in enumerate(zip(draft, target)) if d != t), len(draft))


def score(prompt_ids, generated, rows, k=7, partial=False):
    native, hybrid = f"dspark{k}", f"hybrid{k}"
    sequence = prompt_ids + generated
    pos = len(prompt_ids)
    counts = {native: [0] * k, hybrid: [0] * k}
    gained = lost = same = n = 0
    for row in rows:
        p = row["anchor_pos"]
        if p < len(prompt_ids):
            continue  # intermediate chunk of prefill
        if pos + k >= len(sequence):
            break
        if p != pos or sequence[p] != row["anchor"]:
            raise ValueError(f"Anchor mismatch: expected position {pos}, got {p}, token {row['anchor']}")
        if len(row[native]) != k or len(row[hybrid]) != k or row["mtp1"] != row[hybrid][0]:
            raise ValueError("Invalid hybrid candidate layout")
        if row[native][0] == row["mtp1"]:
            same += 1
            if row[native] != row[hybrid]:
                raise ValueError("Same first token but Markov chains differ")
        ref = sequence[p + 1 : p + 1 + k]
        lengths = {}
        for method, hist in counts.items():
            lengths[method] = accepted(row[method], ref)
            for i in range(lengths[method]):
                hist[i] += 1
        delta = lengths[hybrid] - lengths[native]
        gained += delta > 0
        lost += delta < 0
        pos += lengths[hybrid] + 1
        n += 1
    if n == 0 or (not partial and pos + k < len(sequence)):
        raise ValueError("Missing full trace rounds. Check the installed V2 hook and generation length.")
    metrics = {m: {"AL": 1 + sum(h) / n, "pos": [v / n for v in h]} for m, h in counts.items()}
    return dict(
        anchors=n,
        same_first=same,
        rescued=gained,
        regressed=lost,
        delta_AL=metrics[hybrid]["AL"] - metrics[native]["AL"],
        **metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["target", "mtp", "dspark", "hybrid"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft")
    parser.add_argument("--spec-tokens", type=int, default=7)
    parser.add_argument("--prompt", default="Solve 3x + 7 = 52 step by step and check your answer.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--mtp-config", type=json.loads, default={"method": "mtp", "num_speculative_tokens": 1})
    parser.add_argument("--extra", type=json.loads, default={"enable_cpu_binding": True, "enable_dsa_cp": False})
    parser.add_argument("--memory", type=float, default=0.85)
    parser.add_argument("--defer-comparison", action="store_true")
    args = parser.parse_args()
    if args.tokens < 8:
        parser.error("Need at least 8 generated tokens")
    if args.mode in ("dspark", "hybrid") and not args.draft:
        parser.error("Provide --draft for DSpark or hybrid")
    if "mtp1_dspark6" in args.extra:
        parser.error("--extra is shared by all modes. The script sets mtp1_dspark6 for hybrid only.")
    if args.mtp_config.get("method") != "mtp" or args.mtp_config.get("num_speculative_tokens") != 1:
        parser.error("--mtp-config must specify native one-token MTP")
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"{args.mode}.json"
    if output.exists():
        parser.error(f"{output} already exists. Use a new --out directory.")
    baseline = None
    if args.mode != "target":
        baseline = json.loads((args.out / "target.json").read_text())
        if (args.prompt, args.model, args.tokens, args.tp) != (
            baseline["prompt"],
            baseline["model"],
            baseline["tokens"],
            baseline["tp"],
        ):
            parser.error("Use identical target, prompt and generation length for all modes")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    from vllm import LLM, SamplingParams

    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "paired.jsonl"
        spec = None
        if args.mode == "mtp":
            spec = args.mtp_config
        elif args.mode in ("dspark", "hybrid"):
            spec = {
                "method": "dspark",
                "model": args.draft,
                "num_speculative_tokens": args.spec_tokens,
                "draft_sample_method": "greedy",
            }
            if args.mode == "hybrid":
                args.extra["mtp1_dspark6"] = {"mtp": args.mtp_config, "trace": str(trace)}
        worker_options = {}
        if args.mode != "target":
            # Spawned workers must be able to import this module by name.
            worker_options["worker_extension_cls"] = "probe.MTPWidthProbe"
        llm = LLM(
            **worker_options,
            model=args.model,
            trust_remote_code=True,
            tensor_parallel_size=args.tp,
            data_parallel_size=1,
            max_num_seqs=1,
            max_model_len=4096,
            max_num_batched_tokens=4096,
            enforce_eager=True,
            enable_prefix_caching=False,
            gpu_memory_utilization=args.memory,
            speculative_config=spec,
            additional_config=args.extra,
        )
        audit = args.mode in ("dspark", "hybrid") and args.extra.get("dspark_aligned_greedy") is True
        if audit:
            before = llm.collective_rpc("xing4_verifier_snapshot")
        request = args.prompt if baseline is None else {"prompt_token_ids": baseline["prompt_ids"]}
        result = llm.generate(
            [request],
            SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True),
            use_tqdm=False,
        )[0]
        prompt_ids = list(result.prompt_token_ids)
        ids = list(result.outputs[0].token_ids)
        record = {
            "mode": args.mode,
            "tp": args.tp,
            "model": args.model,
            "draft": args.draft,
            "tokens": args.tokens,
            "prompt": args.prompt,
            "prompt_ids": prompt_ids,
            "generated": ids,
        }
        if args.mode == "mtp":
            record["mtp_workers"] = llm.collective_rpc("xing4_mtp_metadata")
            print("MTP workers", json.dumps(record["mtp_workers"]), flush=True)
        elif args.mode in ("dspark", "hybrid"):
            record["draft_workers"] = llm.collective_rpc("xing4_draft_metadata")
            print("Draft workers", json.dumps(record["draft_workers"]), flush=True)
        if audit:
            record["verifier_before"] = before
            record["verifier_after"] = llm.collective_rpc("xing4_verifier_snapshot")
        if trace.exists():
            record["rows"] = [json.loads(line) for line in trace.read_text().splitlines()]
        with output.open("x") as stream:
            json.dump(record, stream, ensure_ascii=False)
        if len(ids) != args.tokens:
            raise RuntimeError(f"Unexpected generation length. See {output}")
        if args.defer_comparison:
            return
        if baseline is not None and (prompt_ids != baseline["prompt_ids"] or ids != baseline["generated"]):
            diff = next(
                (i for i, pair in enumerate(zip(ids, baseline["generated"])) if pair[0] != pair[1]),
                None,
            )
            raise RuntimeError(f"Greedy output differs from target, first output difference={diff}. See {output}")
        if args.mode == "hybrid":
            metrics = score(prompt_ids, baseline["generated"], record.get("rows", []), args.spec_tokens)
            print(json.dumps(metrics, indent=2))
            with (args.out / "paired_metrics.json").open("x") as stream:
                json.dump(metrics, stream, indent=2)
        print(f"{args.mode} OK, {len(ids)} tokens, {output}")


if __name__ == "__main__":
    main()
