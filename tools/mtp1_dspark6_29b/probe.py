"""Single-request greedy A/B probe. Run each mode in a fresh Python process."""

import argparse
import json
import os
import tempfile
from pathlib import Path


def accepted(draft, target):
    return next((i for i, (d, t) in enumerate(zip(draft, target)) if d != t), len(draft))


def score(prompt_ids, generated, rows):
    sequence = prompt_ids + generated
    pos = len(prompt_ids)
    counts = {"dspark7": [0] * 7, "hybrid7": [0] * 7}
    gained = lost = same = n = 0
    for row in rows:
        p = row["anchor_pos"]
        if p < len(prompt_ids):
            continue  # intermediate chunk of prefill
        if pos + 7 >= len(sequence):
            break
        if p != pos or sequence[p] != row["anchor"]:
            raise ValueError(f"Anchor mismatch: expected position {pos}, got {p}, token {row['anchor']}")
        if len(row["dspark7"]) != 7 or len(row["hybrid7"]) != 7 or row["mtp1"] != row["hybrid7"][0]:
            raise ValueError("Invalid MTP1/DSpark6 candidate layout")
        if row["dspark7"][0] == row["mtp1"]:
            same += 1
            if row["dspark7"] != row["hybrid7"]:
                raise ValueError("Same first token but Markov chains differ")
        ref = sequence[p + 1 : p + 8]
        lengths = {}
        for method, hist in counts.items():
            lengths[method] = accepted(row[method], ref)
            for i in range(lengths[method]):
                hist[i] += 1
        delta = lengths["hybrid7"] - lengths["dspark7"]
        gained += delta > 0
        lost += delta < 0
        pos += lengths["hybrid7"] + 1
        n += 1
    if n == 0 or pos + 7 < len(sequence):
        raise ValueError("Missing full trace rounds. Check the installed V2 hook and generation length.")
    metrics = {m: {"AL": 1 + sum(h) / n, "pos": [v / n for v in h]} for m, h in counts.items()}
    return dict(
        anchors=n,
        same_first=same,
        rescued=gained,
        regressed=lost,
        delta_AL=metrics["hybrid7"]["AL"] - metrics["dspark7"]["AL"],
        **metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["target", "mtp", "dspark", "hybrid"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft")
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
                "num_speculative_tokens": 7,
                "draft_sample_method": "greedy",
            }
            if args.mode == "hybrid":
                args.extra["mtp1_dspark6"] = {"mtp": args.mtp_config, "trace": str(trace)}
        llm = LLM(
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
            metrics = score(prompt_ids, baseline["generated"], record.get("rows", []))
            print(json.dumps(metrics, indent=2))
            with (args.out / "paired_metrics.json").open("x") as stream:
                json.dump(metrics, stream, indent=2)
        print(f"{args.mode} OK, {len(ids)} tokens, {output}")


if __name__ == "__main__":
    main()
