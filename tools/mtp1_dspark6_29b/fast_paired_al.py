"""Single-pass fixed-anchor AL, from checkpoints and data or a prepared run."""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from bench_mtp_dspark import check_rpc, dump, encode, paired, read, rows


def records(path):
    if not path.exists():
        return {}
    data = {}
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):  # ignore interrupted final write
                break
            r = json.loads(line)
            data[r["index"]] = r
    return data


def engine_for(cfg):
    from vllm import LLM

    return LLM(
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
        additional_config={**cfg["extra"], "dspark_aligned_greedy": True, "mtp1_dspark6": {}},
        speculative_config={
            "method": "dspark",
            "model": cfg["draft"],
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
        },
        worker_extension_cls="bench_mtp_dspark.BenchWorker",
    )


def sample(engine, cfg, key, ids):
    from vllm import SamplingParams

    before = engine.collective_rpc("bench_verifier")
    ranks = engine.collective_rpc("bench_trace_begin", args=(key,))
    if sorted(ranks) != list(range(cfg["tp"])):
        raise RuntimeError("Missing TP ranks")
    params = SamplingParams(temperature=0, max_tokens=cfg["tokens"], ignore_eos=not cfg["respect_eos"])
    output = engine.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
    replies = engine.collective_rpc("bench_trace_end", args=(key,))
    if sorted(r[0] for r in replies) != sorted(ranks) or any(r[1] != key for r in replies):
        raise RuntimeError("Trace RPC mismatch")
    generated = list(output.outputs[0].token_ids)
    if (
        list(output.prompt_token_ids) != ids
        or not generated
        or (not cfg["respect_eos"] and len(generated) != cfg["tokens"])
    ):
        raise RuntimeError(f"{key}: prompt or generation length changed")
    if len(generated) >= 8:
        check_rpc(before, engine.collective_rpc("bench_verifier"), cfg["tp"])
    payload = next(r[2] for r in replies if r[0] == 0)
    events = [json.loads(line) for line in payload.splitlines() if line.strip()]
    return generated, paired(ids, generated, events)


def summary(name, data):
    pairs = [x["pair"] for x in data if x["exact"] is not False and x["pair"]["anchors"]]
    result = {
        "dataset": name,
        "prompts": len(data),
        "target_checked": sum(x["exact"] is not None for x in data),
        "mismatch": sum(x["exact"] is False for x in data),
        "scored": len(pairs),
    }
    for key in ("anchors", "same_first", "rescued", "regressed", "both_right", "both_wrong"):
        result[key] = sum(x[key] for x in pairs)
    n = result["anchors"]
    for m, mode in enumerate(("dspark", "hybrid")):
        counts = [sum(x["hist"][m][k] for x in pairs) for k in range(7)]
        result[mode + "_AL"] = 1 + sum(counts) / n if n else None
        for k, v in enumerate(counts):
            result[f"{mode}_pos{k}"] = v / n if n else None
    result["delta_AL"] = result["hybrid_AL"] - result["dspark_AL"] if n else None
    result["status"] = (
        "CHECK"
        if result["mismatch"] or not n
        else ("VERIFIED" if result["target_checked"] == len(data) else "UNVERIFIED")
    )
    return result


def prepare_inputs(cfg, root):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"], trust_remote_code=True)
    manifest = []
    budget = cfg["max_len"] - cfg["tokens"] - 7
    print(f"Prompt budget: {budget} tokens (reserved generation + 7 draft tokens)", flush=True)
    for j, dataset in enumerate(cfg["datasets"]):
        path = Path(dataset["path"])
        files = (
            [path]
            if path.is_file()
            else sorted(
                p
                for p in path.rglob("*")
                if p.is_file() and root not in p.parents and p.suffix.lower() in (".json", ".jsonl", ".parquet")
            )
        )
        if not files:
            raise ValueError(f"No datasets in {path}")
        selected = skipped = 0
        with (root / f"input_{j}.jsonl").open("w") as f:
            for file in files:
                for number, row in enumerate(rows(file), 1):
                    try:
                        ids, kind = encode(tok, row, cfg["format"], cfg["thinking"])
                        if not ids or any(type(x) is not int or x < 0 for x in ids):
                            raise ValueError("Expected nonempty integer token IDs")
                    except Exception as exc:
                        raise ValueError(f"{file} record {number}: {exc}") from exc
                    if len(ids) > budget:
                        skipped += 1
                    else:
                        print(json.dumps({"ids": ids, "format": kind, "record": number, "file": str(file)}), file=f)
                        selected += 1
                    if (selected + skipped) % 10 == 0:
                        print(f"Preparing {dataset['name']} selected={selected} skipped_long={skipped}", flush=True)
                    if selected and selected == cfg["limit"]:
                        break
                if selected and selected == cfg["limit"]:
                    break
        info = {"name": dataset["name"], "selected": selected, "skipped_long": skipped}
        print(info, flush=True)
        manifest.append(info)
    dump(root / "manifest.json", manifest)


def direct_run(ap, args):
    if not (args.model and args.draft and args.data and args.max_len):
        ap.error("Provide --model --draft --data --max-len or a previous run directory")
    cfg = {k: v for k, v in vars(args).items() if k not in ("previous", "out", "data")}
    cfg["tokens"] = 128 if args.tokens is None else args.tokens
    if args.max_len <= cfg["tokens"] + 7 or cfg["tokens"] < 8 or args.limit < 0:
        ap.error("Require tokens >= 8, max-len > tokens + 7 and limit >= 0")
    if min(args.tp, args.batched_tokens) < 1 or not 0 < args.memory < 1:
        ap.error("Invalid TP, batched tokens or memory")
    if args.format != "auto" and not args.format.startswith(("chat:", "raw:")):
        ap.error("Use auto, chat:field or raw:field")
    for key in ("model", "draft"):
        path = Path(cfg[key]).expanduser().resolve()
        if not (path / "config.json").is_file():
            ap.error(f"Missing {path}/config.json")
        cfg[key] = str(path)
    draft = read(Path(cfg["draft"]) / "config.json")
    if (
        draft.get("block_size") != 7
        or draft.get("sample_from_anchor") is not True
        or draft.get("markov_head_type", "vanilla") != "vanilla"
    ):
        ap.error("Expected anchor-first B7 vanilla Markov checkpoint")
    cfg["extra"] = {"enable_cpu_binding": True, "enable_dsa_cp": False}
    cfg["datasets"] = []
    for item in args.data:
        name, sep, value = item.partition("=")
        path = Path(value if sep and not Path(item).exists() else item).expanduser().resolve()
        if not path.exists():
            ap.error(f"Dataset not found: {path}")
        cfg["datasets"].append(
            {"name": name if sep and value and not Path(item).exists() else path.stem, "path": str(path)}
        )
    root = (args.out or Path(time.strftime("fast_al_%Y%m%d_%H%M%S") + f"_{os.getpid()}")).resolve()
    print("Run directory:", root, flush=True)
    if root.exists() and any(root.iterdir()):
        if (
            not (root / "manifest.json").exists()
            or not (root / "config.json").exists()
            or read(root / "config.json") != cfg
        ):
            ap.error("Output directory is incomplete or belongs to a different configuration. Use a fresh --out.")
    else:
        root.mkdir(parents=True, exist_ok=True)
        dump(root / "config.json", cfg)
        prepare_inputs(cfg, root)
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("previous", nargs="?", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--draft")
    ap.add_argument("--data", action="append", help="FILE, DIR or NAME=PATH, repeatable")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-len", "--max-model-len", type=int)
    ap.add_argument("--tp", type=int, default=16)
    ap.add_argument("--batched-tokens", type=int, default=8192)
    ap.add_argument("--memory", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thinking", choices=("true", "false", "default"), default="true")
    ap.add_argument("--format", default="auto")
    ap.add_argument("--respect-eos", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="First N prepared prompts per dataset, 0=all")
    ap.add_argument("--tokens", type=int, help="Optionally shorten generation")
    args = ap.parse_args()
    if args.previous and any(
        opt.startswith("--") and opt.split("=")[0] not in ("--limit", "--tokens") for opt in sys.argv[1:]
    ):
        ap.error("Previous run mode only accepts --limit and --tokens")
    root = args.previous.resolve() if args.previous else direct_run(ap, args)
    cfg = read(root / "config.json")
    manifest = read(root / "manifest.json")
    original = cfg["tokens"]
    if args.tokens is not None:
        cfg["tokens"] = args.tokens
    if args.limit < 0 or not 8 <= cfg["tokens"] <= original:
        ap.error("Check limit or generation budget")
    out = root / f"fast_al_t{cfg['tokens']}_n{args.limit}"
    out.mkdir(exist_ok=True)
    if (out / "config.json").exists() and read(out / "config.json") != cfg:
        ap.error("Saved config changed")
    dump(out / "config.json", cfg)
    print("Fixed-anchor AL:", out, flush=True)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if "," in os.getenv("LOCAL_RANK", ""):
        del os.environ["LOCAL_RANK"]
    paths = [str(Path.cwd() / x) for x in ("vllm", "vllm-ascend")] + [str(Path(__file__).resolve().parent)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [os.environ.get("PYTHONPATH", "")])
    os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OMP_PROC_BIND", "false")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    cache = root / f"fast_al_t{cfg['tokens']}_cache"
    cache.mkdir(exist_ok=True)
    if (cache / "config.json").exists() and read(cache / "config.json") != cfg:
        ap.error("Cached config changed")
    dump(cache / "config.json", cfg)
    engine = None
    results = []
    for j, d in enumerate(manifest):
        total = min(args.limit or d["selected"], d["selected"])
        refs = records(root / f"target_{j}.jsonl")
        old = records(root / f"paired_{j}.jsonl") if cfg["tokens"] == original else {}
        data = []
        for i, r in enumerate(rows(root / f"input_{j}.jsonl")):
            if i >= total:
                break
            key = f"{j}_{i}"
            dest = cache / f"sample_{key}.json"
            if old.get(i, {}).get("exact") is True and "pair" in old[i]:
                rec = {"pair": old[i]["pair"], "exact": True}
            else:
                if dest.exists():
                    rec = read(dest)
                else:
                    if engine is None:
                        engine = engine_for(cfg)
                    ids, pair = sample(engine, cfg, key, r["ids"])
                    rec = {"pair": pair, "output": ids}
                    dump(dest, rec)
                rec["exact"] = rec["output"] == refs[i]["output"][: cfg["tokens"]] if i in refs else None
            data.append(rec)
            print(f"{d['name']} {i + 1}/{total} {100 * (i + 1) / total:.1f}% target_match={rec['exact']}", flush=True)
        if len(data) != total:
            raise RuntimeError("Incomplete inputs")
        result = summary(d["name"], data)
        result["skipped_long"] = d.get("skipped_long", 0)
        if not total:
            result["status"] = "SKIPPED"
        results.append(result)
        print(json.dumps(results[-1]), flush=True)
        dump(out / "summary.json", results)
        with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
    if not any(r["prompts"] for r in results):
        print("No eligible prompts. Check max-len, tokens and input data.", flush=True)
    if any(r["status"] == "CHECK" for r in results):
        raise SystemExit("Check output mismatches or missing anchors.")


if __name__ == "__main__":
    main()
