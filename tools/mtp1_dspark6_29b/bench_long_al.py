"""Measure actual Ascend V2 B7 acceptance by prompt length, without trace."""

import argparse
import csv
import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from bench_mtp_dspark import check_rpc, dump, encode, read, rows

KEYS = ["drafts", "draft_tokens", "accepted_tokens", "accepted_tokens_per_pos"]
NAMES = ["vllm:spec_decode_num_" + k for k in KEYS]


def snapshot(engine):
    groups = {n: [] for n in NAMES}
    for m in engine.get_metrics():
        if m.name in groups:
            groups[m.name].append(m)
    if any(len(v) != 1 for v in groups.values()):
        raise RuntimeError(f"Expected one V2 DP1 counter per metric: {[(k, len(v)) for k, v in groups.items()]}")
    counts = [int(groups[n][0].value) for n in NAMES[:3]]
    pos = list(map(int, groups[NAMES[3]][0].values))
    if len(pos) != 7:
        raise RuntimeError(f"Expected B7 counters, got {pos}")
    return counts + pos


def stats(c):
    n, d, a, *pos = c
    if (
        len(pos) != 7
        or n < 1
        or not n <= d <= 7 * n
        or not 0 <= a <= d
        or sum(pos) != a
        or not n >= pos[0]
        or pos[-1] < 0
        or pos != sorted(pos, reverse=True)
    ):
        raise RuntimeError(f"Invalid B7 metric deltas: {c}")
    return {
        "rounds": n,
        "draft_tokens": d,
        "accepted": a,
        "AL": 1 + a / n,
        "accept_rate": a / d,
        **{f"pos{i}": v / n for i, v in enumerate(pos)},
    }


def prepare(out, cfg, tok):
    edges = cfg["edges"]
    groups = [[] for _ in edges[1:]]
    seen = [0] * len(groups)
    rng = random.Random(cfg["seed"])
    skipped = {"outside": 0, "overlength": 0}
    limit = cfg["limit"]
    for source in cfg["data"]:
        for line, row in enumerate(rows(Path(source)), 1):
            try:
                ids, _ = encode(tok, row, cfg["format"], cfg["thinking"])
                if not ids or any(type(x) is not int or x < 0 for x in ids):
                    raise ValueError("Expected integer prompt IDs")
            except Exception as exc:
                raise ValueError(f"{source} row {line}: {exc}") from exc
            n = len(ids)
            i = next((i for i, (lo, hi) in enumerate(itertools.pairwise(edges)) if lo * 1024 <= n < hi * 1024), None)
            if i is None:
                skipped["outside"] += 1
                continue
            if n + cfg["tokens"] + 7 > cfg["max_len"]:
                skipped["overlength"] += 1
                continue
            seen[i] += 1
            item = {"file": source, "row": line, "length": n, "ids": ids, "bucket": f"{edges[i]}-{edges[i + 1]}K"}
            if len(groups[i]) < limit:
                groups[i].append(item)
            elif cfg["random"]:
                j = rng.randrange(seen[i])
                if j < limit:
                    groups[i][j] = item
            if not cfg["random"] and all(len(g) == limit for g in groups):
                break
        if not cfg["random"] and all(len(g) == limit for g in groups):
            break
    manifest = {"skipped_in_scan": skipped, "buckets": {}}
    with (out / "inputs.jsonl").open("w") as f:
        for i, g in enumerate(groups):
            name = f"{edges[i]}-{edges[i + 1]}K"
            manifest["buckets"][name] = {"eligible_in_scan": seen[i], "selected": len(g)}
            for item in g:
                print(json.dumps(item), file=f)
            if g:
                print(
                    name,
                    "first prompt head/tail:",
                    repr(tok.decode(g[0]["ids"][:20])),
                    repr(tok.decode(g[0]["ids"][-20:])),
                )
    print(manifest, flush=True)
    if not any(groups):
        raise ValueError("No eligible prompts. Check edges, template and max-len.")
    dump(out / "manifest.json", manifest)


def run(out, cfg, mode):
    from vllm import LLM, SamplingParams

    extra = dict(cfg["extra"])
    extra.pop("mtp1_dspark6", None)
    extra["dspark_aligned_greedy"] = True
    if mode == "hybrid":
        extra["mtp1_dspark6"] = {}
    spec = (
        None
        if mode == "target"
        else {
            "method": "dspark",
            "model": cfg["draft"],
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
            "rejection_sample_method": "standard",
        }
    )
    kw = {} if not spec else {"worker_extension_cls": "bench_mtp_dspark.BenchWorker"}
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
        disable_log_stats=False,
        additional_config=extra,
        speculative_config=spec,
        seed=cfg["seed"],
        gpu_memory_utilization=cfg["memory"],
        **kw,
    )
    params = SamplingParams(temperature=0, max_tokens=cfg["tokens"], ignore_eos=not cfg["respect_eos"])
    total = sum(d["selected"] for d in read(out / "manifest.json")["buckets"].values())
    if spec:
        before = engine.collective_rpc("bench_verifier")
    for i, r in enumerate(rows(out / "inputs.jsonl")):
        dest = out / mode / f"{i}.json"
        if dest.exists():
            continue
        if spec:
            prev = snapshot(engine)
        result = engine.generate([{"prompt_token_ids": r["ids"]}], params, use_tqdm=False)[0]
        ids = list(result.outputs[0].token_ids)
        if (
            list(result.prompt_token_ids) != r["ids"]
            or not ids
            or (not cfg["respect_eos"] and len(ids) != cfg["tokens"])
        ):
            raise RuntimeError(f"Unexpected prompt or output length: {i}")
        rec = {"index": i, "bucket": r["bucket"], "length": r["length"], "output": ids}
        if spec:
            count = [x - y for x, y in zip(snapshot(engine), prev)]
            if any(count) or len(ids) > 1:
                stats(count)
            rec["counts"] = count
            after = engine.collective_rpc("bench_verifier")
            if count[0]:
                rec["calls"] = check_rpc(before, after, cfg["tp"])
            before = after
        dump(dest, rec)
        print(mode, i + 1, "/", total, r["bucket"], r["length"], rec.get("counts"), flush=True)


def summarize(out, cfg):
    result = []
    mismatches = []
    index = 0
    for bucket, info in read(out / "manifest.json")["buckets"].items():
        n = info["selected"]
        if not n:
            continue
        agg = {mode: [0] * 10 for mode in ("dspark", "hybrid")}
        bad = 0
        for i in range(index, index + n):
            outputs = {}
            for mode in cfg["modes"]:
                rec = read(out / mode / f"{i}.json")
                if rec["index"] != i or rec["bucket"] != bucket:
                    raise RuntimeError("Wrong row order")
                outputs[mode] = rec["output"]
                if mode in agg:
                    agg[mode] = [x + y for x, y in zip(agg[mode], rec["counts"])]
            if len({tuple(v) for v in outputs.values()}) > 1:
                bad += 1
                mismatches.append({"index": i, "bucket": bucket})
        index += n
        s = {"bucket": bucket, "prompts": n, "mismatch": bad, "status": "CHECK" if bad else "OK"}
        for mode, c in agg.items():
            s.update({mode + "_" + key: v for key, v in stats(c).items()})
        s["delta_AL"] = s["hybrid_AL"] - s["dspark_AL"]
        s["pos0_gain_pp"] = 100 * (s["hybrid_pos0"] - s["dspark_pos0"])
        result.append(s)
        print(
            f"{bucket:>10} N={n} DSpark={s['dspark_AL']:.4f} Hybrid={s['hybrid_AL']:.4f} delta={s['delta_AL']:+.4f} pos0={s['pos0_gain_pp']:+.2f}pp mismatch={bad}"
        )
    dump(out / "summary.json", result)
    dump(out / "mismatches.json", mismatches)
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    if mismatches:
        raise SystemExit("CHECK: divergent outputs included in totals. Inspect mismatches.json before comparing.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("bench_smoke/config.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, action="append")
    ap.add_argument(
        "--edges", type=int, nargs="+", default=[32, 64, 96, 128], help="Prompt boundaries in Ki tokens, [lo,hi)"
    )
    ap.add_argument("--limit", type=int, default=5, help="first N eligible per bucket")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=131072)
    ap.add_argument("--batched-tokens", type=int, default=8192)
    ap.add_argument("--thinking", choices=["true", "false", "default"], default="true")
    ap.add_argument("--format", default="auto")
    ap.add_argument("--with-target", action="store_true")
    ap.add_argument("--respect-eos", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--phase", choices=["target", "dspark", "hybrid"], help=argparse.SUPPRESS)
    args = ap.parse_args()
    out = args.out.resolve()
    if args.phase:
        run(out, read(out / "config.json"), args.phase)
        return
    if args.resume:
        cfg = read(out / "config.json")
    else:
        if (
            not args.data
            or args.limit < 1
            or args.tokens < 8
            or args.max_len <= args.tokens + 7
            or args.batched_tokens < 1
        ):
            ap.error("Check --data, --limit, --tokens and context limits")
        if len(args.edges) < 2 or sorted(set(args.edges)) != args.edges or min(args.edges) < 0:
            ap.error("Increasing edges required")
        if args.format != "auto" and not args.format.startswith(("chat:", "raw:")):
            ap.error("Use raw:field or chat:field")
        base = read(args.config)
        cfg = {k: base[k] for k in ("model", "draft", "tp", "memory", "seed", "extra")}
        if isinstance(cfg["extra"], str):
            cfg["extra"] = json.loads(cfg["extra"])
        draft = read(Path(cfg["draft"]) / "config.json")
        if draft.get("block_size") != 7 or draft.get("sample_from_anchor") is not True:
            ap.error("Expected anchor-first B7")
        cfg.update(
            {
                k: v
                for k, v in vars(args).items()
                if k not in ("config", "out", "data", "prepare_only", "resume", "phase")
            }
        )
        cfg["modes"] = (["target"] if args.with_target else []) + ["dspark", "hybrid"]
        cfg["data"] = [str(p.resolve()) for p in args.data]
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["model"], trust_remote_code=True)
        out.mkdir(parents=True, exist_ok=False)
        dump(out / "config.json", cfg)
        prepare(out, cfg, tok)
    if args.prepare_only:
        return
    script = Path(__file__).resolve()
    root = Path.cwd()
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root / "vllm"), str(root / "vllm-ascend"), str(script.parent), env.get("PYTHONPATH")])
    )
    if "," in env.get("LOCAL_RANK", ""):
        env.pop("LOCAL_RANK")
    total = sum(x["selected"] for x in read(out / "manifest.json")["buckets"].values())
    for mode in cfg["modes"]:
        (out / mode).mkdir(exist_ok=True)
        if all((out / mode / f"{i}.json").exists() for i in range(total)):
            continue
        print("Running", mode, out / f"{mode}.log", flush=True)
        with (out / f"{mode}.log").open("a") as f:
            rc = subprocess.call(
                [sys.executable, str(script), "--out", str(out), "--phase", mode],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if rc:
            raise SystemExit(f"See {out}/{mode}.log. Resume with --out {out} --resume")
    summarize(out, cfg)


if __name__ == "__main__":
    main()
