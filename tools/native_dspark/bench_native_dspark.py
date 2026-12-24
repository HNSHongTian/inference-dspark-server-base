"""Ascend V2 pure DSpark B7. Run from the vLLM + vLLM-Ascend checkout root."""

import argparse
import json
import os
import sys
import time
from pathlib import Path


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            yield from batch.to_pylist()
    elif path.suffix.lower() == ".json":
        data = read(path)
        if isinstance(data, dict):
            data = data.get("data", data.get("test", data))
            if isinstance(data, dict):
                data = list(data.values()) if all(isinstance(x, dict) for x in data.values()) else [data]
        yield from data
    else:
        raise ValueError(f"Expected .jsonl, .json or .parquet: {path}")


def encode(tok, row, fmt, thinking):
    if isinstance(row, str):
        row = {"prompt": row}
    if fmt == "auto" and "prompt_token_ids" in row:
        return list(row["prompt_token_ids"]), "prompt_token_ids"
    if fmt == "auto":
        key = next(
            (
                x
                for x in ("prompt", "messages", "turns", "problem", "question", "Problem", "instruction", "input")
                if row.get(x)
            ),
            None,
        )
    else:
        key = fmt.split(":", 1)[1]
    if not key or key not in row:
        raise ValueError(f"Missing prompt field. Available keys: {list(row)}")
    value = row[key]
    if key == "turns":
        value = value[0]
    if isinstance(value, dict):
        value = value["content"]
    raw = fmt.startswith("raw:") or (fmt == "auto" and key == "prompt" and isinstance(value, str))
    if raw:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected nonempty raw string")
        return tok.encode(value, add_special_tokens=False), "raw:" + key
    msgs = value if isinstance(value, list) else [{"role": "user", "content": value}]
    if not msgs or not isinstance(msgs[-1], dict) or msgs[-1].get("role") in ("assistant", "bot"):
        raise ValueError("Supply a prompt ending before the assistant response")
    kw = {} if thinking == "default" else {"enable_thinking": thinking == "true"}
    if row.get("tools"):
        kw["tools"] = row["tools"]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids), "chat:" + key + (" (turn 1)" if key == "turns" else "")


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


class NativeWorker:
    def native_info(self):
        import inspect

        runner = self.model_runner
        draft = runner.speculator
        return {
            "rank": self.rank,
            "speculator": type(draft).__name__,
            "verifier": type(runner.rejection_sampler).__name__,
            "aligned_calls": getattr(runner.rejection_sampler, "aligned_calls", None),
            "fallback_calls": getattr(runner.rejection_sampler, "fallback_calls", None),
            "anchor": draft.sample_from_anchor,
            "queries": draft.num_query_per_req,
            "file": inspect.getfile(type(draft)),
        }


def configure():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prepared", type=Path, help="Reuse config.json and input_N.jsonl in this directory")
    src.add_argument("--data", type=Path, help="JSONL, JSON or Parquet file")
    p.add_argument("--dataset", type=int, default=0)
    p.add_argument("--model")
    p.add_argument("--draft")
    p.add_argument("--tokens", type=int)
    p.add_argument("--max-len", type=int)
    p.add_argument("--batched-tokens", type=int)
    p.add_argument("--tp", type=int)
    p.add_argument("--memory", type=float)
    p.add_argument("--thinking", choices=["true", "false", "default"])
    p.add_argument("--format", default="auto")
    p.add_argument("--respect-eos", action="store_true", default=None)
    p.add_argument("--limit", type=int, default=0, help="First N eligible prompts, 0=all")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--aligned-greedy", action="store_true", help="Opt in to Ascend V2 AlignedGreedy and check every TP rank"
    )
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    cfg = {
        "tokens": 512,
        "max_len": 131072,
        "batched_tokens": 16384,
        "tp": 16,
        "memory": 0.85,
        "seed": 42,
        "thinking": "true",
        "respect_eos": False,
        "extra": {"enable_cpu_binding": True, "enable_dsa_cp": False},
        "model": None,
        "draft": None,
    }
    if a.prepared:
        old = read(a.prepared / "config.json")
        cfg.update({k: old[k] for k in cfg if k in old})
        if a.thinking or a.format != "auto":
            p.error("Prepared token IDs cannot be reformatted")
    cfg.update({k: v for k, v in vars(a).items() if k in cfg and v is not None})
    if not cfg["model"] or not cfg["draft"]:
        p.error("Provide --model and --draft")
    if (
        min(cfg["tp"], cfg["batched_tokens"]) < 1
        or cfg["tokens"] < 8
        or cfg["max_len"] <= cfg["tokens"] + 7
        or a.limit < 0
        or not 0 < cfg["memory"] < 1
    ):
        p.error("Invalid length, TP, limit or memory")
    if a.format != "auto" and not a.format.startswith(("chat:", "raw:")):
        p.error("Expected auto, chat:field or raw:field")
    for key in ("model", "draft"):
        cfg[key] = str(Path(cfg[key]).expanduser().resolve())
    raw = read(Path(cfg["draft"]) / "config.json")
    if raw.get("block_size") != 7 or raw.get("sample_from_anchor") is not True:
        p.error("Expected B7 and sample_from_anchor=true")
    if isinstance(cfg["extra"], str):
        cfg["extra"] = json.loads(cfg["extra"])
    for key in ("mtp1_dspark6", "dspark_aligned_greedy"):
        cfg["extra"].pop(key, None)
    if a.aligned_greedy:
        cfg["extra"]["dspark_aligned_greedy"] = True
    return a, cfg


def prepare(a, cfg):
    src = a.prepared / f"input_{a.dataset}.jsonl" if a.prepared else a.data
    if not a.prepared:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["model"], trust_remote_code=True)
    selected = skipped = 0
    with (a.out / "input_0.jsonl").open("w") as f:
        for i, r in enumerate(rows(src)):
            ids = r["ids"] if a.prepared else encode(tok, r, a.format, cfg["thinking"])[0]
            if not ids or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError(f"Invalid token IDs at index {i}")
            if len(ids) + cfg["tokens"] + 7 > cfg["max_len"]:
                skipped += 1
                continue
            print(json.dumps({"index": i, "ids": ids}), file=f)
            selected += 1
            if selected == a.limit:
                break
    manifest = {"source": str(src.resolve()), "selected": selected, "skipped_long": skipped}
    dump(a.out / "manifest.json", manifest)
    print(manifest, flush=True)
    return manifest


def check_calls(before, after):
    def counters(snapshot):
        return {w["rank"]: (w["aligned_calls"], w["fallback_calls"]) for w in snapshot}

    start, end = counters(before), counters(after)
    if start.keys() != end.keys() or len(start) != len(after) or any(w["verifier"] != "AlignedGreedy" for w in after):
        raise RuntimeError("Verifier or TP ranks changed")
    calls = {end[r][0] - start[r][0] for r in start}
    if len(calls) != 1 or min(calls) <= 0 or any(end[r][1] != start[r][1] for r in start):
        raise RuntimeError(f"AlignedGreedy inactive, inconsistent or fell back: {start} -> {end}")
    return calls.pop()


def main():
    a, cfg = configure()
    root = Path.cwd()
    paths = [str(root / "vllm"), str(root / "vllm-ascend"), str(Path(__file__).resolve().parent)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [os.environ.get("PYTHONPATH", "")])
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if "," in os.getenv("LOCAL_RANK", ""):
        del os.environ["LOCAL_RANK"]
    a.out.mkdir(parents=True, exist_ok=False)
    dump(a.out / "config.json", cfg)
    manifest = prepare(a, cfg)
    n = manifest["selected"]
    if not n or a.prepare_only:
        return
    import vllm
    from vllm import LLM, SamplingParams

    if not Path(vllm.__file__).resolve().is_relative_to(root / "vllm"):
        raise RuntimeError(f"Unexpected vLLM source: {vllm.__file__}")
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
        additional_config=cfg["extra"],
        speculative_config={
            "method": "dspark",
            "model": cfg["draft"],
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
            "rejection_sample_method": "standard",
        },
        worker_extension_cls="bench_native_dspark.NativeWorker",
    )
    workers = engine.collective_rpc("native_info")
    dump(a.out / "workers.json", workers)
    expected = "AlignedGreedy" if a.aligned_greedy else "RejectionSampler"
    if sorted(w["rank"] for w in workers) != list(range(cfg["tp"])) or any(
        w["speculator"] != "AscendDSparkSpeculator"
        or w["verifier"] != expected
        or not w["anchor"]
        or w["queries"] != 7
        or not Path(w["file"]).resolve().is_relative_to(root / "vllm-ascend")
        for w in workers
    ):
        raise RuntimeError(f"Unexpected DSpark runtime: {workers}")
    print("DSpark confirmed", workers[0], flush=True)
    params = SamplingParams(temperature=0, max_tokens=cfg["tokens"], ignore_eos=not cfg["respect_eos"])
    totals = [0] * 10
    elapsed = generated = 0
    with (a.out / "results.jsonl").open("w") as f:
        for i, r in enumerate(rows(a.out / "input_0.jsonl"), 1):
            before = snapshot(engine)
            start = time.perf_counter()
            result = engine.generate([{"prompt_token_ids": r["ids"]}], params, use_tqdm=False)[0]
            seconds = time.perf_counter() - start
            counts = [v - u for v, u in zip(snapshot(engine), before)]
            ids = list(result.outputs[0].token_ids)
            if (
                list(result.prompt_token_ids) != r["ids"]
                or not ids
                or (not cfg["respect_eos"] and len(ids) != cfg["tokens"])
            ):
                raise RuntimeError(f"Unexpected generation at {i}")
            if any(counts) or len(ids) > 1:
                stats(counts)
            print(
                json.dumps(
                    {
                        "index": r["index"],
                        "prompt_len": len(r["ids"]),
                        "counts": counts,
                        "output": ids,
                        "seconds": seconds,
                    }
                ),
                file=f,
                flush=True,
            )
            totals = [x + y for x, y in zip(totals, counts)]
            elapsed += seconds
            generated += len(ids)
            summary = {
                "verifier": expected,
                "prompts": i,
                "skipped_long": manifest["skipped_long"],
                "tokens": generated,
                "tok_s": generated / elapsed,
                "ms_per_request": 1000 * elapsed / i,
                "AL": None,
            }
            if totals[0]:
                summary.update(stats(totals))
            dump(a.out / "summary.json", summary)
            print(f"{i}/{n} {100 * i / n:.1f}% AL={summary['AL']} tok/s={generated / elapsed:.2f}", flush=True)
    if a.aligned_greedy:
        after = engine.collective_rpc("native_info")
        dump(a.out / "workers_after.json", after)
        if totals[0]:
            summary["aligned_calls_per_rank"] = check_calls(workers, after)
            summary["fallback_calls_per_rank"] = 0
        else:
            summary["status"] = "NO_DRAFT_ROUNDS"
        dump(a.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
