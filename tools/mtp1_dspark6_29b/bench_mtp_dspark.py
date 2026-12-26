#!/usr/bin/env python3
"""Ascend V2 DSpark7 vs MTP1+DSpark6. Run from the patched repository root."""

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

B7 = 7
MODES = ("target", "dspark", "hybrid", "paired")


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


def prepare(cfg, out):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"], trust_remote_code=True)
    manifest = []
    for j, d in enumerate(cfg["datasets"]):
        rng = random.Random(cfg["seed"])
        chosen = []
        count = 0
        too_long = 0
        kinds = {}
        path = Path(d["path"])
        files = (
            sorted(p for p in path.rglob("*") if p.suffix.lower() in (".jsonl", ".json", ".parquet"))
            if path.is_dir()
            else [path]
        )
        dest = out / f"input_{j}.jsonl"
        with dest.open("w") as f:
            for file in files:
                for line, row in enumerate(rows(file), 1):
                    try:
                        ids, kind = encode(tok, row, d["format"], cfg["thinking"])
                        if not ids or any(type(x) is not int or x < 0 for x in ids):
                            raise ValueError("Expected nonempty list of integer prompt IDs")
                    except Exception as e:
                        raise ValueError(f"{file} record {line}: {e}") from e
                    if len(ids) + cfg["tokens"] + 7 > cfg["max_len"]:
                        too_long += 1
                        continue
                    count += 1
                    r = {"file": str(file), "record": line, "ids": ids, "format": kind}
                    kinds[kind] = kinds.get(kind, 0) + 1
                    limit = d["limit"]
                    if not limit:
                        print(json.dumps(r), file=f)
                    elif len(chosen) < limit:
                        chosen.append(r)
                    else:
                        ix = rng.randrange(count)
                        if ix < limit:
                            chosen[ix] = r
            for r in chosen:
                print(json.dumps(r), file=f)
        if not count:
            raise ValueError(f"{d['name']}: no usable prompts, overlength={too_long}")
        n = len(chosen) or count
        info = {"name": d["name"], "eligible": count, "selected": n, "skipped_long": too_long, "formats": kinds}
        manifest.append(info)
        print(info, flush=True)
        with dest.open() as f:
            ids = json.loads(next(f))["ids"]
        print("First prompt start/end:", repr(tok.decode(ids[:45])), repr(tok.decode(ids[-45:])), flush=True)
    dump(out / "manifest.json", manifest)


class BenchWorker:
    def bench_trace_begin(self, key):
        import tempfile

        if getattr(self, "_bench_session", None) is not None:
            raise RuntimeError("Previous trace still active")
        spec = self.model_runner.speculator
        folder = tempfile.TemporaryDirectory(prefix="dspark_pair_")
        path = Path(folder.name) / "request.jsonl"
        path.touch()
        self._bench_session = (key, folder, path)
        spec.trace = str(path)
        return self.rank

    def bench_trace_end(self, key):
        active, folder, path = self._bench_session
        if key != active:
            raise RuntimeError(f"Trace key mismatch: {key} != {active}")
        self.model_runner.speculator.trace = None
        try:
            return self.rank, active, path.read_text() if self.rank == 0 else ""
        finally:
            self._bench_session = None
            folder.cleanup()

    def bench_verifier(self):
        s = self.model_runner.rejection_sampler
        return [self.rank, type(s).__name__, getattr(s, "aligned_calls", None), getattr(s, "fallback_calls", None)]


def check_rpc(before, after, tp):
    counts = []
    for snap in [before, after]:
        if sorted(x[0] for x in snap) != list(range(tp)):
            raise RuntimeError("Incomplete RPC snapshot")
    for a, b in zip(sorted(before), sorted(after)):
        if (
            a[1] != "AlignedGreedy"
            or b[1] != a[1]
            or a[2] is None
            or b[2] is None
            or a[3] is None
            or b[3] != a[3]
            or b[2] <= a[2]
        ):
            raise RuntimeError(f"Aligned greedy inactive or fallback: {a} -> {b}. Install the RPC counter patch.")
        counts.append(b[2] - a[2])
    if len(set(counts)) != 1:
        raise RuntimeError(f"TP verifier calls differ: {counts}")
    return counts[0]


def paired(ids, generated, trace):
    # Score only complete K=7 windows along the hybrid trajectory.
    start = len(ids)
    cursor = 0
    hist = [[0] * 7 for _ in range(2)]
    stats = {"anchors": 0, "same_first": 0, "rescued": 0, "regressed": 0, "both_right": 0, "both_wrong": 0}
    for r in trace:
        p = r["anchor_pos"]
        if p < start:
            continue
        if cursor + 7 >= len(generated):
            break
        d, h = r["dspark7"], r["hybrid7"]
        if (
            p != start + cursor
            or r["anchor"] != generated[cursor]
            or r["mtp_anchor"] != r["anchor"]
            or r["mtp_anchor_pos"] != p
            or not r["slots_ok"]
            or len(h) != 7
            or len(d) != 7
            or r["sample_positions"] != list(range(p + 1, p + 8))
            or r["mtp1"] != h[0]
            or r["markov_inputs"] != h[:-1]
            or (d[0] == h[0] and d != h)
        ):
            raise ValueError(
                f"Bad trace at anchor {p}, expected {start + cursor}, prompt_len={start}, cursor={cursor}, rounds={stats['anchors']}"
            )
        target = generated[cursor + 1 : cursor + 8]
        lengths = []
        for chain, bins in zip((d, h), hist):
            length = 0
            for i, (x, y) in enumerate(zip(chain, target)):
                if x != y:
                    break
                bins[i] += 1
                length += 1
            lengths.append(length)
        x, y = lengths
        stats["anchors"] += 1
        stats["same_first"] += d[0] == h[0]
        stats["rescued"] += y > x
        stats["regressed"] += x > y
        stats["both_right"] += x > 0 and y > 0
        stats["both_wrong"] += x == 0 and y == 0
        cursor += y + 1
    if cursor + 7 < len(generated):
        raise ValueError("Incomplete trace")
    return dict(**stats, hist=hist)


def phase_plan(cfg):
    return {
        "target": 1,
        "dspark": cfg["repeat"],
        "hybrid": cfg["repeat"],
        **({} if cfg["speed_only"] else {"paired": 1}),
    }


def show_progress(mode, dataset, rep, repeats, done, phase_before, total, overall_before, overall_total, console):
    n = dataset["selected"]
    current = phase_before + rep * n + done
    filled = 20 * done // n
    bar = "#" * filled + "-" * (20 - filled)
    line = (
        f"{mode} {dataset['name']} {rep + 1}/{repeats} [{bar}] {done}/{n} {100 * done / n:.1f}%"
        f" | phase {100 * current / total:.1f}% | overall {100 * (overall_before + current) / overall_total:.1f}%"
    )
    print(line, flush=True)
    if console is not None:
        if console.isatty():
            print("\r\033[K" + line, end="\n" if done == n else "", file=console, flush=True)
        else:
            print(line, file=console, flush=True)


def schedule_plan(cfg):
    # DSpark parallel drafting reserves one slot per mask. Use the largest
    # max_num_seqs across phases, including when target/paired run serially.
    k = cfg.get("block_size", B7)
    if k != B7:
        raise ValueError("Only B7 DSpark is supported")
    budget = cfg["batched_tokens"] - (k - 1) * cfg["batch"]
    if budget < cfg["batch"] or cfg["batch"] < 1:
        raise ValueError("Increase --batched-tokens or reduce --batch for B7")
    return {
        "version": 1,
        "max_num_scheduled_tokens": budget,
        "block_size": k,
        "batch": cfg["batch"],
        "batched_tokens": cfg["batched_tokens"],
    }


def validate_resume(out, cfg):
    plan = schedule_plan(cfg)
    if cfg.get("aligned_schedule") != plan:
        raise ValueError(
            "Old or changed schedule. Use verify_aligned_bench.py with a fresh output directory."
        )
    for mode in phase_plan(cfg):
        marker = out / f"{mode}.done.json"
        if marker.exists() and read(marker) != {"ok": True, "schedule": plan}:
            raise ValueError(f"Incompatible {mode} results. Start a fresh run.")


def run_phase(out, mode, console=None):
    from vllm import LLM, SamplingParams

    cfg = read(out / "config.json")
    plan_config = schedule_plan(cfg)
    budget = plan_config["max_num_scheduled_tokens"]
    extra = dict(cfg["extra"])
    extra["dspark_aligned_greedy"] = True
    spec = None
    kwargs = {}
    if mode != "target":
        spec = {
            "method": "dspark",
            "model": cfg["draft"],
            "num_speculative_tokens": plan_config["block_size"],
            "draft_sample_method": "greedy",
        }
        kwargs["worker_extension_cls"] = "bench_mtp_dspark.BenchWorker"
        if mode in ("hybrid", "paired"):
            extra["mtp1_dspark6"] = {}
            if mode == "paired":
                # Only the diagnostic phase needs a strict end-of-request boundary.
                kwargs["async_scheduling"] = False
    batch = 1 if mode in ("target", "paired") else cfg["batch"]
    engine = LLM(
        model=cfg["model"],
        trust_remote_code=True,
        tensor_parallel_size=cfg["tp"],
        data_parallel_size=1,
        max_num_seqs=batch,
        max_model_len=cfg["max_len"],
        max_num_batched_tokens=cfg["batched_tokens"],
        max_num_scheduled_tokens=budget,
        enable_chunked_prefill=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=cfg["memory"],
        additional_config=extra,
        speculative_config=spec,
        seed=cfg["seed"],
        **kwargs,
    )
    if mode != "target":
        snapshot = engine.collective_rpc("bench_verifier")
        if sorted(row[0] for row in snapshot) != list(range(cfg["tp"])) or any(
            row[1] != "AlignedGreedy" or None in row[2:] for row in snapshot
        ):
            raise RuntimeError(f"AlignedGreedy missing on workers: {snapshot}. Check the Ascend patch.")
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    actual = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
    print(f"{mode} effective schedule budget {actual}, expected {budget}, max_num_seqs={batch}", flush=True)
    if actual != budget:
        raise RuntimeError(f"{mode}: schedule budget {actual} != {budget}")
    params = SamplingParams(temperature=0, max_tokens=cfg["tokens"], ignore_eos=not cfg["respect_eos"])

    def generate(group):
        inputs = [{"prompt_token_ids": r["ids"]} for r in group]
        t = time.perf_counter()
        res = engine.generate(inputs, params, use_tqdm=False)
        elapsed = time.perf_counter() - t
        if len(res) != len(group) or any(list(o.prompt_token_ids) != r["ids"] for o, r in zip(res, group)):
            raise RuntimeError("Prompt IDs or order changed")
        outs = [list(o.outputs[0].token_ids) for o in res]
        if not cfg["respect_eos"] and any(len(x) != cfg["tokens"] for x in outs):
            raise RuntimeError("Generation truncated")
        return outs, elapsed

    manifest = read(out / "manifest.json")
    plan = phase_plan(cfg)
    repeats = plan[mode]
    samples = sum(d["selected"] for d in manifest)
    phase_before = 0
    overall_before = samples * sum(r for m, r in plan.items() if m != mode and (out / f"{m}.done.json").exists())
    for j, d in enumerate(manifest):
        data = out / f"input_{j}.jsonl"
        ref = out / f"target_{j}.jsonl"
        if mode in ("dspark", "hybrid"):
            import itertools

            generate(list(itertools.islice(rows(data), batch)))
        before = engine.collective_rpc("bench_verifier") if mode != "target" else None
        with (out / f"{mode}_{j}.jsonl").open("w") as f:
            for rep in range(repeats):
                show_progress(
                    mode,
                    d,
                    rep,
                    repeats,
                    0,
                    phase_before,
                    samples * repeats,
                    overall_before,
                    samples * sum(plan.values()),
                    console,
                )
                it = iter(rows(data))
                refs = iter(rows(ref)) if mode != "target" else None
                done = 0
                while done < d["selected"]:
                    group = [next(it) for _ in range(min(batch, d["selected"] - done))]
                    if mode == "paired":
                        key = f"{j}_{done}"
                        ranks = engine.collective_rpc("bench_trace_begin", args=(key,))
                        if sorted(ranks) != list(range(cfg["tp"])):
                            raise RuntimeError(f"Missing trace workers: {ranks}")
                    outputs, elapsed = generate(group)
                    if mode == "paired":
                        replies = engine.collective_rpc("bench_trace_end", args=(key,))
                        if sorted(r[0] for r in replies) != sorted(ranks) or any(r[1] != key for r in replies):
                            raise RuntimeError(f"Trace workers out of sync for {key}")
                        payload = next(r[2] for r in replies if r[0] == 0)
                    for i, ids in enumerate(outputs):
                        rec = {
                            "index": done + i,
                            "repeat": rep,
                            "tokens": len(ids),
                            "seconds": elapsed if i == 0 else 0,
                        }
                        if refs is None:
                            rec["output"] = ids
                        else:
                            refrow = next(refs)
                            truth = refrow["output"]
                            if refrow["index"] != rec["index"]:
                                raise ValueError("Reference order mismatch")
                            rec["exact"] = ids == truth
                            if not rec["exact"]:
                                pos = next(
                                    (z for z, (a, b) in enumerate(zip(ids, truth)) if a != b), min(len(ids), len(truth))
                                )
                                rec.update(first_diff=pos, target=truth[pos : pos + 1], actual=ids[pos : pos + 1])
                            elif mode == "paired":
                                try:
                                    events = [json.loads(line) for line in payload.splitlines() if line.strip()]
                                    rec["pair"] = paired(group[i]["ids"], truth, events)
                                except (ValueError, KeyError, TypeError, IndexError) as exc:
                                    evidence = out / f"bad_trace_{key}.json"
                                    dump(
                                        evidence,
                                        {
                                            "dataset": d["name"],
                                            "index": done,
                                            "prompt_len": len(group[i]["ids"]),
                                            "generated": ids,
                                            "trace_jsonl": payload,
                                            "error": str(exc),
                                        },
                                    )
                                    raise ValueError(f"{d['name']} index={done}: {exc}. See {evidence}") from exc
                        print(json.dumps(rec), file=f, flush=True)
                    done += len(group)
                    show_progress(
                        mode,
                        d,
                        rep,
                        repeats,
                        done,
                        phase_before,
                        samples * repeats,
                        overall_before,
                        samples * sum(plan.values()),
                        console,
                    )
        phase_before += repeats * d["selected"]
        if mode != "target":
            after = engine.collective_rpc("bench_verifier")
            dump(out / f"rpc_{mode}_{j}.json", {"before": before, "after": after})
            calls = check_rpc(before, after, cfg["tp"])
            print(f"{mode} {d['name']} RPC OK: {calls} calls/rank, fallback=0", flush=True)
    dump(out / f"{mode}.done.json", {"ok": True, "schedule": plan_config})


def summarize(out, cfg):
    result = []
    for j, d in enumerate(read(out / "manifest.json")):
        s = {"dataset": d["name"], "prompts": d["selected"], "skipped_long": d["skipped_long"]}
        timings = []
        for mode in ("dspark", "hybrid"):
            rec = list(rows(out / f"{mode}_{j}.jsonl"))
            seconds = sum(r["seconds"] for r in rec)
            durations = {}
            for r in rec:
                if r["seconds"] > 0:
                    durations[r["index"]] = durations.get(r["index"], 0) + r["seconds"]
            timings.append(durations)
            if len(rec) != d["selected"] * cfg["repeat"]:
                raise ValueError("Incomplete timing run")
            s[mode + "_mismatch"] = sum(not r["exact"] for r in rec)
            s[mode + "_tok_s"] = sum(r["tokens"] for r in rec) / seconds
            s[mode + "_ms_per_request"] = 1000 * seconds / len(rec)
            if cfg["batch"] == 1:
                s[mode + "_p50_ms"] = statistics.median(r["seconds"] * 1000 for r in rec)
        s["throughput_gain_pct"] = 100 * (s["hybrid_tok_s"] / s["dspark_tok_s"] - 1)
        s["timing_outputs_match"] = not (s["dspark_mismatch"] or s["hybrid_mismatch"])
        s["gain_ci_low_pct"] = s["gain_ci_high_pct"] = None
        if s["timing_outputs_match"] and len(timings[0]) >= 10:
            # Paired bootstrap over prompt groups, keeping repeats together.
            rng = random.Random(cfg["seed"])
            keys = list(timings[0])
            gains = []
            for _ in range(1000):
                sample = rng.choices(keys, k=len(keys))
                a, b = (sum(times[i] for i in sample) for times in timings)
                gains.append(100 * (a / b - 1))
            gains.sort()
            s["gain_ci_low_pct"], s["gain_ci_high_pct"] = gains[24], gains[974]
        if not cfg["speed_only"]:
            rec = list(rows(out / f"paired_{j}.jsonl"))
            if len(rec) != d["selected"]:
                raise ValueError("Incomplete paired run")
            s["paired_mismatch"] = sum(not r["exact"] for r in rec)
            pairs = [r["pair"] for r in rec if r.get("pair", {}).get("anchors")]
            s["scored_prompts"] = len(pairs)
            for key in ("anchors", "same_first", "rescued", "regressed", "both_right", "both_wrong"):
                s[key] = sum(r[key] for r in pairs)
            n = s["anchors"]
            for m, mode in enumerate(("dspark", "hybrid")):
                h = [sum(r["hist"][m][i] for r in pairs) for i in range(7)]
                s[mode + "_AL"] = 1 + sum(h) / n if n else None
                for i, v in enumerate(h):
                    s[f"{mode}_pos{i}"] = v / n if n else None
            s["delta_AL"] = s["hybrid_AL"] - s["dspark_AL"] if n else None
            s["pos0_gain_pp"] = 100 * (s["hybrid_pos0"] - s["dspark_pos0"]) if n else None
            s["same_first_rate"] = s["same_first"] / n if n else None
        s["status"] = (
            "OK" if s["timing_outputs_match"] and not s.get("paired_mismatch") and s.get("anchors", 1) else "CHECK"
        )
        result.append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)
    dump(out / "summary.json", result)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    if any(r["status"] != "OK" for r in result):
        raise SystemExit("CHECK: output mismatch or no complete anchors. See per-prompt JSONL. Do not claim speedup.")


def source_paths():
    # Resolve packages independently, including editable/symlinked source trees.
    override = os.environ.get("DSPARK_REPO_ROOT")
    roots = (
        [Path(override).resolve()]
        if override
        else [
            Path.cwd(),
            *Path(__file__).absolute().parents,
            *Path(__file__).resolve().parents,
        ]
    )
    paths = []
    for package, checkout in (("vllm", "vllm"), ("vllm_ascend", "vllm-ascend")):
        candidates = [base for root in roots for base in (root / checkout, root)]
        if not override:
            candidates.extend(Path(x) for x in sys.path if x)
        base = next(
            (base for base in candidates if (base / package / "__init__.py").is_file()),
            None,
        )
        if base is None:
            raise ValueError(
                f"Cannot locate {package} in {roots[0]} or script/import paths. "
                "Set DSPARK_REPO_ROOT to the directory containing vllm and vllm-ascend."
            )
        print(f"[source] {package}: {(base / package).resolve()}", flush=True)
        paths.append(str(base.resolve()))
    v2 = Path(paths[1]) / "vllm_ascend/worker/v2"
    aligned = v2 / "spec_decode/dspark_aligned.py"
    runner = v2 / "model_runner.py"
    if not runner.is_file():
        raise ValueError(f"Missing Ascend V2 runner: {runner}. Check DSPARK_REPO_ROOT.")
    code = runner.read_text(encoding="utf-8")
    if (
        "import install_aligned_greedy" in code
        and "spec_decode.dspark_aligned" in code
        and not aligned.is_file()
    ):
        raise ValueError(
            f"Ascend runner imports missing file: {aligned}. Restore it from the matching patch."
        )
    if not aligned.is_file():
        print(
            f"[source] No standalone {aligned}. Will require AlignedGreedy via worker RPC.",
            flush=True,
        )
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model")
    ap.add_argument("--draft")
    ap.add_argument(
        "--data", action="append", default=[], help="NAME=FILE or NAME=DIR, repeatable"
    )
    ap.add_argument(
        "--format",
        action="append",
        default=[],
        help="NAME=raw:prompt or NAME=chat:question",
    )
    ap.add_argument("--limit", type=int, default=0, help="per dataset, 0=all")
    ap.add_argument(
        "--thinking", choices=["default", "true", "false"], default="default"
    )
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--batched-tokens", type=int, default=4096)
    ap.add_argument("--memory", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tp", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1, help="timed batch size only")
    ap.add_argument("--extra", type=json.loads, default={})
    ap.add_argument(
        "--speed-only", action="store_true", help="skip the fixed-anchor trace"
    )
    ap.add_argument("--respect-eos", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="reuse saved configuration and completed phases",
    )
    ap.add_argument("--phase", choices=MODES, help=argparse.SUPPRESS)
    ap.add_argument("--progress-fd", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    out = args.out.resolve()
    if args.phase:
        if args.progress_fd is None:
            run_phase(out, args.phase)
        else:
            os.set_inheritable(args.progress_fd, False)
            with os.fdopen(args.progress_fd, "w", encoding="utf-8") as console:
                run_phase(out, args.phase, console)
        return
    try:
        sources = source_paths()
    except ValueError as exc:
        ap.error(str(exc))
    if args.resume:
        if not (out / "config.json").is_file():
            ap.error("Missing config.json. Set OUT to an existing aligned run directory.")
        cfg = read(out / "config.json")
        try:
            validate_resume(out, cfg)
        except ValueError as exc:
            ap.error(str(exc))
        if not (out / "manifest.json").exists():
            ap.error("Preparation incomplete. Use a new --out.")
    else:
        if not args.model or not args.draft or not args.data:
            ap.error("Supply --model --draft --data")
        if (
            min(args.tp, args.batch, args.repeat) < 1
            or args.limit < 0
            or args.tokens < 8
            or args.max_len <= args.tokens + 7
            or args.batched_tokens < args.batch
            or not 0 < args.memory < 1
        ):
            ap.error("Invalid batch/length/limit/memory")
        if "mtp1_dspark6" in args.extra:
            ap.error("Do not set mtp1_dspark6 in shared options")
        raw = read(Path(args.draft) / "config.json")
        if (
            raw.get("block_size") != 7
            or raw.get("sample_from_anchor") is not True
            or raw.get("markov_head_type", "vanilla") != "vanilla"
        ):
            ap.error("Expected anchor-first B7 vanilla Markov checkpoint")
        formats = dict(x.split("=", 1) for x in args.format)
        datasets = []
        for item in args.data:
            name, path = item.split("=", 1)
            if not name or name in [d["name"] for d in datasets]:
                ap.error("Duplicate or empty dataset name")
            fmt = formats.pop(name, "auto")
            if fmt != "auto" and not fmt.startswith(("raw:", "chat:")):
                ap.error("Use raw:field or chat:field")
            datasets.append({"name": name, "path": str(Path(path).resolve()), "format": fmt, "limit": args.limit})
        if formats:
            ap.error(f"Unmatched --format names: {list(formats)}")
        cfg = {
            k: v
            for k, v in vars(args).items()
            if k not in ("out", "phase", "progress_fd", "resume", "prepare_only", "data", "format")
        }
        cfg.update(datasets=datasets, model=str(Path(args.model).resolve()), draft=str(Path(args.draft).resolve()))
        cfg["block_size"] = raw["block_size"]
        cfg["aligned_schedule"] = schedule_plan(cfg)
        out.mkdir(parents=True, exist_ok=False)
        dump(out / "config.json", cfg)
        prepare(cfg, out)
    if args.prepare_only:
        return
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", PYTHONUNBUFFERED="1")
    if "," in env.get("LOCAL_RANK", ""):
        env.pop("LOCAL_RANK")
    script = Path(__file__).resolve()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [*sources, str(script.parent), env.get("PYTHONPATH")])
    )
    for mode in phase_plan(cfg):
        if (out / f"{mode}.done.json").exists():
            print(f"Skipping completed phase: {mode}", flush=True)
            continue
        print("Starting", mode, "log:", out / f"{mode}.log", flush=True)
        with (out / f"{mode}.log").open("w") as f, os.fdopen(os.dup(sys.stdout.fileno()), "w") as progress:
            fd = progress.fileno()
            code = subprocess.call(
                [sys.executable, str(script), "--out", str(out), "--phase", mode, "--progress-fd", str(fd)],
                pass_fds=(fd,),
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if code:
            raise SystemExit(f"{mode} failed. See {out}/{mode}.log and resume with --resume --out {out}")
    summarize(out, cfg)


if __name__ == "__main__":
    main()
