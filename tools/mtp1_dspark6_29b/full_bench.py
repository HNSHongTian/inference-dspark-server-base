#!/usr/bin/env python3
"""Ascend V2 DSpark7 vs MTP1+DSpark6. Run from the patched repository root."""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

B7 = 7
MODES = ("target", "dspark", "hybrid", "paired", "tree")


def comparison(cfg):
    return ("hybrid", "tree") if cfg.get("enable_tree_mtp_dspark") else ("dspark", "hybrid")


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
                data = (
                    list(data.values())
                    if all(isinstance(x, dict) for x in data.values())
                    else [data]
                )
        yield from data
    else:
        raise ValueError(f"Expected .jsonl, .json or .parquet: {path}")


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

    def bench_tree_calls(self):
        return self.rank, getattr(self.model_runner.speculator, "tree_calls", 0)

    def bench_verifier(self):
        s = self.model_runner.rejection_sampler
        return [
            self.rank,
            type(s).__name__,
            getattr(s, "aligned_calls", None),
            getattr(s, "fallback_calls", None),
        ]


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
            raise RuntimeError(
                f"Aligned greedy inactive or fallback: {a} -> {b}. Install the RPC counter patch."
            )
        counts.append(b[2] - a[2])
    if len(set(counts)) != 1:
        raise RuntimeError(f"TP verifier calls differ: {counts}")
    return counts[0]


def paired(ids, generated, trace):
    # Score only complete K=7 windows along the hybrid trajectory.
    start = len(ids)
    cursor = 0
    hist = [[0] * 7 for _ in range(2)]
    stats = {
        "anchors": 0,
        "same_first": 0,
        "rescued": 0,
        "regressed": 0,
        "both_right": 0,
        "both_wrong": 0,
    }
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
        **({"target": 1} if cfg["reference_mode"] == "fresh" else {}),
        **{mode: cfg["repeat"] for mode in comparison(cfg)},
        **({} if cfg["speed_only"] else {"paired": 1}),
    }


def show_progress(
    mode,
    dataset,
    rep,
    repeats,
    done,
    phase_before,
    total,
    overall_before,
    overall_total,
    console,
):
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
            print(
                "\r\033[K" + line,
                end="\n" if done == n else "",
                file=console,
                flush=True,
            )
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
        "version": "full-al-v1",
        "max_num_scheduled_tokens": budget,
        "block_size": k,
        "batch": cfg["batch"],
        "batched_tokens": cfg["batched_tokens"],
    }


def validate_resume(out, cfg):
    plan = schedule_plan(cfg)
    if cfg.get("aligned_schedule") != plan:
        raise ValueError(
            "Old or changed schedule. Use full_bench.py with a fresh output directory."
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
        kwargs["worker_extension_cls"] = "full_bench.BenchWorker"
        if mode in ("hybrid", "paired", "tree"):
            extra["mtp1_dspark6"] = {}
            if mode == "tree":
                kwargs["enable_tree_mtp_dspark"] = True
            if mode == "paired":
                # Only the diagnostic phase needs a strict end-of-request boundary.
                kwargs["async_scheduling"] = False
    batch = 1 if mode in ("target", "paired") else cfg["batch"]
    engine = LLM(
        disable_log_stats=False,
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
            raise RuntimeError(
                f"AlignedGreedy missing on workers: {snapshot}. Check the Ascend patch."
            )
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    actual = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
    print(
        f"{mode} effective schedule budget {actual}, expected {budget}, max_num_seqs={batch}",
        flush=True,
    )
    if actual != budget:
        raise RuntimeError(f"{mode}: schedule budget {actual} != {budget}")
    params = SamplingParams(
        temperature=0, max_tokens=cfg["tokens"], ignore_eos=not cfg["respect_eos"]
    )

    def generate(group):
        inputs = [{"prompt_token_ids": r["ids"]} for r in group]
        t = time.perf_counter()
        res = engine.generate(inputs, params, use_tqdm=False)
        elapsed = time.perf_counter() - t
        if len(res) != len(group) or any(
            list(o.prompt_token_ids) != r["ids"] for o, r in zip(res, group)
        ):
            raise RuntimeError("Prompt IDs or order changed")
        outs = [list(o.outputs[0].token_ids) for o in res]
        for row, result, ids in zip(group, res, outs):
            if not cfg["respect_eos"] and len(ids) != cfg["tokens"]:
                sample = result.outputs[0]
                detail = {
                    "mode": mode, "source": row.get("file"), "record": row.get("record"),
                    "prompt_tokens": len(row["ids"]), "expected_tokens": cfg["tokens"],
                    "actual_tokens": len(ids), "max_len": cfg["max_len"],
                    "remaining_context": cfg["max_len"] - len(row["ids"]),
                    "finish_reason": getattr(sample, "finish_reason", None),
                    "stop_reason": getattr(sample, "stop_reason", None),
                }
                dump(out / f"generation_error_{mode}.json", detail)
                raise RuntimeError(f"Generation length mismatch: {detail}")
        return outs, elapsed

    manifest = read(out / "manifest.json")
    plan = phase_plan(cfg)
    repeats = plan[mode]
    samples = sum(d["selected"] for d in manifest)
    phase_before = 0
    overall_before = samples * sum(
        r for m, r in plan.items() if m != mode and (out / f"{m}.done.json").exists()
    )
    for j, d in enumerate(manifest):
        data = out / f"input_{j}.jsonl"
        ref = out / f"target_{j}.jsonl"
        if mode in comparison(cfg):
            import itertools

            generate(list(itertools.islice(rows(data), batch)))
        timed = mode in comparison(cfg)
        if timed:
            baseline = snapshot_metrics(engine)
        if mode == "tree":
            tree_before = dict(engine.collective_rpc("bench_tree_calls"))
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
                refs = (
                    iter(rows(ref))
                    if mode != "target" and cfg["reference_mode"] != "none"
                    else None
                )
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
                        if sorted(r[0] for r in replies) != sorted(ranks) or any(
                            r[1] != key for r in replies
                        ):
                            raise RuntimeError(f"Trace workers out of sync for {key}")
                        payload = next(r[2] for r in replies if r[0] == 0)
                    for i, ids in enumerate(outputs):
                        rec = {
                            "index": done + i,
                            "repeat": rep,
                            "tokens": len(ids),
                            "seconds": elapsed if i == 0 else 0,
                        }
                        rec["exact"] = None
                        rec["output"] = ids
                        if refs is not None:
                            refrow = next(refs)
                            truth = refrow["output"]
                            if refrow["index"] != rec["index"]:
                                raise ValueError("Reference order mismatch")
                            rec["exact"] = ids == truth
                            if not rec["exact"]:
                                pos = next(
                                    (
                                        z
                                        for z, (a, b) in enumerate(zip(ids, truth))
                                        if a != b
                                    ),
                                    min(len(ids), len(truth)),
                                )
                                rec.update(
                                    first_diff=pos,
                                    target=truth[pos : pos + 1],
                                    actual=ids[pos : pos + 1],
                                )
                        if mode == "paired":
                            try:
                                events = [
                                    json.loads(line)
                                    for line in payload.splitlines()
                                    if line.strip()
                                ]
                                rec["pair"] = paired(group[i]["ids"], ids, events)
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
                                raise ValueError(
                                    f"{d['name']} index={done}: {exc}. See {evidence}"
                                ) from exc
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
        if timed:
            final = snapshot_metrics(engine)
            delta = metric_delta(baseline, final)
            dump(
                out / f"counters_{mode}_{j}.json",
                {"before": baseline, "after": final, "delta": delta},
            )
            print(
                mode, "runtime AL", delta["AL"], "drafts", delta["drafts"], flush=True
            )
        phase_before += repeats * d["selected"]
        if mode != "target":
            after = engine.collective_rpc("bench_verifier")
            dump(out / f"rpc_{mode}_{j}.json", {"before": before, "after": after})
            calls = check_rpc(before, after, cfg["tp"])
            if mode == "tree":
                tree_after = dict(engine.collective_rpc("bench_tree_calls"))
                if any(tree_after[r] - tree_before[r] != calls for r in range(cfg["tp"])):
                    raise RuntimeError("Tree verification did not run on every rank and draft round")
                dump(out / f"tree_calls_{j}.json", {"before": tree_before, "after": tree_after})
            print(
                f"{mode} {d['name']} RPC OK: {calls} calls/rank, fallback=0", flush=True
            )
    dump(out / f"{mode}.done.json", {"ok": True, "schedule": plan_config})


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


def snapshot_metrics(engine):
    counts = {}
    for m in engine.get_metrics():
        name = m.name.removesuffix("_total")
        if not name.startswith("vllm:spec_decode_num_"):
            continue
        key = name.removeprefix("vllm:spec_decode_num_")
        if key in ("drafts", "draft_tokens", "accepted_tokens"):
            counts[key] = counts.get(key, 0) + int(m.value)
        elif key == "accepted_tokens_per_pos":
            vec = counts.setdefault("positions", [0] * 7)
            if hasattr(m, "values"):
                if len(m.values) != 7:
                    raise ValueError("Expected seven position counters")
                for i, n in enumerate(m.values):
                    vec[i] += int(n)
            else:
                vec[int(m.labels["position"])] += int(m.value)
    if not {"drafts", "draft_tokens", "accepted_tokens"} <= counts.keys():
        raise RuntimeError(
            f"Missing vLLM speculative counters: {counts}. Check log stats and get_metrics()."
        )
    return counts


def metric_delta(before, after):
    d = {
        key: after[key] - before[key]
        for key in ("drafts", "draft_tokens", "accepted_tokens")
    }
    n, t, a = d["drafts"], d["draft_tokens"], d["accepted_tokens"]
    if not (n > 0 and 0 < t <= 7 * n and 0 <= a <= t):
        raise ValueError(f"Invalid B7 runtime counters {d}")
    d.update(AL=1 + a / n, accept_rate=a / t)
    if "positions" in before and "positions" in after:
        h = [y - x for x, y in zip(before["positions"], after["positions"])]
        if (
            sum(h) != a
            or not all(0 <= v <= n for v in h)
            or h != sorted(h, reverse=True)
        ):
            raise ValueError(f"Inconsistent position counts {h} vs {d}")
        d.update({f"pos{i}": v / n for i, v in enumerate(h)})
    return d


def summarize(out, cfg):
    results = []
    for j, ds in enumerate(read(out / "manifest.json")):
        n = ds["selected"]
        s = {
            "dataset": ds["name"],
            "prompts": n,
            "reference": cfg["reference_mode"],
            "repeats": cfg["repeat"],
        }
        checked = cfg["reference_mode"] != "none"
        outputs = {}
        base, candidate = comparison(cfg)
        for mode in (base, candidate, "paired"):
            if mode == "paired" and cfg["speed_only"]:
                continue
            rec = list(rows(out / f"{mode}_{j}.jsonl"))
            reps = 1 if mode == "paired" else cfg["repeat"]
            if [(r["repeat"], r["index"]) for r in rec] != [
                (rep, i) for rep in range(reps) for i in range(n)
            ]:
                raise ValueError(f"{mode}: incomplete or duplicate results")
            outputs[mode] = [r["output"] for r in rec]
            s[mode + "_mismatch"] = (
                sum(r["exact"] is False for r in rec) if checked else None
            )
            if mode == "paired":
                pairs = [r["pair"] for r in rec if r["pair"]["anchors"]]
                s["paired_scored_prompts"] = len(pairs)
                for key in (
                    "anchors",
                    "same_first",
                    "rescued",
                    "regressed",
                    "both_right",
                    "both_wrong",
                ):
                    s["paired_" + key] = sum(r[key] for r in pairs)
                anchors = s["paired_anchors"]
                for m, name in enumerate(("dspark", "hybrid")):
                    h = [sum(r["hist"][m][i] for r in pairs) for i in range(7)]
                    s["paired_" + name + "_AL"] = (
                        1 + sum(h) / anchors if anchors else None
                    )
                    for i, v in enumerate(h):
                        s[f"paired_{name}_pos{i}"] = v / anchors if anchors else None
                s["paired_delta_AL"] = (
                    s["paired_hybrid_AL"] - s["paired_dspark_AL"] if anchors else None
                )
                s["paired_pos0_gain_pp"] = (
                    100 * (s["paired_hybrid_pos0"] - s["paired_dspark_pos0"])
                    if anchors
                    else None
                )
                continue
            wall = sorted(r["seconds"] * 1000 for r in rec)
            if min(wall) <= 0:
                raise ValueError("Expected BATCH=1 request timings")
            seconds = sum(wall) / 1000
            tokens = sum(r["tokens"] for r in rec)
            s.update(
                {
                    mode + "_requests": len(rec),
                    mode + "_tokens": tokens,
                    mode + "_tok_s": tokens / seconds,
                    mode + "_requests_s": len(rec) / seconds,
                    mode + "_ms_per_request": statistics.mean(wall),
                    mode + "_p50_ms": statistics.median(wall),
                    mode + "_p95_ms": wall[math.ceil(0.95 * len(wall)) - 1],
                    mode + "_p99_ms": wall[math.ceil(0.99 * len(wall)) - 1],
                }
            )
            counters = read(out / f"counters_{mode}_{j}.json")
            d = metric_delta(counters["before"], counters["after"])
            s.update({mode + "_" + k: v for k, v in d.items()})
        s[f"{base}_vs_{candidate}_mismatch"] = sum(
            a != b for a, b in zip(outputs[base], outputs[candidate])
        )
        if "paired" in outputs:
            s["paired_vs_hybrid_mismatch"] = sum(
                a != b for a, b in zip(outputs["paired"], outputs["hybrid"][:n])
            )
        s["delta_AL"] = s[f"{candidate}_AL"] - s[f"{base}_AL"]
        s["AL_gain_pct"] = 100 * s["delta_AL"] / s[f"{base}_AL"]
        s["pos0_gain_pp"] = (
            100 * (s[f"{candidate}_pos0"] - s[f"{base}_pos0"])
            if f"{candidate}_pos0" in s and f"{base}_pos0" in s
            else None
        )
        s["throughput_gain_pct"] = 100 * (s[f"{candidate}_tok_s"] / s[f"{base}_tok_s"] - 1)
        s["latency_reduction_pct"] = 100 * (
            1 - s[f"{candidate}_ms_per_request"] / s[f"{base}_ms_per_request"]
        )
        mismatch = any(v for k, v in s.items() if k.endswith("_mismatch"))
        s["status"] = "CHECK" if mismatch else ("OK" if checked else "UNVERIFIED")
        s["target_checked"] = checked
        results.append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)
    dump(out / "summary.json", results)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in results for k in r))
        )
        w.writeheader()
        w.writerows(results)
    print("Results:", out / "summary.json", flush=True)


def prepare_full(source, out, args):
    cfg = read(source / "config.json")
    if cfg["batch"] != 1 or cfg["tokens"] < 8 or cfg["repeat"] < 1:
        raise ValueError("Requires BATCH=1 and TOKENS>=8")
    raw = read(Path(cfg["draft"]) / "config.json")
    if (
        raw.get("block_size") != 7
        or raw.get("sample_from_anchor") is not True
        or raw.get("markov_head_type", "vanilla") != "vanilla"
    ):
        raise ValueError("Expected anchor-first B7 vanilla Markov")
    manifest = read(source / "manifest.json")
    plan = schedule_plan(cfg)
    if args.reference == "saved":
        expected = {**plan, "version": 1}
        if cfg.get("aligned_schedule") != expected or read(
            source / "target.done.json"
        ) != {"ok": True, "schedule": expected}:
            raise ValueError(
                "Source needs a completed aligned Target. Use --skip-target or --fresh-target."
            )
    cfg.update(
        aligned_schedule=plan,
        reference_mode=args.reference,
        full_source=str(source),
        speed_only=args.runtime_only or getattr(args, "enable_tree_mtp_dspark", False),
        enable_tree_mtp_dspark=getattr(args, "enable_tree_mtp_dspark", False),
    )
    out.mkdir(parents=True, exist_ok=False)
    for j, d in enumerate(manifest):
        src = source / f"input_{j}.jsonl"
        n = d["selected"]
        if n < 1 or sum(1 for _ in rows(src)) != n:
            raise ValueError("Input count differs from manifest")
        shutil.copyfile(src, out / src.name)
        if args.reference == "saved":
            ref = source / f"target_{j}.jsonl"
            if [r["index"] for r in rows(ref) if r["output"]] != list(range(n)):
                raise ValueError("Target reference is incomplete")
            shutil.copyfile(ref, out / ref.name)
    dump(out / "manifest.json", manifest)
    dump(out / "config.json", cfg)
    return cfg


def main():
    p = argparse.ArgumentParser(
        description="All-prompt runtime AL, throughput and latency for aligned Xing4 B7"
    )
    p.add_argument(
        "source",
        type=Path,
        help="Existing BATCH=1 bench folder containing input_N.jsonl",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--enable-tree-mtp-dspark", action="store_true",
                   help="Compare linear MTP+DSpark against tree MTP+DSpark. Runtime metrics only.")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--skip-target", dest="reference", action="store_const", const="none"
    )
    group.add_argument(
        "--fresh-target", dest="reference", action="store_const", const="fresh"
    )
    p.set_defaults(reference="saved")
    p.add_argument(
        "--runtime-only", action="store_true", help="Skip fixed-anchor replay"
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Use saved options and resume at first unfinished phase",
    )
    p.add_argument("--phase", choices=MODES, help=argparse.SUPPRESS)
    p.add_argument("--progress-fd", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    out = args.out.resolve()
    source = args.source.resolve()
    if args.phase:
        os.set_inheritable(args.progress_fd, False)
        with os.fdopen(args.progress_fd, "w", encoding="utf-8") as console:
            run_phase(out, args.phase, console)
        return
    if args.resume:
        cfg = read(out / "config.json")
        if args.enable_tree_mtp_dspark and not cfg.get("enable_tree_mtp_dspark"):
            p.error("Cannot resume a linear-only run as tree")
        if cfg.get("full_source") != str(source):
            p.error("Resume source mismatch")
        validate_resume(out, cfg)
    else:
        cfg = prepare_full(source, out, args)
    print(
        "Results:",
        out,
        "schedule:",
        cfg["aligned_schedule"],
        "target:",
        cfg["reference_mode"],
        "phases:",
        list(phase_plan(cfg)),
        flush=True,
    )
    sources = source_paths()
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", PYTHONUNBUFFERED="1")
    if "," in env.get("LOCAL_RANK", ""):
        env.pop("LOCAL_RANK")
    script = Path(__file__).resolve()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [*sources, str(script.parent), env.get("PYTHONPATH")])
    )
    for mode in phase_plan(cfg):
        if (out / f"{mode}.done.json").exists():
            continue
        log = out / f"{mode}.log"
        print("Running", mode, log, flush=True)
        with (
            log.open("w") as f,
            os.fdopen(os.dup(sys.stdout.fileno()), "w") as progress,
        ):
            fd = progress.fileno()
            rc = subprocess.call(
                [
                    sys.executable,
                    str(script),
                    str(source),
                    "--out",
                    str(out),
                    "--phase",
                    mode,
                    "--progress-fd",
                    str(fd),
                ],
                pass_fds=(fd,),
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if rc:
            raise SystemExit(
                f"{mode} failed. See {log}. Resume with --resume --out {out}"
            )
    summarize(out, cfg)


if __name__ == "__main__":
    main()
