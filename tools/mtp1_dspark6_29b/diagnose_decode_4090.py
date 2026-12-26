"""Replay selected B7 bench_mtp_dspark mismatches in two separate V2 engines."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2))


def diff(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)) if len(x) != len(y) else None)


class TraceWorker:
    def start_verify_trace(self):
        r = self.model_runner
        orig = r.sample
        apply = r.sampler.apply_sampling_params
        self._saved_diag = (orig, apply)
        self._records = []
        self._scores = []
        self._vinit = (
            getattr(r.rejection_sampler, "aligned_calls", 0),
            getattr(r.rejection_sampler, "fallback_calls", 0),
        )

        def record(logits, *args, **kwargs):
            raw = logits.float().topk(2, dim=-1)
            result = apply(logits, *args, **kwargs)
            proc = result.float().topk(2, dim=-1)
            self._scores.append((raw, proc))
            return result

        def trace(hidden_states, input_batch, grammar_output=None):
            b = input_batch
            ids = b.input_ids[b.logits_indices].clone()
            pos = b.positions[b.logits_indices].clone()
            result = orig(hidden_states, b, grammar_output)
            out = result[0]
            if len(self._scores) != 1 or b.num_reqs != 1:
                raise RuntimeError("Expected single request V2 sampler with one apply_sampling_params call")
            self._records.append((ids, pos, out.sampled_token_ids.clone(), out.num_sampled.clone(), self._scores.pop()))
            return result

        r.sample = trace
        r.sampler.apply_sampling_params = record
        return self.rank

    def finish_verify_trace(self):
        r = self.model_runner
        r.sample, r.sampler.apply_sampling_params = self._saved_diag
        rec = []
        for ids, pos, out, n, scores in self._records:
            count = int(n[0].item())
            if not count:
                continue
            row = {"ids": ids.tolist(), "pos": pos.tolist(), "out": out[0, :count].tolist()}
            for name, (values, indices) in zip(("raw", "proc"), scores):
                row[name] = [{"top": t, "values": v, "gap": v[0] - v[1]} for t, v in zip(indices.tolist(), values.tolist())]
            rec.append(row)
        self._records = []
        v = r.rejection_sampler
        return {
            "rank": self.rank,
            "rows": rec,
            "verifier": type(v).__name__,
            "calls": getattr(v, "aligned_calls", 0) - self._vinit[0],
            "fallback": getattr(v, "fallback_calls", 0) - self._vinit[1],
        }


def audit(prompt, generated, records):
    emitted = []
    details = []
    issues = []
    for j, r in enumerate(records):
        start = len(emitted)
        if start >= len(generated):
            break
        ids, pos, out = r["ids"], r["pos"], r["out"]
        if not ids or not out or len(out) > len(ids) or len(ids) != len(r["proc"]):
            raise ValueError("Invalid packed trace")
        if pos != list(range(len(prompt) + start - 1, len(prompt) + start - 1 + len(ids))) or ids[0] != (
            emitted[-1] if emitted else prompt[-1]
        ):
            issues.append([j, "anchor_or_position"])
        if out[:-1] != ids[1 : len(out)]:
            issues.append([j, "accepted_prefix"])
        for k, t in enumerate(out):
            if start + k >= len(generated):
                break
            s = r["proc"][k]
            if s["gap"] > 0 and t != s["top"][0]:
                issues.append([j, "non_argmax", k])
            if k == len(out) - 1 and k + 1 < len(ids) and t == ids[k + 1]:
                issues.append([j, "stopped_on_match", k])
            details.append(
                {
                    "round": j,
                    "offset": k,
                    "input_position": pos[k],
                    "draft": ids[k + 1] if k + 1 < len(ids) else None,
                    "emitted": t,
                    "raw": r["raw"][k],
                    "processed": s,
                }
            )
        emitted.extend(out)
    bad = diff(emitted[: len(generated)], generated)
    if bad is not None:
        issues.append([bad, "writeback_or_trace"])
    return details, issues


def replay_budget(cfg):
    plan = cfg.get("aligned_schedule", {})
    expected = cfg["batched_tokens"] - 6
    if (cfg["batch"] != 1 or plan.get("block_size") != 7 or
            plan.get("max_num_scheduled_tokens") != expected or expected < 1):
        raise ValueError("Requires an aligned B7 BATCH=1 result directory with saved schedule")
    return expected


def engine_run(folder, mode):
    import vllm
    from vllm import LLM, SamplingParams

    if not Path(vllm.__file__).resolve().is_relative_to(Path.cwd() / "vllm"):
        raise RuntimeError(vllm.__file__)
    cfg = read(folder / "config.json")
    extra = dict(cfg["extra"])
    extra.pop("mtp1_dspark6", None)
    extra["dspark_aligned_greedy"] = True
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
    engine = LLM(
        model=cfg["model"],
        trust_remote_code=True,
        tensor_parallel_size=cfg["tp"],
        data_parallel_size=1,
        max_num_seqs=1,
        max_model_len=cfg["max_len"],
        max_num_batched_tokens=cfg["batched_tokens"],
        max_num_scheduled_tokens=replay_budget(cfg),
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        gpu_memory_utilization=cfg["memory"],
        additional_config=extra,
        seed=cfg["seed"],
        speculative_config=spec,
        worker_extension_cls="diagnose_decode_4090.TraceWorker",
        **({"async_scheduling": False} if cfg["sync"] else {}),
    )
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budget = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
    if budget != replay_budget(cfg):
        raise RuntimeError(f"Unexpected schedule budget: {budget}")
    print(mode, "effective schedule budget", budget, flush=True)
    for i in cfg["selected"]:
        prompt = read(folder / f"case_{i}.json")["ids"]
        params = SamplingParams(temperature=0, max_tokens=cfg["tokens"], ignore_eos=not cfg["respect_eos"])
        engine.collective_rpc("start_verify_trace")
        result = engine.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0]
        gen = list(result.outputs[0].token_ids)
        if list(result.prompt_token_ids) != prompt or not gen:
            raise ValueError("Prompt mismatch or empty generation")
        traces = sorted(engine.collective_rpc("finish_verify_trace"), key=lambda r: r["rank"])
        save(folder / f"{mode}_{i}_trace.json", traces)
        if [r["rank"] for r in traces] != list(range(cfg["tp"])):
            raise ValueError("Missing TP worker")
        if mode == "dspark" and (
            any(t["verifier"] != "AlignedGreedy" or t["fallback"] for t in traces)
            or len({t["calls"] for t in traces}) != 1
            or (len(gen) > 1 and not traces[0]["calls"])
        ):
            raise ValueError("AlignedGreedy inactive, fallback or TP call mismatch")
        first = traces[0]["rows"]
        mismatched_ranks = [t["rank"] for t in traces if t["rows"] != first]
        details, issues = audit(prompt, gen, first)
        save(folder / f"{mode}_{i}.json", {"gen": gen, "details": details, "issues": issues, "rank_diff": mismatched_ranks})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--dataset", type=int, default=0)
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--tokens", type=int)
    p.add_argument("--sync", action="store_true")
    p.add_argument("--phase", choices=["target", "dspark"], help=argparse.SUPPRESS)
    a = p.parse_args()
    root = a.root.resolve()
    if a.phase:
        return engine_run(root, a.phase)
    j = a.dataset
    cfg = read(root / "config.json")
    replay_budget(cfg)
    if cfg["batch"] != 1:
        p.error("Requires BATCH=1")
    old = {r["index"]: r for r in rows(root / f"dspark_{j}.jsonl") if r.get("repeat", 0) == 0}
    bad = sorted((r["first_diff"], i) for i, r in old.items() if not r["exact"])
    selected = a.indices or [i for pos, i in bad if pos == 0][:2] + [i for pos, i in bad if 0 < pos <= 32][:2]
    if not selected:
        selected = [i for _, i in bad[:2]]
    if not selected or not set(selected) <= old.keys():
        p.error("No cases or invalid indices")
    if a.tokens is not None:
        if not 8 <= a.tokens <= cfg["tokens"]:
            p.error("Invalid replay length")
        cfg["tokens"] = a.tokens
    dst = Path(tempfile.mkdtemp(prefix="diagnose_", dir=root))
    print("Results", dst, "indices", selected, flush=True)
    cfg.update(selected=selected, sync=a.sync)
    save(dst / "config.json", cfg)
    refs = {r["index"]: r["output"] for r in rows(root / f"target_{j}.jsonl") if r["index"] in selected}
    for i, r in enumerate(rows(root / f"input_{j}.jsonl")):
        if i in selected:
            save(dst / f"case_{i}.json", r)
        if i >= max(selected):
            break
    path = Path(__file__).resolve()
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path.cwd() / x) for x in ("vllm", "vllm-ascend")] + [str(path.parent), env.get("PYTHONPATH", "")]
    )
    if "," in env.get("LOCAL_RANK", ""):
        env.pop("LOCAL_RANK")
    for m in ("target", "dspark"):
        print("Running", m, flush=True)
        with (dst / f"{m}.log").open("w") as f:
            subprocess.run(
                [sys.executable, str(path), str(dst), "--phase", m],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
    report = []
    for i in selected:
        x, y = [read(dst / f"{m}_{i}.json") for m in ("target", "dspark")]
        k = diff(x["gen"], y["gen"])
        orig = old[i]
        rec = {
            "index": i,
            "schedule_budget": replay_budget(cfg),
            "original_diff": orig.get("first_diff"),
            "replay_diff": k,
            "target_vs_saved": diff(x["gen"], refs[i][: cfg["tokens"]]),
        }
        for name, r in (("target", x), ("dspark", y)):
            rec[name] = {
                "issues": r["issues"][:5],
                "rank_diff": r["rank_diff"],
                "at_diff": r["details"][k] if k is not None and k < len(r["details"]) else None,
            }
        rec["reproduced"] = (
            k is not None
            and k == orig.get("first_diff")
            and rec["target_vs_saved"] is None
            and y["gen"][k : k + 1] == orig["actual"]
        )
        report.append(rec)
    save(dst / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
