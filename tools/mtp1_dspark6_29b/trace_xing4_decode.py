"""Trace the first decode anchor in independent Xing4 target and B7 runs."""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


class Capture:
    def __init__(self, runner, position, mode, rank):
        self.runner = runner
        self.position = position
        self.mode, self.rank = mode, rank
        self.last_id = None
        self.proposal = None
        self.query = None
        self.pending = False
        self.prefill_logits = None
        self.is_prefill_end = False
        self.row = self.layer = None
        self.data = {}
        self.handles = []
        self.restore = []
        self.chunks = []
        self.warnings = []
        self.done = False

    def patch(self, obj, name, fn):
        self.restore.append((obj, name, name in vars(obj), getattr(obj, name)))
        setattr(obj, name, fn)

    def close(self):
        for handle in self.handles:
            handle.remove()
        for obj, name, owned, orig in reversed(self.restore):
            if owned:
                setattr(obj, name, orig)
            else:
                delattr(obj, name)
        self.handles.clear()
        self.restore.clear()

    def begin(self, module, args, kwargs):
        self.row = None
        self.is_prefill_end = False
        if self.done:
            return
        pos = kwargs.get("positions", args[1] if len(args) > 1 else None)
        ids = kwargs.get("input_ids", args[0] if args else None)
        if pos is None or ids is None or pos.ndim != 1:
            raise RuntimeError("Expected token IDs and 1D positions")
        positions = pos.detach().cpu().tolist()
        self.n = len(positions)
        if not self.pending:
            start = sum(c[2] for c in self.chunks)
            n = min(self.n, self.position - start)
            if n <= 0 or positions[:n] != list(range(start, start + n)):
                raise RuntimeError(
                    f"Unexpected prefill layout: {start=} {n=} {positions[:8]}"
                )
            self.chunks.append([start, start + n - 1, n, self.n])
            self.pending = self.is_prefill_end = start + n == self.position
            return
        q = 1 if self.mode == "target" else 8
        if positions[:q] != list(range(self.position, self.position + q)):
            raise RuntimeError(
                f"Expected Q={q} at {self.position}, got {positions[:8]}"
            )
        self.query = ids[:q].tolist()
        self.last_id = self.query[0]
        self.done = True
        self.row = 0
        print(
            f"[decode] rank={self.rank} mode={self.mode} Q={q} padded={self.n} pos={self.position} ids={self.query}",
            flush=True,
        )

    def wrap_proposal(self):
        proposer = self.runner.speculator
        original = proposer.propose

        def propose(*a, **kw):
            result = original(*a, **kw)
            if not self.is_prefill_end or self.proposal is not None:
                return result
            if tuple(result.shape) != (1, 7):
                raise RuntimeError(f"Expected B7 proposal, got {result.shape}")
            self.proposal = result[0].tolist()
            if self.mode != "changed":
                return result
            # Change only the seven candidates returned to the scheduler.
            # The anchor and the drafter's own tensors are untouched.
            altered = result.clone()
            altered[0] = (result[0].long() + 1) % self.vocab
            return altered

        self.patch(proposer, "propose", propose)

    def put(self, key, value):
        if self.rank != 0 or self.row is None:
            return
        if isinstance(value, (tuple, list)):
            value = value[0]
        if value is None or value.ndim < 2 or value.shape[0] != self.n:
            self.warnings.append(key + ": unavailable or sharded token axis")
            return
        if key in self.data:
            self.warnings.append(key + ": multiple calls, keeping first")
            return
        self.data[key] = value[self.row].detach().clone().reshape(-1)

    def output(self, module, key):
        def hook(mod, args, result):
            self.put(key, result)

        self.handles.append(module.register_forward_hook(hook))

    def before(self, module, key):
        def hook(mod, args, kwargs):
            if self.row is not None:
                self.put(key, kwargs.get("hidden_states", args[0] if args else None))

        self.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))

    def mlp_hooks(self, mlp, prefix):
        def start(mod, args):
            self.layer = prefix

        def end(mod, args, result):
            self.put(prefix + "mlp_out", result)
            self.layer = None

        self.handles.extend(
            [mlp.register_forward_pre_hook(start), mlp.register_forward_hook(end)]
        )
        if hasattr(mlp, "gate"):
            self.output(mlp.gate, prefix + "gate")

    def install(self):
        r = self.runner
        m = r.get_model().model
        # @support_torch_compile calls self.forward directly in eager mode,
        # bypassing nn.Module._call_impl and its pre-hooks.
        original_forward = m.forward
        self.model_class = type(m).__name__

        def traced_forward(*args, **kwargs):
            self.begin(m, args, kwargs)
            return original_forward(*args, **kwargs)

        self.patch(m, "forward", traced_forward)
        print(
            f"[decode-v1] wrapping {self.model_class}.forward position={self.position}",
            flush=True,
        )
        self.vocab = int(m.config.vocab_size)
        if self.mode != "target":
            self.wrap_proposal()
        self.output(m.embed_tokens, "embedding")
        self.k = int(m.config.num_experts_per_tok)
        self.expected = []
        for i, layer in enumerate(m.layers):
            key = f"L{i:02d}."
            self.before(layer.attn_hc, key + "layer_in")
            self.output(layer.attn_hc, key + "attn_hc_aggregate")
            self.before(layer.self_attn, key + "attn_in")
            self.output(layer.self_attn, key + "attn_out")
            self.before(layer.ffn_hc, key + "post_attn_mhc")
            self.output(layer.ffn_hc, key + "ffn_hc_aggregate")
            self.output(layer.post_attention_layernorm, key + "mlp_in")
            self.mlp_hooks(layer.mlp, key)
            if hasattr(layer.mlp, "gate"):
                self.expected.append(key + "experts")
            self.output(layer, key + "layer_out")
        self.before(m.norm, "norm_in")
        self.output(m.norm, "norm_out")
        try:
            from vllm_ascend.ops.fused_moe import fused_moe

            orig = fused_moe.select_experts
        except (ImportError, AttributeError):
            self.warnings.append("Ascend select_experts unavailable")
        else:

            def select(*a, **kw):
                weights, ids = orig(*a, **kw)
                if self.layer and self.row is not None:
                    self.put(self.layer + "experts", ids[:, : self.k])
                    self.put(self.layer + "route_weights", weights[:, : self.k])
                return weights, ids

            self.patch(fused_moe, "select_experts", select)
        sample = r.sample
        apply = r.sampler.apply_sampling_params
        self.logit_row = None

        def record(logits, *args, **kwargs):
            if self.is_prefill_end and self.rank == 0:
                if logits.shape[0] != 1:
                    raise RuntimeError("Unexpected final prefill logits layout")
                self.prefill_logits = logits[0].detach().clone()
            if self.logit_row is not None and self.rank == 0:
                self.data["raw_logits"] = logits[self.logit_row].detach().clone()
                self.logit_row = None
            return apply(logits, *args, **kwargs)

        def capture_sample(hidden_states, input_batch, grammar_output=None):
            if self.row is not None:
                indices = input_batch.logits_indices.tolist()
                if (
                    indices != list(range(len(self.query)))
                    or input_batch.num_draft_tokens != len(self.query) - 1
                ):
                    raise RuntimeError(
                        f"Unexpected decode logits layout: {indices}, {input_batch.num_draft_tokens=}"
                    )
                if indices.count(self.row) != 1:
                    raise RuntimeError(
                        f"Prompt row {self.row} missing from logits_indices {indices}"
                    )
                self.logit_row = indices.index(self.row)
                self.row = None
            return sample(hidden_states, input_batch, grammar_output)

        self.patch(r.sampler, "apply_sampling_params", record)
        self.patch(r, "sample", capture_sample)

    def dump(self, file):
        if not self.done or "raw_logits" not in self.data:
            raise RuntimeError(
                f"[decode-v1] model={self.model_class} position={self.position} "
                f"hit={self.done} logits={'raw_logits' in self.data} "
                f"stages={len(self.data)} chunks={self.chunks}"
            )
        if self.prefill_logits is None:
            raise RuntimeError("Missing final prefill logits")
        np.save(str(file) + ".prefill.npy", self.prefill_logits.float().cpu().numpy())
        arrays = {k: v.float().cpu().numpy() for k, v in self.data.items()}
        np.savez(file, **arrays)
        return {
            "chunks": self.chunks,
            "query": self.query,
            "padded": self.n,
            "proposal": self.proposal,
            "vocab": self.vocab,
            "warnings": self.warnings,
            "missing_routes": sorted(set(self.expected) - arrays.keys()),
            "stages": list(arrays),
            "position": self.position,
            "last_id": self.last_id,
        }


class DecodeWorker:
    def start_decode_probe(self, pos, mode):
        r = self.model_runner
        c = Capture(r, pos, mode, self.rank)
        self._decode_probe = c
        if mode != "target":
            v = r.rejection_sampler
            if type(v).__name__ != "AlignedGreedy":
                raise RuntimeError("AlignedGreedy required")
            c.counts = (v.aligned_calls, v.fallback_calls)
        try:
            c.install()
        except Exception:
            c.close()
            raise
        return self.rank

    def finish_decode_probe(self, file):
        c = self._decode_probe
        c.close()
        del self._decode_probe
        if c.mode != "target":
            v = self.model_runner.rejection_sampler
            if v.aligned_calls <= c.counts[0] or v.fallback_calls != c.counts[1]:
                raise RuntimeError("AlignedGreedy inactive or fallback")
        return self.rank, c.query, c.proposal, c.dump(file) if self.rank == 0 else None


def validate_inputs(mode, meta):
    query = meta["query"]
    if not query or query[0] != meta["generated"][0]:
        raise ValueError(f"{mode}: anchor mismatch")
    if mode == "target":
        if len(query) != 1:
            raise ValueError("Target is not Q=1")
        return
    orig = meta["proposal"]
    if not orig or len(orig) != 7 or any(not 0 <= x < meta["vocab"] for x in orig):
        raise ValueError("Invalid draft IDs")
    expected = [(x + 1) % meta["vocab"] for x in orig] if mode == "changed" else orig
    if query[1:] != expected:
        raise ValueError(
            f"{mode}: actual verification inputs disagree with proposed candidates"
        )


def run_engine(folder, mode):
    import vllm
    from vllm import LLM, SamplingParams

    if (
        not Path(vllm.__file__)
        .resolve()
        .is_relative_to(Path(os.environ["DSPARK_REPO_ROOT"]) / "vllm")
    ):
        raise RuntimeError(f"Unexpected vLLM source: {vllm.__file__}")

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
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        gpu_memory_utilization=cfg["memory"],
        seed=cfg["seed"],
        additional_config=extra,
        speculative_config=spec,
        worker_extension_cls="trace_xing4_decode.DecodeWorker",
        max_num_scheduled_tokens=cfg["budget"],
        **({"async_scheduling": False} if cfg["sync"] else {}),
    )
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budget = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
    print(mode, "effective schedule budget", budget, flush=True)
    if budget != cfg["budget"]:
        raise RuntimeError(f"{mode}: unexpected B7 schedule budget {budget}")

    for idx in cfg["selected"]:
        ids = read(folder / f"case_{idx}.json")["ids"]
        for label in (
            ["target"] if mode == "target" else ["dspark", "repeat", "changed"]
        ):
            base = folder / f"{label}_{idx}"
            ranks = engine.collective_rpc("start_decode_probe", args=(len(ids), label))
            if sorted(ranks) != list(range(cfg["tp"])):
                raise RuntimeError("Missing workers")
            out = engine.generate(
                [{"prompt_token_ids": ids}],
                SamplingParams(
                    temperature=0, max_tokens=cfg["trace_tokens"], ignore_eos=True
                ),
                use_tqdm=False,
            )[0]
            info = sorted(
                engine.collective_rpc("finish_decode_probe", args=(str(base) + ".npz",))
            )
            if (
                list(out.prompt_token_ids) != ids
                or [r[0] for r in info] != sorted(ranks)
                or any(r[1:3] != info[0][1:3] for r in info)
            ):
                raise RuntimeError("Prompt or TP decode input mismatch")
            meta = info[0][3]
            meta["generated"] = list(out.outputs[0].token_ids)
            meta["ranks_checked"] = len(info)
            validate_inputs(label, meta)
            write(base.with_suffix(".json"), meta)
            print(idx, label, meta["query"], meta["generated"], flush=True)


def metrics(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Shape mismatch or nonfinite values: {a.shape}, {b.shape}")
    a, b = a.astype(np.float64), b.astype(np.float64)
    d = np.abs(a - b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return {
        "changed": int(np.count_nonzero(d)),
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "rel_l2": float(np.linalg.norm(d) / na) if na else None,
        "cosine": float(np.clip(np.dot(a, b) / (na * nb), -1, 1))
        if na and nb
        else None,
    }


def compare(folder, idx, left, right):
    meta = [read(folder / f"{mode}_{idx}.json") for mode in (left, right)]
    if any(meta[0][k] != meta[1][k] for k in ("position", "last_id")):
        raise ValueError("Unaligned prompt positions")
    rows, routes, top = [], [], []
    warnings = [
        f"{name}: {w}" for name, m in zip((left, right), meta) for w in m["warnings"]
    ]
    with (
        np.load(folder / f"{left}_{idx}.npz") as x,
        np.load(folder / f"{right}_{idx}.npz") as y,
    ):
        for key in dict.fromkeys(x.files + y.files):
            if key not in x or key not in y:
                warnings.append("Unpaired stage " + key)
                continue
            a, b = x[key], y[key]
            if key.endswith(".experts"):
                u, v = a.astype(int).tolist(), b.astype(int).tolist()
                routes.append(
                    {
                        "stage": key,
                        "left": u,
                        "right": v,
                        "same_set": sorted(u) == sorted(v),
                        "same_order": u == v,
                        "overlap": len(set(u) & set(v)) / len(u),
                    }
                )
                continue
            if key.endswith(".route_weights"):
                ids = key.replace("route_weights", "experts")
                if ids not in x or ids not in y or sorted(x[ids]) != sorted(y[ids]):
                    continue
                a, b = a[np.argsort(x[ids])], b[np.argsort(y[ids])]
            if key == "raw_logits":
                for z, m in zip((a, b), meta):
                    order = np.argsort(-z, kind="stable")[:5]
                    token = m["generated"][1]
                    top.append(
                        {
                            "token": token,
                            "is_max": bool(z[token] == z.max()),
                            "top5": [[int(j), float(z[j])] for j in order],
                        }
                    )
            rows.append(dict(stage=key, **metrics(a, b)))
    required = {"embedding", "norm_in", "norm_out", "raw_logits"}
    for key in [r["stage"] for r in rows if r["stage"].endswith(".layer_out")]:
        required.update(
            key.split(".")[0] + "." + suffix
            for suffix in (
                "layer_in",
                "attn_in",
                "attn_out",
                "post_attn_mhc",
                "mlp_in",
                "mlp_out",
            )
        )
    if len(top) != 2:
        raise RuntimeError("No paired raw logits")
    missing = sorted(required - {r["stage"] for r in rows})
    if missing or not any(r["stage"].endswith(".layer_out") for r in rows):
        warnings.append("Incomplete layer coverage: " + str(missing))
    with (folder / f"layers_{idx}_{left}_vs_{right}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    changed = [r for r in rows if r["changed"]]
    pre = metrics(
        *(np.load(folder / f"{m}_{idx}.npz.prefill.npy") for m in (left, right))
    )
    return {
        "index": idx,
        "modes": [left, right],
        "prefill_logits": pre,
        "query_ids": [m["query"] for m in meta],
        "padded_rows": [m["padded"] for m in meta],
        "layer_count": sum(r["stage"].endswith(".layer_out") for r in rows),
        "changed_stages": len(changed),
        "position": meta[0]["position"],
        "left": top[0],
        "right": top[1],
        "mismatch": top[0]["token"] != top[1]["token"],
        "chunks_match": meta[0]["chunks"] == meta[1]["chunks"],
        "first_observed_diff": changed[0] if changed else None,
        "logits": rows[-1],
        "routes_checked": len(routes),
        "route_match_rate": sum(r["same_set"] for r in routes) / len(routes)
        if routes
        else None,
        "route_diffs": [r for r in routes if not r["same_order"]],
        "missing_routes": sorted(
            set(meta[0]["missing_routes"] + meta[1]["missing_routes"])
        ),
        "warnings": warnings,
    }


def report(folder, idx):
    labels = ["target", "dspark", "repeat", "changed"]
    meta = {label: read(folder / f"{label}_{idx}.json") for label in labels}
    for label, m in meta.items():
        validate_inputs(label, m)
    checks = {}
    for name, left, right in [
        ("A_B", "target", "dspark"),
        ("B_B2", "dspark", "repeat"),
        ("B_C", "dspark", "changed"),
    ]:
        result = compare(folder, idx, left, right)
        problems = list(result["warnings"])
        if not result["chunks_match"] or result["prefill_logits"]["changed"]:
            problems.append("Prefill layout or scores differ")
        if result["layer_count"] != 40:
            problems.append("Expected 40 layer outputs")
        if left == "dspark" and (
            meta[left]["proposal"] != meta[right]["proposal"]
            or meta[left]["padded"] != meta[right]["padded"]
        ):
            problems.append("Original drafts or padded shapes differ")
        if not all(result[k]["is_max"] for k in ("left", "right")):
            problems.append("Non-max output")
        result["control_issues"] = problems
        checks[name] = result
        print(
            idx,
            name,
            "first difference",
            result["first_observed_diff"],
            "logit max abs",
            result["logits"]["max_abs"],
            "controls",
            problems,
            flush=True,
        )
    baseline = checks["B_B2"]
    if (
        baseline["changed_stages"]
        or baseline["route_diffs"]
        or baseline["control_issues"]
    ):
        checks["B_C"]["control_issues"].append(
            "Natural B7 repeat unstable or incomplete"
        )
    return {
        "index": idx,
        "generated": {k: m["generated"] for k, m in meta.items()},
        "prefill_chunks": meta["target"]["chunks"],
        "comparisons": checks,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, help="Aligned BATCH=1 bench or diagnose directory"
    )
    p.add_argument("--indices", type=int, nargs="+", default=[93])
    p.add_argument(
        "--tokens",
        type=int,
        default=12,
        help="Generate at least 9 tokens. Only the first decode step is traced.",
    )
    p.add_argument("--compare-only", action="store_true")
    p.add_argument("--phase", choices=["target", "dspark"], help=argparse.SUPPRESS)
    a = p.parse_args()
    root = folder = a.root.resolve()
    if a.phase:
        return run_engine(root, a.phase)
    cfg = read(root / "config.json")
    if not a.compare_only:
        plan = cfg.get("aligned_schedule", {})
        budget = plan.get("max_num_scheduled_tokens")
        if (
            cfg["batch"] != 1
            or plan.get("block_size") != 7
            or budget != cfg["batched_tokens"] - 6
        ):
            p.error("Expected aligned B7 BATCH=1 directory")
        if a.tokens < 9 or min(a.indices) < 0 or len(set(a.indices)) != len(a.indices):
            p.error("Use --tokens >=9 and unique nonnegative indices")
        folder = Path(tempfile.mkdtemp(prefix="decode_layers_", dir=root))
        print("Results:", folder, flush=True)
        cfg.update(
            selected=a.indices,
            trace_tokens=a.tokens,
            sync=True,
            budget=budget,
            source=str(root),
        )
        if (root / "input_0.jsonl").exists():
            for i, r in enumerate(records(root / "input_0.jsonl")):
                if i in a.indices:
                    write(folder / f"case_{i}.json", {"ids": r["ids"]})
                if i >= max(a.indices):
                    break
        else:
            for i in a.indices:
                write(
                    folder / f"case_{i}.json",
                    {"ids": read(root / f"case_{i}.json")["ids"]},
                )
        for i in a.indices:
            case = folder / f"case_{i}.json"
            if not case.exists():
                p.error(f"Missing local row {i}. Use the full n145 directory.")
            ids = read(case)["ids"]
            if not ids or len(ids) + a.tokens + 7 > cfg["max_len"]:
                p.error(f"Invalid length for row {i}")
        write(folder / "config.json", cfg)
        path = Path(__file__).resolve()
        repo = Path(os.environ.get("DSPARK_REPO_ROOT", path.parents[2])).resolve()
        env = dict(
            os.environ,
            VLLM_USE_V2_MODEL_RUNNER="1",
            PYTHONUNBUFFERED="1",
            DSPARK_REPO_ROOT=str(repo),
        )
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(repo / "vllm"),
                str(repo / "vllm-ascend"),
                str(path.parent),
                env.get("PYTHONPATH", ""),
            ]
        )
        if "," in env.get("LOCAL_RANK", ""):
            env.pop("LOCAL_RANK")
        for mode in ("target", "dspark"):
            log = folder / f"{mode}.log"
            print("Running", mode, log, flush=True)
            with log.open("w") as f:
                rc = subprocess.call(
                    [sys.executable, str(path), str(folder), "--phase", mode],
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            if rc:
                raise SystemExit(f"{mode} exited {rc}. See {log}")
    results = [report(folder, i) for i in cfg["selected"]]
    write(folder / "report.json", results)
    print("Report:", folder / "report.json")
    if any(c["control_issues"] for row in results for c in row["comparisons"].values()):
        raise SystemExit("CHECK: control conditions not satisfied. Inspect report.json")


if __name__ == "__main__":
    main()
