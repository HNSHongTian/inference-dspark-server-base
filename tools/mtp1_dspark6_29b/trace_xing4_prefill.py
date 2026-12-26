"""Compare the last real prompt token in two independent Xing4 V2 engines."""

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
    def __init__(self, runner, position, last_id):
        self.runner = runner
        self.position = position
        self.last_id = last_id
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
        if self.done:
            return
        pos = kwargs.get("positions", args[1] if len(args) > 1 else None)
        ids = kwargs.get("input_ids", args[0] if args else None)
        if pos is None or pos.ndim != 1:
            raise RuntimeError("Expected 1D Xing4 positions")
        p = pos.detach().cpu().numpy()
        self.n = len(p)
        self.chunks.append([int(p[0]), int(p.max()), self.n])
        hit = np.flatnonzero(p == self.position)
        if len(hit):
            if (
                len(hit) != 1
                or ids is None
                or int(ids[int(hit[0])].item()) != self.last_id
            ):
                raise RuntimeError("Ambiguous prompt position or input ID mismatch")
            self.row = int(hit[0])
            self.done = True

    def put(self, key, value):
        if self.row is None:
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
            f"[xing4-trace-v2] wrapping {self.model_class}.forward position={self.position}",
            flush=True,
        )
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
            if self.logit_row is not None:
                self.data["raw_logits"] = logits[self.logit_row].detach().clone()
                self.logit_row = None
            return apply(logits, *args, **kwargs)

        def capture_sample(hidden_states, input_batch, grammar_output=None):
            if self.row is not None:
                indices = input_batch.logits_indices.tolist()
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
                f"[xing4-trace-v2] model={self.model_class} position={self.position} "
                f"hit={self.done} logits={'raw_logits' in self.data} "
                f"stages={len(self.data)} chunks={self.chunks}"
            )
        arrays = {k: v.float().cpu().numpy() for k, v in self.data.items()}
        np.savez(file, **arrays)
        return {
            "chunks": self.chunks,
            "warnings": self.warnings,
            "missing_routes": sorted(set(self.expected) - arrays.keys()),
            "stages": list(arrays),
            "position": self.position,
            "last_id": self.last_id,
        }


class PrefillWorker:
    def start_xing4_trace(self, pos, token):
        if self.rank == 0:
            self._xing_capture = Capture(self.model_runner, pos, token)
            self._xing_capture.install()
        return self.rank

    def finish_xing4_trace(self, file):
        if self.rank != 0:
            return None
        c = self._xing_capture
        c.close()
        del self._xing_capture
        return c.dump(file)


def schedule_options(cfg, mode):
    # B7 parallel drafting reserves 7 - 1 mask slots for max_num_seqs=1.
    if cfg.get("align_chunks") and mode == "target":
        return {"max_num_scheduled_tokens": cfg["batched_tokens"] - 6}
    return {}


def run_engine(folder, mode):
    import vllm
    from vllm import LLM, SamplingParams

    if (
        not Path(vllm.__file__)
        .resolve()
        .is_relative_to(Path(__file__).resolve().parents[2] / "vllm")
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
        worker_extension_cls="trace_xing4_prefill.PrefillWorker",
        **schedule_options(cfg, mode),
        **({"async_scheduling": False} if cfg["sync"] else {}),
    )
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budget = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
    print(mode, "effective schedule budget", budget, flush=True)
    if cfg.get("align_chunks") and budget != cfg["batched_tokens"] - 6:
        raise RuntimeError(f"{mode}: unexpected B7 schedule budget {budget}")
    for idx in cfg["selected"]:
        ids = read(folder / f"case_{idx}.json")["ids"]
        base = folder / f"{mode}_{idx}"
        engine.collective_rpc("start_xing4_trace", args=(len(ids) - 1, ids[-1]))
        output = engine.generate(
            [{"prompt_token_ids": ids}],
            SamplingParams(
                temperature=0,
                max_tokens=cfg["trace_tokens"],
                ignore_eos=not cfg["respect_eos"],
            ),
            use_tqdm=False,
        )[0]
        if list(output.prompt_token_ids) != ids:
            raise RuntimeError("Prompt changed")
        (meta,) = [
            v
            for v in engine.collective_rpc(
                "finish_xing4_trace", args=(str(base) + ".npz",)
            )
            if v
        ]
        meta["generated"] = list(output.outputs[0].token_ids)
        write(base.with_suffix(".json"), meta)
        print(mode, idx, meta["generated"], meta["warnings"], flush=True)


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


def compare(folder, idx):
    meta = [read(folder / f"{mode}_{idx}.json") for mode in ("target", "dspark")]
    if any(meta[0][k] != meta[1][k] for k in ("position", "last_id")):
        raise ValueError("Unaligned prompt positions")
    rows, routes, top = [], [], []
    warnings = [
        f"{name}: {w}"
        for name, m in zip(("target", "dspark"), meta)
        for w in m["warnings"]
    ]
    with (
        np.load(folder / f"target_{idx}.npz") as x,
        np.load(folder / f"dspark_{idx}.npz") as y,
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
                        "target": u,
                        "dspark": v,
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
                    token = m["generated"][0]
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
    with (folder / f"layers_{idx}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    changed = [r for r in rows if r["changed"]]
    return {
        "index": idx,
        "position": meta[0]["position"],
        "target": top[0],
        "dspark": top[1],
        "mismatch": top[0]["token"] != top[1]["token"],
        "target_chunks": meta[0]["chunks"],
        "dspark_chunks": meta[1]["chunks"],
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root",
        type=Path,
        help="bench directory or diagnose_* directory with case files",
    )
    p.add_argument("--indices", type=int, nargs="+", default=[20, 27])
    p.add_argument("--dataset", type=int, default=0)
    p.add_argument(
        "--tokens",
        type=int,
        default=8,
        help="Generate this many tokens, inspect first only",
    )
    p.add_argument("--batched-tokens", type=int)
    p.add_argument(
        "--align-chunks",
        action="store_true",
        help="Match target schedule budget to B7 DSpark (batch budget minus six)",
    )
    p.add_argument("--sync", action="store_true", help="Force async_scheduling=False")
    p.add_argument(
        "--compare-only",
        action="store_true",
        help="Rebuild report from existing trace directory",
    )
    p.add_argument("--phase", choices=["target", "dspark"], help=argparse.SUPPRESS)
    a = p.parse_args()
    folder = root = a.root.resolve()
    cfg = read(root / "config.json")
    if a.phase:
        return run_engine(root, a.phase)
    if not a.compare_only:
        if min(a.indices) < 0 or len(set(a.indices)) != len(a.indices) or a.tokens < 1:
            p.error("Invalid indices or generation length")
        if a.batched_tokens is not None:
            if a.batched_tokens < 8:
                p.error("Choose at least 8 batched tokens")
            cfg["batched_tokens"] = a.batched_tokens
        cfg.update(
            align_chunks=a.align_chunks,
            selected=a.indices,
            trace_tokens=a.tokens,
            sync=a.sync or cfg.get("sync", False),
            trace_source=str(root),
            reference={},
        )
        folder = Path(tempfile.mkdtemp(prefix="prefill_trace_", dir=root))
        print("Results:", folder, flush=True)
        source = root / f"input_{a.dataset}.jsonl"
        if source.exists():
            for i, row in enumerate(records(source)):
                if i in a.indices:
                    write(folder / f"case_{i}.json", {"ids": row["ids"]})
                if i >= max(a.indices):
                    break
            for mode in ("target", "dspark"):
                f = root / f"{mode}_{a.dataset}.jsonl"
                if f.exists():
                    for rec in records(f):
                        if (
                            mode == "dspark"
                            and rec["index"] in a.indices
                            and rec.get("repeat", 0) == 0
                        ):
                            ref = cfg["reference"].setdefault(str(rec["index"]), {})
                            if rec.get("first_diff") == 0 and rec.get("actual"):
                                ref[mode] = rec["actual"][0]
                            elif "target" in ref and (
                                rec.get("exact") or rec.get("first_diff", 0) > 0
                            ):
                                ref[mode] = ref["target"]
                        if (
                            rec["index"] in a.indices
                            and rec.get("repeat", 0) == 0
                            and rec.get("output")
                        ):
                            cfg["reference"].setdefault(str(rec["index"]), {})[mode] = (
                                rec["output"][0]
                            )
        else:
            for i in a.indices:
                write(
                    folder / f"case_{i}.json",
                    {"ids": read(root / f"case_{i}.json")["ids"]},
                )
        for i in a.indices:
            ids = read(folder / f"case_{i}.json")["ids"]
            if not ids or len(ids) + a.tokens > cfg["max_len"]:
                p.error(f"Invalid length for case {i}")
            for mode in ("target", "dspark"):
                old = root / f"{mode}_{i}.json"
                if old.exists() and (gen := read(old).get("gen")):
                    cfg["reference"].setdefault(str(i), {})[mode] = gen[0]
        write(folder / "config.json", cfg)
        path = Path(__file__).resolve()
        repo = path.parents[2]
        env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", PYTHONUNBUFFERED="1")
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
                raise SystemExit(f"{mode} exited {rc}, see {log}")
    result = []
    for i in cfg["selected"]:
        rec = compare(folder, i)
        ref = cfg.get("reference", {}).get(str(i), {})
        rec["saved_first"] = ref
        rec["matches_saved_first"] = {m: rec[m]["token"] == v for m, v in ref.items()}
        result.append(rec)
        print(
            i,
            "first tokens",
            rec["target"]["token"],
            rec["dspark"]["token"],
            "first observed difference",
            rec["first_observed_diff"],
            "route agreement",
            rec["route_match_rate"],
            "missing routes",
            len(rec["missing_routes"]),
            "warnings",
            rec["warnings"],
            "matches saved",
            rec["matches_saved_first"],
        )
    write(folder / "report.json", result)
    print("Report:", folder / "report.json")


if __name__ == "__main__":
    main()
