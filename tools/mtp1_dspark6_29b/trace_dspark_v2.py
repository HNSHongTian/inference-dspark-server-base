"""Trace single-request DSpark7 verification in a fresh standalone V2 process."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


class TraceWorker:
    def start_draft_trace(self):
        r = self.model_runner
        if self.rank != 0:
            return self.rank
        original = r.rejection_sampler
        if original is None:
            raise RuntimeError("No V2 rejection sampler")
        self._draft_trace = []

        from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

        def capture(logits, input_batch, *args, **kwargs):
            idx = input_batch.logits_indices
            ids = input_batch.input_ids[idx]
            pos = input_batch.positions[idx]
            # Keep only top two raw verifier logits. Delay CPU copies until generation finishes.
            values, tokens = logits.topk(2, dim=-1)
            raw0 = logits[0].clone()
            stage = {}
            native = rs.rejection_sample
            scope = native.__globals__
            kernel = scope.get("_probabilistic_rejection_kernel")

            class Observe:
                def __getitem__(self, grid):
                    launch = kernel[grid]

                    def run(*a, **kw):
                        result = launch(*a, **kw)
                        # Ascend V2 signature. Snapshot before any bonus insertion.
                        if len(a) >= 27 and a[7].ndim == a[9].ndim == 2:
                            stage.update(
                                block_tokens=a[7][0].clone(),
                                block_values=a[9][0].clone(),
                                before_insert=a[0][0, :1].clone(),
                                accepted=a[2][:1].clone(),
                            )
                        return result

                    return run

            def observe(*a, **kw):
                stage.update(
                    processed0=a[0][0].clone(),
                    draft=a[2].clone(),
                    cu=a[3].clone(),
                    mapping=a[5].clone(),
                    expanded=a[6].clone(),
                    local=a[7].clone(),
                    temperatures=a[8].clone(),
                )
                sampled, counts = native(*a, **kw)
                stage["after_insert"] = sampled[0, :1].clone()
                return sampled, counts

            rs.rejection_sample = observe
            if kernel is not None:
                scope["_probabilistic_rejection_kernel"] = Observe()
            try:
                result = original(logits, input_batch, *args, **kwargs)
            finally:
                rs.rejection_sample = native
                if kernel is not None:
                    scope["_probabilistic_rejection_kernel"] = kernel
            if "processed0" not in stage:
                raise RuntimeError("Expected V2 rejection_sample was not invoked")
            self._draft_trace.append(
                {
                    "raw0": raw0,
                    **stage,
                    "ids": ids,
                    "pos": pos,
                    "values": values.float(),
                    "tokens": tokens,
                    "sampled": result.sampled_token_ids.clone(),
                    "n": result.num_sampled.clone(),
                    "rejected": result.num_rejected.clone(),
                    "seq_len": input_batch.seq_lens[:1].clone(),
                }
            )
            return result

        r.rejection_sampler = capture
        return self.rank

    def get_draft_trace(self):
        if self.rank != 0:
            return []
        rows = []
        for saved in self._draft_trace:
            row = {
                k: v.cpu().tolist()
                for k, v in saved.items()
                if k not in ("raw0", "processed0")
            }
            row["sampled"] = [row["sampled"][0][: row["n"][0]]]
            for key in ("raw0", "processed0"):
                scores = saved[key].cpu().float()
                vals, indices = scores.topk(2)
                row[key] = {
                    "top2": indices.tolist(),
                    "values": vals.tolist(),
                    "chosen_score": scores[row["sampled"][0][0]].item()
                    if row["sampled"][0]
                    else None,
                    "nan": bool(scores.isnan().any()),
                }
            rows.append(row)
        self._draft_trace.clear()
        return rows


def analyze(prompt, target, generated, rows):
    if len(target) != len(generated) or not rows:
        raise ValueError("Incomplete output or no rejection sampler trace")
    diff = next((i for i, (x, y) in enumerate(zip(target, generated)) if x != y), None)
    report = {"first_diff": diff, "rounds": len(rows), "errors": [], "ties": []}
    if diff == 0:
        report["prefill_diff"] = True
    report["offset0_anomalies"] = []
    cursor = 1
    for i, row in enumerate(rows):
        if cursor >= len(generated):
            break
        n = row["n"][0]
        base = len(prompt) + cursor - 1
        ids = row["ids"]
        out = row["sampled"][0][:n]

        def check(ok, label, index=i):
            if not ok:
                report["errors"].append([index, label])

        check(row["pos"] == list(range(base, base + len(ids))), "input positions")
        check(row["seq_len"][0] == base + len(ids), "sequence length")
        check(ids[0] == generated[cursor - 1], "anchor")
        check(
            1 <= n <= len(ids) and n + row["rejected"][0] == len(ids),
            "sample/reject counts",
        )
        check(out[:-1] == ids[1:n], "accepted prefix")
        remaining = len(generated) - cursor
        check(out[:remaining] == generated[cursor : cursor + n], "output assembly")
        if "processed0" in row and n:
            raw, proc = row["raw0"], row["processed0"]
            temp = row["temperatures"][row["mapping"][0]]
            flags = []
            if temp != 0:
                flags.append("temperature")
            if (
                row["local"][0] != 0
                or row["expanded"][0] != row["mapping"][0]
                or row["cu"] != [0, len(ids)]
                or row["draft"] != ids
            ):
                flags.append("metadata")
            if raw["nan"] or proc["nan"]:
                flags.append("NaN")
            if raw["chosen_score"] != raw["values"][0]:
                flags.append("raw mismatch")
            if proc["chosen_score"] != proc["values"][0]:
                flags.append("processed mismatch")
            if (
                raw["values"][0] != proc["values"][0]
                or raw["top2"][0] != proc["top2"][0]
            ):
                flags.append("top1 changed")
            if row["after_insert"][0] != out[0]:
                flags.append("sampler return")
            if "block_values" in row and len(ids) > 1 and temp == 0:
                best = max(row["block_values"])
                winners = [
                    t
                    for t, v in zip(row["block_tokens"], row["block_values"])
                    if v == best
                ]
                if best != proc["values"][0] or (
                    proc["values"][0] > proc["values"][1]
                    and proc["top2"][0] not in winners
                ):
                    flags.append("block reduction")
                if row["before_insert"][0] not in winners:
                    flags.append("kernel selection")
                if row["before_insert"] != row["after_insert"]:
                    flags.append("insert changed first")
            if flags:
                report["offset0_anomalies"].append(
                    {
                        "round_index": i,
                        "flags": flags,
                        "raw": raw,
                        "processed": proc,
                        "temperature": temp,
                        "before": row.get("before_insert"),
                        "after": row["after_insert"],
                        "emitted": out[0],
                    }
                )
        for j, tok in enumerate(out):
            top = row["tokens"][j]
            gap = row["values"][j][0] - row["values"][j][1]
            if gap == 0:
                report["ties"].append([i, j])
            else:
                check(tok == top[0], f"raw verifier argmax at offset {j}")
                if j == n - 1 and n < len(ids):
                    check(tok != ids[n], "rejected matching token")
        if diff is not None and cursor <= diff < cursor + n:
            j = diff - cursor
            report["divergence"] = {
                "round_index": i,
                "offset": j,
                "verifier_input_position": row["pos"][j],
                "output_position": len(prompt) + diff,
                "kind": "bonus"
                if j == len(ids) - 1
                else ("accepted" if j < n - 1 else "replacement"),
                "target": target[diff],
                "dspark": generated[diff],
                "verifier_top2": row["tokens"][j],
                "raw_logits": row["values"][j],
                "inputs": ids,
                "emitted": out,
                "rejected": row["rejected"][0],
            }
        cursor += n
    if cursor < len(generated):
        report["errors"].append(["end", "incomplete coverage"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--logprobs", type=int, choices=[0, 5], default=0)
    parser.add_argument("--sync", action="store_true", help="Disable async scheduling")
    a = parser.parse_args()
    if a.repeat < 1:
        parser.error("repeat must be positive")
    root = a.run.resolve()
    cfg, ref, old = [
        json.loads((root / f"{m}.json").read_text())
        for m in ("args", "target", "dspark")
    ]
    repo = Path.cwd()
    paths = [
        str(repo / "vllm"),
        str(repo / "vllm-ascend"),
        str(Path(__file__).resolve().parent),
    ]
    if not all(Path(p).is_dir() for p in paths):
        parser.error("Run from the repository containing vllm and vllm-ascend")
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(
        paths + list(filter(None, [os.getenv("PYTHONPATH")]))
    )
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if "," in os.getenv("LOCAL_RANK", ""):
        del os.environ["LOCAL_RANK"]
    from vllm import LLM, SamplingParams

    out = Path(tempfile.mkdtemp(prefix="trace_", dir=root))
    print("Trace directory", out, flush=True)
    extra = cfg["extra"]
    llm = LLM(
        model=cfg["model"],
        trust_remote_code=True,
        tensor_parallel_size=cfg["tp"],
        data_parallel_size=1,
        max_num_seqs=1,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=cfg["memory"],
        additional_config=json.loads(extra) if isinstance(extra, str) else extra,
        speculative_config={
            "method": "dspark",
            "model": cfg["draft"],
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
        },
        worker_extension_cls="trace_dspark_v2.TraceWorker",
        **({"async_scheduling": False} if a.sync else {}),
    )
    ranks = llm.collective_rpc("start_draft_trace")
    zero = ranks.index(0)
    reports = []
    for i in range(a.repeat):
        result = llm.generate(
            [{"prompt_token_ids": ref["prompt_ids"]}],
            SamplingParams(
                temperature=0,
                max_tokens=cfg["tokens"],
                ignore_eos=True,
                logprobs=a.logprobs or None,
            ),
            use_tqdm=False,
        )[0]
        rows = llm.collective_rpc("get_draft_trace")[zero]
        ids = list(result.outputs[0].token_ids)
        (out / f"rounds_{i}.json").write_text(
            json.dumps({"generated": ids, "rows": rows})
        )
        report = analyze(ref["prompt_ids"], ref["generated"], ids, rows)
        report.update(
            kernel_snapshots=sum("before_insert" in row for row in rows),
            repeat=i,
            original_match=ids == old["generated"],
            logprobs=a.logprobs,
            sync_requested=a.sync,
        )
        reports.append(report)
        print(json.dumps(report), flush=True)
        (out / "report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
