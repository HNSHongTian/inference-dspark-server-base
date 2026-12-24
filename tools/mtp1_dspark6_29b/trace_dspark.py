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

        def capture(logits, input_batch, *args, **kwargs):
            idx = input_batch.logits_indices
            ids = input_batch.input_ids[idx]
            pos = input_batch.positions[idx]
            # Keep only top two raw verifier logits. Delay CPU copies until generation finishes.
            values, tokens = logits.topk(2, dim=-1)
            result = original(logits, input_batch, *args, **kwargs)
            self._draft_trace.append(
                {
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
        rows = [
            {k: v.cpu().tolist() for k, v in row.items()} for row in self._draft_trace
        ]
        self._draft_trace.clear()
        return rows


def analyze(prompt, target, generated, rows):
    if len(target) != len(generated) or not rows:
        raise ValueError("Incomplete output or no rejection sampler trace")
    diff = next((i for i, (x, y) in enumerate(zip(target, generated)) if x != y), None)
    report = {"first_diff": diff, "rounds": len(rows), "errors": [], "ties": []}
    if diff == 0:
        report["prefill_diff"] = True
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
        worker_extension_cls="trace_dspark.TraceWorker",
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
