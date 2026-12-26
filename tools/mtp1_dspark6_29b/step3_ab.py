"""Isolated V2, single-request, greedy B7 verifier A/B. No changes to installed packages."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from probe import MTPWidthProbe


def verify_chain(picks, inputs, k):
    """inputs = anchor followed by drafts. Emit through the first mismatch or bonus."""
    import torch

    m = inputs.numel()
    if not (1 <= m <= k + 1 and picks.shape == inputs.shape and picks.ndim == 1):
        raise ValueError("Invalid single-request verification layout")
    out = picks.new_zeros((1, k + 1), dtype=torch.int64)
    out[0, :m] = picks
    # Sentinel terminates an all-accepted chain. No NPU->host synchronization.
    stop = torch.cat((picks[:-1] != inputs[1:], picks.new_ones((1,), dtype=torch.bool)))
    n = stop.float().argmax().reshape(1).to(torch.int32) + 1
    return out, n


def audit(scores, ids, emitted, normal):
    """Independent CPU check. Never feed baseline IDs into sampling."""
    if not 1 <= len(emitted) <= len(ids):
        raise ValueError("Invalid sampler output length")
    problems, ties = [], []
    for j, token in enumerate(emitted):
        row = scores[j]
        best = row.max().item()
        if not (0 <= token < row.numel()) or row[token].item() != best:
            problems.append([j, "not_max", token, int(row.argmax())])
        elif (row == best).sum().item() > 1:
            ties.append([j, token, normal[j]])
        if j < len(ids) - 1 and ((token == ids[j + 1]) != (j < len(emitted) - 1)):
            problems.append([j, "prefix_count"])
    return problems, ties


class Step3Worker(MTPWidthProbe):
    def step3_begin(self, mode):
        from vllm.v1.worker.gpu.sample.sampler import gumbel_sample
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

        if mode not in ("native", "shadow", "aligned") or hasattr(self, "_s3_prev"):
            raise ValueError(mode)
        spec = self.model_runner.speculator
        if type(spec).__name__ != "AscendDSparkSpeculator" or spec.num_speculative_steps != 7:
            raise RuntimeError("Expected standalone Ascend V2 DSpark7")
        spec._phase0_pending = True
        self._s3_rows = []
        native = rs.rejection_sample
        self._s3_prev = native

        def compare(*args, **kwargs):
            logits, draft_logits, ids, cu, pos, idx, expanded, local, temp, seeds, k, synthetic = args
            if (
                cu.numel() != 2
                or idx.numel() != 1
                or k != 7
                or draft_logits is not None
                or synthetic is not None
                or kwargs.get("use_block_verification")
                or kwargs.get("use_fp64")
            ):
                raise RuntimeError("Only standard single-request greedy B7 supported")
            # Run the original kernel first in shadow mode, then compare the same processed logits.
            old = native(*args, **kwargs) if mode == "shadow" else None
            picks = gumbel_sample(logits, expanded, temp, seeds, pos, apply_temperature=False)
            aligned = verify_chain(picks, ids, k)
            answer = old if old is not None else aligned
            # Keep scalar evidence from all ranks. Copy scores only for rank zero.
            self._s3_rows.append(
                (
                    logits.clone() if self.rank == 0 else None,
                    [
                        x.clone()
                        for x in (
                            ids,
                            pos,
                            picks,
                            answer[0],
                            answer[1],
                            aligned[1],
                            temp,
                            idx,
                            cu,
                            expanded,
                            local,
                        )
                    ],
                )
            )
            return answer

        if mode != "native":
            rs.rejection_sample = compare
        return {"rank": self.rank, "native": native.__module__, "ordinary": gumbel_sample.__module__}

    def step3_finish(self):
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

        rs.rejection_sample = self._s3_prev
        del self._s3_prev
        rows = []
        saved, self._s3_rows = self._s3_rows, []
        for scores, tensors in saved:
            ids, pos, picks, out, n, alt, temp, idx, cu, expanded, local = [t.cpu().tolist() for t in tensors]
            if (
                temp[idx[0]] != 0
                or cu != [0, len(ids)]
                or expanded != idx * len(ids)
                or local != list(range(len(ids)))
            ):
                raise RuntimeError(f"Invalid greedy metadata: {idx=} {temp=} {cu=} {expanded=} {local=}")
            emitted = out[0][: n[0]]
            row = {"ids": ids, "positions": pos, "emitted": emitted, "ordinary": picks[: alt[0]]}
            if scores is not None:
                cpu = scores.cpu().float()
                row["errors"], row["ties"] = audit(cpu, ids, emitted, picks)
                row["ordinary_errors"], _ = audit(cpu, ids, row["ordinary"], picks)
                vals, toks = cpu.topk(2, dim=-1)
                row.update(top2=toks.tolist(), values=vals.tolist())
            rows.append(row)
        return {"rank": self.rank, "rows": rows, "layout": self.xing4_draft_metadata()}


def summarize(workers, prompt, target, actual, mode, mask, tp):
    if sorted(w["rank"] for w in workers) != list(range(tp)) or len(actual) != len(target):
        raise ValueError("Missing workers or truncated generation")
    start = len(prompt)
    for w in workers:
        m = w["layout"]
        if (
            m["speculator"] != "AscendDSparkSpeculator"
            or m["bonus_anchor"]
            or not m["sample_from_anchor"]
            or m["queries"] != 7
            or m["steps"] != 7
            or m["mask_id"] != mask
            or m["phase0"]
            != {
                "anchor_ok": True,
                "masks_ok": True,
                "query_positions": list(range(start, start + 7)),
                "sample_indices": list(range(7)),
                "sample_positions": list(range(start + 1, start + 8)),
            }
        ):
            raise ValueError(f"Incorrect anchor: {m}")
    diff = next((i for i, (x, y) in enumerate(zip(target, actual)) if x != y), None)
    report = {"mode": mode, "exact": diff is None, "first_diff": diff}
    if diff is not None:
        report.update(target=target[diff], actual=actual[diff])
    if mode == "native":
        return report
    rows = next(w["rows"] for w in workers if w["rank"] == 0)
    if not rows:
        raise RuntimeError("No rejection_sample calls recorded")
    rank_errors = []
    for w in workers:
        if len(w["rows"]) != len(rows):
            rank_errors.append([w["rank"], "length"])
            continue
        for i, (a, b) in enumerate(zip(w["rows"], rows)):
            if any(a[k] != b[k] for k in ("ids", "positions", "emitted", "ordinary")):
                rank_errors.append([w["rank"], i])
    cursor = 1
    errors = []
    different = []
    for i, row in enumerate(rows):
        if cursor >= len(actual):
            break
        p = start + cursor - 1
        ids, emitted = row["ids"], row["emitted"]
        if row["positions"] != list(range(p, p + len(ids))) or ids[0] != actual[cursor - 1]:
            errors.append([i, "anchor_or_positions"])
        if actual[cursor : cursor + len(emitted)] != emitted[: len(actual) - cursor]:
            errors.append([i, "assembly"])
        if row["errors"] or row["ordinary_errors"]:
            errors.append([i, row["errors"], row["ordinary_errors"]])
        if emitted != row["ordinary"]:
            different.append(i)
        if diff is not None and cursor <= diff < cursor + len(emitted):
            j = diff - cursor
            report["boundary"] = {
                "round": i,
                "offset": j,
                "top2": row["top2"][j],
                "values": row["values"][j],
                "ordinary": row["ordinary"],
                "emitted": emitted,
                "inputs": ids,
            }
        cursor += len(emitted)
    if cursor < len(actual):
        errors.append(["incomplete_trace"])
    report.update(
        rounds=len(rows),
        errors=errors,
        rank_errors=rank_errors,
        different_rounds=different,
        ties=sum(len(r["ties"]) for r in rows),
    )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("previous", type=Path)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    root = args.previous.resolve()
    cfg, ref = [json.loads((root / f"{m}.json").read_text()) for m in ("args", "target")]
    if (
        args.repeat < 1
        or len(ref["generated"]) != cfg["tokens"]
        or any(ref[k] != cfg[k] for k in ("model", "tp", "prompt", "tokens"))
    ):
        ap.error("Check run config, target output and --repeat")
    draft = json.loads((Path(cfg["draft"]) / "config.json").read_text())
    if draft["block_size"] != 7 or draft.get("sample_from_anchor", True) is not True:
        ap.error("Expected anchor-first B7")
    here = Path(__file__).resolve().parent
    repo = Path.cwd()
    paths = [str(repo / "vllm"), str(repo / "vllm-ascend"), str(here)]
    if not all(Path(p).is_dir() for p in paths):
        ap.error("Run from the directory containing vllm and vllm-ascend")
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + list(filter(None, [os.getenv("PYTHONPATH")])))
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if "," in os.getenv("LOCAL_RANK", ""):
        del os.environ["LOCAL_RANK"]
    from vllm import LLM, SamplingParams

    out = Path(tempfile.mkdtemp(prefix="step3_ab_", dir=root))
    print("Results", out, flush=True)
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
        worker_extension_cls="step3_ab.Step3Worker",
    )
    reports = []
    for i in range(args.repeat):
        for mode in ("native", "shadow", "aligned"):
            sources = llm.collective_rpc("step3_begin", args=(mode,))
            try:
                result = llm.generate(
                    [{"prompt_token_ids": ref["prompt_ids"]}],
                    SamplingParams(temperature=0, max_tokens=cfg["tokens"], ignore_eos=True),
                    use_tqdm=False,
                )[0]
            finally:
                workers = llm.collective_rpc("step3_finish")
            actual = list(result.outputs[0].token_ids)
            (out / f"{mode}_{i}.json").write_text(
                json.dumps({"generated": actual, "workers": workers, "sources": sources})
            )
            if list(result.prompt_token_ids) != ref["prompt_ids"]:
                raise ValueError("Prompt mismatch")
            report = summarize(
                workers, ref["prompt_ids"], ref["generated"], actual, mode, draft["mask_token_id"], cfg["tp"]
            )
            report["repeat"] = i
            reports.append(report)
            print(json.dumps(report), flush=True)
            (out / "report.json").write_text(json.dumps(reports, indent=2))
    return int(any(not r["exact"] or r.get("errors") or r.get("rank_errors") for r in reports))


if __name__ == "__main__":
    sys.exit(main())
