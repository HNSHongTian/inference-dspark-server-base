"""Exercise the deployed implementation on CPU without importing NPU libraries."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

path = Path(__file__).resolve().parents[2] / "vllm-ascend/vllm_ascend/worker/v2/spec_decode/dspark_aligned.py"
nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
ns = {"torch": torch, "logger": NS(info=lambda *args: None)}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
api = NS(**ns)


@pytest.mark.parametrize("k", [1, 3, 6, 7, 15])
def test_prefix(k):
    # Cover every rejection offset, full acceptance, variable lengths, prefill, and token 0.
    ids, picks, cu, expected = [], [], [0], []
    for n in range(k + 1):
        for accepted in range(n + 1):
            draft = list(range(n))
            ids.extend([991] + draft)
            pred = draft + [0]
            pred[accepted] = 123456 if accepted < n else 0
            picks.extend(pred)
            cu.append(len(ids))
            expected.append(pred[: accepted + 1])
    out, counts = api.verify_prefix(
        torch.tensor(picks), torch.tensor(ids, dtype=torch.int32), torch.tensor(cu, dtype=torch.int32), k
    )
    assert counts.dtype == torch.int32 and out.dtype == torch.int64
    assert counts.tolist() == list(map(len, expected))
    for row, ref in zip(out.tolist(), expected):
        assert row == ref + [0] * (k + 1 - len(ref))


def test_dispatch(monkeypatch):
    class Native:
        num_speculative_steps = 3

        def __call__(self, *args):
            return "fallback"

        def _get_logprobs_tensors(self, batch, out, n, logits):
            return n.tolist()

    native = Native()
    temps = np.array([0.0, 1.0, 0.0])
    states = NS(temperature=NS(np=temps, gpu=None), seeds=NS(gpu=None))
    native.sampler = NS(
        sampling_states=states,
        compute_nans=False,
        use_fp64_gumbel=False,
        req_states=NS(prefill_len=NS(gpu=None)),
        logprobs_mode="raw_logits",
        apply_sampling_params=lambda logits, *args: logits,
    )
    monkeypatch.setitem(
        ns,
        "rs",
        NS(
            RejectionSampler=Native,
            SamplerOutput=NS,
            get_num_sampled_and_rejected=lambda n, seq, cu, *args: (n, cu.diff() - n),
        ),
    )
    monkeypatch.setitem(ns, "gumbel_sample", lambda logits, *args, **kwargs: logits.argmax(-1))
    spec = NS(use_dspark=lambda: True, rejection_sample_method="standard", draft_sample_method="greedy")
    runner = NS(speculative_config=spec, is_last_pp_rank=True, rejection_sampler=native)
    api.install_aligned_greedy(runner)
    batch = NS(
        idx_mapping_np=np.array([2, 0]),
        idx_mapping=None,
        expanded_idx_mapping=None,
        logits_indices=torch.arange(5),
        positions=torch.arange(5),
        input_ids=torch.tensor([3, 1, 2, 5, 4]),
        expanded_local_pos=None,
        cu_num_logits=torch.tensor([0, 3, 5], dtype=torch.int32),
        seq_lens=None,
    )
    logits = torch.eye(7)[[1, 2, 0, 6, 3]]
    sample = runner.rejection_sampler
    result = sample(logits, batch)
    assert result.sampled_token_ids.tolist() == [[1, 2, 0, 0], [6, 0, 0, 0]]
    assert result.num_sampled.tolist() == result.logprobs_tensors == [3, 1]
    assert result.num_rejected.tolist() == [0, 1]
    assert sample(logits, batch, logits) == "fallback"
    temps[2] = 1.0
    assert sample(logits, batch) == "fallback"


def test_calls():
    from bench_native_dspark import check_calls

    def snap(calls, fallback=0):
        return [
            {"rank": i, "verifier": "AlignedGreedy", "aligned_calls": n, "fallback_calls": fallback}
            for i, n in enumerate(calls)
        ]

    start = snap([1, 2])
    assert check_calls(start, snap([4, 5])[::-1]) == 3
    for end in (snap([1, 2]), snap([2, 4]), snap([2]), snap([2, 3], 1)):
        with pytest.raises(RuntimeError):
            check_calls(start, end)


@pytest.mark.parametrize("mode", ["off", "non_dspark", "non_greedy", "other_verifier", "non_last"])
def test_opt_in(mode):
    spec = NS(
        use_dspark=lambda: mode != "non_dspark",
        draft_sample_method="greedy" if mode != "non_greedy" else "random",
        rejection_sample_method="standard" if mode != "other_verifier" else "synthetic",
    )
    native = object()
    runner = NS(
        speculative_config=None if mode == "off" else spec, is_last_pp_rank=mode != "non_last", rejection_sampler=native
    )
    api.install_aligned_greedy(runner)
    assert runner.rejection_sampler is native
