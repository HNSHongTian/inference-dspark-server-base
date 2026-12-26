import sys
from types import SimpleNamespace as NS

import pytest
import torch
from step3_ab import Step3Worker, audit, summarize, verify_chain


@pytest.mark.parametrize("accepted", range(8))
def test_accepted_prefix(accepted):
    ids = torch.arange(8)
    picks = torch.arange(1, 9)
    picks[accepted] = 11
    out, n = verify_chain(picks, ids, 7)
    assert n.tolist() == [accepted + 1]
    assert out[0, : accepted + 1].tolist() == list(range(1, accepted + 1)) + [11]
    assert n.dtype == torch.int32 and out.dtype == torch.int64


def test_tie_vs_wrong():
    scores = torch.tensor([[2.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    assert audit(scores, [0, 2], [1], [0]) == ([], [[0, 1, 0]])
    assert audit(scores, [0, 1], [2], [0])[0][0][1] == "not_max"


@pytest.mark.parametrize("mode", ["native", "shadow", "aligned"])
def test_worker_mock(monkeypatch, mode):
    def bad(*args, **kwargs):
        return torch.tensor([[2] * 8]), torch.tensor([1], dtype=torch.int32)

    def greedy(logits, *args, **kwargs):
        return logits.argmax(-1)

    rs = NS(rejection_sample=bad)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode", NS(rejection_sampler=rs))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample.sampler", NS(gumbel_sample=greedy))
    spec = type("AscendDSparkSpeculator", (), {})()
    spec.num_speculative_steps = spec.num_query_per_req = 7
    spec.sample_from_anchor = True
    spec.parallel_drafting_token_id = 139
    spec.draft_model_config = NS(hf_config=NS(dspark_bonus_anchor=False))
    spec._phase0_snapshot = {
        "anchor_ok": True,
        "masks_ok": True,
        "query_positions": list(range(1, 8)),
        "sample_indices": list(range(7)),
        "sample_positions": list(range(2, 9)),
    }
    worker = Step3Worker()
    worker.model_runner = NS(speculator=spec)
    worker.rank = 0
    worker.step3_begin(mode)
    ids = torch.tensor([0, 3, 2, 3, 4, 5, 6, 7])
    logits = torch.eye(9)[1:]
    out, n = rs.rejection_sample(
        logits,
        None,
        ids,
        torch.tensor([0, 8]),
        torch.arange(1, 9),
        torch.tensor([0]),
        torch.zeros(8, dtype=torch.int32),
        torch.arange(8),
        torch.zeros(1),
        torch.zeros(1),
        7,
        None,
    )
    result = worker.step3_finish()
    assert rs.rejection_sample is bad and n.item() == 1
    report = summarize([result], [5], [0, 1], [0, out[0, 0].item()], mode, 139, 1)
    assert report["exact"] == (mode == "aligned")
    if mode == "shadow":
        assert report["errors"] and report["different_rounds"] == [0]
    if mode == "aligned":
        assert not report["errors"]
