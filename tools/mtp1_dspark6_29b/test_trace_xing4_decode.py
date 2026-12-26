import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

import trace_xing4_decode as d


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_hc = nn.Identity()
        self.ffn_hc = nn.Identity()
        self.self_attn = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.mlp = nn.Identity()

    def forward(self, x):
        x = self.self_attn(self.attn_hc(x))
        return self.mlp(self.post_attention_layernorm(self.ffn_hc(x)))


class Model(nn.Module):
    config = NS(vocab_size=16, num_experts_per_tok=4)

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 4)
        self.layers = nn.ModuleList(Layer() for _ in range(40))
        self.norm = nn.Identity()

    def __call__(self, *args):
        return self.forward(*args)

    def forward(self, ids, pos):
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


def test_probe(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.fused_moe",
        NS(fused_moe=NS(select_experts=lambda: None)),
    )
    m = Model()
    orig = torch.tensor([[1, 2, 3, 4, 5, 6, 15]])
    r = NS(
        get_model=lambda: NS(model=m),
        speculator=NS(propose=lambda: orig),
        sampler=NS(apply_sampling_params=lambda x: x),
    )
    r.sample = lambda h, b, g: r.sampler.apply_sampling_params(h)
    for mode in ["target", "dspark", "repeat", "changed"]:
        capture = d.Capture(r, 5, mode, 0)
        capture.install()
        m(torch.arange(3), torch.arange(3))
        m(torch.tensor([3, 4, 0]), torch.tensor([3, 4, 0]))
        r.sample(torch.eye(16)[[6]], NS())
        ids = [6]
        if mode != "target":
            ids += r.speculator.propose()[0].tolist()
        n = len(ids)
        m(torch.tensor(ids), torch.arange(5, 5 + n))
        logits = torch.eye(16)[[10] * n]
        if n == 8:
            logits[0, 4] = 0.25
        r.sample(logits, NS(logits_indices=torch.arange(n), num_draft_tokens=n - 1))
        capture.close()
        assert "forward" not in vars(m)
        assert r.speculator.propose() is orig and orig[0, -1].item() == 15
        meta = capture.dump(tmp_path / f"{mode}_93.npz")
        meta["generated"] = [6, 10]
        d.write(tmp_path / f"{mode}_93.json", meta)
    report = d.report(tmp_path, 93)
    d.write(tmp_path / "report.json", [report])
    checks = report["comparisons"]
    assert checks["A_B"]["first_observed_diff"]["stage"] == "raw_logits"
    assert checks["B_C"]["query_ids"][1] == [6, 2, 3, 4, 5, 6, 7, 0]
    assert checks["B_C"]["changed_stages"] == 0
    assert not any(c["control_issues"] for c in checks.values())
    meta["query"][1] = 1
    with pytest.raises(ValueError, match="actual verification"):
        d.validate_inputs("changed", meta)
