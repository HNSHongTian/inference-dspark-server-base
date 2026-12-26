"""CPU tests. Optional VLLM_SRC points at a local vllm repository checkout."""

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from probe import score


def read_node(path, name):
    tree = ast.parse(Path(path).read_text())
    return next(n for n in tree.body if getattr(n, "name", "") == name)


class Parent:
    def propose(self, *args, **kwargs):
        self.calls.append(("dspark", args, kwargs))
        if getattr(self, "fail", False):
            raise ValueError("mock forward failure")
        self._sample_sequential(args[0].num_reqs, self.logits)
        return self.draft_tokens


def load_cpu():
    # Isolate the exact extension methods from vendor-only imports.
    path = Path(__file__).resolve().parents[2] / "vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py"
    nodes = [read_node(path, name) for name in ("draft_groups", "sample_block", "make_mtp_config", "AscendMTP1DSpark6")]
    ns = {
        "copy": __import__("copy").copy,
        "torch": torch,
        "json": json,
        "AscendDSparkSpeculator": Parent,
        "logger": NS(info=lambda *a: None),
        "get_tensor_model_parallel_rank": lambda: 0,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    return NS(**ns)


ext = load_cpu()


class Head:
    def __init__(self):
        self.seen = []

    def compute_draft_logits(self, hidden):
        return hidden

    def markov_embed(self, prev):
        self.seen.append(prev.clone())
        return prev

    def markov_bias(self, prev):
        return 10.0 * torch.nn.functional.one_hot((prev + 1) % 13, 13)

    def map_draft_to_target(self, ids):
        return ids


def fixture(b):
    obj = object.__new__(ext.AscendMTP1DSpark6)
    obj.model = Head()
    obj.calls = []
    obj._reported = False
    obj.trace = None
    obj.draft_tokens = torch.full((b, 7), -1, dtype=torch.long)
    obj.logits = torch.zeros(b * 7, 13)
    obj.sample_indices = torch.arange(b * 7)
    obj.sample_pos = torch.arange(6, 6 + b * 7)
    obj.sample_idx_mapping = torch.zeros(b * 7, dtype=torch.long)
    obj._anchor_idx = torch.arange(b) * 7
    obj.input_buffers = NS(input_ids=torch.arange(b * 7))
    obj.num_query_per_req = 7
    obj.num_speculative_steps = 7
    obj.draft_logits = obj._d2t_scatter_index = None
    obj._trace_now = False

    def mtp(*args, **kwargs):
        obj.calls.append(("mtp", args, kwargs))
        return (torch.arange(8, 8 + b) % obj.logits.shape[-1]).view(b, 1)

    obj.mtp = NS(propose=mtp, hidden_states=torch.zeros(10, 4), draft_attn_layer_names={"m"})
    obj.block_tables = NS(slot_mappings=torch.arange(7).view(1, 7))
    obj.draft_kv_cache_group_ids = [0]
    obj.mtp.input_buffers = NS(input_ids=obj.input_buffers.input_ids, positions=torch.tensor([4]))
    obj.mtp.last_token_indices = obj._anchor_idx
    return obj


def inputs(b):
    return (
        NS(num_reqs=b),
        {"m": NS(seq_lens=torch.ones(b)), "target": NS()},
        {"m": torch.arange(b), "target": torch.arange(b)},
        torch.zeros(10, 4),
        [torch.ones(10, 4)],
        torch.ones(b),
        torch.arange(b),
        torch.arange(b),
        torch.arange(b),
        torch.zeros(b),
        torch.arange(b),
    )


@pytest.mark.parametrize("b", [1, 3, 8])
def test_batched_handoff(b):
    obj = fixture(b)
    args = inputs(b)
    result = obj.propose(*args)
    assert [name for name, *_ in obj.calls] == ["mtp", "dspark"]
    assert obj.calls[0][1][4] is None
    assert obj.calls[1][1][4] is args[4]
    native = obj.calls[0][1]
    assert set(native[1]) == set(native[2]) == {"m"}
    assert native[1]["m"] is not args[1]["m"]
    assert native[2]["m"] is args[2]["m"]
    assert obj.calls[1][1][1] is args[1] and obj.calls[1][1][2] is args[2]
    for _, call, _ in obj.calls:
        assert all(call[i] is args[i] for i in [0, 3, 5, 6, 7, 8])
    assert obj._first is None and len(obj.model.seen) == 6
    assert torch.equal(result, (torch.arange(8, 8 + b)[:, None] + torch.arange(7)) % 13)


def test_hidden_and_error_guards():
    obj = fixture(1)
    args = list(inputs(1))
    with pytest.raises(RuntimeError, match="width"):
        obj.propose(*args[:3], torch.ones(2, 16), *args[4:])
    with pytest.raises(RuntimeError, match="auxiliary"):
        obj.propose(*args[:4], None, *args[5:])
    with pytest.raises(RuntimeError, match="metadata"):
        obj.propose(args[0], {}, *args[2:])
    obj.fail = True
    with pytest.raises(ValueError, match="mock"):
        obj.propose(*args)
    assert obj._first is None


@pytest.mark.parametrize("k,offset", [(1, 0), (6, 1), (7, 0), (7, 1)])
def test_trace(tmp_path, k, offset):
    obj = fixture(1)
    obj.trace = tmp_path / "trace"
    obj.num_speculative_steps = k
    obj.num_query_per_req = q = k + offset
    obj.block_tables.slot_mappings = torch.arange(q).view(1, q)
    obj.sample_indices = torch.arange(offset, q)
    obj.logits = torch.zeros(q, 13)
    obj.draft_tokens = obj.draft_tokens[:, :k]
    obj.propose(*inputs(1), dummy_run=True)
    assert not obj.trace.exists()
    obj.propose(*inputs(1))
    row = json.loads(obj.trace.read_text())
    assert row["markov_inputs"] == row[f"hybrid{k}"][:-1]
    assert row[f"dspark{k}"] == list(range(1, k + 1))
    assert row[f"hybrid{k}"] == [8, 9, 10, 11, 12, 0, 1][:k]
    assert row["anchor_pos"] == 5 and row["anchor"] == 0
    report = score([1] * 5, [0] + row[f"hybrid{k}"], [row], k)
    assert report["delta_AL"] == k and report["rescued"] == 1


def test_score_rejection_alignment():
    rows = [
        {"anchor_pos": 1, "anchor": 0, "mtp1": 9, "dspark7": list(range(1, 8)), "hybrid7": [9] * 7},
        {"anchor_pos": 2, "anchor": 1, "mtp1": 2, "dspark7": list(range(2, 9)), "hybrid7": list(range(2, 9))},
    ]
    result = score([99], list(range(9)), rows)
    assert result["same_first"] == result["regressed"] == 1
    assert result["delta_AL"] == -3.5
    rows[1]["anchor_pos"] += 1
    with pytest.raises(ValueError, match="Anchor"):
        score([99], list(range(9)), rows)


@pytest.mark.skipif(not os.getenv("VLLM_SRC"), reason="optional original vLLM implementation")
@pytest.mark.parametrize("k", [1, 3, 6, 7])
@pytest.mark.parametrize("offset", [0, 1])
def test_upstream_greedy(monkeypatch, k, offset):
    path = Path(os.environ["VLLM_SRC"]) / "vllm/v1/worker/gpu/spec_decode/dspark/speculator.py"
    node = read_node(path, "DSparkSpeculator")
    method = next(n for n in node.body if getattr(n, "name", "") == "_sample_sequential")
    monkeypatch.delenv("VLLM_DSPARK_DUMP", raising=False)
    monkeypatch.delenv("VLLM_DSPARK_SAMPLE_DEBUG", raising=False)
    ns = {"torch": torch, "os": os}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    rng = torch.Generator().manual_seed(42)
    for b in [1, 3, 16]:
        obj = fixture(b)
        q = k + offset
        obj.num_query_per_req = q
        obj.num_speculative_steps = k
        obj.sample_indices = torch.arange(q * b).view(b, q)[:, offset:].reshape(-1)
        obj._anchor_idx = torch.arange(b) * q
        obj.input_buffers.input_ids = torch.arange(q * b) % 13
        obj.draft_tokens = torch.full((b, k), -1, dtype=torch.long)
        original = obj.input_buffers.input_ids.clone()
        obj.model.map_draft_to_target = lambda ids: (ids * 3 + 1) % 13
        obj.logits = torch.randn(q * b, 13, generator=rng) * 9
        ns["_sample_sequential"](obj, b, obj.logits)
        ref = obj.draft_tokens.clone()
        obj.draft_tokens.fill_(-1)
        obj._first = ref[:, 0].clone()
        obj._sample_sequential(b, obj.logits)
        assert torch.equal(ref, obj.draft_tokens)
        obj._first = (ref[:, 0] + 1) % 13
        obj.model.seen.clear()
        obj._sample_sequential(b, obj.logits)
        assert torch.equal(obj.input_buffers.input_ids, original)
        assert torch.equal(obj.draft_tokens[:, 0], obj._first)
        assert len(obj.model.seen) == k - 1
        for i, prev in enumerate(obj.model.seen, 1):
            assert torch.equal(prev, obj.draft_tokens[:, i - 1])
            bias = obj.model.markov_bias(prev)
            ids = (obj.logits[obj.sample_indices[i::k]] + bias).argmax(-1)
            assert torch.equal(obj.draft_tokens[:, i], obj.model.map_draft_to_target(ids))


def test_kv_group_ownership():
    config = NS(kv_cache_groups=[NS(layer_names=["target", "m"]), NS(layer_names=["d", "d2"])])
    assert ext.draft_groups(config, {"d", "d2"}, {"m"}) == {"d": 1, "d2": 1, "m": 0}
    with pytest.raises(ValueError, match="overlapping"):
        ext.draft_groups(config, {"m"}, {"m"})
    with pytest.raises(ValueError, match="Missing"):
        ext.draft_groups(config, {"other"}, {"m"})
    config.kv_cache_groups[1].layer_names.append("m")
    with pytest.raises(ValueError, match="Duplicate"):
        ext.draft_groups(config, {"d"}, {"m"})


def test_cache_binding_and_slots():
    obj = fixture(1)
    obj.cache_groups = {"d": 1, "m": 0}
    registry = {k: NS(kv_cache=(torch.ones(2), torch.ones(2))) for k in obj.cache_groups}
    obj.vllm_config = NS(compilation_config=NS(static_forward_context=registry))
    obj.block_tables = NS(slot_mappings=torch.ones(2, 10))
    obj.mtp.block_tables = NS(slot_mappings=torch.zeros(2, 10))
    obj.validate_bound_caches()
    obj.mtp.block_tables = obj.block_tables
    with pytest.raises(RuntimeError, match="alias"):
        obj.validate_bound_caches()
    registry["d"].kv_cache = torch.empty(0)
    with pytest.raises(RuntimeError, match="Unbound"):
        obj.validate_bound_caches()


def test_different_anchor_rejected(tmp_path):
    obj = fixture(1)
    obj.trace = tmp_path / "trace"
    obj.mtp.input_buffers = NS(input_ids=torch.tensor([123]), positions=torch.tensor([4]))
    with pytest.raises(RuntimeError, match="anchors differ"):
        obj.propose(*inputs(1))
    assert not obj.trace.exists()


def test_invalid_query_slots(tmp_path):
    obj = fixture(1)
    obj.trace = tmp_path / "trace"
    obj.block_tables.slot_mappings.zero_()
    obj.propose(*inputs(1))
    assert json.loads(obj.trace.read_text())["slots_ok"] is False


def test_dual_tables_share_allocation_but_not_query_slots(monkeypatch):
    from contextlib import nullcontext

    def bind(self, state, config, tables, *rest):
        self.block_tables = tables
        self.draft_kv_cache_group_ids = [1]

    monkeypatch.setattr(Parent, "set_attn", bind, raising=False)
    obj = fixture(1)
    obj.draft_attn_layer_names = {"d"}
    obj.mtp_config = NS()
    obj.mtp.set_attn = lambda *args: bind(obj.mtp, *args)
    monkeypatch.setitem(obj.set_attn.__globals__, "set_current_vllm_config", lambda _: nullcontext())
    config = NS(kv_cache_groups=[NS(layer_names=["target", "m"]), NS(layer_names=["d"])])
    tables = NS(input_block_tables=[torch.ones(1), torch.ones(1)], slot_mappings=torch.zeros(2, 7))
    obj.set_attn(None, config, tables, None, None)
    assert obj.mtp.block_tables is tables
    obj.block_tables.slot_mappings.fill_(77)
    assert not tables.slot_mappings.any()
    tables.input_block_tables[1].fill_(123)
    assert obj.block_tables.input_block_tables[1].item() == 123


def test_mtp_config_does_not_change_scheduler(monkeypatch):
    model = NS(get_vocab_size=lambda: 13)
    cfg = NS(
        model_config=model,
        parallel_config=NS(),
        additional_config={"mtp1_dspark6": {}},
        speculative_config=NS(num_speculative_tokens=7),
        compilation_config=NS(static_forward_context={}),
    )
    monkeypatch.setitem(
        ext.make_mtp_config.__globals__, "SpeculativeConfig", lambda **kw: NS(**kw, draft_model_config=model)
    )
    native = ext.make_mtp_config(cfg, {})
    assert native.speculative_config.num_speculative_tokens == 1
    assert cfg.speculative_config.num_speculative_tokens == 7
    assert native.compilation_config is cfg.compilation_config
    assert "mtp1_dspark6" in cfg.additional_config and not native.additional_config
    with pytest.raises(ValueError, match="one native"):
        ext.make_mtp_config(cfg, {"num_speculative_tokens": 2})


def test_tree_slot_reordering_and_linear_isolation(monkeypatch):
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[2] / "vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp_tree.py"
    spec = importlib.util.spec_from_file_location("mock_spec.mtp_tree", path)
    tree = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tree)
    sent = []
    group = NS(broadcast=lambda x, src: sent.append(x.clone()) or x)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: group))
    monkeypatch.setitem(sys.modules, "mock_spec.mtp_tree", tree)
    obj = fixture(2)
    monkeypatch.setitem(obj._sample_sequential.__globals__, "__package__", "mock_spec")
    args = inputs(2)
    args[0].idx_mapping = torch.tensor([2, 0], dtype=torch.int32)
    linear = obj.propose(*args).clone()
    assert not sent
    obj.tree_enabled = True
    obj.tree_layout = torch.full((3, 16), -1, dtype=torch.int32)
    out = obj.propose(*args)
    assert torch.equal(out, linear)  # confident chain
    assert torch.equal(sent[0][:, 7:], obj.tree_layout[[2, 0]])
    assert (obj.tree_layout[1] == -1).all()
    assert len(sent) == 1
    obj.model.markov_bias = lambda prev: torch.zeros(len(prev), 13)
    obj.logits[:, 1] = 0.1
    out = obj.propose(*args)
    assert out[:, 0].tolist() == [8, 9]
    assert (obj.tree_layout[[2, 0], 2:8] == 1).all()
    assert len(sent) == 2


def test_tree_handoff_restores_mtp_rotary_and_compacts_hs(monkeypatch):
    import sys

    obj = fixture(1)
    args = inputs(1)
    order = torch.tensor([0, 1, 3, 5, 4, 5, 6, 7, 8, 9])
    args[0].mtp_tree = NS(done=True, compact=lambda x: x[order])
    args[0].positions = torch.arange(10)
    args[1]["m"].decode = NS(cos="tree", sin="tree")
    args[1]["m"].num_decode_tokens = 10
    args[3][:, 0] = torch.arange(10)
    args[4][0][:, 0] = torch.arange(10) + 10
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.rotary_embedding",
                        NS(get_cos_and_sin_mla=lambda x: (x + 10, x + 20), update_cos_sin=lambda x: None))
    obj.propose(*args)
    mtp, ds = [r[1] for r in obj.calls]
    assert torch.equal(mtp[1]["m"].decode.cos, torch.arange(10) + 10)
    assert args[1]["m"].decode.cos == "tree"
    assert torch.equal(mtp[3][:, 0], order.float())
    assert torch.equal(ds[4][0][:, 0], order.float() + 10)
