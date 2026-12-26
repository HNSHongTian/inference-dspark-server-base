# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests, also runnable without vllm/torch_npu."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

src = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/mtp_tree.py"
spec = importlib.util.spec_from_file_location("mtp_tree", src)
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)


def test_fixed_first_and_branches():
    logits = torch.full((2, 7, 64), -50.0)
    logits[:, 0, 1] = 1000
    logits[:, 1, 2:4] = torch.tensor([1.0, 0.95])
    logits[:, 2:] = 0
    seen = []

    def bias(x):
        seen.append(x.clone())
        result = torch.zeros(len(x), 64)
        result[x == 12, 4] = 9
        result[x == 13, 5] = 9
        return result

    model = NS(markov_embed=lambda x: x, markov_bias=bias, map_draft_to_target=lambda x: x + 10)
    wire = t.build_tree(model, logits, torch.tensor([30, 31]))
    assert wire.shape == (2, 23)
    assert wire[:, 0].tolist() == [30, 31]
    assert seen[0].tolist() == [30, 31]
    assert wire[0, 1:5].tolist() == [12, 14, 13, 15]
    assert wire[0, 7:13].tolist() == [-1, 0, 1, 2, 1, 4]
    assert wire[0, 15:21].tolist() == [0, 1, 2, 3, 2, 3]
    assert all(p >= 1 for p in wire[0, 9:15])


def test_chain_and_root_miss():
    ids = torch.arange(8).expand(3, 8)
    parents = ids - 1
    picks = (ids + 1).clone()
    picks[0, 0] = 45
    emitted, counts, _ = t.verify(picks, ids, parents, torch.tensor([8, 8, 4]))
    assert counts.tolist() == [1, 8, 4]
    assert emitted[0].tolist() == [45] + [0] * 7
    assert emitted[1].tolist() == list(range(1, 9))
    assert emitted[2].tolist() == [1, 2, 3, 4, 0, 0, 0, 0]


@pytest.mark.parametrize("nz", [True, False])
def test_verify_mla_and_compact(nz):
    torch.manual_seed(9)
    # Non-contiguous physical slots, one full tree, one truncated tree and prefill.
    parents = [-1, 0, 1, 1, 2, 3, 5, 4]
    depths = [0, 1, 2, 2, 3, 3, 4, 4]
    layout = torch.tensor([parents + depths] * 3)
    batch = NS(
        num_reqs=3,
        num_tokens=15,
        num_scheduled_tokens=np.array([8, 4, 3]),
        num_draft_tokens_per_req=np.array([7, 3, 0]),
        cu_num_logits=torch.tensor([0, 8, 12, 13], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8, 12, 15]),
        positions=torch.arange(15),
        input_ids=torch.arange(15, dtype=torch.int32),
        logits_indices=torch.tensor([*range(12), 14]),
    )
    step = t.TreeStep(batch, layout, 1)
    assert batch.positions.tolist() == depths + [8, 9, 10, 10, 12, 13, 14]
    assert step.visible[0, 6].nonzero().flatten().tolist() == [0, 1, 3, 5, 6]
    slots = torch.tensor([10, 11, 0, 1, 2, 3, 6, 7, 12, 13, 14, 15])
    meta = NS(
        num_decodes=2,
        decode=NS(seq_lens_list=[12, 9], block_table=torch.zeros(2, 4), actual_seq_lengths_q=[8, 12]),
        slot_mapping=slots,
        query_start_loc=batch.query_start_loc,
    )
    impl = NS(
        fa_quant_layer=False,
        num_kv_heads=1,
        enable_kv_nz=nz,
        scale=0.1,
        num_heads=2,
        head_padding=0,
        _v_up_proj=lambda x: x.transpose(0, 1),
    )
    q, rope = torch.randn(12, 2, 32), torch.randn(12, 2, 16)
    k, pe = torch.randn(12, 32), torch.randn(12, 16)

    def cache(values):
        data = torch.zeros(4, 4, 1, values.shape[-1])
        data.view(16, -1)[slots] = values
        if nz:
            data = data.view(4, 4, -1, 16).transpose(1, 2).contiguous().view_as(data)
        return data

    kc, pc = cache(k), cache(pe)
    prefix = torch.randn(12, 2, 32)
    lse = torch.randn(12, 2, 1)

    def fia(query, key, value, **kwargs):
        assert kwargs["actual_seq_kvlen"] == [5, 6]
        assert kwargs["return_softmax_lse"]
        return prefix.transpose(0, 1), lse

    output = step.attention(impl, q, rope, kc, pc, 4, meta, fia)
    for i in range(12):
        start = 0 if i < 8 else 8
        nodes = []
        node = i - start
        while node:
            nodes.append(node + start)
            node = parents[node]
        score = (q[i] @ k[nodes].T + rope[i] @ pe[nodes].T) * 0.1
        w = torch.cat([lse[i], score], 1).softmax(1)
        expected = w[:, :1] * prefix[i] + w[:, 1:] @ k[nodes]
        torch.testing.assert_close(output[i], expected)
    picks = torch.tensor([1, 3, 0, 5, 0, 6, 99, 0, 9, 11, 0, 45, 100])
    emitted, counts = step.finish(batch, picks, batch.input_ids[batch.logits_indices])
    assert counts.tolist() == [5, 3, 1]
    assert emitted[0, :5].tolist() == [1, 3, 5, 6, 99]
    assert emitted[1, :3].tolist() == [9, 11, 45]
    assert batch.positions.tolist() == list(range(15))
    assert batch.input_ids[:5].tolist() == [0, 1, 3, 5, 6]
    assert batch.input_ids[8:11].tolist() == [8, 9, 11]
    assert batch.input_ids[12:].tolist() == [12, 13, 14]
    for data, orig in [(kc, k), (pc, pe)]:
        torch.testing.assert_close(t.cache_rows(data, slots, 4, nz), orig[step.order[:12]])
    assert step.compact(torch.arange(15)).tolist() == batch.input_ids.tolist()


def test_invalid_modes():
    with pytest.raises(ValueError):
        t.validate_sampling(NS(temperature=1.0))
    with pytest.raises(ValueError):
        t.build_tree(None, torch.zeros(1, 6, 20), torch.zeros(1))


def test_random_tree_walk_matches_scalar_reference():
    rng = np.random.default_rng(91)
    size = 256
    parents = np.array([[-1, 0] + [rng.integers(1, i) for i in range(2, 8)] for _ in range(size)])
    widths = rng.integers(1, 9, size)
    ids = np.array([rng.permutation(8) for _ in range(size)])
    picks = rng.integers(0, 10, (size, 8))
    for i in range(size):
        for j in range(1, widths[i]):
            if rng.random() < 0.8:
                picks[i, parents[i, j]] = ids[i, j]
    output, counts, paths = t.verify(*map(torch.tensor, (picks, ids, parents, widths)))
    for i in range(size):
        node = 0
        emitted, accepted = [], []
        while node is not None:
            accepted.append(node)
            emitted.append(picks[i, node])
            node = next((j for j in range(1, widths[i]) if parents[i, j] == node and ids[i, j] == emitted[-1]), None)
        assert counts[i] == len(accepted)
        assert output[i, : counts[i]].tolist() == emitted
        assert paths[i, : counts[i]].tolist() == accepted
