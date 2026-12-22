# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch import nn

from vllm.model_executor.models import qwen3_dspark


class _Embedding(nn.Embedding):
    def __init__(self, num_embeddings: int, embedding_dim: int, prefix: str = ""):
        super().__init__(num_embeddings, embedding_dim)


class _LMHead(nn.Linear):
    def __init__(self, num_embeddings: int, embedding_dim: int, prefix: str = ""):
        super().__init__(embedding_dim, num_embeddings, bias=False)


class _ReplicatedLinear(nn.Linear):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        return_bias: bool = True,
        prefix: str = "",
    ):
        assert not return_bias
        super().__init__(input_size, output_size, bias=bias)


def _make_head(
    monkeypatch: pytest.MonkeyPatch,
    *,
    head_type: str,
) -> qwen3_dspark.DSparkMarkovHead:
    monkeypatch.setattr(qwen3_dspark, "VocabParallelEmbedding", _Embedding)
    monkeypatch.setattr(qwen3_dspark, "ParallelLMHead", _LMHead)
    monkeypatch.setattr(qwen3_dspark, "ReplicatedLinear", _ReplicatedLinear)
    return qwen3_dspark.DSparkMarkovHead(
        vocab_size=17,
        draft_vocab_size=11,
        markov_rank=4,
        prefix="markov_head",
        hidden_size=6,
        head_type=head_type,
    )


def _apply_bias(head: qwen3_dspark.DSparkMarkovHead, values: torch.Tensor):
    return head.bias(values, lambda module, x: module(x))


@pytest.mark.cpu_test
def test_rnn_markov_head_matches_training_state_update(monkeypatch):
    head = _make_head(monkeypatch, head_type="rnn")
    assert {"joint_proj.weight", "joint_proj.bias"} <= set(
        name for name, _ in head.named_parameters()
    )

    torch.manual_seed(0)
    prev_token_ids = torch.tensor([1, 7, 13])
    hidden_states = torch.randn(3, 4, 6)
    expected_state = head.init_state(batch_size=3)
    actual_state = head.init_state(batch_size=3)
    assert torch.count_nonzero(actual_state) == 0

    expected_biases = []
    reset_second_bias = None
    for step in range(4):
        prev_emb = head.embed(prev_token_ids)
        joint = head.joint_proj(
            torch.cat(
                [expected_state, prev_emb, hidden_states[:, step]], dim=-1
            )
        )
        gate_raw, candidate, output = joint.chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        expected_state = (
            gate * expected_state
            + (1.0 - gate) * torch.tanh(candidate)
        )
        expected_biases.append(_apply_bias(head, torch.tanh(output)))

        next_actual_state, actual_output = head.step(
            actual_state,
            prev_emb,
            hidden_states[:, step],
        )
        torch.testing.assert_close(next_actual_state, expected_state)
        torch.testing.assert_close(
            _apply_bias(head, actual_output),
            expected_biases[-1],
        )
        actual_state = next_actual_state
        if step == 1:
            _, reset_second_output = head.step(
                head.init_state(batch_size=3),
                prev_emb,
                hidden_states[:, step],
            )
            reset_second_bias = _apply_bias(head, reset_second_output)

    assert torch.count_nonzero(actual_state) > 0
    assert reset_second_bias is not None
    assert not torch.allclose(expected_biases[1], reset_second_bias)


@pytest.mark.cpu_test
def test_vanilla_markov_head_does_not_create_rnn_projection(monkeypatch):
    head = _make_head(monkeypatch, head_type="vanilla")
    assert not hasattr(head, "joint_proj")

    tokens = torch.tensor([2, 5])
    state = head.init_state(batch_size=2)
    next_state, output = head.step(
        state,
        head.embed(tokens),
        torch.randn(2, 6),
    )

    assert next_state is state
    torch.testing.assert_close(output, head.embed(tokens))
