# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


class _StatefulDraftModel:
    def __init__(self):
        self.state_inputs = []
        self.hidden_inputs = []
        self.step_count = 0

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.zeros((hidden_states.shape[0], 4), dtype=torch.float32)

    def markov_init_state(self, batch_size: int) -> torch.Tensor:
        return torch.zeros((batch_size, 1), dtype=torch.float32)

    def markov_step(
        self,
        state: torch.Tensor,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.state_inputs.append(state.clone())
        self.hidden_inputs.append(hidden_states.clone())
        self.step_count += 1
        bias = torch.zeros((token_ids.shape[0], 4), dtype=torch.float32)
        bias[:, self.step_count - 1] = 10
        return state + 1, bias

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids


@pytest.mark.cpu_test
def test_sample_sequential_propagates_rnn_state_and_hidden_states():
    num_reqs = 2
    num_spec = 3
    hidden_size = 2
    num_sample = num_reqs * num_spec

    speculator = object.__new__(DSparkSpeculator)
    speculator.num_speculative_steps = num_spec
    speculator.sample_indices = torch.arange(num_sample)
    speculator.sample_idx_mapping = torch.zeros(num_sample, dtype=torch.int64)
    speculator.sample_pos = torch.arange(num_sample, dtype=torch.int64)
    speculator.draft_logits = None
    speculator.draft_tokens = torch.zeros((num_reqs, num_spec), dtype=torch.int64)
    speculator._anchor_idx = torch.arange(num_reqs) * num_spec
    speculator.input_buffers = SimpleNamespace(
        input_ids=torch.tensor([2, 5, 0, 0, 0, 0], dtype=torch.int64)
    )
    speculator.model = _StatefulDraftModel()

    head_hidden = torch.arange(
        num_sample * hidden_size, dtype=torch.float32
    ).view(num_sample, hidden_size)
    DSparkSpeculator._sample_sequential(speculator, num_reqs, head_hidden)

    assert speculator.model.step_count == num_spec
    for step, state in enumerate(speculator.model.state_inputs):
        assert torch.all(state == step)
    hidden_by_step = head_hidden.view(num_reqs, num_spec, hidden_size)
    for step, hidden in enumerate(speculator.model.hidden_inputs):
        assert torch.equal(hidden, hidden_by_step[:, step])
    assert torch.equal(
        speculator.draft_tokens,
        torch.arange(num_spec).expand(num_reqs, -1),
    )
