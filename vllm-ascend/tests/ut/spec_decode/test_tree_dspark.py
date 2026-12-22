import numpy as np
import torch

from tests.ut.base import TestBase
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendMetadata,
)
from vllm_ascend.worker.v2.spec_decode.tree.beam import BeamTreeBuilder
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout
from vllm_ascend.worker.v2.spec_decode.tree.reference import build_reference_tree
from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import (
    greedy_tree_reject_torch,
)
from vllm_ascend.worker.v2.spec_decode.tree.speculator import (
    AscendTreeSpeculator,
    _tree_temperature_requires_greedy,
)


def _layout(budget: int, num_reqs: int = 1) -> TreeLayout:
    return TreeLayout(
        tokens=torch.full((num_reqs, budget), -1, dtype=torch.long),
        depths=torch.zeros((num_reqs, budget), dtype=torch.int32),
        parents=torch.full((num_reqs, budget), -1, dtype=torch.int32),
        num_nodes=torch.zeros(num_reqs, dtype=torch.int32),
        visibility=torch.zeros((num_reqs, budget, budget), dtype=torch.bool),
        first_child=torch.full((num_reqs, budget + 1), -1, dtype=torch.int32),
        next_sibling=torch.full((num_reqs, budget + 1), -1, dtype=torch.int32),
    )


class TestBeamTreeBuilder(TestBase):
    def test_deferred_draft_seq_lens_are_exact_after_reject_correction(self):
        speculator = object.__new__(AscendTreeSpeculator)
        speculator._dsv4_dspark_draft = False
        speculator._draft_metadata_deferred_active = True
        speculator.max_num_reqs = 4
        speculator.num_query_per_req = 7
        speculator._draft_seq_lens_cpu = torch.empty(
            4,
            dtype=torch.int32,
        )
        speculator.input_batch = type(
            "InputBatch",
            (),
            {
                "num_reqs": 2,
                # Exact worker prefix + target tree query width.
                "seq_lens_cpu_upper_bound": torch.tensor(
                    [40, 80, 0, 0],
                    dtype=torch.int32,
                ),
            },
        )()
        speculator.num_rejected_tokens_cpu = torch.tensor(
            [25, 26, 0, 0],
            dtype=torch.int32,
        )
        speculator.num_rejected_tokens_event = object()

        kwargs = speculator._draft_metadata_kwargs()
        self.assertTrue(
            torch.equal(
                kwargs["parallel_draft_seq_lens_cpu"],
                torch.tensor([47, 87, 0, 0], dtype=torch.int32),
            )
        )

        class Event:
            def __init__(self):
                self.sync_count = 0

            def synchronize(self):
                self.sync_count += 1

        event = Event()
        metadata = AscendMetadata(
            seq_lens_list=kwargs["parallel_draft_seq_lens_cpu"].tolist(),
            pending_reject_cpu=speculator.num_rejected_tokens_cpu,
            pending_reject_event=event,
            pending_reject_num_reqs=2,
        )
        AscendAttentionBackendImpl._finalize_pending_draft_seq_lens(metadata)

        # Draft seq_lens must equal prefix + accepted target tokens + draft Q.
        # target query width is 33, so accepted counts are 8 and 7.
        self.assertEqual(metadata.seq_lens_list[:2], [22, 61])
        AscendAttentionBackendImpl._finalize_pending_draft_seq_lens(metadata)
        self.assertEqual(metadata.seq_lens_list[:2], [22, 61])
        self.assertEqual(event.sync_count, 1)

    def test_rejected_context_positions_match_reference(self):
        speculator = object.__new__(AscendTreeSpeculator)
        speculator._debug_context_calls = 0
        positions = torch.tensor(
            [10, 11, 12, 13, 20, 21, 22, 23],
            dtype=torch.int64,
        )
        expected = positions.clone()
        query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32)
        num_sampled = torch.tensor([2, 3], dtype=torch.int32)
        num_rejected = torch.tensor([2, 1], dtype=torch.int32)
        for req in range(2):
            start = int(query_start_loc[req])
            end = int(query_start_loc[req + 1])
            valid_end = start + int(num_sampled[req])
            destination = torch.arange(valid_end, end)
            expected[destination] = expected[valid_end - 1] + torch.arange(
                1,
                destination.numel() + 1,
            )

        speculator._prepare_rejected_context_positions(
            positions,
            query_start_loc,
            num_sampled,
            num_rejected,
            query_len=4,
        )

        self.assertTrue(torch.equal(positions, expected))

    def test_low_concurrency_graphs_cover_every_batch_size(self):
        speculator = object.__new__(AscendTreeSpeculator)
        speculator.max_num_reqs = 16
        speculator.num_query_per_req = 7
        speculator.query_cudagraph_manager = type(
            "Manager",
            (),
            {"_capture_descs": {}},
        )()

        self.assertEqual(
            speculator._draft_capture_num_reqs(),
            list(range(1, 17)),
        )

    def test_tree_temperature_check_uses_cpu_mirror(self):
        sampler = type(
            "Sampler",
            (),
            {
                "sampling_states": type(
                    "States",
                    (),
                    {
                        "temperature": type(
                            "Temperature",
                            (),
                            {"np": np.array([0.0, 0.5])},
                        )()
                    },
                )()
            },
        )()

        self.assertFalse(_tree_temperature_requires_greedy(sampler, [0]))
        self.assertTrue(_tree_temperature_requires_greedy(sampler, [1]))

    def test_pool_keeps_every_parent_child_edge(self):
        builder = BeamTreeBuilder(budget=8, topk=3)
        self.assertEqual(builder._pool_capacity(3, 4), 30)

    def test_budget_selection_is_topological_and_prefix_closed(self):
        budget = 7
        builder = BeamTreeBuilder(budget=budget, topk=2)
        draft_logits = torch.tensor(
            [
                [
                    [4.0, 3.0, 2.0, 1.0],
                    [4.0, 3.0, 2.0, 1.0],
                    [4.0, 3.0, 2.0, 1.0],
                ]
            ]
        )
        tree = builder.build(
            draft_logits,
            _layout(budget),
            root_token_ids=torch.tensor([0]),
            graph_safe=True,
        )

        self.assertEqual(int(tree.num_nodes[0]), budget)
        parents = tree.parents[0].tolist()
        for node, parent in enumerate(parents, start=1):
            self.assertGreaterEqual(parent, 0)
            self.assertLess(parent, node)

    def test_stateful_markov_step_advances_selected_frontier(self):
        class StatefulMarkovModel:
            def __init__(self):
                self.state_inputs = []
                self.step_hidden = []

            def markov_init_state(self, batch_size):
                return torch.zeros((batch_size, 2), dtype=torch.float32)

            def markov_step(self, state, token_ids, hidden_states):
                self.state_inputs.append(state.clone())
                self.step_hidden.append(hidden_states.clone())
                bias = torch.zeros((token_ids.shape[0], 4), dtype=torch.float32)
                bias[:, token_ids % 4] = 20.0
                return state + 1.0, bias

        model = StatefulMarkovModel()
        builder = BeamTreeBuilder(budget=6, topk=2, draft_model=model)
        draft_logits = torch.zeros((1, 3, 4), dtype=torch.float32)
        hidden = torch.arange(12, dtype=torch.float32).view(1, 3, 4)
        tree = builder.build(
            draft_logits,
            _layout(6),
            root_token_ids=torch.tensor([1]),
            draft_hidden=hidden,
            graph_safe=True,
        )

        self.assertEqual(len(model.state_inputs), 3)
        self.assertEqual(len(model.step_hidden), 3)
        self.assertEqual(int(tree.num_nodes[0]), 6)
        for depth, hidden_states in enumerate(model.step_hidden):
            self.assertTrue(
                torch.equal(
                    hidden_states,
                    hidden[0, depth].expand(hidden_states.shape[0], -1),
                )
            )

    def test_builder_matches_reference_candidate_policy(self):
        class IdentityMarkovModel:
            def markov_init_state(self, batch_size):
                return torch.zeros((batch_size, 2), dtype=torch.float32)

            def markov_step(self, state, token_ids, hidden_states):
                bias = torch.zeros((token_ids.shape[0], 8), dtype=torch.float32)
                bias[torch.arange(token_ids.shape[0]), token_ids % 8] = 3.0
                return state, bias

            def map_draft_to_target(self, token_ids):
                return token_ids

        model = IdentityMarkovModel()
        logits = torch.tensor(
            [
                [
                    [4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0],
                    [3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0],
                    [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0],
                ]
            ]
        )
        hidden = torch.zeros((1, 3, 4), dtype=torch.float32)
        root = torch.tensor([1])
        builder = BeamTreeBuilder(budget=6, topk=2, draft_model=model)
        actual = builder.build(
            logits,
            _layout(6),
            root_token_ids=root,
            draft_hidden=hidden,
            graph_safe=True,
        )
        expected_tokens, expected_parents, expected_depths = build_reference_tree(
            model,
            draft_logits=logits,
            draft_hidden=hidden,
            root_token_ids=root,
            top_k=2,
            max_nodes=6,
        )

        self.assertTrue(
            torch.equal(actual.tokens[0, :6], expected_tokens)
        )
        self.assertTrue(
            torch.equal(actual.parents[0, :6], expected_parents)
        )
        self.assertTrue(
            torch.equal(actual.depths[0, :6], expected_depths)
        )


class TestGreedyTreeRejection(TestBase):
    def test_follows_matching_children_then_emits_bonus(self):
        tree = _layout(3)
        tree.tokens[0] = torch.tensor([7, 8, 9])
        tree.first_child[0, 0] = 1
        tree.first_child[0, 1] = 2
        tree.first_child[0, 2] = 3

        target_token_ids = torch.tensor([7, 8, 9, 99])
        target_logits = torch.full((1, 4, 100), -100.0)
        target_logits[0, torch.arange(4), target_token_ids] = 100.0
        sampled = torch.full((1, 4), -1, dtype=torch.long)
        path = torch.full((1, 3), -1, dtype=torch.long)

        result = greedy_tree_reject_torch(
            tree,
            target_logits,
            num_speculative_tokens=3,
            path_node_ids=path,
            sampled_token_ids=sampled,
        )

        self.assertEqual(result[0].tolist(), [7, 8, 9, 99])
        self.assertEqual(path[0].tolist(), [1, 2, 3])

    def test_stops_at_first_missing_child(self):
        tree = _layout(2)
        tree.tokens[0] = torch.tensor([7, 8])
        tree.first_child[0, 0] = 1
        tree.next_sibling[0, 1] = 2

        target_token_ids = torch.tensor([7, 9, 6])
        target_logits = torch.full((1, 3, 100), -100.0)
        target_logits[0, torch.arange(3), target_token_ids] = 100.0
        sampled = torch.full((1, 3), -1, dtype=torch.long)
        path = torch.full((1, 2), -1, dtype=torch.long)

        result = greedy_tree_reject_torch(
            tree,
            target_logits,
            num_speculative_tokens=2,
            path_node_ids=path,
            sampled_token_ids=sampled,
        )

        self.assertEqual(result[0].tolist(), [7, 9, -1])
        self.assertEqual(path[0].tolist(), [1, -1])
