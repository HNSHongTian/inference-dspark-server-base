#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from typing import Any, cast

import torch
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
    DSparkSpeculator,
)

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_wrapper


logger = init_logger(__name__)


class AscendDSparkSpeculator(DSparkSpeculator):
    _speculator_name = "DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self.input_batch: InputBatch | None = None
        hf = self.draft_model_config.hf_config
        logger.info(
            "[DSpark Phase0] V2 chain block_size=%s configured_sample_from_anchor=%s "
            "dspark_bonus_anchor=%s runtime_sample_from_anchor=%s num_query_per_req=%d "
            "num_speculative_steps=%d mask_id=%s",
            getattr(hf, "block_size", None),
            getattr(hf, "sample_from_anchor", None),
            getattr(hf, "dspark_bonus_anchor", None),
            self.sample_from_anchor,
            self.num_query_per_req,
            self.num_speculative_steps,
            self.parallel_drafting_token_id,
        )
        self._phase0_pending = vllm_config.model_config.enforce_eager

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        super().init_cudagraph_manager(cudagraph_mode)
        # The Ascend graph manager is patched onto the upstream module and
        # created by super().init_cudagraph_manager without a speculator ref.
        # It needs this speculator to update full-graph params, so set it here.
        self.query_cudagraph_manager.speculator = self
        self.query_cudagraph_manager.update_stream = self.update_stream

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        self._context_slot_mappings = self._context_slot_mappings.to(torch.int32)  # type: ignore[has-type]
        # npu needs attn_backends to update full graph params in run_fullgraph.
        attn_backends: dict[str, type[AttentionBackend]] = {}
        active_layer_names = self.draft_attn_layer_names
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            layer_names = kv_cache_group_spec.layer_names
            if active_layer_names is not None:
                layer_names = list(active_layer_names.intersection(layer_names))

            layer_type = cast(type[Any], AttentionLayerBase)
            attn_layers = get_layers_from_vllm_config(self.vllm_config, layer_type, layer_names)

            for layer_name in layer_names:
                attn_backends[layer_name] = attn_layers[layer_name].get_attn_backend()

        self.attn_backends = attn_backends

    # The signature is split on vllm_version_is: v0.26.0's
    # _build_draft_attn_metadata does not accept seq_lens_cpu_upper_bound /
    # step; d02df748bf+ does.
    if vllm_version_is("0.26.0"):

        def build_draft_attn_metadatas(self, num_reqs_padded, seq_lens_cpu_upper_bound):
            num_tokens_padded = num_reqs_padded * self.num_query_per_req
            assert self.input_batch is not None
            with build_attn_metadata_wrapper():
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=self.input_batch.num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    num_tokens_padded=num_tokens_padded,
                    causal=self._group_causal,
                )
            return [attn_metadata]
    else:

        def build_draft_attn_metadatas(self, num_reqs_padded, seq_lens_cpu_upper_bound):
            num_tokens_padded = num_reqs_padded * self.num_query_per_req
            assert self.input_batch is not None
            with build_attn_metadata_wrapper():
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=self.input_batch.num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    num_tokens_padded=num_tokens_padded,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=self.num_query_per_req,
                    causal=self._group_causal,
                )
            return [attn_metadata]

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        num_tokens_across_dp: torch.Tensor | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
    ) -> torch.Tensor:
        self.input_batch = input_batch
        with build_attn_metadata_wrapper():
            result = super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                num_tokens_across_dp,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile=is_profile,
            )
        if self._phase0_pending and not (dummy_run or is_profile) and input_batch.num_reqs == 1:
            # Eager diagnostic only. Copy one short vector, never log token IDs.
            q = self.num_query_per_req
            k = self.num_speculative_steps
            ids = self.input_buffers.input_ids[:q]
            idx = input_batch.idx_mapping[:1].long()
            row = torch.cat([
                num_sampled[:1].reshape(-1).long(),
                (ids[:1] == last_sampled.reshape(-1)[idx]).long(),
                (ids[1:] == self.parallel_drafting_token_id).all().reshape(1).long(),
                self.input_buffers.positions[:q].long(),
                self.sample_indices[:k].long(),
                self.sample_pos[:k].long(),
            ]).cpu().tolist()
            if row[0] > 0:  # skip intermediate prefill chunks
                self._phase0_pending = False
                # Retain the first real query before later rounds reuse the buffers.
                self._phase0_snapshot = {
                    "anchor_ok": bool(row[1]),
                    "masks_ok": bool(row[2]),
                    "query_positions": row[3:3 + q],
                    "sample_indices": row[3 + q:3 + q + k],
                    "sample_positions": row[3 + q + k:],
                }
                logger.info(
                    "[DSpark Phase0] anchor_ok=%s masks_ok=%s query_positions=%s "
                    "sample_indices=%s sample_positions=%s",
                    bool(row[1]), bool(row[2]), row[3:3 + q],
                    row[3 + q:3 + q + k], row[3 + q + k:],
                )
        return result
