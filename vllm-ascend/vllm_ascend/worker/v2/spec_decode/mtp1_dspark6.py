# SPDX-License-Identifier: Apache-2.0
"""Opt-in Ascend V2 eager MTP1 + DSpark6 for Xing4."""

import json
from copy import copy

import torch
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.parallel_state import prepare_communication_buffer_for_model
from vllm.logger import init_logger

from .dspark.speculator import AscendDSparkSpeculator
from .mtp.speculator import AscendMTPSpeculator

logger = init_logger(__name__)


def sample_block(model, logits, first, out, history=None):
    """All IDs crossing the Markov boundary are in target vocabulary space."""
    if logits.shape[:2] != out.shape or out.ndim != 2 or first.shape != out.shape[:1] or out.shape[1] < 1:
        raise ValueError("Expected logits [B,K,V], first [B], output [B,K]")
    out[:, 0] = first
    prev = first
    for i in range(1, out.shape[1]):
        if history is not None:
            history.append(prev)
        bias = model.markov_bias(model.markov_embed(prev))
        prev = model.map_draft_to_target((logits[:, i] + bias).argmax(dim=-1))
        out[:, i] = prev
    return out


def make_mtp_config(config, options):
    # Share the worker's static_forward_context so the KV planner sees both
    # drafters. Never mutate the scheduler's seven-token speculative config.
    spec = dict(options)
    spec.setdefault("method", "mtp")
    spec.setdefault("num_speculative_tokens", 1)
    if spec["method"] != "mtp" or spec["num_speculative_tokens"] != 1:
        raise ValueError("Only one native MTP token is supported")
    if spec.get("draft_sample_method", "greedy") != "greedy":
        raise ValueError("MTP must use greedy proposals")
    mtp = copy(config)
    mtp.additional_config = dict(config.additional_config)
    mtp.additional_config.pop("mtp1_dspark6")
    mtp.additional_config.pop("enable_tree_mtp_dspark", None)
    mtp.speculative_config = SpeculativeConfig(
        target_model_config=config.model_config,
        target_parallel_config=config.parallel_config,
        **spec,
    )
    native = mtp.speculative_config
    if native.method != "mtp" or native.num_speculative_tokens != 1:
        raise ValueError("The installed backend did not select native one-step MTP")
    if native.draft_model_config.get_vocab_size() != config.model_config.get_vocab_size():
        raise ValueError("MTP and target vocabularies must match")
    return mtp


def draft_groups(config, ds, mtp):
    if not ds or not mtp or ds & mtp:
        raise ValueError("Missing or overlapping draft attention layers")
    groups = {}
    for gid, group in enumerate(config.kv_cache_groups):
        for name in group.layer_names:
            if name in ds or name in mtp:
                if name in groups:
                    raise ValueError(f"Duplicate KV group for {name}")
                groups[name] = gid
    missing = (ds | mtp) - groups.keys()
    if missing:
        raise ValueError(f"Missing draft KV layers: {missing}")
    return groups


class AscendMTP1DSpark6(AscendDSparkSpeculator):
    _speculator_name = "MTP1+DSpark6"

    def __init__(self, vllm_config, device):
        opts = dict(vllm_config.additional_config["mtp1_dspark6"])
        self.trace = opts.pop("trace", None)
        mtp_opts = opts.pop("mtp", {})
        if opts:
            raise ValueError(f"Unknown mtp1_dspark6 keys: {sorted(opts)}")
        parallel = vllm_config.parallel_config
        if not vllm_config.model_config.enforce_eager or parallel.pipeline_parallel_size != 1:
            raise ValueError("Use --enforce-eager and PP=1")
        if parallel.enable_eplb or vllm_config.kv_transfer_config is not None:
            raise ValueError("Disable EPLB and disaggregated KV transfer for hybrid drafting")
        if self.trace and (parallel.data_parallel_size != 1 or vllm_config.scheduler_config.max_num_seqs != 1):
            raise ValueError("Trace requires DP=max_num_seqs=1")
        super().__init__(vllm_config, device)
        hf = self.draft_model_config.hf_config
        if (
            self.speculative_config.draft_sample_method != "greedy"
            or self.num_speculative_steps < 1
            or self.draft_logits is not None
            or getattr(hf, "markov_head_type", "vanilla") != "vanilla"
        ):
            raise ValueError("Expected greedy DSpark with positive candidate count, vanilla Markov")
        self.tree_enabled = vllm_config.additional_config.get("enable_tree_mtp_dspark") is True
        if self.tree_enabled:
            from .mtp_tree import WIDTH

            if (
                self.trace or self.num_speculative_steps != WIDTH - 1 or not self.sample_from_anchor
                or getattr(hf, "block_size", None) != WIDTH - 1
                or self.speculative_config.rejection_sample_method != "standard"
                or not vllm_config.additional_config.get("dspark_aligned_greedy")
                or vllm_config.model_config.use_fp64_gumbel
                or parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1
            ):
                raise ValueError("Tree requires anchor-first B7, AlignedGreedy, CP=1 and no linear trace")
            self.tree_layout = torch.zeros((self.max_num_reqs, WIDTH * 2), dtype=torch.int32, device=device)
            self.tree_layout[:, 0] = -1
            self.tree_calls = 0
            logger.info("Tree MTP+DSpark enabled: Verify-8 = anchor + MTP + 6 best-first nodes")
        self._first = None
        self._trace_now = False
        self._reported = False
        try:
            self.mtp_config = make_mtp_config(vllm_config, mtp_opts)
        except Exception as exc:
            raise RuntimeError(
                "MTP1+DSpark6 could not configure native MTP. Check the Xing4 model "
                "registration and first run standalone method=mtp with one token."
            ) from exc
        config = self.mtp_config.speculative_config.draft_model_config.hf_config
        if config.architectures != ["DeepSeekMTPModel"] or config.num_nextn_predict_layers != 1:
            raise ValueError("Expected one native Xing4 MTP layer")
        if "Xing4_0ForCausalLM" not in vllm_config.model_config.hf_config.architectures:
            raise ValueError("Hybrid MTP1 requires Xing4_0ForCausalLM")
        with set_current_vllm_config(self.mtp_config):
            self.mtp = AscendMTPSpeculator(self.mtp_config, device)

    def load_model(self, target_model):
        registry = self.vllm_config.compilation_config.static_forward_context
        original = dict(registry)
        super().load_model(target_model)
        ds_layers = {name: registry[name] for name in self.draft_attn_layer_names}
        with set_current_vllm_config(self.mtp_config):
            self.mtp.load_model(target_model)
            if self.mtp_config.load_config.load_format != "dummy":
                prepare_communication_buffer_for_model(self.mtp.model)
        ds, mtp = self.draft_attn_layer_names, self.mtp.draft_attn_layer_names
        if any(registry.get(name) is not layer for name, layer in (original | ds_layers).items()):
            raise RuntimeError("Hybrid registration replaced an existing layer")
        if ds != set(self.model.get_draft_kv_cache_layer_names()) or len(mtp) != 1:
            raise RuntimeError(f"Unexpected hybrid layer registration: {ds=} {mtp=}")
        if not ds or not mtp or ds & mtp:
            raise RuntimeError(f"Expected independent attention layers, DSpark={ds}, MTP={mtp}")
        logger.info("Hybrid registration %s", json.dumps({"mtp": sorted(mtp), "dspark": sorted(ds)}))
        logger.info(
            "MTP1+DSpark6 loaded. MTP=%s layers=%s DSpark=%s layers=%s",
            type(self.mtp.model).__name__,
            sorted(mtp),
            type(self.model).__name__,
            sorted(ds),
        )

    def set_attn(self, model_state, kv_cache_config, block_tables, target_input_buffers, target_attn_groups):
        ds, mtp = self.draft_attn_layer_names, self.mtp.draft_attn_layer_names
        self.cache_groups = draft_groups(kv_cache_config, ds, mtp)
        # The scheduler owns block allocation, rollback and reclamation. Keep
        # live references to its tables, but never overwrite target/MTP slots
        # with the seven-query DSpark scratch mapping.
        query_tables = copy(block_tables)
        query_tables.slot_mappings = torch.full_like(block_tables.slot_mappings, -1)
        tail = (target_input_buffers, target_attn_groups)
        super().set_attn(model_state, kv_cache_config, query_tables, *tail)
        with set_current_vllm_config(self.mtp_config):
            self.mtp.set_attn(model_state, kv_cache_config, block_tables, *tail)
        if set(self.draft_kv_cache_group_ids) != {self.cache_groups[name] for name in ds}:
            raise RuntimeError("DSpark KV group routing mismatch")

    def validate_bound_caches(self):
        registry = self.vllm_config.compilation_config.static_forward_context
        owners = {}
        for name, gid in self.cache_groups.items():
            cache = registry[name].kv_cache
            tensors = cache if isinstance(cache, (tuple, list)) else [cache]
            if not tensors or any(not isinstance(x, torch.Tensor) or not x.numel() for x in tensors):
                raise RuntimeError(f"Unbound KV cache: {name}")
            # Distinct groups can share physical pages through vLLM's block
            # allocator. Two layers in the same group cannot share a write.
            for tensor in tensors:
                key = (gid, tensor.data_ptr())
                if key in owners and owners[key] != name:
                    raise RuntimeError(f"Aliased KV layers in group {gid}: {owners[key]}, {name}")
                owners[key] = name
        if self.block_tables.slot_mappings.data_ptr() == self.mtp.block_tables.slot_mappings.data_ptr():
            raise RuntimeError("DSpark and MTP must not alias slot buffers")
        self._validated_cache_groups = dict(self.cache_groups)
        logger.info("Hybrid KV independent_slots=True groups=%s", json.dumps(self.cache_groups))

    def init_cudagraph_manager(self, cudagraph_mode):
        if cudagraph_mode != CUDAGraphMode.NONE:
            raise ValueError("MTP1+DSpark6 requires graph mode NONE")
        super().init_cudagraph_manager(cudagraph_mode)
        self.mtp.update_stream = self.update_stream
        self.mtp.init_cudagraph_manager(cudagraph_mode)

    def propose(
        self,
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
        num_tokens_across_dp=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
    ):
        if not aux_hidden_states:
            raise RuntimeError("Missing DSpark auxiliary target states")
        if last_hidden_states.shape[-1] != self.mtp.hidden_states.shape[-1]:
            raise RuntimeError(
                f"Target returned width {last_hidden_states.shape[-1]}, MTP expects "
                f"{self.mtp.hidden_states.shape[-1]}. Check Xing4 hc_mult and "
                "get_mtp_target_hidden_states. Do not reshape or repeat hidden states."
            )
        if not (dummy_run or is_profile) and attn_metadata is not None:
            missing = self.mtp.draft_attn_layer_names.difference(attn_metadata)
            if missing:
                raise RuntimeError(f"Missing MTP attention metadata for {missing}")
        tree = getattr(input_batch, "mtp_tree", None)
        if tree is not None:
            if not tree.done:
                raise RuntimeError("Tree verification was bypassed")
            last_hidden_states = tree.compact(last_hidden_states)
            aux_hidden_states = [tree.compact(h) for h in aux_hidden_states]
        self._tree_requests = (
            input_batch.idx_mapping
            if getattr(self, "tree_enabled", False) and not (dummy_run or is_profile)
            else None
        )
        common = (input_batch, attn_metadata, slot_mappings, last_hidden_states)
        tail = (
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
        )
        # Ascend updates seq_lens after MTP forward. Its metadata may be
        # shared with the verifier, so isolate the objects before updating.
        names = self.mtp.draft_attn_layer_names
        metadata = (
            None
            if attn_metadata is None
            else {name: copy(value) for name, value in attn_metadata.items() if name in names}
        )
        slots = (
            None if slot_mappings is None else {name: value for name, value in slot_mappings.items() if name in names}
        )
        if not (dummy_run or is_profile) and (not metadata or not slots or names.difference(slots)):
            raise RuntimeError("Missing MTP metadata or KV slots")
        if tree is not None:
            # MTP prefill reuses verifier metadata. Its cached rotary tensors
            # still refer to tree depths, even after restoring batch.positions.
            from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla, update_cos_sin

            update_cos_sin(input_batch.positions)
            for meta in metadata.values():
                meta.decode = copy(meta.decode)
                positions = input_batch.positions[:meta.num_decode_tokens].long()
                meta.decode.input_positions = positions
                meta.decode.cos, meta.decode.sin = get_cos_and_sin_mla(positions)
                meta.mtp_tree = None
        self._trace_now = bool(self.trace and not (dummy_run or is_profile))
        if self._trace_now:
            self._target_slots = next(iter(slots.values()))
            self._slot_snapshot = self._target_slots.clone()
        first = self.mtp.propose(input_batch, metadata, slots, last_hidden_states, None, *tail, is_profile=is_profile)
        if first.shape != (input_batch.num_reqs, 1):
            raise RuntimeError(f"Expected one MTP token per request, got {first.shape}")
        self._first = first[:, 0]
        try:
            result = super().propose(*common, aux_hidden_states, *tail, is_profile=is_profile)
            if not self._reported and not (dummy_run or is_profile):
                logger.info(
                    "MTP1+DSpark6 active. target width=%d aux_count=%d candidates=%s",
                    last_hidden_states.shape[-1],
                    len(aux_hidden_states),
                    tuple(result.shape),
                )
                self._forward_snapshot = {
                    "target_width": last_hidden_states.shape[-1],
                    "aux_count": len(aux_hidden_states),
                    "candidates": list(result.shape),
                }
                self._reported = True
            return result
        finally:
            self._first = None
            self._trace_now = False

    def _sample_sequential(self, num_reqs, head_hidden):
        if self._first is None:
            raise RuntimeError("Missing MTP proposal")
        # Keep native query layout. Candidate zero predicts the token AFTER
        # the anchor in both layouts. MTP seeds the remaining Markov chain.
        k = self.num_speculative_steps
        hidden = head_hidden[self.sample_indices[: num_reqs * k]]
        logits = self.model.compute_draft_logits(hidden).view(num_reqs, k, -1)
        if getattr(self, "_tree_requests", None) is not None:
            from vllm.distributed import get_tp_group
            from .mtp_tree import build_tree

            wire = build_tree(self.model, logits, self._first)
            get_tp_group().broadcast(wire, src=0)
            self.draft_tokens[:num_reqs].copy_(wire[:, :k])
            self.tree_layout[self._tree_requests[:num_reqs].long()] = wire[:, k:]
            return
        history = [] if self._trace_now else None
        out = sample_block(self.model, logits, self._first, self.draft_tokens[:num_reqs], history)
        if self._trace_now and num_reqs:
            # Diagnostic only. Recompute a vanilla DSpark chain on the SAME backbone
            # output. Never copy logits or hidden states to the host.
            anchor = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
            bias = self.model.markov_bias(self.model.markov_embed(anchor))
            first = self.model.map_draft_to_target((logits[:, 0] + bias).argmax(dim=-1))
            base = sample_block(self.model, logits, first, torch.empty_like(out))
            if get_tensor_model_parallel_rank() != 0:
                return
            mtp_anchor = self.mtp.input_buffers.input_ids[self.mtp.last_token_indices[:1].long()]
            # MTP shifts input IDs left by one, keeping the predecessor's
            # position. _prefill compacts that position to the first row.
            mtp_pos = int(self.mtp.input_buffers.positions[0].item()) + 1
            if not torch.equal(anchor[:1], mtp_anchor) or mtp_pos != int(self.sample_pos[0].item()) - 1:
                raise RuntimeError("MTP and DSpark anchors differ")
            query_slots = self.block_tables.slot_mappings[self.draft_kv_cache_group_ids, : self.num_query_per_req]
            slots_ok = (
                torch.equal(self._target_slots, self._slot_snapshot)
                and bool((self._target_slots[self.mtp.last_token_indices[:1].long()] >= 0).all().item())
                and bool((query_slots >= 0).all().item())
                and bool((query_slots.sort(dim=-1).values.diff(dim=-1) > 0).all().item())
            )
            row = {
                "slots_ok": slots_ok,
                "mtp_anchor": int(mtp_anchor[0].item()),
                "mtp_anchor_pos": mtp_pos,
                "markov_inputs": torch.stack(history, dim=1)[0].tolist() if history else [],
                "sample_positions": self.sample_pos[:k].tolist(),
                "anchor_pos": int(self.sample_pos[0].item()) - 1,
                "anchor": int(anchor[0].item()),
                "mtp1": int(self._first[0].item()),
                f"dspark{k}": base[0].tolist(),
                f"hybrid{k}": out[0].tolist(),
            }
            with open(self.trace, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
