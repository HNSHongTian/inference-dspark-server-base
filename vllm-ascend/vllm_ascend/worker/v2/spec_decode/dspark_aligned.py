# SPDX-License-Identifier: Apache-2.0
"""Opt-in Ascend V2 DSpark verifier for standard all-greedy batches."""

import torch
from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

from vllm_ascend.worker.v2.sample.gumbel import gumbel_sample

logger = init_logger(__name__)


def verify_prefix(picks, ids, cu, k):
    """Each packed segment has one anchor and 0..k drafts. Return the
    accepted prefix plus one correction or bonus, with int32 valid counts.
    """
    offsets = torch.arange(k + 1, device=picks.device, dtype=torch.long)
    start = cu[:-1].long().unsqueeze(1)
    last = cu[1:].long().unsqueeze(1) - 1
    # Clamp within each request, including prefill-only rows of length one.
    index = torch.minimum(start + offsets, last)
    chosen = picks[index]
    following = ids[torch.minimum(index + 1, last)]
    stop = (index == last) | (chosen != following)
    count = stop.float().argmax(dim=1).int() + 1
    return torch.where(offsets < count[:, None], chosen, 0), count


class AlignedGreedy:
    def __init__(self, native):
        self.native = native
        self.reported = False
        self.aligned_calls = 0
        self.fallback_calls = 0

    def __call__(self, logits, input_batch, draft_logits=None):
        native = self.native
        sampler = native.sampler
        states = sampler.sampling_states
        batch = input_batch
        # Use the same host metadata as SamplingStates.apply_temperature.
        # A mixed batch must never be forced into greedy sampling.
        if (
            draft_logits is not None
            or sampler.use_fp64_gumbel
            or (states.temperature.np[batch.idx_mapping_np] != 0).any()
        ):
            if getattr(batch, "mtp_tree", None) is not None:
                raise RuntimeError("Tree cannot use linear rejection or stochastic sampling")
            self.fallback_calls += 1
            return native(logits, batch, draft_logits)
        num_nans = rs.get_num_nans(logits) if sampler.compute_nans else None
        ids = batch.input_ids[batch.logits_indices]
        pos = batch.positions[batch.logits_indices]
        processed = sampler.apply_sampling_params(
            logits, batch.expanded_idx_mapping, batch.idx_mapping_np, pos, ids, batch.expanded_local_pos
        )
        picks = gumbel_sample(
            processed,
            batch.expanded_idx_mapping,
            states.temperature.gpu,
            states.seeds.gpu,
            pos,
            apply_temperature=False,
        )
        tree = getattr(batch, "mtp_tree", None)
        if tree is None:
            sampled, count = verify_prefix(picks, ids, batch.cu_num_logits, native.num_speculative_steps)
        else:
            from vllm.distributed import get_tp_group

            if batch.has_structured_output_reqs or sampler.returns_logprobs(batch.idx_mapping_np):
                raise ValueError("Tree requires plain greedy generation without logprobs")
            picks = get_tp_group().broadcast(picks.contiguous(), src=0)
            sampled, count = tree.finish(batch, picks, ids)
        logprobs = native._get_logprobs_tensors(
            batch,
            sampled,
            count,
            processed if sampler.logprobs_mode in ("processed_logprobs", "processed_logits") else logits,
        )
        count, rejected = rs.get_num_sampled_and_rejected(
            count, batch.seq_lens, batch.cu_num_logits, batch.idx_mapping, sampler.req_states.prefill_len.gpu
        )
        self.aligned_calls += 1
        if not self.reported:
            logger.info("DSpark aligned greedy active: K=%d", native.num_speculative_steps)
            self.reported = True
        return rs.SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs,
            num_nans=num_nans,
            num_sampled=count,
            num_rejected=rejected,
        )


def install_aligned_greedy(runner):
    spec = runner.speculative_config
    if spec is None or not spec.use_dspark() or not runner.is_last_pp_rank:
        return
    if spec.rejection_sample_method != "standard" or spec.draft_sample_method != "greedy":
        return
    if type(runner.rejection_sampler) is not rs.RejectionSampler:
        raise RuntimeError("DSpark aligned greedy requires the standard V2 RejectionSampler")
    runner.rejection_sampler = AlignedGreedy(runner.rejection_sampler)
