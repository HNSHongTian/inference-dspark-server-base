# SPDX-License-Identifier: Apache-2.0
"""Eager Xing4 Verify-8. Physical KV slots stay linear until verification."""

import torch

WIDTH = 8
FREE = WIDTH - 2
SHORTLIST = 64


def build_tree(model, logits, first):
    """Return target IDs (without root), parents and RoPE depths in TP wire order."""
    batch, steps, vocab = logits.shape
    if steps != WIDTH - 1 or vocab < FREE or first.shape != (batch,):
        raise ValueError("Tree MTP+DSpark requires B7 and one MTP token per request")
    device = logits.device
    tokens = torch.zeros((batch, WIDTH), dtype=torch.long, device=device)
    parents = torch.full_like(tokens, -1)
    depths = torch.zeros_like(tokens)
    tokens[:, 1] = first
    parents[:, 1] = 0
    depths[:, 1] = 1
    # Each pop appends at most the remaining budget: 6+5+4+3+2+1.
    capacity = FREE * (FREE + 1) // 2
    scores = torch.full((batch, capacity), -torch.inf, device=device, dtype=torch.float32)
    pool = torch.zeros_like(scores, dtype=torch.long)
    sources = torch.zeros_like(pool)
    prefix = scores.new_zeros(batch, 1)
    rows = torch.arange(batch, device=device)
    offset = 0
    for parent in range(1, WIDTH - 1):
        remaining = WIDTH - parent - 1
        bias = model.markov_bias(model.markov_embed(tokens[:, parent]))
        base = logits[rows, depths[:, parent]]
        values, ids = (base + bias).topk(min(SHORTLIST, vocab), dim=-1)
        lp = values.float().log_softmax(-1)
        span = slice(offset, offset + remaining)
        scores[:, span] = prefix + lp[:, :remaining]
        pool[:, span] = model.map_draft_to_target(ids[:, :remaining].reshape(-1)).view(batch, remaining)
        sources[:, span] = parent
        offset += remaining
        prefix, pop = scores.max(dim=1, keepdim=True)
        scores.scatter_(1, pop, -torch.inf)
        src = sources.gather(1, pop)
        tokens[:, parent + 1] = pool.gather(1, pop).flatten()
        parents[:, parent + 1] = src.flatten()
        depths[:, parent + 1] = depths.gather(1, src).flatten() + 1
    return torch.cat((tokens[:, 1:], parents, depths), dim=1).int().contiguous()


def visibility(parents):
    cols = torch.arange(WIDTH, device=parents.device)
    node = cols.expand_as(parents)
    visible = node[:, :, None] == cols
    for _ in range(WIDTH - 1):
        node = parents.gather(1, node.clamp_min(0))
        visible |= node[:, :, None] == cols
    return visible


def verify(picks, ids, parents, widths):
    """Walk only children of the current node. Last prediction seeds next round."""
    cols = torch.arange(WIDTH, device=picks.device)
    node = torch.zeros_like(widths)
    live = widths > 0
    emitted, path, counts = [], [], torch.zeros_like(widths)
    for _ in range(WIDTH):
        chosen = picks.gather(1, node[:, None]).flatten()
        emitted.append(torch.where(live, chosen, 0))
        path.append(torch.where(live, node, len(path)))
        counts = counts + live.long()
        match = (parents == node[:, None]) & (ids == chosen[:, None]) & (cols < widths[:, None])
        live = live & match.any(1)
        node = match.int().argmax(1)
    return torch.stack(emitted, 1), counts.int(), torch.stack(path, 1)


def cache_rows(cache, slots, block_size, nz, values=None):
    """Gather/scatter split MLA cache rows. NZ stores D/16 before the block offset."""
    blocks, offsets = slots // block_size, slots % block_size
    if nz:
        data = cache.view(cache.shape[0], -1, block_size, 16).transpose(1, 2)
    else:
        data = cache.view(cache.shape[0], block_size, -1)
    if values is None:
        return data[blocks, offsets].reshape(slots.numel(), -1)
    data[blocks, offsets] = values.reshape(-1, *data.shape[2:])


def merge_tree(q, rope, key, pe, output, lse, visible, scale):
    """FIA already includes the root. Merge all visible non-root keys in FP32."""
    score = (q.float() @ key.float().transpose(1, 2) + rope.float() @ pe.float().transpose(1, 2)) * scale
    score.masked_fill_(~visible[:, None, 1:], -torch.inf)
    weights = torch.cat((lse.float(), score), dim=-1).softmax(-1)
    return (weights[..., :1] * output.float() + weights[..., 1:] @ key.float()).to(output.dtype)


class TreeStep:
    """One target forward. The planner may reorder requests or truncate the final tree."""

    def __init__(self, batch, layout, layers):
        self.layers = layers
        self.caches = []
        self.done = False
        self.sizes = batch.num_scheduled_tokens.tolist()
        if any(k and size != k + 1 for k, size in zip(batch.num_draft_tokens_per_req, self.sizes)):
            raise RuntimeError("Tree verify needs one anchor per scheduled draft segment")
        self.last_tree = max(i for i, k in enumerate(batch.num_draft_tokens_per_req) if k)
        self.parents = layout[:, :WIDTH].long()
        self.cols = torch.arange(WIDTH, device=layout.device)
        self.widths = batch.cu_num_logits[: batch.num_reqs + 1].long().diff()
        self.starts = batch.query_start_loc[: batch.num_reqs].long()
        self.visible = visibility(self.parents)
        self.original = batch.positions.clone()
        self.decode_indices = None
        self.logit_rows = batch.logits_indices.long()
        self.req = torch.repeat_interleave(
            torch.arange(batch.num_reqs, device=layout.device), self.widths, output_size=self.logit_rows.numel()
        )
        self.local = torch.arange(self.req.numel(), device=layout.device) - batch.cu_num_logits[self.req]
        depth = layout[self.req, WIDTH + self.local]
        # Slot mapping was computed with the original contiguous positions.
        batch.positions[self.logit_rows] += (depth - self.local).to(batch.positions.dtype)

    def attention(self, impl, q, rope, key, pe, block, meta, fia):
        """FIA sees history + root only. Non-root staged KVs are masked by ancestry."""
        n = meta.num_decodes
        sizes = self.sizes[:n]
        total = sum(sizes)
        if (
            self.last_tree >= n
            or max(sizes) > WIDTH
            or total != q.shape[0]
            or impl.fa_quant_layer
            or impl.num_kv_heads != 1
        ):
            raise RuntimeError("Tree requires eager unquantized single-KV-head MLA decode, widths 1..8")
        decode = meta.decode
        prefix = [int(length) - size + 1 for length, size in zip(decode.seq_lens_list[:n], sizes)]
        if len(prefix) != n or min(prefix) < 1:
            raise RuntimeError("Invalid tree prefix length")
        slots = meta.slot_mapping[:total].long().reshape(-1)
        nz = impl.enable_kv_nz
        q = q.view(total, impl.num_heads, -1).contiguous()
        rope = rope.view(total, impl.num_heads, -1).contiguous()
        if impl.head_padding:
            pad = (0, 0, 0, impl.head_padding)
            q = torch.nn.functional.pad(q, pad)
            rope = torch.nn.functional.pad(rope, pad)

        def paged(x):
            return x.view(x.shape[0], 1, -1, block, 16) if nz else x.view(x.shape[0], 1, block, -1)

        k = paged(key)
        out, lse = fia(
            q,
            k,
            k,
            query_rope=rope,
            key_rope=paged(pe),
            num_query_heads=q.shape[1],
            num_key_value_heads=1,
            input_layout="TND_NTD",
            atten_mask=None,
            sparse_mode=0,
            softmax_scale=impl.scale,
            block_table=decode.block_table[:n],
            block_size=block,
            actual_seq_qlen=decode.actual_seq_lengths_q,
            actual_seq_kvlen=prefix,
            return_softmax_lse=True,
        )
        if out.shape != (q.shape[1], total, q.shape[-1]) or lse.shape != (*q.shape[:2], 1):
            raise RuntimeError(f"Unexpected TND_NTD output or LSE layout: {out.shape}, {lse.shape}")
        if self.decode_indices is None:
            lengths = meta.query_start_loc[: n + 1].long().diff()
            row = torch.repeat_interleave(torch.arange(n, device=q.device), lengths, output_size=total)
            local = torch.arange(total, device=q.device) - self.starts[row]
            idx = self.starts[:n, None] + torch.minimum(self.cols[1:], lengths[:, None] - 1)
            visible = self.visible[row, local]
            # Short prefill chunks classified as decode still use causal attention.
            visible = torch.where(self.widths[row, None] > 1, visible, self.cols <= local[:, None])
            self.decode_indices = idx[row], visible
        idx, visible = self.decode_indices
        staged_k = cache_rows(key, slots, block, nz)
        staged_pe = cache_rows(pe, slots, block, nz)
        self.caches.append((key, pe, slots, block, nz, staged_k, staged_pe))
        suffix, suffix_pe = staged_k[idx], staged_pe[idx]
        merged = merge_tree(q, rope, suffix, suffix_pe, out.transpose(0, 1), lse, visible, impl.scale)
        return impl._v_up_proj(merged[:, : impl.num_heads].transpose(0, 1).contiguous())

    def finish(self, batch, picks, ids):
        if len(self.caches) != self.layers:
            raise RuntimeError(f"Tree MLA ran on {len(self.caches)}/{self.layers} target layers")
        idx = batch.cu_num_logits[: batch.num_reqs, None] + torch.minimum(self.cols, self.widths[:, None] - 1)
        sampled, counts, path = verify(picks[idx], ids[idx], self.parents, self.widths)
        source = self.logit_rows[batch.cu_num_logits[self.req] + path[self.req, self.local]]
        order = torch.arange(batch.num_tokens, device=ids.device)
        order[self.logit_rows] = source
        for key, pe, slots, block, nz, staged_k, staged_pe in self.caches:
            # Gather first: a branch can move into a physical sibling slot.
            for cache, staged in ((key, staged_k), (pe, staged_pe)):
                cache_rows(cache, slots, block, nz, staged[order[: slots.numel()]])
        self.caches.clear()
        self.done = True
        self.order = order
        batch.positions.copy_(self.original)
        batch.input_ids[: batch.num_tokens].copy_(batch.input_ids[order])
        return sampled, counts

    def compact(self, tensor):
        if tensor.shape[0] == self.order.numel():
            return tensor.index_select(0, self.order)
        result = tensor.clone()
        result[: self.order.numel()] = tensor.index_select(0, self.order)
        return result


def validate_sampling(params):
    # Linear penalty histories would include siblings from unrelated branches.
    if (
        params is None
        or params.temperature != 0
        or params.logprobs is not None
        or params.prompt_logprobs is not None
        or params.min_tokens
        or params.frequency_penalty
        or params.presence_penalty
        or params.repetition_penalty != 1
        or getattr(params, "bad_words", None)
        or getattr(params, "structured_outputs", None)
        or getattr(params, "thinking_token_budget", None) is not None
        or getattr(params, "logprob_token_ids", None)
    ):
        raise ValueError(
            "Tree MTP+DSpark needs greedy sampling without history penalties, grammar, min_tokens or logprobs"
        )
