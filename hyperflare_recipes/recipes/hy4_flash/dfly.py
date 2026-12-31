# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""5-layer KV-Share/Index-Share DFly2 draft model and stochastic speculative round."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from b12x.attention import sparse_mla

from hyperflare_recipes.components.bf12_csr import (
    BF12CSRProjection,
    is_bf12_csr_weight,
    with_bf12_csr_compilation_variant,
)
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_batch import Metadata, prepare_batch, row_rotary_offsets
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
)
from ignition.components.state import gather_rows, save_hidden
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.tuning import declare, register_finalizer

from .attention import MLA_SCALE, QK_HEAD_DIM, split_kv_b_weights
from .config import (
    HIDDEN_SIZE,
    KV_LORA_RANK,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    Q_LORA_RANK,
    SPARSE_HEADS,
    VOCABULARY,
    V_HEAD_DIM,
    dense_activation_mode,
)
from .pool import PAGE_TOKENS, SPARSE_RECORD_BYTES, SWA_RECORD_WIDTH
from .rotary import InterleavedMRoPE


def _prepare_dfly_projection(source, weight, output, *, session, name, workspace, activation_mode):
    """Prepare a DFly2/2.1 bounded-M (M <= 64) projection, supporting bit-exact BF12 + CSR."""
    if is_bf12_csr_weight(weight):
        return BF12CSRProjection(source, weight, output, session=session, name=name)
    return prepare_projection(
        source,
        weight,
        output,
        session=session,
        name=name,
        workspace=workspace,
        activation_mode=activation_mode,
    )


def combine_three_way_lse(
    out_hist: torch.Tensor,
    lse_hist: torch.Tensor,
    out_blk: torch.Tensor,
    lse_blk: torch.Tensor,
    sink: torch.Tensor,
    selected_lengths: torch.Tensor,
) -> torch.Tensor:
    """Combine target history attention, causal draft block attention, and learnable sink in FP32."""
    has_hist = (selected_lengths > 0)[:, None] & torch.isfinite(lse_hist)
    safe_lse_hist = torch.where(has_hist, lse_hist, float("-inf"))
    sink_row = sink[None, :]
    max_lse = torch.maximum(torch.maximum(safe_lse_hist, lse_blk), sink_row)
    w_hist = torch.where(has_hist, torch.exp(safe_lse_hist - max_lse), 0.0)
    w_blk = torch.exp(lse_blk - max_lse)
    w_sink = torch.exp(sink_row - max_lse)
    denom = (w_hist + w_blk + w_sink).unsqueeze(-1)
    return ((w_hist.unsqueeze(-1) * out_hist.float() + w_blk.unsqueeze(-1) * out_blk.float()) / denom).to(
        out_hist.dtype
    )


def resolve_logical_slots(
    logical_tokens: torch.Tensor,
    page_tables: torch.Tensor,
    active: torch.Tensor,
    *,
    page_tokens: int = PAGE_TOKENS,
) -> torch.Tensor:
    """Resolve logical token positions ``[B, K]`` through live ``page_tables [B, blocks]`` to physical KV slots."""
    valid = active[:, None] & (logical_tokens >= 0)
    safe_tok = logical_tokens.clamp_min(0).long()
    blocks = page_tables.shape[1]
    page_idx = safe_tok // page_tokens
    in_bounds = page_idx < blocks
    phys_page = page_tables.gather(1, page_idx.clamp(0, blocks - 1)).long()
    valid = valid & in_bounds & (phys_page >= 0)
    slots = phys_page * page_tokens + (safe_tok % page_tokens)
    return torch.where(valid, slots.to(torch.int32), -1)


@dataclass(frozen=True)
class DFlyScratch:
    """Reusable scratch buffers for 5-layer DFly2/DFly2.1 block proposal and correction."""

    embedding: torch.Tensor
    mtp_concat: torch.Tensor
    mtp_fused: torch.Tensor
    hidden: torch.Tensor
    normalized: torch.Tensor
    projected: torch.Tensor
    projected_fused: torch.Tensor
    q_resid: torch.Tensor
    kv_nope: torch.Tensor
    q_raw: torch.Tensor
    q_abs: torch.Tensor
    attended_hist: torch.Tensor
    lse_hist: torch.Tensor
    expanded: torch.Tensor
    gate: torch.Tensor
    o_proj_out: torch.Tensor
    o_proj_reduced: torch.Tensor
    attn_out: torch.Tensor
    mlp: MLPScratch
    mlp_reduced: torch.Tensor
    visible: torch.Tensor
    selected_slots: torch.Tensor
    selected_lengths: torch.Tensor
    corr_concat: torch.Tensor
    corr_gate_up: torch.Tensor
    corr_inter: torch.Tensor
    hc_out: torch.Tensor | None
    lc_gu_hidden: torch.Tensor | None
    lc_low: torch.Tensor | None
    lc_local_delta: torch.Tensor | None
    lc_delta: torch.Tensor | None
    step_hidden: torch.Tensor
    head_hidden: torch.Tensor
    head_local_logits: torch.Tensor
    head_logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        batch: int,
        query_width: int,
        intermediate_size: int,
        corr_intermediate_size: int,
        topk: int,
        device: torch.device,
        *,
        shard,
        num_steps: int | None = None,
        logit_correction_rank: int | None = None,
        num_heads: int = SPARSE_HEADS,
    ) -> DFlyScratch:
        tokens = batch * query_width
        head_rows = batch * num_steps if (logit_correction_rank is not None and num_steps is not None) else batch
        first, last = shard.padded_partition(VOCABULARY, alignment=64)
        local_vocab = last - first

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        corr_w = max(1, corr_intermediate_size)
        return cls(
            embedding=zeros(tokens, HIDDEN_SIZE),
            mtp_concat=zeros(batch, 2 * HIDDEN_SIZE),
            mtp_fused=zeros(batch, HIDDEN_SIZE),
            hidden=zeros(tokens, HIDDEN_SIZE),
            normalized=zeros(tokens, HIDDEN_SIZE),
            projected=zeros(tokens, Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM),
            projected_fused=zeros(tokens, Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM + num_heads * V_HEAD_DIM),
            q_resid=zeros(tokens, Q_LORA_RANK),
            kv_nope=zeros(tokens, KV_LORA_RANK),
            q_raw=zeros(tokens, num_heads, QK_HEAD_DIM),
            q_abs=zeros(tokens, num_heads, SWA_RECORD_WIDTH),
            attended_hist=zeros(tokens, num_heads, KV_LORA_RANK),
            lse_hist=zeros(tokens, num_heads, dtype=torch.float32),
            expanded=zeros(tokens, num_heads, V_HEAD_DIM),
            gate=zeros(tokens, num_heads * V_HEAD_DIM),
            o_proj_out=zeros(tokens, HIDDEN_SIZE),
            o_proj_reduced=zeros(tokens, HIDDEN_SIZE),
            attn_out=zeros(tokens, HIDDEN_SIZE),
            mlp=MLPScratch.allocate(tokens, HIDDEN_SIZE, intermediate_size, device),
            mlp_reduced=zeros(tokens, HIDDEN_SIZE),
            visible=zeros(tokens, dtype=torch.int32),
            selected_slots=torch.full((tokens, topk), -1, dtype=torch.int32, device=device),
            selected_lengths=zeros(tokens, dtype=torch.int32),
            corr_concat=zeros(batch, 2 * HIDDEN_SIZE),
            corr_gate_up=zeros(batch, 2 * corr_w),
            corr_inter=zeros(batch, corr_w),
            hc_out=zeros(batch, HIDDEN_SIZE) if logit_correction_rank is None else None,
            lc_gu_hidden=zeros(head_rows, 2 * corr_w) if logit_correction_rank is not None else None,
            lc_low=zeros(batch, logit_correction_rank) if logit_correction_rank is not None else None,
            lc_local_delta=zeros(batch, local_vocab) if logit_correction_rank is not None else None,
            lc_delta=zeros(batch, VOCABULARY) if logit_correction_rank is not None else None,
            step_hidden=zeros(batch, HIDDEN_SIZE),
            head_hidden=zeros(head_rows, HIDDEN_SIZE),
            head_local_logits=zeros(head_rows, local_vocab, dtype=torch.bfloat16),
            head_logits=zeros(head_rows, VOCABULARY, dtype=torch.bfloat16),
        )


class PreparedDFlyLayer:
    """One causal DFly2 layer reusing target KV cache and sparse indices without mutating them."""

    def __init__(
        self,
        draft_index: int,
        target_kv_layer: int,
        weights,
        scratch: DFlyScratch,
        pool,
        rotary: InterleavedMRoPE,
        *,
        batch: int,
        width: int,
        topk: int,
        eps: float,
        session,
        name: str,
        workspace,
        max_cache_pages: int | None = None,
        runtime=None,
        coordinator=None,
        sharded: bool = False,
    ):
        self.draft_index = draft_index
        self.target_kv_layer = target_kv_layer
        self.pool = pool
        self.rotary = rotary
        self.batch = batch
        self.width = width
        self.cache = pool.latent_cache(target_kv_layer)
        self.sink = weights.attention["sink"]  # [num_heads] FP32
        self.num_heads = int(self.sink.shape[0])
        self.sharded = bool(sharded or weights.attention.get("sharded_heads", self.num_heads < SPARSE_HEADS))
        tokens = batch * width
        device = scratch.hidden.device

        self.input_norm = PreparedRMSNorm(
            scratch.hidden,
            weights.input_norm,
            scratch.normalized,
            eps=eps,
            session=session,
            name=f"{name}.input_norm",
        ).functional()
        a = weights.attention
        dense_mode = dense_activation_mode(session)
        self.fused_gate = bool(a.get("fused_gate", False))
        proj_buf = scratch.projected_fused if self.fused_gate else scratch.projected
        self.qkv_a = _prepare_dfly_projection(
            scratch.normalized,
            a["qkv_a"],
            proj_buf,
            session=session,
            name=f"{name}.qkv_a",
            workspace=workspace,
            activation_mode=dense_mode,
        ).functional(session=session)
        self.q_norm = PreparedRMSNorm(
            scratch.projected[:, :Q_LORA_RANK],
            a["q_norm"],
            scratch.q_resid,
            eps=eps,
            session=session,
            name=f"{name}.q_norm",
        ).functional()
        self.kv_norm = PreparedRMSNorm(
            scratch.projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
            a["kv_norm"],
            scratch.kv_nope,
            eps=eps,
            session=session,
            name=f"{name}.kv_norm",
        ).functional()
        self.q_b = _prepare_dfly_projection(
            scratch.q_resid,
            a["q_b"],
            scratch.q_raw.view(tokens, -1),
            session=session,
            name=f"{name}.q_b",
            workspace=workspace,
            activation_mode=dense_mode,
        ).functional(session=session)

        absorb_w, expand_w, batched_cls = split_kv_b_weights(a["kv_b"], self.num_heads)
        self.query_absorption = batched_cls(
            scratch.q_raw[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
            absorb_w,
            scratch.q_abs[:, :, :KV_LORA_RANK].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        ).functional(session=session)
        self.value_expansion = batched_cls(
            scratch.attended_hist.transpose(0, 1),
            expand_w,
            scratch.expanded.transpose(0, 1),
            major="k",
            session=session,
            name=f"{name}.expand_value",
        ).functional(session=session)

        self.gate_proj = (
            None
            if self.fused_gate
            else _prepare_dfly_projection(
                scratch.normalized,
                a["gate"],
                scratch.gate,
                session=session,
                name=f"{name}.gate",
                workspace=workspace,
                activation_mode=dense_mode,
            ).functional(session=session)
        )
        self.o_proj = _prepare_dfly_projection(
            scratch.expanded.view(tokens, -1),
            a["o_proj"],
            scratch.o_proj_out,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            activation_mode=dense_mode,
        ).functional(session=session)
        self.attn_reduction = (
            PreparedAllReduce(
                scratch.o_proj_out,
                scratch.o_proj_reduced,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.o_reduce",
            ).functional(session=session)
            if (self.sharded and runtime is not None)
            else None
        )
        self.post_proj_norm = (
            PreparedRMSNorm(
                scratch.o_proj_reduced if self.attn_reduction is not None else scratch.o_proj_out,
                a["post_proj_norm"],
                scratch.attn_out,
                eps=eps,
                session=session,
                name=f"{name}.post_proj_norm",
            ).functional()
            if a.get("post_proj_norm") is not None
            else None
        )

        max_kv_rows = max(self.cache.shape[0], 4 * (max_cache_pages or 0)) * 64
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=self.num_heads,
            max_q_rows=tokens,
            max_width=topk,
            softmax_scale=MLA_SCALE,
            max_batch=tokens,
            max_kv_rows=max_kv_rows,
            kv_dtype=torch.uint8,
            head_dim=SWA_RECORD_WIDTH,
            v_head_dim=KV_LORA_RANK,
            page_size=64,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=SPARSE_RECORD_BYTES,
            return_lse=True,
            lse_scale="natural",
            has_attention_sink=False,
            mode="decode",
        )
        self.history_attention = PreparedSparseMLA(
            scratch.q_abs,
            self.cache,
            scratch.selected_slots,
            scratch.visible,
            scratch.selected_lengths,
            scratch.attended_hist,
            caps=caps,
            session=session,
            name=f"{name}.history_attn",
            workspace=workspace,
            lse=scratch.lse_hist,
        ).functional(session=session)

        self.post_attn_norm = PreparedRMSNorm(
            scratch.hidden,
            weights.post_attn_norm,
            scratch.normalized,
            eps=eps,
            session=session,
            name=f"{name}.post_attn_norm",
        ).functional()
        if is_bf12_csr_weight(weights.mlp.gate_up) or is_bf12_csr_weight(weights.mlp.down):
            from b12x.norm.hyperconnection import api as hyperconnection
            from b12x.preparation import PreparedCall

            self.mlp = None
            self.mlp_gate_up = _prepare_dfly_projection(
                scratch.normalized,
                weights.mlp.gate_up,
                scratch.mlp.gate_up,
                session=session,
                name=f"{name}.mlp.gate_up",
                workspace=workspace,
                activation_mode=dense_mode,
            ).functional(session=session)
            self.mlp_down = _prepare_dfly_projection(
                scratch.mlp.intermediate,
                weights.mlp.down,
                scratch.mlp.output,
                session=session,
                name=f"{name}.mlp.down",
                workspace=workspace,
                activation_mode=dense_mode,
            ).functional(session=session)
            mlp_gu_buf = scratch.mlp.gate_up
            mlp_inter_buf = scratch.mlp.intermediate
            self._mlp_inter_shape = tuple(mlp_inter_buf.shape)
            self.mlp_act_plan = hyperconnection.plan(
                hyperconnection.Caps(
                    device=device,
                    max_tokens=tokens,
                    hidden_size=mlp_inter_buf.shape[1],
                    streams=1,
                    lowrank=1,
                    dtype=mlp_gu_buf.dtype,
                ),
                invocation={"operation": "swiglu", "limit": float("inf"), "round_silu": False},
            )
            declare(
                session,
                (
                    self.mlp_act_plan.request(
                        name=f"{name}.mlp.activation",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.launch(
                                mlp_gu_buf,
                                mlp_inter_buf,
                                limit=float("inf"),
                                round_silu=False,
                            )
                        ),
                    ),
                ),
            )
        else:
            self.mlp_gate_up = self.mlp_down = self.mlp_act_plan = None
            self._mlp_inter_shape = ()
            self.mlp = PreparedMLP(
                scratch.normalized,
                weights.mlp,
                scratch.mlp.gate_up,
                scratch.mlp.intermediate,
                scratch.mlp.output,
                session=session,
                name=f"{name}.mlp",
                workspace=workspace,
                round_silu=False,
                activation_mode=dense_mode,
            ).functional(session=session)
        self.mlp_reduction = (
            PreparedAllReduce(
                scratch.mlp.output,
                scratch.mlp_reduced,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.mlp_reduce",
            ).functional(session=session)
            if (self.sharded and runtime is not None)
            else None
        )

    def bf12_targets(self) -> tuple[object, ...]:
        return tuple(
            p
            for p in (self.qkv_a, self.q_b, self.gate_proj, self.o_proj, self.mlp_gate_up, self.mlp_down)
            if p is not None
        )

    def rebind_pages(self) -> None:
        self.cache = self.pool.latent_cache(self.target_kv_layer)
        self.history_attention.rebind_cache(self.cache)

    def __call__(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        selected_slots: torch.Tensor,
        visible: torch.Tensor,
        selected_lengths: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        tokens = hidden.shape[0]
        b, w = self.batch, self.width
        dtype = hidden.dtype

        normed = self.input_norm(hidden)
        projected = self.qkv_a(normed)
        base_end = Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM
        q_resid = self.q_norm(projected[:, :Q_LORA_RANK])
        kv_nope = self.kv_norm(projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK])
        k_rope = projected[:, Q_LORA_RANK + KV_LORA_RANK : base_end]
        gate = projected[:, base_end : base_end + self.num_heads * V_HEAD_DIM] if self.fused_gate else None

        q_raw = self.q_b(q_resid).view(tokens, self.num_heads, QK_HEAD_DIM)
        q_nope, q_rope = q_raw.split((QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM), dim=-1)
        q_rope = self.rotary.apply(q_rope, cos, sin)
        k_rope = self.rotary.apply(k_rope, cos, sin)

        q_absorbed = torch.empty((tokens, self.num_heads, SWA_RECORD_WIDTH), dtype=dtype, device=hidden.device)
        q_absorbed[:, :, KV_LORA_RANK:].copy_(q_rope)
        self.query_absorption(
            q_nope.transpose(0, 1),
            output=q_absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
        )

        # 1. Sparse history attention over the reused target KV cache (no target mutation).
        out_hist, lse_hist = self.history_attention(
            q_absorbed, selected_slots, visible, selected_lengths, cache=self.cache
        )

        # 2. Exact FP32 causal self-attention over this layer's own [B, W] draft block.
        q_blk = q_absorbed.view(b, w, self.num_heads, SWA_RECORD_WIDTH).transpose(1, 2).float()
        k_blk = torch.cat((kv_nope, k_rope), dim=-1).view(b, 1, w, SWA_RECORD_WIDTH).float()
        v_blk = kv_nope.view(b, 1, w, KV_LORA_RANK).float()
        scores_blk = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * MLA_SCALE
        scores_blk = scores_blk.masked_fill(~causal_mask[None, None, :, :], float("-inf"))
        lse_blk = torch.logsumexp(scores_blk, dim=-1)
        probs_blk = torch.exp(scores_blk - lse_blk.unsqueeze(-1))
        out_blk = torch.matmul(probs_blk, v_blk).transpose(1, 2).reshape(tokens, self.num_heads, KV_LORA_RANK)
        lse_blk = lse_blk.transpose(1, 2).reshape(tokens, self.num_heads)

        # 3. Exact 3-way LogSumExp combine of target history, causal draft block, and learnable sink.
        attended = combine_three_way_lse(out_hist, lse_hist, out_blk, lse_blk, self.sink, selected_lengths)

        expanded_buf = torch.empty((tokens, self.num_heads, V_HEAD_DIM), dtype=dtype, device=hidden.device)
        self.value_expansion(attended.transpose(0, 1), output=expanded_buf.transpose(0, 1))
        expanded = expanded_buf.view(tokens, -1)
        if gate is None:
            gate = self.gate_proj(normed)
        gated = (expanded * torch.sigmoid(gate)).contiguous()
        attn_proj = self.o_proj(gated)
        if self.attn_reduction is not None:
            attn_proj = self.attn_reduction(attn_proj)
        hidden = hidden + (attn_proj if self.post_proj_norm is None else self.post_proj_norm(attn_proj))

        normed_mlp = self.post_attn_norm(hidden)
        if self.mlp is not None:
            mlp_out = self.mlp(normed_mlp)
        else:
            gu = self.mlp_gate_up(normed_mlp)
            inter = torch.empty(self._mlp_inter_shape, dtype=normed_mlp.dtype, device=normed_mlp.device)
            torch.ops.b12x.hyperconnection_swiglu(gu, inter, float("inf"), False, self.mlp_act_plan.handle)
            mlp_out = self.mlp_down(inter)
        if self.mlp_reduction is not None:
            mlp_out = self.mlp_reduction(mlp_out)
        hidden = hidden + mlp_out
        return hidden


class PreparedDFlyDraft:
    """5-layer DFly2/DFly2.1 block proposal backbone + sequential hidden- or logit-correction head."""

    def __init__(
        self,
        weights,
        pool,
        *,
        batch: int,
        width: int,
        session,
        name: str,
        workspace,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        max_cache_pages: int | None = None,
        sharded: bool = False,
    ):
        assert weights.draft is not None and weights.config.draft is not None
        draft_cfg = weights.config.draft
        draft_w = weights.draft
        self.weights = weights
        self.pool = pool
        self.batch = batch
        self.verify_width = width
        self.num_steps = width - 1
        self.query_width = draft_cfg.query_width(width)
        self.width = self.query_width
        self.slot_offset = draft_cfg.slot_offset
        self.mask_token_id = draft_cfg.mask_token_id
        self.topk = draft_cfg.target_index_topk
        self.eps = float(draft_cfg.rms_norm_eps)
        self.enable_hidden_correction = bool(draft_cfg.enable_hidden_correction)
        self.enable_logit_correction = bool(draft_cfg.enable_logit_correction)
        if (
            self.enable_logit_correction
            and draft_cfg.logit_correction_num_slots is not None
            and self.num_steps > draft_cfg.logit_correction_num_slots
        ):
            raise ValueError(
                f"DFly2.1 logit_correction_num_slots ({draft_cfg.logit_correction_num_slots}) "
                f"is smaller than draft steps ({self.num_steps})"
            )
        device = weights.embedding.device
        tokens = batch * self.query_width

        corr_inter = (
            draft_cfg.logit_correction_intermediate_size
            if self.enable_logit_correction
            else draft_cfg.hidden_correction_intermediate_size
        ) or HIDDEN_SIZE
        first_layer_heads = int(draft_w.layers[0].attention["sink"].shape[0])
        dfly_sharded = bool(sharded or draft_w.layers[0].attention.get("sharded_heads", first_layer_heads < SPARSE_HEADS))
        first_mlp_down = draft_w.layers[0].mlp.down
        local_dfly_inter = (
            int(first_mlp_down.shape[1]) if isinstance(first_mlp_down, torch.Tensor) else int(first_mlp_down.in_features)
        )
        self.scratch = DFlyScratch.allocate(
            batch,
            self.query_width,
            local_dfly_inter,
            corr_inter,
            self.topk,
            device,
            shard=weights.shard,
            num_steps=self.num_steps,
            logit_correction_rank=draft_cfg.logit_correction_rank if self.enable_logit_correction else None,
            num_heads=first_layer_heads,
        )
        self.rotary = InterleavedMRoPE(weights.config, device)
        self.causal_mask = torch.tril(torch.ones((self.query_width, self.query_width), dtype=torch.bool, device=device))

        if getattr(weights, "host_embedding", False):
            self.host_block_embed = weights.embedding_gather(rows=tokens, noise_token=self.mask_token_id)
            self.host_step_embed = weights.embedding_gather(rows=batch)
            self.block_embed = None
            self.step_embed = None
        else:
            self.host_block_embed = None
            self.host_step_embed = None
            self.block_embed = PreparedEmbedding(
                weights.embedding,
                torch.zeros(tokens, dtype=torch.int64, device=device),
                self.scratch.embedding,
                session=session,
                name=f"{name}.embed",
            ).functional(session=session, dynamic_inputs=True)
            self.step_embed = PreparedEmbedding(
                weights.embedding,
                torch.zeros(batch, dtype=torch.int64, device=device),
                self.scratch.step_hidden,
                session=session,
                name=f"{name}.step_embed",
            ).functional(session=session, dynamic_inputs=True)

        # Anchor fusion: slot0 (Hy4.0) or fuse012 (Hy4.1) over slots 0..2.
        self.mtp_enorm = PreparedRMSNorm(
            self.scratch.step_hidden,
            draft_w.mtp_enorm,
            self.scratch.step_hidden,
            eps=self.eps,
            session=session,
            name=f"{name}.mtp_enorm",
        ).functional()
        self.mtp_hnorm = PreparedRMSNorm(
            self.scratch.step_hidden,
            draft_w.mtp_hnorm,
            self.scratch.step_hidden,
            eps=self.eps,
            session=session,
            name=f"{name}.mtp_hnorm",
        ).functional()
        dense_mode = dense_activation_mode(session)
        self.mtp_eh_proj = _prepare_dfly_projection(
            self.scratch.mtp_concat,
            draft_w.mtp_eh_proj,
            self.scratch.mtp_fused,
            session=session,
            name=f"{name}.mtp_eh_proj",
            workspace=workspace,
            activation_mode=dense_mode,
        ).functional(session=session)
        self.mtp_gate = draft_w.mtp_gate
        self.mtp_gate1 = draft_w.mtp_gate1
        self.mtp_gate2 = draft_w.mtp_gate2

        self.layers = tuple(
            PreparedDFlyLayer(
                d,
                draft_cfg.target_kv_layers[d],
                draft_w.layers[d],
                self.scratch,
                pool,
                self.rotary,
                batch=batch,
                width=self.query_width,
                topk=self.topk,
                eps=self.eps,
                session=session,
                name=f"{name}.l{d}",
                workspace=workspace,
                max_cache_pages=max_cache_pages,
                runtime=runtime,
                coordinator=coordinator,
                sharded=dfly_sharded,
            )
            for d in range(draft_cfg.layers)
        )
        self.final_norm = PreparedRMSNorm(
            self.scratch.hidden,
            draft_w.final_norm,
            self.scratch.hidden,
            eps=self.eps,
            session=session,
            name=f"{name}.final_norm",
        ).functional()

        self.corr_act_plan = None
        self._corr_inter_shape = tuple(self.scratch.corr_inter.shape)
        if self.enable_hidden_correction or self.enable_logit_correction:
            from b12x.norm.hyperconnection import api as hyperconnection
            from b12x.preparation import PreparedCall

            corr_gate_up_buf = self.scratch.corr_gate_up
            corr_inter_buf = self.scratch.corr_inter
            self.corr_act_plan = hyperconnection.plan(
                hyperconnection.Caps(
                    device=device,
                    max_tokens=batch,
                    hidden_size=corr_inter_buf.shape[1],
                    streams=1,
                    lowrank=1,
                    dtype=corr_gate_up_buf.dtype,
                ),
                invocation={"operation": "swiglu", "limit": float("inf"), "round_silu": False},
            )
            declare(
                session,
                (
                    self.corr_act_plan.request(
                        name=f"{name}.corr.activation",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.launch(
                                corr_gate_up_buf,
                                corr_inter_buf,
                                limit=float("inf"),
                                round_silu=False,
                            )
                        ),
                    ),
                ),
            )

        self.hc_hidden_norm = self.hc_embed_norm = self.hc_gate_up = self.hc_down = None
        if self.enable_hidden_correction:
            # Hidden correction (DFly2.0): hidden + down(silu(gate(cat)) * up(cat))
            self.hc_hidden_norm = PreparedRMSNorm(
                self.scratch.step_hidden,
                draft_w.hc_hidden_norm,
                self.scratch.step_hidden,
                eps=self.eps,
                session=session,
                name=f"{name}.hc_hnorm",
            ).functional()
            self.hc_embed_norm = PreparedRMSNorm(
                self.scratch.step_hidden,
                draft_w.hc_embed_norm,
                self.scratch.step_hidden,
                eps=self.eps,
                session=session,
                name=f"{name}.hc_enorm",
            ).functional()
            self.hc_gate_up = _prepare_dfly_projection(
                self.scratch.corr_concat,
                draft_w.hc_gate_up,
                self.scratch.corr_gate_up,
                session=session,
                name=f"{name}.hc_gate_up",
                workspace=workspace,
                activation_mode=dense_mode,
            ).functional(session=session)
            self.hc_down = _prepare_dfly_projection(
                self.scratch.corr_inter,
                draft_w.hc_down,
                self.scratch.hc_out,
                session=session,
                name=f"{name}.hc_down",
                workspace=workspace,
                activation_mode=dense_mode,
            ).functional(session=session)

        self.lc_hidden_norm = self.lc_embed_norm = self.lc_gate_up = None
        self.lc_gate_up_hidden = self.lc_gate_up_embed = self.lc_down = None
        self.lc_out_proj = self.lc_slot_scale = None
        if self.enable_logit_correction:
            # Low-rank logit correction (DFly2.1):
            # logits + out_proj(slot_scale[s] * down(silu(gate(cat)) * up(cat)))
            use_split_lc = (
                getattr(draft_w, "lc_gate_up_hidden", None) is not None
                and getattr(draft_w, "lc_gate_up_embed", None) is not None
            )
            lc_hnorm_buf = self.scratch.head_hidden if use_split_lc else self.scratch.step_hidden
            self.lc_hidden_norm = PreparedRMSNorm(
                lc_hnorm_buf,
                draft_w.lc_hidden_norm,
                lc_hnorm_buf,
                eps=self.eps,
                session=session,
                name=f"{name}.lc_hnorm",
            ).functional()
            self.lc_embed_norm = PreparedRMSNorm(
                self.scratch.step_hidden,
                draft_w.lc_embed_norm,
                self.scratch.step_hidden,
                eps=self.eps,
                session=session,
                name=f"{name}.lc_enorm",
            ).functional()
            if use_split_lc:
                self.lc_gate_up_hidden = _prepare_dfly_projection(
                    self.scratch.head_hidden,
                    draft_w.lc_gate_up_hidden,
                    self.scratch.lc_gu_hidden,
                    session=session,
                    name=f"{name}.lc_gate_up_hidden",
                    workspace=workspace,
                    activation_mode=dense_mode,
                ).functional(session=session)
                self.lc_gate_up_embed = _prepare_dfly_projection(
                    self.scratch.step_hidden,
                    draft_w.lc_gate_up_embed,
                    self.scratch.corr_gate_up,
                    session=session,
                    name=f"{name}.lc_gate_up_embed",
                    workspace=workspace,
                    activation_mode=dense_mode,
                ).functional(session=session)
            else:
                self.lc_gate_up = _prepare_dfly_projection(
                    self.scratch.corr_concat,
                    draft_w.lc_gate_up,
                    self.scratch.corr_gate_up,
                    session=session,
                    name=f"{name}.lc_gate_up",
                    workspace=workspace,
                    activation_mode=dense_mode,
                ).functional(session=session)
            self.lc_down = _prepare_dfly_projection(
                self.scratch.corr_inter,
                draft_w.lc_down,
                self.scratch.lc_low,
                session=session,
                name=f"{name}.lc_down",
                workspace=workspace,
                activation_mode=dense_mode,
            ).functional(session=session)
            lc_out_rows = (
                int(draft_w.lc_out_proj.shape[0])
                if isinstance(draft_w.lc_out_proj, torch.Tensor)
                else int(draft_w.lc_out_proj.out_features)
            )
            if lc_out_rows < VOCABULARY and vocabulary_runtime is not None:
                self.lc_out_proj = PreparedVocabularyProjection(
                    self.scratch.lc_low,
                    draft_w.lc_out_proj,
                    self.scratch.lc_local_delta,
                    self.scratch.lc_delta,
                    runtime=vocabulary_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.lc_out_proj",
                    activation_mode="a16",
                    workspace=workspace,
                ).functional(session=session)
            else:
                self.lc_out_proj = _prepare_dfly_projection(
                    self.scratch.lc_low,
                    draft_w.lc_out_proj,
                    self.scratch.lc_delta,
                    session=session,
                    name=f"{name}.lc_out_proj",
                    workspace=workspace,
                    activation_mode=dense_mode,
                ).functional(session=session)
            self.lc_slot_scale = draft_w.lc_slot_scale

        draft_head = weights.head if draft_w.draft_head is None else draft_w.draft_head
        self.head = PreparedVocabularyProjection(
            self.scratch.head_hidden,
            draft_head,
            self.scratch.head_local_logits,
            self.scratch.head_logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.head",
            activation_mode="a16",
            workspace=workspace,
        ).functional(session=session)
        register_finalizer(session, self._release_examples)

    def _release_examples(self) -> None:
        self.scratch = None

    def bf12_targets(self) -> tuple[object, ...]:
        targets: list[object] = [self.mtp_eh_proj, self.head]
        for layer in self.layers:
            targets.extend(layer.bf12_targets())
        for proj in (
            self.hc_gate_up,
            self.hc_down,
            self.lc_gate_up,
            self.lc_gate_up_hidden,
            self.lc_gate_up_embed,
            self.lc_down,
            self.lc_out_proj,
        ):
            if proj is not None:
                targets.append(proj)
        return tuple(targets)

    def rebind_pages(self) -> None:
        for layer in self.layers:
            layer.rebind_pages()

    def encode_block(
        self,
        anchor_tokens: torch.Tensor,
        before: torch.Tensor,
        rotary_offsets: torch.Tensor | None,
        state_rows: torch.Tensor,
        page_tables: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Run the 5 DFly layers over ``[anchor, MASK, ..., MASK]`` and return ``[B, query_width, 3072]``."""
        b, w = self.batch, getattr(self, "query_width", self.width)
        device = anchor_tokens.device

        # Gather target last_hidden and reused top-2048 logical token positions per draft layer,
        # resolving through each request's live page table so restored/offloaded rows stay valid.
        target_hidden = torch.zeros((b, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        gather_rows(self.pool.last_hidden, state_rows, target_hidden)
        saved_logical = torch.full((b, len(self.layers), self.topk), -1, dtype=torch.int32, device=device)
        gather_rows(self.pool.region("dfly_target_indices"), state_rows, saved_logical)

        block_ids = torch.full((b, w), self.mask_token_id, dtype=torch.int64, device=device)
        block_ids[:, 0].copy_(anchor_tokens.clamp(0, VOCABULARY - 1))
        flat_block_ids = block_ids.reshape(-1)
        host_block_embed = getattr(self, "host_block_embed", None)
        if host_block_embed is not None:
            embeds = host_block_embed(flat_block_ids).view(b, w, HIDDEN_SIZE)
        else:
            embeds = self.block_embed(token_ids=flat_block_ids).view(b, w, HIDDEN_SIZE)

        # Fuse anchor embedding with target_hidden into slot 0 (and slots 1..2 for fuse012).
        anchors = embeds[:, 0].contiguous()
        cat = torch.cat((self.mtp_enorm(anchors), self.mtp_hnorm(target_hidden)), dim=-1).contiguous()
        fused = self.mtp_eh_proj(cat)
        mtp_gate1 = getattr(self, "mtp_gate1", None)
        mtp_gate2 = getattr(self, "mtp_gate2", None)
        parts = [(anchors + self.mtp_gate * fused).unsqueeze(1)]
        if w > 1:
            slot1 = embeds[:, 1] + mtp_gate1 * fused if mtp_gate1 is not None else embeds[:, 1]
            parts.append(slot1.unsqueeze(1))
        if w > 2:
            slot2 = embeds[:, 2] + mtp_gate2 * fused if mtp_gate2 is not None else embeds[:, 2]
            parts.append(slot2.unsqueeze(1))
        if w > 3:
            parts.append(embeds[:, 3:])
        embeds = torch.cat(parts, dim=1).reshape(b * w, HIDDEN_SIZE).contiguous()

        cols = torch.arange(w, dtype=torch.int64, device=device)[None, :]
        logical_pos = before[:, None] + cols  # [B, query_width]
        rope_pos = logical_pos if rotary_offsets is None else (logical_pos + rotary_offsets[:, None])
        rope_pos = torch.where(active[:, None], rope_pos, 0).reshape(-1)
        cos, sin = self.rotary.cos_sin(rope_pos, indexed=True, dtype=embeds.dtype)

        visible = torch.where(active[:, None], before[:, None].clamp_min(0), 0).expand(b, w).reshape(-1).to(torch.int32)
        all_slots = resolve_logical_slots(
            saved_logical.reshape(b, -1), page_tables, active
        ).view(b, len(self.layers), self.topk)
        all_sel_len = (all_slots >= 0).sum(dim=-1, dtype=torch.int32)  # [B, 5]
        hidden = embeds
        for d, layer in enumerate(self.layers):
            slots_rep = all_slots[:, d, None, :].expand(b, w, self.topk).reshape(b * w, self.topk).contiguous()
            len_rep = all_sel_len[:, d, None].expand(b, w).reshape(b * w).contiguous()
            hidden = layer(hidden, cos, sin, slots_rep, visible, len_rep, self.causal_mask)

        return self.final_norm(hidden).view(b, w, HIDDEN_SIZE)

    def compute_base_logits(self, block_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project all ``num_steps`` DFly2.1 slot hidden states through shared lm_head in one batched GEMM."""
        step_hiddens = (
            block_hidden[:, self.slot_offset : self.slot_offset + self.num_steps]
            .transpose(0, 1)
            .contiguous()
        )
        base_logits = self.head(step_hiddens.reshape(self.num_steps * self.batch, HIDDEN_SIZE)).view(
            self.num_steps, self.batch, VOCABULARY
        )
        return step_hiddens, base_logits

    def prepare_logit_correction_hidden(self, step_hiddens: torch.Tensor) -> torch.Tensor | None:
        """Precompute the hidden-state half of DFly2.1 ``lc_gate_up`` once for all draft steps."""
        if getattr(self, "lc_gate_up_hidden", None) is None:
            return None
        flat = step_hiddens.reshape(self.num_steps * self.batch, HIDDEN_SIZE)
        return self.lc_gate_up_hidden(self.lc_hidden_norm(flat)).view(self.num_steps, self.batch, -1)

    def correct_step_logits(
        self,
        base_logits: torch.Tensor,
        slot_hidden: torch.Tensor,
        prev_tokens: torch.Tensor,
        step: int,
        *,
        gu_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply DFly2.1 low-rank logit correction conditioned on ``prev_tokens`` and ``slot_scale[step]``."""
        clamped_prev = prev_tokens.clamp(0, VOCABULARY - 1)
        host_step_embed = getattr(self, "host_step_embed", None)
        prev_embed = (
            host_step_embed(clamped_prev)
            if host_step_embed is not None
            else self.step_embed(token_ids=clamped_prev)
        ).to(slot_hidden.dtype)
        if gu_hidden is not None and getattr(self, "lc_gate_up_embed", None) is not None:
            gu = (gu_hidden + self.lc_gate_up_embed(self.lc_embed_norm(prev_embed))).contiguous()
        else:
            combined = torch.cat((self.lc_hidden_norm(slot_hidden), self.lc_embed_norm(prev_embed)), dim=-1).contiguous()
            gu = self.lc_gate_up(combined)
        corr_act_plan = getattr(self, "corr_act_plan", None)
        if corr_act_plan is not None:
            inter = torch.empty(self._corr_inter_shape, dtype=gu.dtype, device=gu.device)
            torch.ops.b12x.hyperconnection_swiglu(gu, inter, float("inf"), False, corr_act_plan.handle)
        else:
            gate, up = gu.chunk(2, dim=-1)
            inter = (F.silu(gate) * up).contiguous()
        low = self.lc_down(inter)
        if self.lc_slot_scale is not None:
            low = (low * self.lc_slot_scale[step].to(low.dtype)).contiguous()
        delta = self.lc_out_proj(low)
        return base_logits + (delta if delta.dtype == base_logits.dtype else delta.to(base_logits.dtype))

    def step_logits(self, slot_hidden: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        """Apply DFly2.0 hidden correction conditioned on ``prev_tokens`` and project through shared lm_head."""
        if not self.enable_hidden_correction:
            return self.head(slot_hidden)
        clamped_prev = prev_tokens.clamp(0, VOCABULARY - 1)
        host_step_embed = getattr(self, "host_step_embed", None)
        prev_embed = (
            host_step_embed(clamped_prev)
            if host_step_embed is not None
            else self.step_embed(token_ids=clamped_prev)
        ).to(slot_hidden.dtype)
        combined = torch.cat((self.hc_hidden_norm(slot_hidden), self.hc_embed_norm(prev_embed)), dim=-1).contiguous()
        gu = self.hc_gate_up(combined)
        corr_act_plan = getattr(self, "corr_act_plan", None)
        if corr_act_plan is not None:
            inter = torch.empty(self._corr_inter_shape, dtype=combined.dtype, device=combined.device)
            torch.ops.b12x.hyperconnection_swiglu(gu, inter, float("inf"), False, corr_act_plan.handle)
        else:
            gate, up = gu.chunk(2, dim=-1)
            inter = (F.silu(gate) * up).contiguous()
        corrected = slot_hidden + self.hc_down(inter)
        return self.head(corrected)


class PreparedDFlySpeculativeRound:
    """Captured DFly2 speculative round: propose K drafts, verify with target, commit accepted prefix."""

    def __init__(
        self,
        owner,
        batch: int,
        width: int,
        name: str,
    ):
        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name
        o, b, w = owner, batch, width
        device = o.pool.backing.device
        blocks = o.inputs.page_tables.shape[1]

        self.metadata = Metadata.allocate(b * w, b, blocks, device, samples=b * w, max_query_tokens=w)
        self.validator = prepare_batch(
            o.inputs,
            o.requests,
            Metadata.allocate(b, b, blocks, device),
            mode="decode",
            shard=o.weights.shard,
            pool=o.pool,
            verification_width=w,
            target_token_capacity=b * w,
            page_tokens=o.page_tokens,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input,
            self.validator.validation_sum,
            runtime=o.runtime,
            coordinator=o.coordinator,
            session=o.session,
            name=f"{name}.validation",
        )
        self.decoder = o.decoder_factory(
            o.weights,
            o.tables,
            o.scratch.rows(b * w, b, b * w, w),
            self.metadata,
            o.pool,
            mode="decode" if w == 1 else "verify",
            runtime=o.runtime,
            vocabulary_runtime=o.vocabulary_runtime,
            coordinator=o.coordinator,
            session=o.session,
            name=f"{name}.target",
            workspace=o.workspace,
            max_cache_pages=o.max_cache_pages,
            examples=o.examples,
        )
        self.draft = (
            None
            if w == 1
            else PreparedDFlyDraft(
                o.weights,
                o.pool,
                batch=b,
                width=w,
                session=o.session,
                name=f"{name}.dfly",
                workspace=o.workspace,
                runtime=o.runtime,
                vocabulary_runtime=getattr(o, "draft_vocabulary_runtime", None) or o.vocabulary_runtime,
                coordinator=o.coordinator,
                max_cache_pages=o.max_cache_pages,
                sharded=bool(getattr(o, "shard_draft", False)),
            )
        )

        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((b, w - 1, VOCABULARY), dtype=torch.float32, device=device)
        self.valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        self.step_logits_buf = torch.zeros((b, 1, VOCABULARY), dtype=torch.float32, device=device)
        self.seed = torch.zeros(b, dtype=torch.int64, device=device)
        self.offset = torch.zeros(b, dtype=torch.int64, device=device)
        self.sampled = torch.zeros(b, dtype=torch.int64, device=device)
        self.operations = None
        bf12_targets: list[object] = []
        if getattr(self.decoder, "head", None) is not None:
            bf12_targets.append(self.decoder.head)
        if self.draft is not None:
            bf12_targets.extend(self.draft.bf12_targets())
        self.compilation_variant = with_bf12_csr_compilation_variant("shared", *bf12_targets)

    def rebind_pages(self) -> None:
        self.decoder.rebind_pages()
        if self.draft is not None:
            self.draft.rebind_pages()

    def prepare(self) -> None:
        if self.operations is not None:
            return
        o, b, w = self.owner, self.batch, self.width
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)

        target = PreparedSpeculativeDistributions(
            self.decoder.scratch.logits.view(b, w, -1),
            *args,
            self.drafts,
            token_limits=o.inputs.query_lengths[:b],
            row_offsets=self.metadata.query_start_loc[:b],
            workspace=None,
        )
        target.prepare()

        proposals = tuple(
            PreparedDraftDistribution(
                self.step_logits_buf,
                *args,
                self.drafts,
                prefix_offset=i,
                seed=self.seed,
                offset=self.offset,
                sampled=self.sampled,
                workspace=None,
            )
            for i in range(w - 1)
        )
        for proposal in proposals:
            proposal.prepare()

        verify = PreparedStochasticVerification(
            self.probabilities,
            self.drafts,
            target.probabilities,
            *args,
            rng=o.rng,
            draft_valid=self.valid,
            target_valid=target.valid,
            token_limits=o.inputs.query_lengths[:b],
            workspace=None,
        )
        verify.prepare()

        from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts

        prepare_sampling_broadcasts(
            proposals,
            verify,
            collectives={
                "runtime": o.runtime,
                "vocabulary_runtime": o.vocabulary_runtime,
                "coordinator": o.coordinator,
            },
            session=o.session,
            name=self.name,
            result_runtime=getattr(o, "result_runtime", None),
        )

        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self.candidates,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
            o.completion,
            o.frame,
            o.sequence,
            logits=self.decoder.scratch.logits.view(b, w, -1),
            rng=o.rng,
            draft_context_lag=0,
            token_limits=o.inputs.query_lengths[:b],
        )
        commit.prepare()
        if commit.logprobs is not None:
            commit.logprobs.release_logits()

        self.decoder.release_outputs()
        self.validator.functional()
        self.validation.functional(session=o.session)
        target.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)
        self.operations = (target, proposals, verify, commit)

        self.metadata = self.candidates = self.drafts = self.probabilities = self.valid = None
        self.step_logits_buf = self.seed = self.offset = self.sampled = None

    def __call__(self) -> None:
        o, b, w = self.owner, self.batch, self.width
        target, proposals, verify, commit = self.operations
        device = o.requests.histogram.device

        val_in, present = self.validator.validate()
        validated = self.validator.begin(self.validation(val_in), present=present)
        active = validated.lengths > 0
        rotary_offsets = row_rotary_offsets(validated)
        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        before = o.requests.consumed_tokens[safe]
        limits = validated.lengths if w == 1 else torch.where(active, o.inputs.query_lengths[:b], 0)
        states = validated.state_rows

        candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, VOCABULARY), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        candidates[:, 0].copy_(o.requests.pending_token[safe])

        if self.draft is not None:
            base_offset = torch.where(o.generation[safe] == o.requests.generation[safe], o.offset[safe], 0)
            seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
            block_hidden = self.draft.encode_block(
                candidates[:, 0], before, rotary_offsets, states, validated.page_table, active
            )
            prev_tokens = torch.where(active, candidates[:, 0], 0)
            sampled = torch.zeros(b, dtype=torch.int64, device=device)
            use_logit_correction = bool(getattr(self.draft, "enable_logit_correction", False))
            slot_offset = int(getattr(self.draft, "slot_offset", 1))
            if use_logit_correction:
                step_hiddens, base_logits = self.draft.compute_base_logits(block_hidden)
                lc_gu_hidden = self.draft.prepare_logit_correction_hidden(step_hiddens)
            else:
                step_hiddens = base_logits = lc_gu_hidden = None
            for step, sampler in enumerate(proposals):
                if use_logit_correction:
                    step_logits = self.draft.correct_step_logits(
                        base_logits[step],
                        step_hiddens[step],
                        prev_tokens,
                        step,
                        gu_hidden=None if lc_gu_hidden is None else lc_gu_hidden[step],
                    )
                else:
                    step_logits = self.draft.step_logits(
                        block_hidden[:, slot_offset + step].contiguous(), prev_tokens
                    )
                scratch = {
                    name: torch.empty(shape, dtype=dtype, device=device)
                    for name, (shape, dtype) in sampler.layout.items()
                }
                step_probs = sampler.run(
                    scratch,
                    step_logits.float().unsqueeze(1).contiguous(),
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * step,
                    sampled=sampled,
                )
                drafts[:, step].copy_(sampled)
                probabilities[:, step].copy_(step_probs[:, 0])
                valid[:, step].copy_(scratch["valid"][:, 0] & active & (step < limits - 1))
                prev_tokens = sampled.clone()
            candidates[:, 1:].copy_(drafts)

            slot_ids = torch.arange(o.requests.capacity, device=device)
            matches = active[None, :] & (slots[None, :] == slot_ids[:, None])
            base = torch.where(matches, base_offset[None, :], 0).sum(1)
            o.offset.copy_(torch.where(matches.any(1), base + 4 * (w - 1), o.offset))
            o.generation.copy_(torch.where(matches.any(1), o.requests.generation, o.generation))

        metadata = Metadata.pack(
            before,
            limits,
            states,
            validated.page_table,
            candidates,
            o.inputs.live_rows,
            token_capacity=b * w,
            sample_count=b * w,
            max_query_tokens=w,
            rotary_offset=rotary_offsets,
        )
        gd = getattr(target, "grammar_delivery", None)
        row_offsets = metadata.query_start_loc[:b] if gd is not None else None
        if gd is not None:
            from ignition.components.grammar_delivery import publish_grammar_proposals

            publish_grammar_proposals(
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                row_offsets,
                metadata.lengths,
                o.inputs.live_rows,
                metadata.query_start_loc[b : b + 1],
                drafts,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )
        hidden, logits, _, records = self.decoder(metadata)
        target_scratch = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in target.layout.items()
        }
        verify_scratch = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in verify.layout.items()
            if name not in ("safe_draft_probs", "safe_target_probs")
        }
        offset_kwargs = {"row_offsets": row_offsets} if gd is not None else {}
        target.run(target_scratch, logits.view(b, w, -1), candidates=drafts, **offset_kwargs)
        acceptance = verify.run(
            verify_scratch,
            probabilities,
            target_scratch["probabilities"],
            target_scratch["valid"],
            disjoint=True,
            drafts=drafts,
            draft_valid=valid,
            consume_inputs=True,
        )
        committed = commit(logits.view(b, w, -1), acceptance=acceptance, inputs=candidates)
        counts = committed.emitted_count
        if w > 1:
            self.decoder.commit(counts, records, metadata)
        row_ids = torch.arange(b, device=device)
        accepted_hidden = hidden.view(b, w, HIDDEN_SIZE)[row_ids, (counts - 1).long().clamp_min(0)]
        save_hidden(accepted_hidden, o.pool.last_hidden, metadata.state_rows, counts > 0)
