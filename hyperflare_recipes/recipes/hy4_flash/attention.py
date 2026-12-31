# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hybrid sparse-indexed (32-head) and sliding-window-512 (64-head) gated MLA for Hy4-flash."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from b12x.attention import dense_mla, sparse_mla

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.dense_epilogues import (
    PreparedFusedSigmoidMulProj,
    supports_fused_sigmoid_mul_mxfp8_proj,
)
from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
from hyperflare_recipes.components.linear import (
    BatchedQuantizedProjection,
    BatchedUnquantizedProjection,
    prepare_projection,
)
from hyperflare_recipes.components.paged_batch import rotary_positions
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.sparse_mla import (
    PreparedGlmNsaLatentCacheWriter,
    PreparedSparseMLA,
)
from hyperflare_recipes.components.swa_mla_prefill import (
    PreparedSwaMlaPrefill,
    PreparedSwaMlaVerify,
    commit_swa_ring,
    pack_swa_unabsorbed_k,
    stage_swa_ring,
    stage_swa_ring_split,
    warmup_pack_swa_unabsorbed_k,
    warmup_stage_swa_ring,
    warmup_stage_swa_ring_split,
)
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.components.state import scatter_rows
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

from .config import (
    HIDDEN_SIZE,
    INDEX_HEAD_DIM,
    INDEX_HEADS,
    INDEX_TOPK,
    KV_LORA_RANK,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    Q_LORA_RANK,
    SPARSE_HEADS,
    SWA_HEADS,
    SWA_WINDOW,
    V_HEAD_DIM,
    prefill_dense_activation_mode,
)
from .indexer import IndexScratch, PreparedCompressedIndexer
from .rotary import (
    rotary_1d,
    rotary_kv_pack,
    rotary_tail_copy,
    rotary_tail_inplace,
    warmup_rotary_1d,
    warmup_rotary_kv_pack,
    warmup_rotary_tail_copy,
    warmup_rotary_tail_inplace,
)
from .pool import PAGE_TOKENS, SPARSE_RECORD_BYTES, SWA_RECORD_WIDTH

QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM  # 256
MLA_SCALE = QK_HEAD_DIM ** -0.5  # 1 / 16
SWA_PAGE_SIZE = 64
_FP8_MAX = 448.0
_QKV_BASE_WIDTH = Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM  # 1600
_QKV_INDEXER_WIDTH = _QKV_BASE_WIDTH + INDEX_HEAD_DIM + INDEX_HEADS  # 1744
# Worst-case fused qkv_a width: SWA with fused gate (1600 + 16384 = 17984) vs sparse with fused gate + indexer (9936).
_QKV_MAX_WIDTH = max(
    _QKV_BASE_WIDTH + SWA_HEADS * V_HEAD_DIM,
    _QKV_INDEXER_WIDTH + SPARSE_HEADS * V_HEAD_DIM,
)


def _projection_out_features(weight) -> int:
    return int(weight.shape[0]) if isinstance(weight, torch.Tensor) else int(weight.out_features)


def prepare_swa_plan(metadata, stage_len: int, max_query_tokens: int) -> tuple:
    """Precompute shared SWA-512 cache lengths and ring-commit slots once per forward."""
    del stage_len
    m = metadata
    tokens = m.positions.numel()
    device = m.positions.device
    hist_len = m.starts.clamp(0, SWA_WINDOW - 1)  # [R]
    cache_seqlens = torch.where(m.lengths > 0, hist_len + m.lengths.long(), 0).to(torch.int32)
    live = m.positions >= 0
    t_idx = torch.arange(tokens, dtype=torch.int64, device=device)
    req = m.requests.long()
    local_off = t_idx - m.query_start_loc[:-1].long()[req]
    ring_write_slots = req * (SWA_WINDOW + max_query_tokens) + SWA_WINDOW + local_off
    return (cache_seqlens, live, ring_write_slots)


def prepare_sparse_slots(metadata) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute shared paged sparse-MLA physical slots and visible lengths once per forward."""
    m = metadata
    live = m.positions >= 0
    safe_pos = m.positions.clamp_min(0)
    req = m.requests.long()
    page_col = (safe_pos // PAGE_TOKENS).clamp(0, m.page_table.shape[1] - 1)
    pages = m.page_table[req, page_col].long()
    token_slots = torch.where(live & (pages >= 0), pages * PAGE_TOKENS + (safe_pos % PAGE_TOKENS), -1)
    visible = torch.where(live, safe_pos + 1, 0).to(torch.int32)
    return (live, token_slots, visible)


def split_kv_b_weights(kv_b, heads: int, *, split_layout: bool = False):
    """Split ``kv_b_proj`` into batched query-absorption and value-expansion operands.

    When ``split_layout`` is True, rows are stored as ``[heads * QK_NOPE_HEAD_DIM ; heads * V_HEAD_DIM]``
    rather than interleaved per head.
    """
    k_rows = heads * QK_NOPE_HEAD_DIM
    if isinstance(kv_b, torch.Tensor):
        if split_layout:
            return (
                kv_b[:k_rows].view(heads, QK_NOPE_HEAD_DIM, KV_LORA_RANK),
                kv_b[k_rows:].view(heads, V_HEAD_DIM, KV_LORA_RANK),
                BatchedUnquantizedProjection,
            )
        view = kv_b.view(heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
        return view[:, :QK_NOPE_HEAD_DIM], view[:, QK_NOPE_HEAD_DIM:], BatchedUnquantizedProjection
    packed = kv_b.weight
    if split_layout:
        total_rows = heads * (QK_NOPE_HEAD_DIM + V_HEAD_DIM)
        values = packed.values.view(total_rows, KV_LORA_RANK)
        scales = packed.scale_rows.view(total_rows, KV_LORA_RANK // 32)
        return (
            (
                values[:k_rows].view(heads, QK_NOPE_HEAD_DIM, KV_LORA_RANK),
                scales[:k_rows].view(heads, QK_NOPE_HEAD_DIM, KV_LORA_RANK // 32),
            ),
            (
                values[k_rows:].view(heads, V_HEAD_DIM, KV_LORA_RANK),
                scales[k_rows:].view(heads, V_HEAD_DIM, KV_LORA_RANK // 32),
            ),
            BatchedQuantizedProjection,
        )
    values = packed.values.view(heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
    scales = packed.scale_rows.view(heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK // 32)
    return (
        (values[:, :QK_NOPE_HEAD_DIM], scales[:, :QK_NOPE_HEAD_DIM]),
        (values[:, QK_NOPE_HEAD_DIM:], scales[:, QK_NOPE_HEAD_DIM:]),
        BatchedQuantizedProjection,
    )


def pack_glm_nsa_records(kv_nope: torch.Tensor, k_rope: torch.Tensor) -> torch.Tensor:
    """Pack BF16 ``kv_nope [T, 512]`` and ``k_rope [T, 64]`` into 656-byte GLM_NSA records.

    Layout: 512 bytes of E4M3 quantized NoPE (4 x 128-element tiles), 16 bytes of
    inline FP32 tile scales (``absmax / 448.0``), and 128 bytes of raw BF16 RoPE.
    """
    tokens = kv_nope.shape[0]
    blocks = kv_nope.float().view(tokens, 4, 128)
    scales = blocks.abs().amax(dim=-1) / _FP8_MAX  # [T, 4] FP32
    scales = torch.where(scales > 0.0, scales, 1.0)
    quant = (blocks / scales.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    quant_bytes = quant.view(torch.uint8).reshape(tokens, 512)
    scale_bytes = scales.contiguous().view(torch.uint8).reshape(tokens, 16)
    rope_bytes = k_rope.contiguous().view(torch.uint8).reshape(tokens, 128)
    return torch.cat((quant_bytes, scale_bytes, rope_bytes), dim=1).contiguous()


def swa_stage_tokens(max_query_tokens: int) -> int:
    """Linear staging tokens per request (511 prior ring tokens + max_query_tokens, 64-aligned)."""
    needed = (SWA_WINDOW - 1) + max_query_tokens
    return ((needed + SWA_PAGE_SIZE - 1) // SWA_PAGE_SIZE) * SWA_PAGE_SIZE


_UNABSORBED_SWA_MIN_TOKENS = 256


@dataclass(frozen=True)
class AttentionScratch:
    projected: torch.Tensor
    projected_fused: torch.Tensor
    q_resid: torch.Tensor
    kv_nope: torch.Tensor
    q_sparse: torch.Tensor
    q_swa: torch.Tensor
    q_abs_sparse: torch.Tensor
    q_abs_swa: torch.Tensor
    attended_sparse: torch.Tensor
    lse_sparse: torch.Tensor
    attended_swa: torch.Tensor
    lse_swa: torch.Tensor
    expanded_sparse: torch.Tensor
    expanded_swa: torch.Tensor
    gate_sparse: torch.Tensor
    gate_swa: torch.Tensor
    o_proj_out: torch.Tensor
    o_proj_reduced: torch.Tensor
    output: torch.Tensor
    visible: torch.Tensor
    swa_staged: torch.Tensor
    swa_lengths: torch.Tensor
    index: IndexScratch
    q_abs_backing: torch.Tensor
    attended_backing: torch.Tensor
    sparse_heads: int = SPARSE_HEADS
    swa_heads: int = SWA_HEADS

    @classmethod
    def allocate(
        cls,
        tokens: int,
        rows: int,
        max_query_tokens: int,
        device: torch.device,
        *,
        sparse_heads: int = SPARSE_HEADS,
        swa_heads: int = SWA_HEADS,
    ) -> AttentionScratch:
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        stage_len = swa_stage_tokens(max_query_tokens)
        qkv_max_width = max(
            _QKV_BASE_WIDTH + swa_heads * V_HEAD_DIM,
            _QKV_INDEXER_WIDTH + sparse_heads * V_HEAD_DIM,
        )
        projected_fused = zeros(tokens * qkv_max_width)
        q_swa = zeros(tokens, swa_heads, QK_HEAD_DIM)
        q_abs_elems = tokens * swa_heads * SWA_RECORD_WIDTH
        attended_elems = tokens * swa_heads * KV_LORA_RANK
        if rows == 1 and tokens >= _UNABSORBED_SWA_MIN_TOKENS:
            max_kv_tot = (SWA_WINDOW - 1) + max_query_tokens
            q_abs_elems = max(q_abs_elems, max_kv_tot * swa_heads * (QK_NOPE_HEAD_DIM + V_HEAD_DIM))
            attended_elems = max(attended_elems, max_kv_tot * swa_heads * QK_HEAD_DIM)
        q_abs_backing = zeros(q_abs_elems)
        attended_backing = zeros(attended_elems)
        q_abs_swa = q_abs_backing[: tokens * swa_heads * SWA_RECORD_WIDTH].view(
            tokens, swa_heads, SWA_RECORD_WIDTH
        )
        attended_swa = attended_backing[: tokens * swa_heads * KV_LORA_RANK].view(
            tokens, swa_heads, KV_LORA_RANK
        )
        lse_swa = zeros(tokens, swa_heads, dtype=torch.float32)
        expanded_swa = zeros(tokens, swa_heads, V_HEAD_DIM)
        gate_swa = zeros(tokens, swa_heads * V_HEAD_DIM)
        return cls(
            projected=projected_fused[: tokens * _QKV_BASE_WIDTH].view(tokens, _QKV_BASE_WIDTH),
            projected_fused=projected_fused,
            q_resid=zeros(tokens, Q_LORA_RANK),
            kv_nope=zeros(tokens, KV_LORA_RANK),
            q_sparse=q_swa.view(-1)[: tokens * sparse_heads * QK_HEAD_DIM].view(tokens, sparse_heads, QK_HEAD_DIM),
            q_swa=q_swa,
            q_abs_sparse=q_abs_backing[: tokens * sparse_heads * SWA_RECORD_WIDTH].view(
                tokens, sparse_heads, SWA_RECORD_WIDTH
            ),
            q_abs_swa=q_abs_swa,
            attended_sparse=attended_backing[: tokens * sparse_heads * KV_LORA_RANK].view(
                tokens, sparse_heads, KV_LORA_RANK
            ),
            lse_sparse=lse_swa.view(-1)[: tokens * sparse_heads].view(tokens, sparse_heads),
            attended_swa=attended_swa,
            lse_swa=lse_swa,
            expanded_sparse=expanded_swa.view(-1)[: tokens * sparse_heads * V_HEAD_DIM].view(
                tokens, sparse_heads, V_HEAD_DIM
            ),
            expanded_swa=expanded_swa,
            gate_sparse=gate_swa.view(-1)[: tokens * sparse_heads * V_HEAD_DIM].view(tokens, sparse_heads * V_HEAD_DIM),
            gate_swa=gate_swa,
            o_proj_out=zeros(tokens, HIDDEN_SIZE),
            o_proj_reduced=zeros(tokens, HIDDEN_SIZE),
            output=zeros(tokens, HIDDEN_SIZE),
            visible=zeros(tokens, dtype=torch.int32),
            swa_staged=zeros(rows, stage_len, SWA_RECORD_WIDTH),
            swa_lengths=zeros(rows, dtype=torch.int32),
            index=IndexScratch.allocate(tokens, device),
            q_abs_backing=q_abs_backing,
            attended_backing=attended_backing,
            sparse_heads=sparse_heads,
            swa_heads=swa_heads,
        )

    def rows(self, tokens: int, rows: int, max_query_tokens: int) -> AttentionScratch:
        stage_len = swa_stage_tokens(max_query_tokens)
        needed_rows = rows * stage_len
        if needed_rows > self.swa_staged.shape[0] * self.swa_staged.shape[1] or rows > self.swa_lengths.shape[0]:
            raise ValueError("SWA staging rows/tokens exceed allocated attention scratch")
        swa_staged = self.swa_staged.view(-1, SWA_RECORD_WIDTH)[:needed_rows].view(rows, stage_len, SWA_RECORD_WIDTH)
        qkv_max_width = max(
            _QKV_BASE_WIDTH + self.swa_heads * V_HEAD_DIM,
            _QKV_INDEXER_WIDTH + self.sparse_heads * V_HEAD_DIM,
        )
        return AttentionScratch(
            projected=self.projected_fused[: tokens * _QKV_BASE_WIDTH].view(tokens, _QKV_BASE_WIDTH),
            projected_fused=self.projected_fused[: tokens * qkv_max_width],
            q_resid=self.q_resid[:tokens],
            kv_nope=self.kv_nope[:tokens],
            q_sparse=self.q_swa.view(-1)[: tokens * self.sparse_heads * QK_HEAD_DIM].view(
                tokens, self.sparse_heads, QK_HEAD_DIM
            ),
            q_swa=self.q_swa[:tokens],
            q_abs_sparse=self.q_abs_backing[: tokens * self.sparse_heads * SWA_RECORD_WIDTH].view(
                tokens, self.sparse_heads, SWA_RECORD_WIDTH
            ),
            q_abs_swa=self.q_abs_swa[:tokens],
            attended_sparse=self.attended_backing[: tokens * self.sparse_heads * KV_LORA_RANK].view(
                tokens, self.sparse_heads, KV_LORA_RANK
            ),
            lse_sparse=self.lse_swa.view(-1)[: tokens * self.sparse_heads].view(tokens, self.sparse_heads),
            attended_swa=self.attended_swa[:tokens],
            lse_swa=self.lse_swa[:tokens],
            expanded_sparse=self.expanded_swa.view(-1)[: tokens * self.sparse_heads * V_HEAD_DIM].view(
                tokens, self.sparse_heads, V_HEAD_DIM
            ),
            expanded_swa=self.expanded_swa[:tokens],
            gate_sparse=self.gate_swa.view(-1)[: tokens * self.sparse_heads * V_HEAD_DIM].view(
                tokens, self.sparse_heads * V_HEAD_DIM
            ),
            gate_swa=self.gate_swa[:tokens],
            o_proj_out=self.o_proj_out[:tokens],
            o_proj_reduced=self.o_proj_reduced[:tokens],
            output=self.output[:tokens],
            visible=self.visible[:tokens],
            swa_staged=swa_staged,
            swa_lengths=self.swa_lengths[:rows],
            index=self.index.rows(tokens),
            q_abs_backing=self.q_abs_backing,
            attended_backing=self.attended_backing,
            sparse_heads=self.sparse_heads,
            swa_heads=self.swa_heads,
        )

    def unabsorbed_staged_split(self, kv_tot: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Disjoint chronological NoPE and RoPE declaration slices carved from ``swa_staged``."""
        nope_elems = kv_tot * KV_LORA_RANK
        rope_elems = kv_tot * QK_ROPE_HEAD_DIM
        flat = self.swa_staged.view(-1)
        if nope_elems + rope_elems > flat.numel():
            raise ValueError(
                f"unabsorbed SWA staging for {kv_tot} tokens exceeds allocated swa_staged ({flat.numel()} elements)"
            )
        return (
            flat[:nope_elems].view(kv_tot, KV_LORA_RANK),
            flat[nope_elems : nope_elems + rope_elems].view(kv_tot, QK_ROPE_HEAD_DIM),
        )

    def unabsorbed_kv_out(self, kv_tot: int, *, heads: int | None = None) -> torch.Tensor:
        """Declaration view for expanded unabsorbed SWA ``[kv_tot, H * (D_nope + D_v)]``."""
        h = self.swa_heads if heads is None else heads
        width = h * (QK_NOPE_HEAD_DIM + V_HEAD_DIM)
        needed = kv_tot * width
        if needed > self.q_abs_backing.numel():
            raise ValueError(
                f"unabsorbed SWA kv_out for {kv_tot} tokens exceeds allocated backing ({self.q_abs_backing.numel()} elements)"
            )
        return self.q_abs_backing[:needed].view(kv_tot, width)

    def unabsorbed_k(self, kv_tot: int, *, heads: int | None = None) -> torch.Tensor:
        """Declaration view for packed unabsorbed SWA keys ``[kv_tot, H, D_qk]``."""
        h = self.swa_heads if heads is None else heads
        needed = kv_tot * h * QK_HEAD_DIM
        if needed > self.attended_backing.numel():
            raise ValueError(
                f"unabsorbed SWA keys for {kv_tot} tokens exceeds allocated backing ({self.attended_backing.numel()} elements)"
            )
        return self.attended_backing[:needed].view(kv_tot, h, QK_HEAD_DIM)

    def projected_view(self, tokens: int, width: int) -> torch.Tensor:
        if width == _QKV_BASE_WIDTH:
            return self.projected[:tokens]
        if tokens * width <= self.projected_fused.numel():
            return self.projected_fused[: tokens * width].view(tokens, width)
        raise ValueError(
            f"projected_view({tokens}, {width}) exceeds allocated attention scratch ({self.projected_fused.numel()} elements)"
        )


class PreparedSparseAttention:
    """32-head sparse MLA over 656-byte GLM_NSA pages with C4 indexing, sink, and output gate."""

    def __init__(
        self,
        layer: int,
        weights: dict,
        indexer_weights: dict,
        source: torch.Tensor,
        scratch: AttentionScratch,
        metadata,
        pool,
        rotary,
        *,
        mode: str,
        eps: float,
        session,
        name: str,
        workspace,
        max_cache_pages: int | None = None,
        examples: dict | None = None,
        apply_post_norm: bool = True,
        runtime=None,
        coordinator=None,
    ):
        self.layer = layer
        self.pool = pool
        self.rotary = rotary
        self.mode = mode
        self.cache = pool.latent_cache(layer)
        self.num_heads = int(weights["sink"].shape[0])
        self.sharded_heads = bool(weights.get("sharded_heads", self.num_heads < SPARSE_HEADS))
        tokens = source.shape[0]
        device = source.device

        self.fused_gate = bool(weights.get("fused_gate", False))
        self.fused_indexer_projs = bool(weights.get("fused_indexer_projs", False))
        qkv_out_dim = _projection_out_features(weights["qkv_a"])
        proj_buf = scratch.projected_view(tokens, qkv_out_dim)
        self.qkv_a = prepare_projection(
            source,
            weights["qkv_a"],
            proj_buf,
            session=session,
            name=f"{name}.qkv_a",
            workspace=workspace,
            activation_mode=prefill_dense_activation_mode(session, mode=mode, weight=weights["qkv_a"]),
        ).functional(session=session)
        self.q_norm = PreparedRMSNorm(
            proj_buf[:, :Q_LORA_RANK],
            weights["q_norm"],
            scratch.q_resid,
            eps=eps,
            session=session,
            name=f"{name}.q_norm",
        ).functional()
        self.kv_norm = PreparedRMSNorm(
            proj_buf[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
            weights["kv_norm"],
            scratch.kv_nope,
            eps=eps,
            session=session,
            name=f"{name}.kv_norm",
        ).functional()
        self.q_b = prepare_projection(
            scratch.q_resid,
            weights["q_b"],
            scratch.q_sparse.view(tokens, -1),
            session=session,
            name=f"{name}.q_b",
            workspace=workspace,
            activation_mode=prefill_dense_activation_mode(session, mode=mode, weight=weights["q_b"]),
        ).functional(session=session)

        absorb_w, expand_w, batched_cls = split_kv_b_weights(
            weights["kv_b"], self.num_heads, split_layout=bool(weights.get("kv_b_split_layout", False))
        )
        self.quantized_kv_b = batched_cls is BatchedQuantizedProjection
        self.query_absorption = batched_cls(
            scratch.q_sparse[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
            absorb_w,
            scratch.q_abs_sparse[:, :, :KV_LORA_RANK].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        ).functional(session=session)
        self.value_expansion = batched_cls(
            scratch.attended_sparse.transpose(0, 1),
            expand_w,
            scratch.expanded_sparse.transpose(0, 1),
            major="k",
            session=session,
            name=f"{name}.expand_value",
        ).functional(session=session)

        self.gate_proj = (
            None
            if self.fused_gate
            else prepare_projection(
                source,
                weights["gate"],
                scratch.gate_sparse,
                session=session,
                name=f"{name}.gate",
                workspace=workspace,
                activation_mode=prefill_dense_activation_mode(session, mode=mode, weight=weights["gate"]),
            ).functional(session=session)
        )
        o_act_mode = prefill_dense_activation_mode(session, mode=mode, weight=weights["o_proj"])
        sp_gate_decl = (
            proj_buf[:, _QKV_BASE_WIDTH : _QKV_BASE_WIDTH + self.num_heads * V_HEAD_DIM]
            if self.fused_gate
            else scratch.gate_sparse
        )
        self.fused_o_proj = supports_fused_sigmoid_mul_mxfp8_proj(
            scratch.expanded_sparse.view(tokens, -1),
            weights["o_proj"],
            scratch.o_proj_out,
            activation_mode=o_act_mode,
            session=session,
        )
        if self.fused_o_proj:
            self.o_proj = PreparedFusedSigmoidMulProj(
                scratch.expanded_sparse.view(tokens, -1),
                sp_gate_decl,
                weights["o_proj"],
                scratch.o_proj_out,
                session=session,
                name=f"{name}.o_proj",
                workspace=workspace,
            ).functional(session=session)
        else:
            self.o_proj = prepare_projection(
                scratch.expanded_sparse.view(tokens, -1),
                weights["o_proj"],
                scratch.o_proj_out,
                session=session,
                name=f"{name}.o_proj",
                workspace=workspace,
                activation_mode=o_act_mode,
            ).functional(session=session)
        self.o_reduction = (
            PreparedAllReduce(
                scratch.o_proj_out,
                scratch.o_proj_reduced,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.o_reduce",
            ).functional(session=session)
            if (self.sharded_heads and runtime is not None)
            else None
        )
        self.post_proj_norm = (
            PreparedRMSNorm(
                scratch.o_proj_reduced if self.o_reduction is not None else scratch.o_proj_out,
                weights["post_proj_norm"],
                scratch.output,
                eps=eps,
                session=session,
                name=f"{name}.post_proj_norm",
            ).functional()
            if apply_post_norm
            else None
        )

        self.indexer = PreparedCompressedIndexer(
            layer,
            indexer_weights,
            source,
            scratch.q_resid,
            scratch.index,
            metadata,
            pool,
            rotary,
            mode=mode,
            eps=eps,
            session=session,
            name=f"{name}.indexer",
            workspace=workspace,
            max_cache_pages=max_cache_pages,
            examples=examples,
        )

        rope_decl = scratch.projected_fused[: tokens * QK_ROPE_HEAD_DIM].view(tokens, QK_ROPE_HEAD_DIM)
        warmup_rotary_1d(proj_buf[:, Q_LORA_RANK + KV_LORA_RANK : _QKV_BASE_WIDTH], rope_decl, rope_decl, rope_decl)
        warmup_rotary_tail_copy(scratch.q_sparse, scratch.q_abs_sparse, rope_decl, rope_decl, src_offset=QK_NOPE_HEAD_DIM, dst_offset=KV_LORA_RANK)
        self.cache_writer = PreparedGlmNsaLatentCacheWriter(
            scratch.kv_nope,
            scratch.projected_fused[: tokens * QK_ROPE_HEAD_DIM].view(tokens, QK_ROPE_HEAD_DIM),
            self.cache,
            torch.full((tokens,), -1, dtype=torch.int64, device=device),
            session=session,
            name=f"{name}.cache_write",
        ).functional(session=session)

        self.sink = weights["sink"]  # [num_heads] FP32
        self.fused_sink = mode in ("decode", "verify")
        max_kv_rows = max(self.cache.shape[0], 4 * (max_cache_pages or 0)) * 64
        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=self.num_heads,
            max_q_rows=tokens,
            max_width=INDEX_TOPK,
            softmax_scale=MLA_SCALE,
            max_batch=tokens,
            max_kv_rows=max_kv_rows,
            kv_dtype=torch.uint8,
            head_dim=SWA_RECORD_WIDTH,
            v_head_dim=KV_LORA_RANK,
            page_size=64,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=SPARSE_RECORD_BYTES,
            return_lse=not self.fused_sink,
            # Prepared b12x sparse_mla extend launches run_unified_prefill directly, which
            # emits base-2 LSE; request base2 explicitly and scale by ln(2) for the sink.
            lse_scale="base2",
            has_attention_sink=self.fused_sink,
            mode="decode" if self.fused_sink else "extend",
        )
        self.attention = PreparedSparseMLA(
            scratch.q_abs_sparse,
            self.cache,
            scratch.index.physical_topk,
            scratch.visible,
            scratch.index.selected_lengths,
            scratch.attended_sparse,
            caps=caps,
            session=session,
            name=f"{name}.attention",
            workspace=workspace,
            attention_sink=self.sink if self.fused_sink else None,
            lse=None if self.fused_sink else scratch.lse_sparse,
        ).functional(session=session)

    def rebind_pages(self) -> None:
        self.cache = self.pool.latent_cache(self.layer)
        self.cache_writer.rebind_cache(self.cache)
        self.attention.rebind_cache(self.cache)
        self.indexer.rebind_pages()

    def __call__(
        self,
        source: torch.Tensor,
        metadata,
        *,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        sparse_slots: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, object, torch.Tensor]:
        m = metadata
        tokens = source.shape[0]
        dtype = source.dtype

        projected = self.qkv_a(source)
        q_resid = self.q_norm(projected[:, :Q_LORA_RANK])
        kv_nope = self.kv_norm(projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK])
        k_rope_raw = projected[:, Q_LORA_RANK + KV_LORA_RANK : _QKV_BASE_WIDTH]
        col = _QKV_BASE_WIDTH
        if self.fused_gate:
            gate_w = self.num_heads * V_HEAD_DIM
            gate = projected[:, col : col + gate_w]
            col += gate_w
        else:
            gate = None
        if self.fused_indexer_projs:
            token_keys_raw = projected[:, col : col + INDEX_HEAD_DIM]
            col += INDEX_HEAD_DIM
            head_weights_raw = projected[:, col : col + INDEX_HEADS]
        else:
            token_keys_raw = None
            head_weights_raw = None

        if cos_sin is None:
            cos, sin = self.rotary.cos_sin(rotary_positions(m), indexed=True, dtype=dtype)
        else:
            cos, sin = cos_sin
        k_rope = torch.empty((tokens, QK_ROPE_HEAD_DIM), dtype=dtype, device=source.device)
        rotary_1d(k_rope_raw, k_rope, cos, sin)

        # Pack and write 656-byte GLM_NSA records directly into paged latent storage.
        if sparse_slots is None:
            live, token_slots, visible = prepare_sparse_slots(m)
        else:
            live, token_slots, visible = sparse_slots
        self.cache_writer(kv_nope, k_rope, token_slots, cache=self.cache)
        del kv_nope, k_rope

        q_raw = self.q_b(q_resid).view(tokens, self.num_heads, QK_HEAD_DIM)
        q_absorbed = torch.empty((tokens, self.num_heads, SWA_RECORD_WIDTH), dtype=dtype, device=source.device)
        rotary_tail_copy(q_raw, q_absorbed, cos, sin, QK_NOPE_HEAD_DIM, KV_LORA_RANK)
        self.query_absorption(
            q_raw[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
            output=q_absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
        )
        del q_raw

        physical, selected_lengths, pending_record, pools = self.indexer(
            source,
            q_resid,
            m,
            q_cos_sin=(cos, sin),
            token_keys_raw=token_keys_raw,
            head_weights_raw=head_weights_raw,
        )
        del q_resid
        if self.fused_sink and not self.quantized_kv_b:
            expanded = self.attention.attend_and_expand(
                q_absorbed,
                physical,
                visible,
                selected_lengths,
                self.value_expansion.weight,
                cache=self.cache,
            ).reshape(tokens, -1)
            del q_absorbed
        else:
            if self.fused_sink:
                attended = self.attention(q_absorbed, physical, visible, selected_lengths, cache=self.cache)
            else:
                attended, lse = self.attention(q_absorbed, physical, visible, selected_lengths, cache=self.cache)
                # Apply exact post-hoc learnable attention sink in FP32 after converting base-2 LSE.
                sink_scale = torch.sigmoid(lse * math.log(2.0) - self.sink[None, :]).unsqueeze(-1)
                attended = (attended.float() * sink_scale).to(dtype)
                attended = torch.where(live[:, None, None], attended, 0)
            del q_absorbed

            expanded_buf = torch.empty((tokens, self.num_heads, V_HEAD_DIM), dtype=dtype, device=source.device)
            self.value_expansion(attended.transpose(0, 1), output=expanded_buf.transpose(0, 1))
            del attended
            expanded = expanded_buf.view(tokens, -1)

        if gate is None:
            gate = self.gate_proj(source)
        if self.fused_o_proj:
            projected_out = self.o_proj(expanded, gate)
        else:
            gated = (expanded * torch.sigmoid(gate)).contiguous()
            projected_out = self.o_proj(gated)
        if self.o_reduction is not None:
            projected_out = self.o_reduction(projected_out)
        output = projected_out if self.post_proj_norm is None else self.post_proj_norm(projected_out)
        return output, pending_record, pools

    def commit(self, counts: torch.Tensor, record, metadata) -> None:
        self.indexer.commit(counts, record, metadata)


def apply_attention_sink(
    attended: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor,
    live: torch.Tensor,
) -> torch.Tensor:
    """Apply exact post-hoc learnable attention sink in FP32 from natural-log LSE."""
    sink_scale = torch.sigmoid(lse - sink[None, :]).unsqueeze(-1)
    scaled = (attended.float() * sink_scale).to(attended.dtype)
    return torch.where(live[:, None, None], scaled, 0)


class PreparedSlidingAttention:
    """64-head BF16 sliding-window-512 MLA with unabsorbed varlen prefill and exact FP32 sink."""

    def __init__(
        self,
        layer: int,
        weights: dict,
        source: torch.Tensor,
        scratch: AttentionScratch,
        metadata,
        pool,
        rotary,
        *,
        mode: str,
        eps: float,
        session,
        name: str,
        workspace,
        examples: dict | None = None,
        apply_post_norm: bool = True,
        runtime=None,
        coordinator=None,
    ):
        self.layer = layer
        self.pool = pool
        self.rotary = rotary
        self.mode = mode
        self.deferred = mode == "verify"
        self.window = pool.window(layer)  # [max_rows, 512, 576] BF16
        self.sink = weights["sink"]  # [num_heads] FP32
        self.num_heads = int(self.sink.shape[0])
        self.sharded_heads = bool(weights.get("sharded_heads", self.num_heads < SWA_HEADS))
        tokens = source.shape[0]
        rows = metadata.starts.numel()
        device = source.device
        self.max_query_tokens = metadata.max_query_tokens
        kv_b_weight = weights["kv_b"]
        kv_b_split_layout = bool(weights.get("kv_b_split_layout", False))
        self.use_unabsorbed = (
            mode == "prefill"
            and rows == 1
            and tokens >= _UNABSORBED_SWA_MIN_TOKENS
            and (isinstance(kv_b_weight, torch.Tensor) or kv_b_split_layout)
        )
        self.kv_tot = (SWA_WINDOW - 1) + tokens if self.use_unabsorbed else 0
        if mode == "prefill":
            self.stage_len = 0
            self.pages_per_row = 0
            self.page_table = None
        else:
            self.stage_len = swa_stage_tokens(metadata.max_query_tokens)
            self.pages_per_row = self.stage_len // SWA_PAGE_SIZE
            self.page_table = persistent_copy(
                torch.arange(rows * self.pages_per_row, dtype=torch.int32, device=device).view(rows, self.pages_per_row)
            )

        self.fused_gate = bool(weights.get("fused_gate", False))
        qkv_out_dim = _projection_out_features(weights["qkv_a"])
        proj_buf = scratch.projected_view(tokens, qkv_out_dim)
        self.qkv_a = prepare_projection(
            source,
            weights["qkv_a"],
            proj_buf,
            session=session,
            name=f"{name}.qkv_a",
            workspace=workspace,
            activation_mode=prefill_dense_activation_mode(session, mode=mode, weight=weights["qkv_a"]),
        ).functional(session=session)
        self.q_norm = PreparedRMSNorm(
            proj_buf[:, :Q_LORA_RANK],
            weights["q_norm"],
            scratch.q_resid,
            eps=eps,
            session=session,
            name=f"{name}.q_norm",
        ).functional()
        self.kv_norm = PreparedRMSNorm(
            proj_buf[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
            weights["kv_norm"],
            scratch.kv_nope,
            eps=eps,
            session=session,
            name=f"{name}.kv_norm",
        ).functional()
        self.q_b = prepare_projection(
            scratch.q_resid,
            weights["q_b"],
            scratch.q_swa.view(tokens, -1),
            session=session,
            name=f"{name}.q_b",
            workspace=workspace,
            activation_mode=prefill_dense_activation_mode(session, mode=mode, weight=weights["q_b"]),
        ).functional(session=session)

        self.gate_proj = (
            None
            if self.fused_gate
            else prepare_projection(
                source,
                weights["gate"],
                scratch.gate_swa,
                session=session,
                name=f"{name}.gate",
                workspace=workspace,
                activation_mode=prefill_dense_activation_mode(session, mode=mode, weight=weights["gate"]),
            ).functional(session=session)
        )
        o_act_mode = prefill_dense_activation_mode(session, mode=mode, weight=weights["o_proj"])
        swa_gate_decl = (
            proj_buf[:, _QKV_BASE_WIDTH : _QKV_BASE_WIDTH + self.num_heads * V_HEAD_DIM]
            if self.fused_gate
            else scratch.gate_swa
        )
        self.fused_o_proj = supports_fused_sigmoid_mul_mxfp8_proj(
            scratch.expanded_swa.view(tokens, -1),
            weights["o_proj"],
            scratch.o_proj_out,
            activation_mode=o_act_mode,
            session=session,
        )
        if self.fused_o_proj:
            self.o_proj = PreparedFusedSigmoidMulProj(
                scratch.expanded_swa.view(tokens, -1),
                swa_gate_decl,
                weights["o_proj"],
                scratch.o_proj_out,
                positions=metadata.positions if self.use_unabsorbed else None,
                session=session,
                name=f"{name}.o_proj",
                workspace=workspace,
            ).functional(session=session)
        else:
            self.o_proj = prepare_projection(
                scratch.expanded_swa.view(tokens, -1),
                weights["o_proj"],
                scratch.o_proj_out,
                session=session,
                name=f"{name}.o_proj",
                workspace=workspace,
                activation_mode=o_act_mode,
            ).functional(session=session)
        self.o_reduction = (
            PreparedAllReduce(
                scratch.o_proj_out,
                scratch.o_proj_reduced,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.o_reduce",
            ).functional(session=session)
            if (self.sharded_heads and runtime is not None)
            else None
        )
        self.post_proj_norm = (
            PreparedRMSNorm(
                scratch.o_proj_reduced if self.o_reduction is not None else scratch.o_proj_out,
                weights["post_proj_norm"],
                scratch.output,
                eps=eps,
                session=session,
                name=f"{name}.post_proj_norm",
            ).functional()
            if apply_post_norm
            else None
        )

        if self.use_unabsorbed:
            self.use_direct_verify = False
            self.quantized_kv_b = not isinstance(kv_b_weight, torch.Tensor)
            self.query_absorption = None
            self.value_expansion = None
            self.attention = None
            if kv_b_split_layout:
                kv_b_split = kv_b_weight
            else:
                view = kv_b_weight.view(self.num_heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
                kv_b_split = persistent_copy(
                    torch.cat(
                        (
                            view[:, :QK_NOPE_HEAD_DIM].reshape(self.num_heads * QK_NOPE_HEAD_DIM, KV_LORA_RANK),
                            view[:, QK_NOPE_HEAD_DIM:].reshape(self.num_heads * V_HEAD_DIM, KV_LORA_RANK),
                        ),
                        dim=0,
                    ).contiguous()
                )

            def _decl(role: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                if examples is not None:
                    return declaration_tensor(examples, f"swa_unabs.{role}", shape, dtype, device)
                return torch.zeros(shape, dtype=dtype, device=device)

            staged_nope_decl, staged_rope_decl = scratch.unabsorbed_staged_split(self.kv_tot)
            kv_out_decl = scratch.unabsorbed_kv_out(self.kv_tot, heads=self.num_heads)
            k_unabs_decl = scratch.unabsorbed_k(self.kv_tot, heads=self.num_heads)
            v_unabs_decl = kv_out_decl[:, self.num_heads * QK_NOPE_HEAD_DIM :].view(
                self.kv_tot, self.num_heads, V_HEAD_DIM
            )
            cu_q_decl = _decl("cu_q", (2,), torch.int32)
            cu_k_decl = _decl("cu_k", (2,), torch.int32)

            kv_decl = scratch.projected_fused[: tokens * SWA_RECORD_WIDTH].view(tokens, SWA_RECORD_WIDTH)
            warmup_stage_swa_ring_split(
                self.window,
                kv_decl,
                staged_nope_decl,
                staged_rope_decl,
                metadata.state_rows,
                metadata.starts,
                metadata.query_start_loc,
                metadata.lengths,
                SWA_WINDOW,
            )
            warmup_pack_swa_unabsorbed_k(
                kv_out_decl[:, : self.num_heads * QK_NOPE_HEAD_DIM],
                staged_rope_decl,
                k_unabs_decl,
            )
            warmup_rotary_tail_inplace(
                scratch.q_swa,
                staged_rope_decl[:tokens],
                staged_rope_decl[:tokens],
                offset=QK_NOPE_HEAD_DIM,
            )

            self.kv_b_proj = prepare_projection(
                staged_nope_decl,
                kv_b_split,
                kv_out_decl,
                session=session,
                name=f"{name}.kv_b",
                workspace=workspace,
                activation_mode=prefill_dense_activation_mode(session, mode=mode, weight=kv_b_split),
            ).functional(session=session)
            self.unabsorbed_attention = PreparedVarlenAttention(
                scratch.q_swa,
                k_unabs_decl,
                v_unabs_decl,
                cu_q_decl,
                scratch.expanded_swa,
                cu_k=cu_k_decl,
                max_seqlen=tokens,
                max_seqlen_k=self.kv_tot,
                causal=True,
                window=(SWA_WINDOW - 1, 0),
                sink=self.sink,
                softmax_scale=MLA_SCALE,
                session=session,
                workspace=workspace,
                name=f"{name}.attention",
            ).functional(session=session)
            return

        kv_decl_w = scratch.projected_fused[: tokens * SWA_RECORD_WIDTH].view(tokens, SWA_RECORD_WIDTH)
        rope_decl_w = scratch.projected_fused[: tokens * QK_ROPE_HEAD_DIM].view(tokens, QK_ROPE_HEAD_DIM)
        warmup_rotary_kv_pack(scratch.kv_nope, proj_buf[:, Q_LORA_RANK + KV_LORA_RANK : _QKV_BASE_WIDTH], kv_decl_w, rope_decl_w, rope_decl_w)
        warmup_rotary_tail_copy(scratch.q_swa, scratch.q_abs_swa, rope_decl_w, rope_decl_w, src_offset=QK_NOPE_HEAD_DIM, dst_offset=KV_LORA_RANK)
        self.kv_b_proj = None
        self.unabsorbed_attention = None
        absorb_w, expand_w, batched_cls = split_kv_b_weights(
            kv_b_weight, self.num_heads, split_layout=kv_b_split_layout
        )
        self.quantized_kv_b = batched_cls is BatchedQuantizedProjection
        self.query_absorption = batched_cls(
            scratch.q_swa[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
            absorb_w,
            scratch.q_abs_swa[:, :, :KV_LORA_RANK].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        ).functional(session=session)
        self.value_expansion = batched_cls(
            scratch.attended_swa.transpose(0, 1),
            expand_w,
            scratch.expanded_swa.transpose(0, 1),
            major="k",
            session=session,
            name=f"{name}.expand_value",
        ).functional(session=session)

        self.use_direct_verify = (
            mode in ("decode", "verify")
            and 1 <= self.max_query_tokens <= 16
            and tokens == rows * self.max_query_tokens
        )
        if mode == "prefill":
            kv_decl = scratch.projected_fused[: tokens * SWA_RECORD_WIDTH].view(tokens, SWA_RECORD_WIDTH)
            self.attention = PreparedSwaMlaPrefill(
                scratch.q_abs_swa,
                self.window,
                kv_decl,
                self.sink,
                scratch.attended_swa,
                metadata,
                scale=MLA_SCALE,
                window_size=SWA_WINDOW,
                session=session,
                name=f"{name}.attention",
            ).functional(session=session)
        elif self.use_direct_verify:
            kv_decl = scratch.projected_fused[: tokens * SWA_RECORD_WIDTH].view(tokens, SWA_RECORD_WIDTH)
            self.attention = PreparedSwaMlaVerify(
                scratch.q_abs_swa,
                self.window,
                kv_decl,
                self.sink,
                scratch.attended_swa,
                metadata,
                scale=MLA_SCALE,
                window_size=SWA_WINDOW,
                session=session,
                name=f"{name}.attention",
            ).functional(session=session)
        else:
            kv_decl = scratch.projected_fused[: tokens * SWA_RECORD_WIDTH].view(tokens, SWA_RECORD_WIDTH)
            warmup_stage_swa_ring(
                self.window,
                kv_decl,
                scratch.swa_staged,
                metadata.state_rows,
                metadata.starts,
                metadata.query_start_loc,
                metadata.lengths,
                SWA_WINDOW,
            )
            staged_pages = scratch.swa_staged.view(rows * self.pages_per_row, SWA_PAGE_SIZE, SWA_RECORD_WIDTH)
            caps = dense_mla.Caps(
                device=device,
                mode="decode" if mode == "decode" else "verify",
                kv_dtype=torch.bfloat16,
                q_dtype=torch.bfloat16,
                num_q_heads=self.num_heads,
                page_size=SWA_PAGE_SIZE,
                max_total_q=tokens,
                max_batch=rows,
                max_cache_tokens=self.stage_len,
                max_page_table_width=self.pages_per_row,
                num_cache_pages=rows * self.pages_per_row,
                head_dim=SWA_RECORD_WIDTH,
                v_head_dim=KV_LORA_RANK,
                window_size=SWA_WINDOW,
                causal=True,
                partial_dtype=torch.float32,
            )
            self.attention = PreparedDenseMLA(
                scratch.q_abs_swa,
                staged_pages,
                scratch.attended_swa,
                self.page_table,
                scratch.swa_lengths,
                metadata.query_start_loc,
                caps=caps,
                scale=MLA_SCALE,
                session=session,
                name=f"{name}.attention",
                workspace=workspace,
                lse=scratch.lse_swa,
            ).functional(session=session, cache=None)

    def __call__(
        self,
        source: torch.Tensor,
        metadata,
        *,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        swa_plan: tuple | None = None,
        window_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, object, None]:
        m = metadata
        tokens = source.shape[0]
        rows = m.starts.numel()
        dtype = source.dtype

        projected = self.qkv_a(source)
        q_resid = self.q_norm(projected[:, :Q_LORA_RANK])
        kv_nope = self.kv_norm(projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK])
        k_rope_raw = projected[:, Q_LORA_RANK + KV_LORA_RANK : _QKV_BASE_WIDTH]
        gate = (
            projected[:, _QKV_BASE_WIDTH : _QKV_BASE_WIDTH + self.num_heads * V_HEAD_DIM]
            if self.fused_gate
            else None
        )

        if cos_sin is None:
            cos, sin = self.rotary.cos_sin(rotary_positions(m), indexed=False, dtype=dtype)
        else:
            cos, sin = cos_sin
        kv_record = torch.empty((tokens, SWA_RECORD_WIDTH), dtype=dtype, device=source.device)
        rotary_kv_pack(kv_nope, k_rope_raw, kv_record, cos, sin)
        del kv_nope

        q_raw = self.q_b(q_resid).view(tokens, self.num_heads, QK_HEAD_DIM)
        del q_resid

        if self.use_unabsorbed:
            rotary_tail_inplace(q_raw, cos, sin, QK_NOPE_HEAD_DIM)
            q_unabs = q_raw

            # Stage chronological prior ring history + current chunk records before committing new tokens.
            staged_nope = torch.empty((self.kv_tot, KV_LORA_RANK), dtype=dtype, device=source.device)
            staged_rope = torch.empty((self.kv_tot, QK_ROPE_HEAD_DIM), dtype=dtype, device=source.device)
            stage_swa_ring_split(
                self.window,
                kv_record,
                staged_nope,
                staged_rope,
                m.state_rows,
                m.starts,
                m.query_start_loc,
                m.lengths,
                SWA_WINDOW,
            )
            if window_cache is not None:
                _, live, ring_write_slots = prepare_swa_plan(
                    m, swa_stage_tokens(self.max_query_tokens), self.max_query_tokens
                )
                wc_bf16 = window_cache.view(torch.bfloat16).view(
                    rows, SWA_WINDOW + self.max_query_tokens, SWA_RECORD_WIDTH
                )
                scatter_rows(kv_record, ring_write_slots, wc_bf16.view(-1, SWA_RECORD_WIDTH), live, allow_zero=True)
                commit_record = None
            elif self.deferred:
                commit_record = kv_record
            else:
                self.commit(m.lengths, kv_record, m)
                commit_record = None
            del kv_record

            kv_out = self.kv_b_proj(staged_nope)
            del staged_nope
            k_unabs = torch.empty((self.kv_tot, self.num_heads, QK_HEAD_DIM), dtype=dtype, device=source.device)
            pack_swa_unabsorbed_k(kv_out[:, : self.num_heads * QK_NOPE_HEAD_DIM], staged_rope, k_unabs)
            del staged_rope
            v_unabs = kv_out[:, self.num_heads * QK_NOPE_HEAD_DIM :].view(self.kv_tot, self.num_heads, V_HEAD_DIM)

            state_row = m.state_rows[0]
            q_base = m.query_start_loc[0].to(torch.int64)
            span_len = (m.query_start_loc[1].to(torch.int64) - q_base).clamp(0, tokens)
            live_req = state_row > 0
            seq_len = torch.where(
                live_req, m.lengths[0].to(torch.int64).clamp(0, tokens).minimum(span_len), 0
            )
            hist_len = torch.where(
                live_req & (seq_len > 0), m.starts[0].to(torch.int64).clamp(0, SWA_WINDOW - 1), 0
            )
            zero_i32 = torch.zeros(1, dtype=torch.int32, device=source.device)
            cu_q = torch.cat((zero_i32, seq_len.to(torch.int32).view(1)))
            cu_k = torch.cat((zero_i32, (hist_len + seq_len).to(torch.int32).view(1)))
            expanded = self.unabsorbed_attention(q_unabs, k_unabs, v_unabs, cu_q, cu_k=cu_k).view(tokens, -1)
            del q_unabs, k_unabs, v_unabs, kv_out

            if gate is None:
                gate = self.gate_proj(source)
            if self.fused_o_proj:
                projected_out = self.o_proj(expanded, gate, positions=m.positions)
            else:
                expanded = torch.where((m.positions >= 0)[:, None], expanded, 0)
                gated = (expanded * torch.sigmoid(gate)).contiguous()
                projected_out = self.o_proj(gated)
            if self.o_reduction is not None:
                projected_out = self.o_reduction(projected_out)
            output = projected_out if self.post_proj_norm is None else self.post_proj_norm(projected_out)
            return output, commit_record, None

        q_absorbed = torch.empty((tokens, self.num_heads, SWA_RECORD_WIDTH), dtype=dtype, device=source.device)
        rotary_tail_copy(q_raw, q_absorbed, cos, sin, QK_NOPE_HEAD_DIM, KV_LORA_RANK)
        self.query_absorption(
            q_raw[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1),
            output=q_absorbed[:, :, :KV_LORA_RANK].transpose(0, 1),
        )
        del q_raw

        if self.mode == "prefill" or self.use_direct_verify:
            attended = self.attention(q_absorbed, kv_record, m, window=self.window)
            if swa_plan is None:
                live = ring_write_slots = None
            else:
                _, live, ring_write_slots = swa_plan
        else:
            # Stage up to 511 prior ring tokens (evict_first) plus this step's KV records directly into
            # chronological order in one fused Triton pass without intermediate copies.
            if swa_plan is None:
                cache_seqlens, live, ring_write_slots = prepare_swa_plan(
                    m, self.stage_len, self.max_query_tokens
                )
            else:
                cache_seqlens, live, ring_write_slots = swa_plan

            staged = torch.empty((rows, self.stage_len, SWA_RECORD_WIDTH), dtype=dtype, device=source.device)
            stage_swa_ring(
                self.window,
                kv_record,
                staged,
                m.state_rows,
                m.starts,
                m.query_start_loc,
                m.lengths,
                SWA_WINDOW,
            )
            staged_pages = staged.view(rows * self.pages_per_row, SWA_PAGE_SIZE, SWA_RECORD_WIDTH)
            attended, lse = self.attention(
                q_absorbed,
                page_table=self.page_table,
                lengths=cache_seqlens,
                starts=m.query_start_loc,
                cache=staged_pages,
            )

            # Exact post-hoc learnable attention sink using FP32 natural-log LSE.
            attended = apply_attention_sink(attended, lse, self.sink, live)
        del q_absorbed

        if window_cache is not None:
            # Stage only this step's new records for batched PreparedRingCommit across all 30 SWA layers.
            # Active tokens are packed contiguously at the front of kv_record, so decode and verify must
            # both scatter by request-indexed ring_write_slots rather than copying by row index.
            if ring_write_slots is None:
                _, live, ring_write_slots = prepare_swa_plan(
                    m, swa_stage_tokens(self.max_query_tokens), self.max_query_tokens
                )
            wc_bf16 = window_cache.view(torch.bfloat16).view(
                rows, SWA_WINDOW + self.max_query_tokens, SWA_RECORD_WIDTH
            )
            scatter_rows(kv_record, ring_write_slots, wc_bf16.view(-1, SWA_RECORD_WIDTH), live, allow_zero=True)
            commit_record = None
        elif self.deferred:
            commit_record = kv_record
        else:
            self.commit(m.lengths, kv_record, m)
            commit_record = None
        del kv_record

        expanded_buf = torch.empty((tokens, self.num_heads, V_HEAD_DIM), dtype=dtype, device=source.device)
        self.value_expansion(attended.transpose(0, 1), output=expanded_buf.transpose(0, 1))
        del attended
        expanded = expanded_buf.view(tokens, -1)

        if gate is None:
            gate = self.gate_proj(source)
        if self.fused_o_proj:
            projected_out = self.o_proj(expanded, gate)
        else:
            gated = (expanded * torch.sigmoid(gate)).contiguous()
            projected_out = self.o_proj(gated)
        if self.o_reduction is not None:
            projected_out = self.o_reduction(projected_out)
        output = projected_out if self.post_proj_norm is None else self.post_proj_norm(projected_out)
        return output, commit_record, None

    def commit(self, counts: torch.Tensor, record: torch.Tensor | None, metadata) -> None:
        """Write only the last min(count, 512) accepted tokens per request into the circular ring."""
        if record is None:
            return
        commit_swa_ring(
            record,
            self.window,
            metadata.state_rows,
            metadata.starts,
            metadata.query_start_loc,
            metadata.positions,
            counts,
            SWA_WINDOW,
        )
