# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Interleaved 3D M-RoPE for Hy4-flash indexed, sliding, indexer, and DFly2 layers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.triton import warmup_triton

from .config import QK_ROPE_HEAD_DIM


@triton.jit
def _rotary_tail_inplace_kernel(
    Q_PTR,
    COS_PTR,
    SIN_PTR,
    stride_qt,
    stride_qh,
    stride_ct,
    stride_st,
    HEADS: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hb = tl.program_id(1).to(tl.int64)
    h = pid_hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h < HEADS
    p = tl.arange(0, 32)
    c0 = tl.load(COS_PTR + pid_t * stride_ct + 2 * p).to(tl.float32)
    c1 = tl.load(COS_PTR + pid_t * stride_ct + 2 * p + 1).to(tl.float32)
    s0 = tl.load(SIN_PTR + pid_t * stride_st + 2 * p).to(tl.float32)
    s1 = tl.load(SIN_PTR + pid_t * stride_st + 2 * p + 1).to(tl.float32)
    base = Q_PTR + pid_t * stride_qt + h[:, None] * stride_qh + OFFSET
    x0 = tl.load(base + 2 * p[None, :], mask=h_mask[:, None]).to(tl.float32)
    x1 = tl.load(base + 2 * p[None, :] + 1, mask=h_mask[:, None]).to(tl.float32)
    y0 = (x0 * c0[None, :] - x1 * s0[None, :]).to(tl.bfloat16)
    y1 = (x1 * c1[None, :] + x0 * s1[None, :]).to(tl.bfloat16)
    tl.store(base + 2 * p[None, :], y0, mask=h_mask[:, None])
    tl.store(base + 2 * p[None, :] + 1, y1, mask=h_mask[:, None])


def warmup_rotary_tail_inplace(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    offset: int,
) -> None:
    """Warm up the in-place tail-64 interleaved rotary kernel before graph capture."""
    if isinstance(q, torch._subclasses.FakeTensor) or not q.is_cuda:
        return
    tokens, heads, head_dim = q.shape
    if tokens == 0 or heads == 0:
        return
    if head_dim - offset != QK_ROPE_HEAD_DIM:
        raise ValueError(f"rotary tail expects 64 trailing dims, got {head_dim - offset}")
    block_h = min(8, triton.next_power_of_2(heads))
    compiled = warmup_triton(
        _rotary_tail_inplace_kernel,
        (
            q,
            cos,
            sin,
            q.stride(0),
            q.stride(1),
            cos.stride(0),
            sin.stride(0),
            heads,
            offset,
            block_h,
        ),
        (tokens, triton.cdiv(heads, block_h)),
        num_warps=4,
    )
    compiled._init_handles()


@torch.library.custom_op("flare::hy4_rotary_tail_inplace", mutates_args=("q",))
def rotary_tail_inplace(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    offset: int,
) -> None:
    """Rotate ``q[:, :, offset:offset+64]`` in-place in FP32, avoiding a full-Q copy."""
    tokens, heads, head_dim = q.shape
    if tokens == 0 or heads == 0:
        return
    if head_dim - offset != QK_ROPE_HEAD_DIM:
        raise ValueError(f"rotary tail expects 64 trailing dims, got {head_dim - offset}")
    if not q.is_cuda or q.dtype != torch.bfloat16:
        q[:, :, offset:].copy_(InterleavedMRoPE.apply(q[:, :, offset:], cos, sin))
        return
    block_h = min(8, triton.next_power_of_2(heads))
    _rotary_tail_inplace_kernel[(tokens, triton.cdiv(heads, block_h))](
        q,
        cos,
        sin,
        q.stride(0),
        q.stride(1),
        cos.stride(0),
        sin.stride(0),
        HEADS=heads,
        OFFSET=offset,
        BLOCK_H=block_h,
        num_warps=4,
    )


@rotary_tail_inplace.register_fake
def _fake_rotary_tail_inplace(q, cos, sin, offset):
    pass


@triton.jit
def _rotary_kv_pack_kernel(
    KV_NOPE_PTR,
    K_ROPE_PTR,
    COS_PTR,
    SIN_PTR,
    OUT_PTR,
    stride_nt,
    stride_rt,
    stride_ct,
    stride_st,
    stride_ot,
    D_NOPE: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    offs_n = tl.arange(0, D_NOPE)
    nope = tl.load(KV_NOPE_PTR + pid_t * stride_nt + offs_n)
    tl.store(OUT_PTR + pid_t * stride_ot + offs_n, nope)
    p = tl.arange(0, 32)
    c0 = tl.load(COS_PTR + pid_t * stride_ct + 2 * p).to(tl.float32)
    c1 = tl.load(COS_PTR + pid_t * stride_ct + 2 * p + 1).to(tl.float32)
    s0 = tl.load(SIN_PTR + pid_t * stride_st + 2 * p).to(tl.float32)
    s1 = tl.load(SIN_PTR + pid_t * stride_st + 2 * p + 1).to(tl.float32)
    r_base = K_ROPE_PTR + pid_t * stride_rt
    x0 = tl.load(r_base + 2 * p).to(tl.float32)
    x1 = tl.load(r_base + 2 * p + 1).to(tl.float32)
    y0 = (x0 * c0 - x1 * s0).to(tl.bfloat16)
    y1 = (x1 * c1 + x0 * s1).to(tl.bfloat16)
    o_rope = OUT_PTR + pid_t * stride_ot + D_NOPE
    tl.store(o_rope + 2 * p, y0)
    tl.store(o_rope + 2 * p + 1, y1)


@triton.jit
def _rotary_tail_copy_kernel(
    SRC_PTR,
    DST_PTR,
    COS_PTR,
    SIN_PTR,
    stride_st,
    stride_sh,
    stride_dt,
    stride_dh,
    stride_ct,
    stride_sint,
    HEADS: tl.constexpr,
    SRC_OFF: tl.constexpr,
    DST_OFF: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hb = tl.program_id(1).to(tl.int64)
    h = pid_hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h < HEADS
    p = tl.arange(0, 32)
    c0 = tl.load(COS_PTR + pid_t * stride_ct + 2 * p).to(tl.float32)
    c1 = tl.load(COS_PTR + pid_t * stride_ct + 2 * p + 1).to(tl.float32)
    s0 = tl.load(SIN_PTR + pid_t * stride_sint + 2 * p).to(tl.float32)
    s1 = tl.load(SIN_PTR + pid_t * stride_sint + 2 * p + 1).to(tl.float32)
    s_base = SRC_PTR + pid_t * stride_st + h[:, None] * stride_sh + SRC_OFF
    d_base = DST_PTR + pid_t * stride_dt + h[:, None] * stride_dh + DST_OFF
    x0 = tl.load(s_base + 2 * p[None, :], mask=h_mask[:, None]).to(tl.float32)
    x1 = tl.load(s_base + 2 * p[None, :] + 1, mask=h_mask[:, None]).to(tl.float32)
    y0 = (x0 * c0[None, :] - x1 * s0[None, :]).to(tl.bfloat16)
    y1 = (x1 * c1[None, :] + x0 * s1[None, :]).to(tl.bfloat16)
    tl.store(d_base + 2 * p[None, :], y0, mask=h_mask[:, None])
    tl.store(d_base + 2 * p[None, :] + 1, y1, mask=h_mask[:, None])


@triton.jit
def _rotary_1d_kernel(
    SRC_PTR,
    DST_PTR,
    COS_PTR,
    SIN_PTR,
    stride_st,
    stride_dt,
    stride_ct,
    stride_sint,
):
    pid_t = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, 32)
    c0 = tl.load(COS_PTR + pid_t * stride_ct + 2 * p).to(tl.float32)
    c1 = tl.load(COS_PTR + pid_t * stride_ct + 2 * p + 1).to(tl.float32)
    s0 = tl.load(SIN_PTR + pid_t * stride_sint + 2 * p).to(tl.float32)
    s1 = tl.load(SIN_PTR + pid_t * stride_sint + 2 * p + 1).to(tl.float32)
    x0 = tl.load(SRC_PTR + pid_t * stride_st + 2 * p).to(tl.float32)
    x1 = tl.load(SRC_PTR + pid_t * stride_st + 2 * p + 1).to(tl.float32)
    tl.store(DST_PTR + pid_t * stride_dt + 2 * p, (x0 * c0 - x1 * s0).to(tl.bfloat16))
    tl.store(DST_PTR + pid_t * stride_dt + 2 * p + 1, (x1 * c1 + x0 * s1).to(tl.bfloat16))


def warmup_rotary_kv_pack(kv_nope: torch.Tensor, k_rope: torch.Tensor, out: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    if isinstance(kv_nope, torch._subclasses.FakeTensor) or not kv_nope.is_cuda or kv_nope.shape[0] == 0:
        return
    compiled = warmup_triton(
        _rotary_kv_pack_kernel,
        (kv_nope, k_rope, cos, sin, out, kv_nope.stride(0), k_rope.stride(0), cos.stride(0), sin.stride(0), out.stride(0), kv_nope.shape[1]),
        (kv_nope.shape[0],),
        num_warps=4,
    )
    compiled._init_handles()


@torch.library.custom_op("flare::hy4_rotary_kv_pack", mutates_args=("out",))
def rotary_kv_pack(kv_nope: torch.Tensor, k_rope: torch.Tensor, out: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    tokens = kv_nope.shape[0]
    if tokens == 0:
        return
    if not kv_nope.is_cuda or kv_nope.dtype != torch.bfloat16:
        out[:, : kv_nope.shape[1]].copy_(kv_nope)
        out[:, kv_nope.shape[1] :].copy_(InterleavedMRoPE.apply(k_rope, cos, sin))
        return
    _rotary_kv_pack_kernel[(tokens,)](
        kv_nope, k_rope, cos, sin, out,
        kv_nope.stride(0), k_rope.stride(0), cos.stride(0), sin.stride(0), out.stride(0),
        D_NOPE=kv_nope.shape[1], num_warps=4,
    )


@rotary_kv_pack.register_fake
def _fake_rotary_kv_pack(kv_nope, k_rope, out, cos, sin):
    pass


def warmup_rotary_tail_copy(src: torch.Tensor, dst: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, src_offset: int, dst_offset: int) -> None:
    if isinstance(src, torch._subclasses.FakeTensor) or not src.is_cuda or src.shape[0] == 0:
        return
    tokens, heads, _ = src.shape
    block_h = min(8, triton.next_power_of_2(heads))
    compiled = warmup_triton(
        _rotary_tail_copy_kernel,
        (src, dst, cos, sin, src.stride(0), src.stride(1), dst.stride(0), dst.stride(1), cos.stride(0), sin.stride(0), heads, src_offset, dst_offset, block_h),
        (tokens, triton.cdiv(heads, block_h)),
        num_warps=4,
    )
    compiled._init_handles()


@torch.library.custom_op("flare::hy4_rotary_tail_copy", mutates_args=("dst",))
def rotary_tail_copy(src: torch.Tensor, dst: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, src_offset: int, dst_offset: int) -> None:
    tokens, heads, _ = src.shape
    if tokens == 0 or heads == 0:
        return
    if not src.is_cuda or src.dtype != torch.bfloat16:
        dst[:, :, dst_offset : dst_offset + QK_ROPE_HEAD_DIM].copy_(
            InterleavedMRoPE.apply(src[:, :, src_offset : src_offset + QK_ROPE_HEAD_DIM], cos, sin)
        )
        return
    block_h = min(8, triton.next_power_of_2(heads))
    _rotary_tail_copy_kernel[(tokens, triton.cdiv(heads, block_h))](
        src, dst, cos, sin,
        src.stride(0), src.stride(1), dst.stride(0), dst.stride(1), cos.stride(0), sin.stride(0),
        HEADS=heads, SRC_OFF=src_offset, DST_OFF=dst_offset, BLOCK_H=block_h, num_warps=4,
    )


@rotary_tail_copy.register_fake
def _fake_rotary_tail_copy(src, dst, cos, sin, src_offset, dst_offset):
    pass


def warmup_rotary_1d(src: torch.Tensor, dst: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    if isinstance(src, torch._subclasses.FakeTensor) or not src.is_cuda or src.shape[0] == 0:
        return
    compiled = warmup_triton(
        _rotary_1d_kernel,
        (src, dst, cos, sin, src.stride(0), dst.stride(0), cos.stride(0), sin.stride(0)),
        (src.shape[0],),
        num_warps=2,
    )
    compiled._init_handles()


@torch.library.custom_op("flare::hy4_rotary_1d", mutates_args=("dst",))
def rotary_1d(src: torch.Tensor, dst: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    tokens = src.shape[0]
    if tokens == 0:
        return
    if not src.is_cuda or src.dtype != torch.bfloat16:
        dst.copy_(InterleavedMRoPE.apply(src, cos, sin))
        return
    _rotary_1d_kernel[(tokens,)](
        src, dst, cos, sin,
        src.stride(0), dst.stride(0), cos.stride(0), sin.stride(0),
        num_warps=2,
    )


@rotary_1d.register_fake
def _fake_rotary_1d(src, dst, cos, sin):
    pass


class InterleavedMRoPE:
    """Precomputed inverse frequencies and interleaved pair rotation for 3D M-RoPE.

    Supports both 1-column text positions ``[T, 1]`` (broadcast across all three axes)
    and 3-column multimodal positions ``[T, 3]`` (time, height, width), interleaving
    the frequency planes according to ``mrope_section`` (``(12, 10, 10)`` for 64-dim
    RoPE). Matches ``HYV4FlashRotaryEmbedding`` and ``apply_rotary_pos_emb``.
    """

    def __init__(self, config, device: torch.device):
        half = QK_ROPE_HEAD_DIM // 2
        steps = torch.arange(0, QK_ROPE_HEAD_DIM, 2, dtype=torch.float32, device=device) / QK_ROPE_HEAD_DIM
        self.inv_freq_indexed = persistent_copy(1.0 / (config.rope_theta_indexed ** steps))
        self.inv_freq_sliding = persistent_copy(1.0 / (config.rope_theta_sliding ** steps))
        # Map each of the 32 frequency pairs to its axis in {0: T, 1: H, 2: W}.
        axes = [0] * half
        for axis, offset in ((1, 1), (2, 2)):
            for i in range(offset, config.mrope_section[axis] * 3, 3):
                axes[i] = axis
        self.axis_index = persistent_copy(torch.tensor(axes, dtype=torch.int64, device=device))

    def cos_sin(
        self,
        positions: torch.Tensor,
        *,
        indexed: bool,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(cos, sin)`` of shape ``[T, 64]`` in ``dtype`` for interleaved pairs."""
        inv_freq = self.inv_freq_indexed if indexed else self.inv_freq_sliding
        if positions.ndim == 1:
            pos = positions.clamp_min(0).float()[:, None]
            angles = pos * inv_freq[None, :]
        elif positions.shape[1] == 1:
            pos = positions[:, 0].clamp_min(0).float()[:, None]
            angles = pos * inv_freq[None, :]
        else:
            pos3 = positions.clamp_min(0).float()  # [T, 3]
            per_pair_pos = pos3[:, self.axis_index]  # [T, 32]
            angles = per_pair_pos * inv_freq[None, :]
        cos = angles.cos().to(dtype).repeat_interleave(2, dim=-1)
        sin = angles.sin().to(dtype).repeat_interleave(2, dim=-1)
        return cos, sin

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply interleaved pair rotation in FP32 and cast back to ``x.dtype``.

        ``x`` has shape ``[T, ..., 64]``; ``cos`` and ``sin`` have shape ``[T, 64]``.
        """
        view_shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (x.shape[-1],)
        c = cos.view(view_shape)
        s = sin.view(view_shape)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
        return ((x.float() * c) + (rot.float() * s)).to(x.dtype)
