# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused Q/KV RMSNorm + KV RoPE + DeepSeek-V4.1 528-byte SWA FP8 cache scatter-write."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ue8m0_scale_and_inv(amax, min_amax):
    amax = tl.maximum(amax, min_amax)
    bits = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    mant = bits & 0x007FFFFF
    bumped = tl.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits)
    sbyte_i32 = ((bumped >> 23) & 0xFF).to(tl.int32)
    inv_bits = tl.maximum(254 - sbyte_i32, 0).to(tl.uint32) << 23
    inv = tl.where(sbyte_i32 == 0, 0.0, inv_bits.to(tl.float32, bitcast=True))
    return sbyte_i32.to(tl.uint8), inv


@triton.jit
def _quantize_e4m3_u8(values, inv):
    return (
        tl.minimum(tl.maximum(values * inv[:, None], -448.0), 448.0)
        .to(tl.float8e4nv)
        .to(tl.uint8, bitcast=True)
    )


@triton.jit
def _q_kv_norm_rope_swa_write_kernel(
    X,
    QW,
    KW,
    ANGLES,
    SLOTS,
    Q_OUT,
    KV_CACHE,
    BLOCK_STRIDE: tl.int64,
    SLOT_CAPACITY: tl.int64,
    PAGE_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    MIN_AMAX: tl.constexpr,
):
    """Fused Q RMSNorm (1280) + KV RMSNorm (512) + KV RoPE (64) + 528-byte SWA FP8+UE8M0 scatter-write."""
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if task == 0:
        qc = tl.arange(0, 2048)
        qm = qc < 1280
        qx = tl.load(X + row * 1792 + qc, mask=qm, other=0.0).to(tl.float32)
        qw = tl.load(QW + qc, mask=qm, other=0.0).to(tl.float32)
        qinv = tl.rsqrt(tl.sum(qx * qx, 0) / 1280.0 + EPS)
        tl.store(Q_OUT + row * 1280 + qc, (qx * qinv * qw).to(tl.bfloat16), mask=qm)
    else:
        slot = tl.load(SLOTS + row).to(tl.int64)
        if slot < 0 or slot >= SLOT_CAPACITY:
            return
        block_idx = slot // PAGE_SIZE
        entry_idx = slot - block_idx * PAGE_SIZE
        dst = KV_CACHE + block_idx * BLOCK_STRIDE + entry_idx * 528

        g_idx = tl.arange(0, 16)
        c_idx = tl.arange(0, 32)
        off_kv = g_idx[:, None].to(tl.int64) * 32 + c_idx[None, :]
        kx = tl.load(X + row * 1792 + 1280 + off_kv).to(tl.float32)
        kw = tl.load(KW + off_kv).to(tl.float32)
        kinv = tl.rsqrt(tl.sum(kx * kx) / 512.0 + EPS)

        yn = (kx * kinv * kw).to(tl.bfloat16).to(tl.float32)
        sbyte_n, inv_n = _ue8m0_scale_and_inv(tl.max(tl.abs(yn), axis=1), MIN_AMAX)
        qn = _quantize_e4m3_u8(yn, inv_n)
        nope_g = g_idx < 14
        tl.store(dst + off_kv, qn, mask=nope_g[:, None])
        tl.store(dst + 512 + g_idx, sbyte_n, mask=nope_g)

        g2 = tl.arange(0, 2)
        p16 = tl.arange(0, 16)
        pair_idx = g2[:, None] * 16 + p16[None, :]
        rope_col = 448 + pair_idx.to(tl.int64) * 2
        xa = tl.load(X + row * 1792 + 1280 + rope_col).to(tl.float32)
        xb = tl.load(X + row * 1792 + 1280 + rope_col + 1).to(tl.float32)
        wa = tl.load(KW + rope_col).to(tl.float32)
        wb = tl.load(KW + rope_col + 1).to(tl.float32)
        a = (xa * kinv * wa).to(tl.bfloat16).to(tl.float32)
        b = (xb * kinv * wb).to(tl.bfloat16).to(tl.float32)
        cos = tl.load(ANGLES + row * 64 + pair_idx)
        sin = tl.load(ANGLES + row * 64 + 32 + pair_idx)
        ra = (a * cos - b * sin).to(tl.bfloat16).to(tl.float32)
        rb = (a * sin + b * cos).to(tl.bfloat16).to(tl.float32)

        amax_r = tl.maximum(tl.max(tl.abs(ra), axis=1), tl.max(tl.abs(rb), axis=1))
        sbyte_r, inv_r = _ue8m0_scale_and_inv(amax_r, MIN_AMAX)
        qa = _quantize_e4m3_u8(ra, inv_r)
        qb = _quantize_e4m3_u8(rb, inv_r)
        tl.store(dst + rope_col, qa)
        tl.store(dst + rope_col + 1, qb)
        tl.store(dst + 512 + 14 + g2, sbyte_r)


def fused_q_kv_norm_rope_swa_write(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    angles: torch.Tensor,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    eps: float,
    *,
    page_size: int = 128,
    min_amax: float = 1e-4,
) -> torch.Tensor:
    """Run fused Q/KV RMSNorm + KV RoPE + 528-byte DeepSeek-V4.1 SWA cache write, returning query_low [rows, 1280]."""
    page_size_int = int(page_size)
    if page_size_int <= 0:
        raise ValueError("page_size must be positive")
    if (
        projected.ndim != 2
        or projected.shape[1] != 1792
        or projected.dtype != torch.bfloat16
        or not projected.is_contiguous()
    ):
        raise ValueError("projected must be contiguous [rows, 1792] BF16")
    rows = int(projected.shape[0])
    if qw.shape != (1280,) or qw.dtype != torch.bfloat16 or not qw.is_contiguous():
        raise ValueError("qw must be contiguous (1280,) BF16")
    if kw.shape != (512,) or kw.dtype != torch.bfloat16 or not kw.is_contiguous():
        raise ValueError("kw must be contiguous (512,) BF16")
    if (
        angles.shape != (rows, 64)
        or angles.dtype != torch.float32
        or not angles.is_contiguous()
    ):
        raise ValueError("angles must be contiguous (rows, 64) FP32")
    if (
        slots.ndim != 1
        or slots.shape[0] != rows
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
    ):
        raise ValueError("slots must be contiguous 1D int32 or int64 with length rows")
    min_row_bytes = page_size_int * 528
    if (
        kv_cache.ndim != 2
        or kv_cache.dtype != torch.uint8
        or kv_cache.shape[1] < min_row_bytes
        or kv_cache.stride(1) != 1
        or kv_cache.stride(0) < min_row_bytes
    ):
        raise ValueError(
            "kv_cache must be 2D uint8 with stride(1) == 1 and width, stride(0) >= page_size * 528"
        )
    device = projected.device
    if device.type != "cuda" or any(
        t.device != device for t in (qw, kw, angles, kv_cache, slots)
    ):
        raise ValueError("all tensor arguments must be on the same CUDA device")
    query_low = torch.empty((rows, 1280), dtype=torch.bfloat16, device=device)
    if rows == 0:
        return query_low
    slot_capacity = int(kv_cache.shape[0]) * page_size_int
    torch.library.wrap_triton(_q_kv_norm_rope_swa_write_kernel)[(rows, 2)](
        projected,
        qw,
        kw,
        angles,
        slots,
        query_low,
        kv_cache,
        int(kv_cache.stride(0)),
        slot_capacity,
        PAGE_SIZE=page_size_int,
        EPS=float(eps),
        MIN_AMAX=float(min_amax),
        num_warps=4,
    )
    return query_low


__all__ = ["fused_q_kv_norm_rope_swa_write"]
