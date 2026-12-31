# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct-ring tiled-query Triton prefill and ring commit for BF16 sliding-window MLA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import warmup_triton

_BLOCK_M = 32
_BLOCK_N = 32
_NUM_WARPS = 4
_NUM_STAGES = 2
_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


@triton.jit
def _swa_mla_prefill_kernel(
    Q,
    WINDOW_BUF,
    KV_NEW,
    SINK,
    OUT,
    STATE_ROW_PTR,
    START_PTR,
    QSL_PTR,
    LEN_PTR,
    stride_qt,
    stride_qh,
    stride_wr,
    stride_wt,
    stride_kt,
    stride_ot,
    stride_oh,
    stride_sr,
    stride_st,
    stride_qsl,
    stride_len,
    sm_scale,
    TOTAL_TOKENS: tl.constexpr,
    ROWS: tl.constexpr,
    SINGLE_SPAN: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    q_base = tl.load(QSL_PTR + pid_b * stride_qsl).to(tl.int32)
    if SINGLE_SPAN:
        span_len = tl.maximum(0, TOTAL_TOKENS - q_base)
    else:
        span_end = tl.load(QSL_PTR + (pid_b + 1) * stride_qsl).to(tl.int32)
        span_len = tl.maximum(0, span_end - q_base)

    q_start = pid_m * BLOCK_M
    if q_start >= span_len:
        return

    state_row = tl.load(STATE_ROW_PTR + pid_b * stride_sr).to(tl.int64)
    start_pos = tl.load(START_PTR + pid_b * stride_st).to(tl.int64)
    raw_len = tl.load(LEN_PTR + pid_b * stride_len).to(tl.int32)
    seq_len = tl.where(state_row > 0, tl.minimum(tl.maximum(raw_len, 0), span_len), 0)
    min_valid_q = tl.minimum(seq_len, tl.maximum(0, -start_pos).to(tl.int32))

    arange_m = tl.arange(0, BLOCK_M)
    offs_m = q_start + arange_m
    offs_d_nope = tl.arange(0, D_NOPE)
    if (q_start >= seq_len) | ((q_start + BLOCK_M) <= min_valid_q):
        out_rows_z = q_base + offs_m
        out_mask_z = (offs_m < span_len) & (out_rows_z >= 0) & (out_rows_z < TOTAL_TOKENS)
        out_tile_z = OUT + (q_base + q_start).to(tl.int64) * stride_ot + pid_h * stride_oh
        tl.store(
            out_tile_z + arange_m[:, None] * stride_ot + offs_d_nope[None, :],
            tl.zeros((BLOCK_M, D_NOPE), dtype=tl.bfloat16),
            mask=out_mask_z[:, None],
        )
        return

    hist_len = tl.minimum(tl.maximum(start_pos, 0), WINDOW - 1).to(tl.int32)
    hist_start_mod = (tl.maximum(0, start_pos - hist_len.to(tl.int64)) % WINDOW).to(tl.int32)
    offs_d_rope = tl.arange(0, D_ROPE)
    q_mask = (offs_m >= min_valid_q) & (offs_m < seq_len)

    q_tile_ptr = Q + (q_base + q_start).to(tl.int64) * stride_qt + pid_h * stride_qh
    q_ptrs = q_tile_ptr + arange_m[:, None] * stride_qt
    q_nope = tl.load(q_ptrs + offs_d_nope[None, :], mask=q_mask[:, None], other=0.0)
    q_rope = tl.load(q_ptrs + (D_NOPE + offs_d_rope[None, :]), mask=q_mask[:, None], other=0.0)

    qk_scale = sm_scale * _LOG2E
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D_NOPE), dtype=tl.float32)

    # Loop 1: Attend directly to prior committed circular-ring entries [k_lo, ring_end).
    # Later queries within a boundary tile can mask out every ring entry, leaving m_i == -inf.
    k_lo = tl.maximum(0, hist_len + q_start - WINDOW + 1)
    k_hi = hist_len + tl.minimum(seq_len, q_start + BLOCK_M)
    ring_end = tl.minimum(k_hi, hist_len)
    q_comb = hist_len + offs_m
    w_row_base = WINDOW_BUF + state_row * stride_wr
    arange_n = tl.arange(0, BLOCK_N)
    for k_start in range(k_lo, ring_end, BLOCK_N):
        offs_n = k_start + arange_n
        k_mask = offs_n < ring_end
        ring_i = (hist_start_mod + offs_n) % WINDOW
        w_ptrs = w_row_base + ring_i[:, None] * stride_wt
        k_nope = tl.load(
            w_ptrs + offs_d_nope[None, :], mask=k_mask[:, None], other=0.0, eviction_policy="evict_first"
        )
        k_rope = tl.load(
            w_ptrs + (D_NOPE + offs_d_rope[None, :]),
            mask=k_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        qk = tl.dot(q_nope, tl.trans(k_nope))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk) * qk_scale
        valid = (
            (offs_n[None, :] <= q_comb[:, None])
            & (offs_n[None, :] > (q_comb[:, None] - WINDOW))
            & q_mask[:, None]
            & k_mask[None, :]
        )
        qk = tl.where(valid, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        safe_m = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.where(valid, tl.math.exp2(qk - safe_m[:, None]), 0.0)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), k_nope, acc)
        m_i = m_ij

    # Loop 2: Attend to packed chunk KV records [new_lo, new_hi), split into
    # left window-boundary, unmasked interior, and right causal-boundary tiles.
    new_lo = tl.maximum(min_valid_q, q_start - WINDOW + 1)
    new_hi = tl.minimum(seq_len, q_start + BLOCK_M)
    interior_lo = tl.maximum(new_lo, q_start + BLOCK_M - WINDOW)
    n_left = tl.cdiv(tl.maximum(0, interior_lo - new_lo), BLOCK_N) * BLOCK_N
    mid_lo = tl.minimum(new_hi, new_lo + n_left)
    mid_hi = tl.maximum(mid_lo, tl.minimum(new_hi, q_start))
    mid_hi = mid_lo + ((mid_hi - mid_lo) // BLOCK_N) * BLOCK_N

    for n_start in range(new_lo, mid_lo, BLOCK_N):
        offs_n = n_start + arange_n
        k_mask = offs_n < new_hi
        kv_tile_ptr = KV_NEW + (q_base + n_start).to(tl.int64) * stride_kt
        kv_ptrs = kv_tile_ptr + arange_n[:, None] * stride_kt
        k_nope = tl.load(kv_ptrs + offs_d_nope[None, :], mask=k_mask[:, None], other=0.0)
        k_rope = tl.load(kv_ptrs + (D_NOPE + offs_d_rope[None, :]), mask=k_mask[:, None], other=0.0)
        qk = tl.dot(q_nope, tl.trans(k_nope))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk) * qk_scale
        valid = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] > (offs_m[:, None] - WINDOW))
            & q_mask[:, None]
            & k_mask[None, :]
        )
        qk = tl.where(valid, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        safe_m = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.where(valid, tl.math.exp2(qk - safe_m[:, None]), 0.0)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), k_nope, acc)
        m_i = m_ij

    for n_start in range(mid_lo, mid_hi, BLOCK_N):
        kv_tile_ptr = KV_NEW + (q_base + n_start).to(tl.int64) * stride_kt
        kv_ptrs = kv_tile_ptr + arange_n[:, None] * stride_kt
        k_nope = tl.load(kv_ptrs + offs_d_nope[None, :])
        k_rope = tl.load(kv_ptrs + (D_NOPE + offs_d_rope[None, :]))
        qk = tl.dot(q_nope, tl.trans(k_nope))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk) * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_ij))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), k_nope, acc)
        m_i = m_ij

    for n_start in range(mid_hi, new_hi, BLOCK_N):
        offs_n = n_start + arange_n
        k_mask = offs_n < new_hi
        kv_tile_ptr = KV_NEW + (q_base + n_start).to(tl.int64) * stride_kt
        kv_ptrs = kv_tile_ptr + arange_n[:, None] * stride_kt
        k_nope = tl.load(kv_ptrs + offs_d_nope[None, :], mask=k_mask[:, None], other=0.0)
        k_rope = tl.load(kv_ptrs + (D_NOPE + offs_d_rope[None, :]), mask=k_mask[:, None], other=0.0)
        qk = tl.dot(q_nope, tl.trans(k_nope))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk) * qk_scale
        valid = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] > (offs_m[:, None] - WINDOW))
            & q_mask[:, None]
            & k_mask[None, :]
        )
        qk = tl.where(valid, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        safe_m = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.where(valid, tl.math.exp2(qk - safe_m[:, None]), 0.0)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), k_nope, acc)
        m_i = m_ij

    # Round normalized output to BF16 before applying the FP32 natural-log attention sink.
    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    att_bf16 = (acc / safe_l[:, None]).to(tl.bfloat16)
    lse_nat = tl.where(l_i > 0.0, m_i * _LN2 + tl.math.log(safe_l), float("-inf"))
    sink_val = tl.load(SINK + pid_h).to(tl.float32)
    sink_scale = tl.sigmoid(lse_nat - sink_val)
    out = tl.where(
        q_mask[:, None],
        (att_bf16.to(tl.float32) * sink_scale[:, None]).to(tl.bfloat16),
        0.0,
    )
    out_rows = q_base + offs_m
    out_mask = (offs_m < span_len) & (out_rows >= 0) & (out_rows < TOTAL_TOKENS)
    out_tile_ptr = OUT + (q_base + q_start).to(tl.int64) * stride_ot + pid_h * stride_oh
    tl.store(
        out_tile_ptr + arange_m[:, None] * stride_ot + offs_d_nope[None, :],
        out,
        mask=out_mask[:, None],
    )


@triton.jit
def _zero_swa_unowned_rows_kernel(
    OUT,
    QSL_PTR,
    stride_ot,
    stride_oh,
    stride_qsl,
    TOTAL_TOKENS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    D_NOPE: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    in_bounds = offs_t < TOTAL_TOKENS
    first = tl.load(QSL_PTR).to(tl.int32)
    last = tl.load(QSL_PTR + ROWS * stride_qsl).to(tl.int32)
    unowned = in_bounds & ((offs_t < first) | (offs_t >= last))
    if tl.sum(unowned.to(tl.int32), axis=0) == 0:
        return
    offs_d = tl.arange(0, D_NOPE)
    tl.store(
        OUT + offs_t[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :],
        tl.zeros((BLOCK_T, D_NOPE), dtype=tl.bfloat16),
        mask=unowned[:, None],
    )


@triton.jit
def _commit_swa_ring_kernel(
    KV_PTR,
    WIN_PTR,
    STATE_ROW_PTR,
    START_PTR,
    QSL_PTR,
    POS_PTR,
    COUNTS_PTR,
    stride_kt,
    stride_wr,
    stride_wt,
    stride_sr,
    stride_st,
    stride_qsl,
    stride_pos,
    stride_cnt,
    TOTAL_TOKENS: tl.constexpr,
    WINDOW: tl.constexpr,
    RECORD_WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    item = tl.program_id(0)
    req = tl.program_id(1)

    count = tl.load(COUNTS_PTR + req * stride_cnt).to(tl.int64)
    start = tl.load(START_PTR + req * stride_st).to(tl.int64)
    state_row = tl.load(STATE_ROW_PTR + req * stride_sr).to(tl.int64)
    q_base = tl.load(QSL_PTR + req * stride_qsl).to(tl.int64)

    token_off = tl.maximum(0, count - WINDOW) + item
    in_req = (state_row > 0) & (count > 0) & (token_off < count)
    src_row = q_base + token_off
    in_bounds = in_req & (src_row >= 0) & (src_row < TOTAL_TOKENS)
    pos = tl.load(POS_PTR + src_row * stride_pos, mask=in_bounds, other=-1).to(tl.int64)
    end_pos = start + count
    keep = in_bounds & (pos >= 0) & (pos >= end_pos - WINDOW)
    ring_slot = tl.maximum(pos, 0) % WINDOW

    cols = tl.arange(0, BLOCK_D)
    mask = keep & (cols < RECORD_WIDTH)
    vals = tl.load(KV_PTR + src_row * stride_kt + cols, mask=mask, other=0.0, eviction_policy="evict_first")
    tl.store(
        WIN_PTR + state_row * stride_wr + ring_slot * stride_wt + cols,
        vals,
        mask=mask,
        eviction_policy="evict_first",
    )


@triton.jit
def _stage_swa_ring_kernel(
    WIN_PTR,
    KV_PTR,
    STAGED_PTR,
    STATE_ROW_PTR,
    START_PTR,
    QSL_PTR,
    LEN_PTR,
    stride_wr,
    stride_wt,
    stride_kt,
    stride_dr,
    stride_dt,
    stride_sr,
    stride_st,
    stride_qsl,
    stride_len,
    TOTAL_TOKENS: tl.constexpr,
    WINDOW: tl.constexpr,
    RECORD_WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    j = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)

    length = tl.load(LEN_PTR + req * stride_len).to(tl.int64)
    start = tl.load(START_PTR + req * stride_st).to(tl.int64)
    state_row = tl.load(STATE_ROW_PTR + req * stride_sr).to(tl.int64)
    q_base = tl.load(QSL_PTR + req * stride_qsl).to(tl.int64)

    hist_len = tl.minimum(tl.maximum(start, 0), WINDOW - 1)
    hist_start = tl.maximum(0, start - hist_len)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < RECORD_WIDTH
    live_req = (length > 0) & (state_row > 0)

    if j < hist_len:
        ring_slot = (hist_start + j) % WINDOW
        load_mask = live_req & col_mask
        vals = tl.load(
            WIN_PTR + state_row * stride_wr + ring_slot * stride_wt + cols,
            mask=load_mask,
            other=0.0,
            eviction_policy="evict_first",
        )
    else:
        new_off = j - hist_len
        src_row = q_base + new_off
        load_mask = live_req & (new_off < length) & (src_row >= 0) & (src_row < TOTAL_TOKENS) & col_mask
        vals = tl.load(
            KV_PTR + src_row * stride_kt + cols,
            mask=load_mask,
            other=0.0,
        )
    tl.store(STAGED_PTR + req * stride_dr + j * stride_dt + cols, vals, mask=col_mask)


def _launch_swa_mla_prefill(
    query: torch.Tensor,
    window: torch.Tensor,
    kv_record: torch.Tensor,
    sink: torch.Tensor,
    out: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    window_size: int,
    max_query_tokens: int,
) -> None:
    tokens, heads, head_dim = query.shape
    d_nope = out.shape[2]
    d_rope = head_dim - d_nope
    rows = starts.shape[0]
    single_span = rows == 1 and max_query_tokens >= tokens
    grid_tokens = tokens if single_span else max_query_tokens
    if not single_span:
        _zero_swa_unowned_rows_kernel[(triton.cdiv(tokens, 64), heads)](
            out,
            query_start_loc,
            out.stride(0),
            out.stride(1),
            query_start_loc.stride(0),
            TOTAL_TOKENS=tokens,
            ROWS=rows,
            BLOCK_T=64,
            D_NOPE=d_nope,
            num_warps=4,
        )
    grid = (triton.cdiv(grid_tokens, _BLOCK_M), heads, rows)
    _swa_mla_prefill_kernel[grid](
        query,
        window,
        kv_record,
        sink,
        out,
        state_rows,
        starts,
        query_start_loc,
        lengths,
        query.stride(0),
        query.stride(1),
        window.stride(0),
        window.stride(1),
        kv_record.stride(0),
        out.stride(0),
        out.stride(1),
        state_rows.stride(0),
        starts.stride(0),
        query_start_loc.stride(0),
        lengths.stride(0),
        float(scale),
        TOTAL_TOKENS=tokens,
        ROWS=rows,
        SINGLE_SPAN=single_span,
        WINDOW=window_size,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        D_NOPE=d_nope,
        D_ROPE=d_rope,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )


@torch.library.custom_op("flare::swa_mla_prefill", mutates_args=("out",))
def swa_mla_prefill_out(
    query: torch.Tensor,
    window: torch.Tensor,
    kv_record: torch.Tensor,
    sink: torch.Tensor,
    out: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    window_size: int,
    max_query_tokens: int,
) -> None:
    _launch_swa_mla_prefill(
        query,
        window,
        kv_record,
        sink,
        out,
        state_rows,
        starts,
        query_start_loc,
        lengths,
        scale,
        window_size,
        max_query_tokens,
    )


@swa_mla_prefill_out.register_fake
def _fake_swa_mla_prefill_out(
    query,
    window,
    kv_record,
    sink,
    out,
    state_rows,
    starts,
    query_start_loc,
    lengths,
    scale,
    window_size,
    max_query_tokens,
):
    pass


@torch.library.custom_op("flare::swa_ring_commit", mutates_args=("window",))
def commit_swa_ring(
    kv_record: torch.Tensor,
    window: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    counts: torch.Tensor,
    window_size: int,
) -> None:
    tokens, record_width = kv_record.shape
    rows = starts.shape[0]
    if tokens == 0 or rows == 0:
        return
    grid = (min(tokens, window_size), rows)
    _commit_swa_ring_kernel[grid](
        kv_record,
        window,
        state_rows,
        starts,
        query_start_loc,
        positions,
        counts,
        kv_record.stride(0),
        window.stride(0),
        window.stride(1),
        state_rows.stride(0),
        starts.stride(0),
        query_start_loc.stride(0),
        positions.stride(0),
        counts.stride(0),
        TOTAL_TOKENS=tokens,
        WINDOW=window_size,
        RECORD_WIDTH=record_width,
        BLOCK_D=triton.next_power_of_2(record_width),
        num_warps=4,
    )


@commit_swa_ring.register_fake
def _fake_commit_swa_ring(
    kv_record,
    window,
    state_rows,
    starts,
    query_start_loc,
    positions,
    counts,
    window_size,
):
    pass


def warmup_stage_swa_ring(
    window: torch.Tensor,
    kv_record: torch.Tensor,
    staged: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    window_size: int,
) -> None:
    """Warm up the fused SWA ring-staging Triton kernel before CUDA graph capture."""
    if isinstance(window, torch._subclasses.FakeTensor):
        return
    tokens, record_width = kv_record.shape
    rows, stage_len, _ = staged.shape
    if tokens == 0 or rows == 0 or stage_len == 0:
        return
    compiled = warmup_triton(
        _stage_swa_ring_kernel,
        (
            window,
            kv_record,
            staged,
            state_rows,
            starts,
            query_start_loc,
            lengths,
            window.stride(0),
            window.stride(1),
            kv_record.stride(0),
            staged.stride(0),
            staged.stride(1),
            state_rows.stride(0),
            starts.stride(0),
            query_start_loc.stride(0),
            lengths.stride(0),
            tokens,
            window_size,
            record_width,
            triton.next_power_of_2(record_width),
        ),
        (stage_len, rows),
        num_warps=4,
    )
    compiled._init_handles()


@torch.library.custom_op("flare::swa_ring_stage", mutates_args=("staged",))
def stage_swa_ring(
    window: torch.Tensor,
    kv_record: torch.Tensor,
    staged: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    window_size: int,
) -> None:
    """Stage chronological prior ring history (evict_first) and current KV records into ``staged``."""
    tokens, record_width = kv_record.shape
    rows, stage_len, _ = staged.shape
    if tokens == 0 or rows == 0 or stage_len == 0:
        return
    _stage_swa_ring_kernel[(stage_len, rows)](
        window,
        kv_record,
        staged,
        state_rows,
        starts,
        query_start_loc,
        lengths,
        window.stride(0),
        window.stride(1),
        kv_record.stride(0),
        staged.stride(0),
        staged.stride(1),
        state_rows.stride(0),
        starts.stride(0),
        query_start_loc.stride(0),
        lengths.stride(0),
        TOTAL_TOKENS=tokens,
        WINDOW=window_size,
        RECORD_WIDTH=record_width,
        BLOCK_D=triton.next_power_of_2(record_width),
        num_warps=4,
    )


@stage_swa_ring.register_fake
def _fake_stage_swa_ring(
    window,
    kv_record,
    staged,
    state_rows,
    starts,
    query_start_loc,
    lengths,
    window_size,
):
    pass


@triton.jit
def _stage_swa_ring_split_kernel(
    WIN_PTR,
    KV_PTR,
    NOPE_OUT_PTR,
    ROPE_OUT_PTR,
    STATE_ROW_PTR,
    START_PTR,
    QSL_PTR,
    LEN_PTR,
    stride_wr,
    stride_wt,
    stride_kt,
    stride_nt,
    stride_rt,
    TOTAL_TOKENS: tl.constexpr,
    WINDOW: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
):
    j = tl.program_id(0)
    state_row = tl.load(STATE_ROW_PTR).to(tl.int64)
    start = tl.load(START_PTR).to(tl.int64)
    q_base = tl.load(QSL_PTR).to(tl.int64)
    length = tl.load(LEN_PTR).to(tl.int64)

    hist_len = tl.minimum(tl.maximum(start, 0), WINDOW - 1)
    hist_start = tl.maximum(0, start - hist_len)
    live_req = (length > 0) & (state_row > 0)

    c_nope = tl.arange(0, D_NOPE)
    c_rope = tl.arange(0, D_ROPE)
    if j < hist_len:
        ring_slot = (hist_start + j) % WINDOW
        src_base = WIN_PTR + state_row * stride_wr + ring_slot * stride_wt
        nope = tl.load(src_base + c_nope, mask=live_req, other=0.0, eviction_policy="evict_first")
        rope = tl.load(src_base + D_NOPE + c_rope, mask=live_req, other=0.0, eviction_policy="evict_first")
    else:
        new_off = j - hist_len
        src_row = q_base + new_off
        in_bounds = live_req & (new_off < length) & (src_row >= 0) & (src_row < TOTAL_TOKENS)
        src_base = KV_PTR + src_row * stride_kt
        nope = tl.load(src_base + c_nope, mask=in_bounds, other=0.0)
        rope = tl.load(src_base + D_NOPE + c_rope, mask=in_bounds, other=0.0)
    tl.store(NOPE_OUT_PTR + j.to(tl.int64) * stride_nt + c_nope, nope)
    tl.store(ROPE_OUT_PTR + j.to(tl.int64) * stride_rt + c_rope, rope)


def warmup_stage_swa_ring_split(
    window: torch.Tensor,
    kv_record: torch.Tensor,
    staged_nope: torch.Tensor,
    staged_rope: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    window_size: int,
) -> None:
    """Warm up the single-request split SWA ring-staging kernel before CUDA graph capture."""
    if isinstance(window, torch._subclasses.FakeTensor):
        return
    tokens = kv_record.shape[0]
    stage_len, d_nope = staged_nope.shape
    d_rope = staged_rope.shape[1]
    if tokens == 0 or stage_len == 0:
        return
    compiled = warmup_triton(
        _stage_swa_ring_split_kernel,
        (
            window,
            kv_record,
            staged_nope,
            staged_rope,
            state_rows,
            starts,
            query_start_loc,
            lengths,
            window.stride(0),
            window.stride(1),
            kv_record.stride(0),
            staged_nope.stride(0),
            staged_rope.stride(0),
            tokens,
            window_size,
            d_nope,
            d_rope,
        ),
        (stage_len,),
        num_warps=4,
    )
    compiled._init_handles()


@torch.library.custom_op("flare::swa_ring_stage_split", mutates_args=("staged_nope", "staged_rope"))
def stage_swa_ring_split(
    window: torch.Tensor,
    kv_record: torch.Tensor,
    staged_nope: torch.Tensor,
    staged_rope: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    window_size: int,
) -> None:
    """Stage single-request chronological SWA ring history + new records into contiguous NoPE and RoPE buffers."""
    tokens = kv_record.shape[0]
    stage_len, d_nope = staged_nope.shape
    d_rope = staged_rope.shape[1]
    if tokens == 0 or stage_len == 0:
        return
    _stage_swa_ring_split_kernel[(stage_len,)](
        window,
        kv_record,
        staged_nope,
        staged_rope,
        state_rows,
        starts,
        query_start_loc,
        lengths,
        window.stride(0),
        window.stride(1),
        kv_record.stride(0),
        staged_nope.stride(0),
        staged_rope.stride(0),
        TOTAL_TOKENS=tokens,
        WINDOW=window_size,
        D_NOPE=d_nope,
        D_ROPE=d_rope,
        num_warps=4,
    )


@stage_swa_ring_split.register_fake
def _fake_stage_swa_ring_split(
    window,
    kv_record,
    staged_nope,
    staged_rope,
    state_rows,
    starts,
    query_start_loc,
    lengths,
    window_size,
):
    pass


@triton.jit
def _pack_swa_unabsorbed_k_kernel(
    K_NOPE_PTR,
    K_ROPE_PTR,
    K_OUT_PTR,
    stride_nt,
    stride_rt,
    stride_ot,
    stride_oh,
    HEADS: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hb = tl.program_id(1).to(tl.int64)
    h = pid_hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h < HEADS
    base_n = K_NOPE_PTR + pid_t * stride_nt + h[:, None] * D_NOPE
    base_r = K_ROPE_PTR + pid_t * stride_rt
    base_o = K_OUT_PTR + pid_t * stride_ot + h[:, None] * stride_oh
    # D_NOPE == 192 and D_ROPE == 64; handle arbitrary multiples of 64 with 2D vectorized
    # 128-bit transfers and evict_first streaming on dead K_NOPE reads.
    c64 = tl.arange(0, 64)
    for off in tl.static_range(0, D_NOPE, 64):
        vals = tl.load(base_n + off + c64[None, :], mask=h_mask[:, None], eviction_policy="evict_first")
        tl.store(base_o + off + c64[None, :], vals, mask=h_mask[:, None])
    for off in tl.static_range(0, D_ROPE, 64):
        vr = tl.load(base_r + off + c64)
        tl.store(
            base_o + D_NOPE + off + c64[None, :],
            tl.broadcast_to(vr[None, :], (BLOCK_H, 64)),
            mask=h_mask[:, None],
        )


def _pack_swa_block_h(heads: int) -> int:
    return min(8, triton.next_power_of_2(heads))


def warmup_pack_swa_unabsorbed_k(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    k_out: torch.Tensor,
) -> None:
    """Warm up the unabsorbed SWA key-packing Triton kernel before CUDA graph capture."""
    if isinstance(k_nope, torch._subclasses.FakeTensor):
        return
    kv_tot, heads, qk_dim = k_out.shape
    d_rope = k_rope.shape[1]
    d_nope = qk_dim - d_rope
    if kv_tot == 0 or heads == 0:
        return
    block_h = _pack_swa_block_h(heads)
    compiled = warmup_triton(
        _pack_swa_unabsorbed_k_kernel,
        (
            k_nope,
            k_rope,
            k_out,
            k_nope.stride(0),
            k_rope.stride(0),
            k_out.stride(0),
            k_out.stride(1),
            heads,
            d_nope,
            d_rope,
            block_h,
        ),
        (kv_tot, triton.cdiv(heads, block_h)),
        num_warps=4,
    )
    compiled._init_handles()


@torch.library.custom_op("flare::swa_pack_unabsorbed_k", mutates_args=("k_out",))
def pack_swa_unabsorbed_k(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    k_out: torch.Tensor,
) -> None:
    """Concatenate per-head expanded K-NoPE and broadcast shared K-RoPE into contiguous ``[KV, H, D_qk]``."""
    kv_tot, heads, qk_dim = k_out.shape
    d_rope = k_rope.shape[1]
    d_nope = qk_dim - d_rope
    if kv_tot == 0 or heads == 0:
        return
    block_h = _pack_swa_block_h(heads)
    _pack_swa_unabsorbed_k_kernel[(kv_tot, triton.cdiv(heads, block_h))](
        k_nope,
        k_rope,
        k_out,
        k_nope.stride(0),
        k_rope.stride(0),
        k_out.stride(0),
        k_out.stride(1),
        HEADS=heads,
        D_NOPE=d_nope,
        D_ROPE=d_rope,
        BLOCK_H=block_h,
        num_warps=4,
    )


@pack_swa_unabsorbed_k.register_fake
def _fake_pack_swa_unabsorbed_k(k_nope, k_rope, k_out):
    pass


def _validate_swa_operands(
    query: torch.Tensor,
    window: torch.Tensor,
    kv_record: torch.Tensor,
    sink: torch.Tensor,
    output: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    *,
    window_size: int,
    max_query_tokens: int,
) -> None:
    if (
        query.device.type != "cuda"
        or query.ndim != 3
        or window.ndim != 3
        or kv_record.ndim != 2
        or sink.ndim != 1
        or output.ndim != 3
    ):
        raise ValueError("SWA MLA prefill requires CUDA 3D query/window/output, 2D KV records, and 1D sink")
    tokens, heads, head_dim = query.shape
    d_nope = output.shape[2]
    d_rope = head_dim - d_nope
    rows = starts.numel()
    if (
        tokens <= 0
        or heads <= 0
        or rows <= 0
        or max_query_tokens <= 0
        or window_size <= 1
        or d_nope <= 0
        or d_rope <= 0
        or (d_nope & (d_nope - 1)) != 0
        or (d_rope & (d_rope - 1)) != 0
    ):
        raise ValueError("SWA MLA prefill requires positive dimensions and power-of-two NoPE/RoPE widths")
    if (
        window.shape[1:] != (window_size, head_dim)
        or kv_record.shape != (tokens, head_dim)
        or sink.shape != (heads,)
        or output.shape != (tokens, heads, d_nope)
    ):
        raise ValueError("SWA MLA prefill tensor shapes do not match the declared MLA geometry")
    if (
        any(t.dtype != torch.bfloat16 for t in (query, window, kv_record, output))
        or sink.dtype != torch.float32
        or state_rows.dtype != torch.int64
        or starts.dtype != torch.int64
        or query_start_loc.dtype != torch.int32
        or lengths.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("SWA MLA prefill requires BF16 activations, FP32 sink, int64 rows/starts, and int32 offsets")
    if (
        state_rows.shape != (rows,)
        or starts.shape != (rows,)
        or query_start_loc.shape != (rows + 1,)
        or lengths.shape != (rows,)
    ):
        raise ValueError("SWA MLA prefill metadata shapes must match the request row count")
    for tensor in (query, window, kv_record, output):
        if tensor.device != query.device or tensor.stride(-1) != 1:
            raise ValueError("SWA MLA prefill operands must reside on one CUDA device with unit trailing stride")
    for tensor in (sink, state_rows, starts, query_start_loc, lengths):
        if tensor.device != query.device:
            raise ValueError("SWA MLA prefill metadata and sink must reside on the query CUDA device")
    if not sink.is_contiguous():
        raise ValueError("SWA MLA prefill sink vector must be contiguous")


class PreparedSwaMlaPrefill:
    """Direct-ring tiled-query BF16 sliding-window MLA prefill with fused FP32 sink scaling.

    Reads committed circular-ring entries directly from ``window[state_row, pos % window_size]``
    in a separate loop from packed chunk KV records, keeping ``BLOCK_M=32`` queries in SM120
    registers without staging intermediate window pages or materializing post-attention LSE.
    """

    def __init__(
        self,
        query: torch.Tensor,
        window: torch.Tensor,
        kv_record: torch.Tensor,
        sink: torch.Tensor,
        output: torch.Tensor,
        metadata,
        *,
        scale: float,
        window_size: int = 512,
        max_query_tokens: int | None = None,
        session=None,
        name: str = "swa_mla_prefill",
    ):
        del session, name
        resolved_max_q = int(metadata.max_query_tokens if max_query_tokens is None else max_query_tokens)
        _validate_swa_operands(
            query,
            window,
            kv_record,
            sink,
            output,
            metadata.state_rows,
            metadata.starts,
            metadata.query_start_loc,
            metadata.lengths,
            window_size=window_size,
            max_query_tokens=resolved_max_q,
        )
        self.query = query
        self.window = window
        self.kv_record = kv_record
        self.sink = sink
        self.output = output
        self.metadata = metadata
        self.scale = float(scale)
        self.window_size = int(window_size)
        self.max_query_tokens = resolved_max_q

        tokens, heads, head_dim = query.shape
        d_nope = output.shape[2]
        d_rope = head_dim - d_nope
        rows = metadata.starts.numel()
        single_span = rows == 1 and resolved_max_q >= tokens
        grid_tokens = tokens if single_span else resolved_max_q

        if not isinstance(query, torch._subclasses.FakeTensor):
            if not single_span:
                compiled_zero = warmup_triton(
                    _zero_swa_unowned_rows_kernel,
                    (
                        output,
                        metadata.query_start_loc,
                        output.stride(0),
                        output.stride(1),
                        metadata.query_start_loc.stride(0),
                        tokens,
                        rows,
                        64,
                        d_nope,
                    ),
                    (triton.cdiv(tokens, 64), heads),
                    num_warps=4,
                )
                compiled_zero._init_handles()
            compiled_main = warmup_triton(
                _swa_mla_prefill_kernel,
                (
                    query,
                    window,
                    kv_record,
                    sink,
                    output,
                    metadata.state_rows,
                    metadata.starts,
                    metadata.query_start_loc,
                    metadata.lengths,
                    query.stride(0),
                    query.stride(1),
                    window.stride(0),
                    window.stride(1),
                    kv_record.stride(0),
                    output.stride(0),
                    output.stride(1),
                    metadata.state_rows.stride(0),
                    metadata.starts.stride(0),
                    metadata.query_start_loc.stride(0),
                    metadata.lengths.stride(0),
                    self.scale,
                    tokens,
                    rows,
                    single_span,
                    self.window_size,
                    _BLOCK_M,
                    _BLOCK_N,
                    d_nope,
                    d_rope,
                ),
                (triton.cdiv(grid_tokens, _BLOCK_M), heads, rows),
                num_warps=_NUM_WARPS,
                num_stages=_NUM_STAGES,
            )
            compiled_main._init_handles()
            if hasattr(metadata, "positions"):
                compiled_commit = warmup_triton(
                    _commit_swa_ring_kernel,
                    (
                        kv_record,
                        window,
                        metadata.state_rows,
                        metadata.starts,
                        metadata.query_start_loc,
                        metadata.positions,
                        metadata.lengths,
                        kv_record.stride(0),
                        window.stride(0),
                        window.stride(1),
                        metadata.state_rows.stride(0),
                        metadata.starts.stride(0),
                        metadata.query_start_loc.stride(0),
                        metadata.positions.stride(0),
                        metadata.lengths.stride(0),
                        tokens,
                        self.window_size,
                        head_dim,
                        triton.next_power_of_2(head_dim),
                    ),
                    (min(tokens, self.window_size), rows),
                    num_warps=4,
                )
                compiled_commit._init_handles()

        self.output_layout = None

    def functional(self, *, session=None):
        """Release declaration operands and allocate attention outputs locally per forward."""
        del session
        if self.output_layout is None:
            self.output_layout = (
                tuple(self.output.shape),
                tuple(self.output.stride()),
                self.output.dtype,
            )
            self.query_shape = tuple(self.query.shape)
            self.kv_shape = tuple(self.kv_record.shape)
            self.rows = self.metadata.starts.numel()
            self.query = self.kv_record = self.output = self.metadata = None
        return self

    def __call__(
        self,
        query: torch.Tensor | None = None,
        kv_record: torch.Tensor | None = None,
        metadata=None,
        *,
        window: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.output_layout is None:
            m = self.metadata if metadata is None else metadata
            out = self.output if output is None else output
            swa_mla_prefill_out(
                self.query if query is None else query,
                self.window if window is None else window,
                self.kv_record if kv_record is None else kv_record,
                self.sink,
                out,
                m.state_rows,
                m.starts,
                m.query_start_loc,
                m.lengths,
                self.scale,
                self.window_size,
                self.max_query_tokens,
            )
            return out

        if query is None or kv_record is None or metadata is None:
            raise ValueError("functional SWA MLA prefill requires query, kv_record, and metadata operands")
        if tuple(query.shape) != self.query_shape or tuple(kv_record.shape) != self.kv_shape:
            raise ValueError("functional SWA MLA prefill operands differ from prepared geometry")
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        swa_mla_prefill_out(
            query,
            self.window if window is None else window,
            kv_record,
            self.sink,
            output,
            metadata.state_rows,
            metadata.starts,
            metadata.query_start_loc,
            metadata.lengths,
            self.scale,
            self.window_size,
            self.max_query_tokens,
        )
        return output


_VERIFY_BLOCK_N = 32
_VERIFY_NEW_TILE = 16
_VERIFY_NUM_WARPS = 4
_VERIFY_M32_NUM_WARPS = 8
_VERIFY_NUM_STAGES = 2
_WAVE_SPLIT_K = (1, 2, 3, 4, 6, 8)
_COMPACT_SM_WAVE_SPLIT_K = (1, 2, 3, 4, 6)


def _resolve_active_sms(device: torch.device | None) -> int:
    """Resolve runtime active SM count dynamically (40/44/48-SM SM121, Green Contexts, SM120)."""
    if device is None or device.type != "cuda":
        return 48
    try:
        from b12x._lib.utils.device import effective_cooperative_sms

        return max(1, int(effective_cooperative_sms(device, 0)))
    except Exception:
        return max(1, int(torch.cuda.get_device_properties(device).multi_processor_count))


def _verify_tile_config(
    rows: int,
    heads: int,
    max_query_tokens: int,
    *,
    active_sms: int = 48,
) -> tuple[int, int, int, int]:
    """Choose ``(max_w_pad, block_h, split_k, num_warps)`` with STACK=0, LOCAL=0 and wave alignment.

    Eliminates the 40..112 B CUDA stack spill on SM120/SM121 by pairing pure ring-history
    M_TILE=16 (num_warps=4, REG=127..128, STACK=0) + folded-KV_NEW reduction with M_TILE=32
    (num_warps=8, REG=168..196, STACK=0) on compact-SM exact-1-wave and high-concurrency shapes.
    """
    if max_query_tokens < 1 or max_query_tokens > _VERIFY_NEW_TILE:
        raise ValueError(f"SWA MLA verify requires 1 <= max_query_tokens <= {_VERIFY_NEW_TILE}, got {max_query_tokens}")
    w_pad = triton.next_power_of_2(max_query_tokens)
    sms = max(1, int(active_sms))

    bh16 = max(1, min(heads, 16 // w_pad))
    bh16 = 1 << (bh16.bit_length() - 1)
    while bh16 > 1 and heads % bh16 != 0:
        bh16 //= 2
    base16 = (heads // bh16) * rows

    bh32 = max(1, min(heads, 32 // w_pad))
    bh32 = 1 << (bh32.bit_length() - 1)
    while bh32 > 1 and heads % bh32 != 0:
        bh32 //= 2
    base32 = (heads // bh32) * rows

    if sms <= 64 and w_pad * bh32 == 32 and base32 < sms:
        sk32 = 1
        for cand in _COMPACT_SM_WAVE_SPLIT_K:
            if base32 * cand <= sms:
                sk32 = cand
        if sk32 > 1 and base32 * sk32 == sms:
            return w_pad, bh32, sk32, _VERIFY_M32_NUM_WARPS

    if base16 <= sms and w_pad * bh16 >= 16:
        sk16 = 1
        for cand in _WAVE_SPLIT_K:
            if base16 * cand <= sms:
                sk16 = cand
        return w_pad, bh16, sk16, _VERIFY_NUM_WARPS

    if heads % bh32 != 0 or w_pad * bh32 < 16:
        raise ValueError(
            f"SWA MLA verify cannot tile heads={heads} with max_query_tokens={max_query_tokens}"
        )
    return w_pad, bh32, 1, _VERIFY_M32_NUM_WARPS


@triton.jit
def _swa_mla_verify_kernel(
    Q,
    WINDOW_BUF,
    KV_NEW,
    SINK,
    OUT,
    STATE_ROW_PTR,
    START_PTR,
    QSL_PTR,
    LEN_PTR,
    stride_qt,
    stride_qh,
    stride_wr,
    stride_wt,
    stride_kt,
    stride_ot,
    stride_oh,
    stride_sr,
    stride_st,
    stride_qsl,
    stride_len,
    sm_scale,
    TOTAL_TOKENS: tl.constexpr,
    ROWS: tl.constexpr,
    WINDOW: tl.constexpr,
    MAX_QUERY_TOKENS: tl.constexpr,
    MAX_W_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEW_TILE: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
):
    """Single-split direct-ring grouped-(query, head) SWA MLA verify/decode with fused FP32 sink."""
    pid_hg = tl.program_id(0)
    pid_b = tl.program_id(1)

    M_TILE: tl.constexpr = MAX_W_PAD * BLOCK_H
    offs_m = tl.arange(0, M_TILE)
    w_idx = offs_m // BLOCK_H
    h_idx = pid_hg * BLOCK_H + (offs_m % BLOCK_H)
    offs_d_nope = tl.arange(0, D_NOPE)

    # Bijectively zero any unowned rows outside [first_token, live_tokens) without a second launch.
    first_token = tl.load(QSL_PTR).to(tl.int32)
    live_tokens = tl.load(QSL_PTR + ROWS * stride_qsl).to(tl.int32)
    slot_t = pid_b * MAX_QUERY_TOKENS + w_idx
    unowned = (w_idx < MAX_QUERY_TOKENS) & ((slot_t < first_token) | (slot_t >= live_tokens)) & (slot_t < TOTAL_TOKENS)
    if tl.sum(unowned.to(tl.int32), axis=0) > 0:
        tl.store(
            OUT + slot_t.to(tl.int64)[:, None] * stride_ot + h_idx.to(tl.int64)[:, None] * stride_oh + offs_d_nope[None, :],
            tl.zeros((M_TILE, D_NOPE), dtype=tl.bfloat16),
            mask=unowned[:, None],
        )

    state_row = tl.load(STATE_ROW_PTR + pid_b * stride_sr).to(tl.int64)
    start_pos = tl.load(START_PTR + pid_b * stride_st).to(tl.int64)
    q_base = tl.load(QSL_PTR + pid_b * stride_qsl).to(tl.int32)
    raw_len = tl.load(LEN_PTR + pid_b * stride_len).to(tl.int32)
    raw_clamped = tl.minimum(tl.maximum(raw_len, 0), MAX_QUERY_TOKENS)
    seq_len = tl.where(state_row > 0, raw_clamped, 0)
    q_tok = q_base + w_idx

    if seq_len == 0:
        if raw_clamped > 0:
            zero_mask = (w_idx < raw_clamped) & (q_tok >= 0) & (q_tok < TOTAL_TOKENS)
            tl.store(
                OUT + q_tok.to(tl.int64)[:, None] * stride_ot + h_idx.to(tl.int64)[:, None] * stride_oh + offs_d_nope[None, :],
                tl.zeros((M_TILE, D_NOPE), dtype=tl.bfloat16),
                mask=zero_mask[:, None],
            )
        return

    min_valid_q = tl.minimum(seq_len, tl.maximum(0, -start_pos).to(tl.int32))
    q_in_span = (w_idx < seq_len) & (q_tok >= 0) & (q_tok < TOTAL_TOKENS)
    q_valid = q_in_span & (w_idx >= min_valid_q)

    offs_d_rope = tl.arange(0, D_ROPE)
    q_ptrs = Q + q_tok.to(tl.int64)[:, None] * stride_qt + h_idx.to(tl.int64)[:, None] * stride_qh
    q_nope = tl.load(q_ptrs + offs_d_nope[None, :], mask=q_valid[:, None], other=0.0)
    q_rope = tl.load(q_ptrs + (D_NOPE + offs_d_rope[None, :]), mask=q_valid[:, None], other=0.0)

    hist_len = tl.minimum(tl.maximum(start_pos, 0), WINDOW - 1).to(tl.int32)
    hist_start_mod = (tl.maximum(0, start_pos - hist_len.to(tl.int64)) % WINDOW).to(tl.int32)
    q_comb = hist_len + w_idx

    qk_scale = sm_scale * _LOG2E
    m_i = tl.full((M_TILE,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((M_TILE,), dtype=tl.float32)
    acc = tl.zeros((M_TILE, D_NOPE), dtype=tl.float32)

    arange_n = tl.arange(0, BLOCK_N)
    w_row_base = WINDOW_BUF + state_row * stride_wr
    left_bound_max = hist_len + seq_len - WINDOW

    for k_start in range(0, hist_len, BLOCK_N):
        offs_n = k_start + arange_n
        k_mask = offs_n < hist_len
        ring_i = (hist_start_mod + offs_n) % WINDOW
        w_ptrs = w_row_base + ring_i.to(tl.int64)[:, None] * stride_wt
        k_nope = tl.load(w_ptrs + offs_d_nope[None, :], mask=k_mask[:, None], other=0.0, eviction_policy="evict_first")
        k_rope = tl.load(w_ptrs + (D_NOPE + offs_d_rope[None, :]), mask=k_mask[:, None], other=0.0, eviction_policy="evict_first")
        qk = tl.dot(q_nope, tl.trans(k_nope))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk) * qk_scale
        if (k_start < left_bound_max) | (k_start + BLOCK_N > hist_len):
            valid = (offs_n[None, :] > (q_comb[:, None] - WINDOW)) & k_mask[None, :] & q_valid[:, None]
            qk = tl.where(valid, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            p = tl.where(valid, tl.math.exp2(qk - safe_m[:, None]), 0.0)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m))
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_ij))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), k_nope, acc)
        m_i = m_ij

    offs_new = tl.arange(0, NEW_TILE)
    new_tok = q_base + offs_new
    new_mask = (offs_new >= min_valid_q) & (offs_new < seq_len) & (new_tok >= 0) & (new_tok < TOTAL_TOKENS)
    kv_ptrs = KV_NEW + new_tok.to(tl.int64)[:, None] * stride_kt
    k_nope_new = tl.load(kv_ptrs + offs_d_nope[None, :], mask=new_mask[:, None], other=0.0)
    k_rope_new = tl.load(kv_ptrs + (D_NOPE + offs_d_rope[None, :]), mask=new_mask[:, None], other=0.0)
    qk_new = tl.dot(q_nope, tl.trans(k_nope_new))
    qk_new = tl.dot(q_rope, tl.trans(k_rope_new), qk_new) * qk_scale
    valid_new = (
        (offs_new[None, :] <= w_idx[:, None])
        & (offs_new[None, :] > (w_idx[:, None] - WINDOW))
        & new_mask[None, :]
        & q_valid[:, None]
    )
    qk_new = tl.where(valid_new, qk_new, float("-inf"))
    m_ij = tl.maximum(m_i, tl.max(qk_new, axis=1))
    safe_m = tl.where(m_ij == float("-inf"), 0.0, m_ij)
    p_new = tl.where(valid_new, tl.math.exp2(qk_new - safe_m[:, None]), 0.0)
    alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m))
    l_i = l_i * alpha + tl.sum(p_new, axis=1)
    acc = acc * alpha[:, None]
    acc = tl.dot(p_new.to(tl.bfloat16), k_nope_new, acc)
    m_i = m_ij

    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    att_bf16 = (acc / safe_l[:, None]).to(tl.bfloat16)
    lse_nat = tl.where(l_i > 0.0, m_i * _LN2 + tl.math.log(safe_l), float("-inf"))
    sink_val = tl.load(SINK + h_idx).to(tl.float32)
    sink_scale = tl.sigmoid(lse_nat - sink_val)
    out = tl.where(
        q_valid[:, None],
        (att_bf16.to(tl.float32) * sink_scale[:, None]).to(tl.bfloat16),
        0.0,
    )
    out_ptrs = OUT + q_tok.to(tl.int64)[:, None] * stride_ot + h_idx.to(tl.int64)[:, None] * stride_oh
    tl.store(out_ptrs + offs_d_nope[None, :], out, mask=q_in_span[:, None])


@triton.jit
def _swa_mla_verify_splitk_kernel(
    Q,
    WINDOW_BUF,
    PART_OUT,
    PART_LSE,
    STATE_ROW_PTR,
    START_PTR,
    QSL_PTR,
    LEN_PTR,
    stride_qt,
    stride_qh,
    stride_wr,
    stride_wt,
    stride_ps,
    stride_pt,
    stride_ph,
    stride_ls,
    stride_lt,
    stride_sr,
    stride_st,
    stride_qsl,
    stride_len,
    sm_scale,
    TOTAL_TOKENS: tl.constexpr,
    WINDOW: tl.constexpr,
    MAX_QUERY_TOKENS: tl.constexpr,
    MAX_W_PAD: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
):
    """Zero-spill pure ring-history split-K SWA MLA verify/decode partial pass (KV_NEW folded into reduce)."""
    pid_hg = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_s = tl.program_id(2)

    state_row = tl.load(STATE_ROW_PTR + pid_b * stride_sr).to(tl.int64)
    start_pos = tl.load(START_PTR + pid_b * stride_st).to(tl.int64)
    q_base = tl.load(QSL_PTR + pid_b * stride_qsl).to(tl.int32)
    raw_len = tl.load(LEN_PTR + pid_b * stride_len).to(tl.int32)
    raw_clamped = tl.minimum(tl.maximum(raw_len, 0), MAX_QUERY_TOKENS)
    seq_len = tl.where(state_row > 0, raw_clamped, 0)

    M_TILE: tl.constexpr = MAX_W_PAD * BLOCK_H
    offs_m = tl.arange(0, M_TILE)
    w_idx = offs_m // BLOCK_H
    h_idx = pid_hg * BLOCK_H + (offs_m % BLOCK_H)
    q_tok = q_base + w_idx

    if seq_len == 0:
        if raw_clamped > 0:
            zero_mask = (w_idx < raw_clamped) & (q_tok >= 0) & (q_tok < TOTAL_TOKENS)
            l_base = PART_LSE + pid_s.to(tl.int64) * stride_ls
            tl.store(
                l_base + q_tok.to(tl.int64) * stride_lt + h_idx.to(tl.int64),
                tl.full((M_TILE,), float("-inf"), dtype=tl.float32),
                mask=zero_mask,
            )
        return

    min_valid_q = tl.minimum(seq_len, tl.maximum(0, -start_pos).to(tl.int32))
    q_in_span = (w_idx < seq_len) & (q_tok >= 0) & (q_tok < TOTAL_TOKENS)
    q_valid = q_in_span & (w_idx >= min_valid_q)

    offs_d_nope = tl.arange(0, D_NOPE)
    offs_d_rope = tl.arange(0, D_ROPE)
    q_ptrs = Q + q_tok.to(tl.int64)[:, None] * stride_qt + h_idx.to(tl.int64)[:, None] * stride_qh
    q_nope = tl.load(q_ptrs + offs_d_nope[None, :], mask=q_valid[:, None], other=0.0)
    q_rope = tl.load(q_ptrs + (D_NOPE + offs_d_rope[None, :]), mask=q_valid[:, None], other=0.0)

    hist_len = tl.minimum(tl.maximum(start_pos, 0), WINDOW - 1).to(tl.int32)
    hist_start_mod = (tl.maximum(0, start_pos - hist_len.to(tl.int64)) % WINDOW).to(tl.int32)
    q_comb = hist_len + w_idx

    total_tiles = tl.cdiv(hist_len, BLOCK_N)
    tiles_per_split = tl.cdiv(total_tiles, SPLIT_K)
    k_lo = pid_s * tiles_per_split * BLOCK_N
    k_hi = tl.minimum(hist_len, (pid_s + 1) * tiles_per_split * BLOCK_N)

    qk_scale = sm_scale * _LOG2E
    m_i = tl.full((M_TILE,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((M_TILE,), dtype=tl.float32)
    acc = tl.zeros((M_TILE, D_NOPE), dtype=tl.float32)

    arange_n = tl.arange(0, BLOCK_N)
    w_row_base = WINDOW_BUF + state_row * stride_wr
    left_bound_max = hist_len + seq_len - WINDOW

    for k_start in range(k_lo, k_hi, BLOCK_N):
        offs_n = k_start + arange_n
        k_mask = offs_n < k_hi
        ring_i = (hist_start_mod + offs_n) % WINDOW
        w_ptrs = w_row_base + ring_i.to(tl.int64)[:, None] * stride_wt
        k_nope = tl.load(w_ptrs + offs_d_nope[None, :], mask=k_mask[:, None], other=0.0, eviction_policy="evict_first")
        k_rope = tl.load(w_ptrs + (D_NOPE + offs_d_rope[None, :]), mask=k_mask[:, None], other=0.0, eviction_policy="evict_first")
        qk = tl.dot(q_nope, tl.trans(k_nope))
        qk = tl.dot(q_rope, tl.trans(k_rope), qk) * qk_scale
        if (k_start < left_bound_max) | (k_start + BLOCK_N > k_hi):
            valid = (offs_n[None, :] > (q_comb[:, None] - WINDOW)) & k_mask[None, :] & q_valid[:, None]
            qk = tl.where(valid, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            p = tl.where(valid, tl.math.exp2(qk - safe_m[:, None]), 0.0)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m))
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_ij))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), k_nope, acc)
        m_i = m_ij

    has_val = q_valid & (l_i > 0.0)
    safe_l = tl.where(has_val, l_i, 1.0)
    norm_out = tl.where(has_val[:, None], acc / safe_l[:, None], 0.0)
    lse_nat = tl.where(has_val, m_i * _LN2 + tl.math.log(safe_l), float("-inf"))

    p_base = PART_OUT + pid_s.to(tl.int64) * stride_ps
    tl.store(
        p_base + q_tok.to(tl.int64)[:, None] * stride_pt + h_idx.to(tl.int64)[:, None] * stride_ph + offs_d_nope[None, :],
        norm_out,
        mask=q_in_span[:, None],
    )
    l_base = PART_LSE + pid_s.to(tl.int64) * stride_ls
    tl.store(
        l_base + q_tok.to(tl.int64) * stride_lt + h_idx.to(tl.int64),
        lse_nat,
        mask=q_in_span,
    )


@triton.jit
def _swa_mla_verify_reduce_kernel(
    Q,
    KV_NEW,
    PART_OUT,
    PART_LSE,
    SINK,
    OUT,
    STATE_ROW_PTR,
    START_PTR,
    QSL_PTR,
    LEN_PTR,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_ps,
    stride_pt,
    stride_ph,
    stride_ls,
    stride_lt,
    stride_ot,
    stride_oh,
    stride_sr,
    stride_st,
    stride_qsl,
    stride_len,
    sm_scale,
    TOTAL_TOKENS: tl.constexpr,
    ROWS: tl.constexpr,
    WINDOW: tl.constexpr,
    MAX_QUERY_TOKENS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SPLIT_K_PAD: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
):
    """Merge split-K history partials + <=MAX_QUERY_TOKENS causal KV_NEW + FP32 sink (STACK=0)."""
    w_idx = tl.program_id(0).to(tl.int32)
    pid_b = tl.program_id(1).to(tl.int32)
    pid_h = tl.program_id(2).to(tl.int64)
    offs_dn = tl.arange(0, D_NOPE)
    offs_dr = tl.arange(0, D_ROPE)

    first_token = tl.load(QSL_PTR).to(tl.int32)
    live_tokens = tl.load(QSL_PTR + ROWS * stride_qsl).to(tl.int32)
    slot_t = pid_b * MAX_QUERY_TOKENS + w_idx
    if (slot_t < first_token) | (slot_t >= live_tokens):
        if slot_t < TOTAL_TOKENS:
            tl.store(
                OUT + slot_t.to(tl.int64) * stride_ot + pid_h * stride_oh + offs_dn,
                tl.zeros((D_NOPE,), dtype=tl.bfloat16),
            )

    state_row = tl.load(STATE_ROW_PTR + pid_b * stride_sr).to(tl.int64)
    start_pos = tl.load(START_PTR + pid_b * stride_st).to(tl.int64)
    q_base = tl.load(QSL_PTR + pid_b * stride_qsl).to(tl.int32)
    raw_len = tl.load(LEN_PTR + pid_b * stride_len).to(tl.int32)
    raw_clamped = tl.minimum(tl.maximum(raw_len, 0), MAX_QUERY_TOKENS)
    if w_idx >= raw_clamped:
        return
    q_tok = (q_base + w_idx).to(tl.int64)
    if (q_tok < 0) | (q_tok >= TOTAL_TOKENS):
        return

    seq_len = tl.where(state_row > 0, raw_clamped, 0)
    min_valid_q = tl.minimum(seq_len, tl.maximum(0, -start_pos).to(tl.int32))
    if (seq_len == 0) | (w_idx < min_valid_q):
        tl.store(OUT + q_tok * stride_ot + pid_h * stride_oh + offs_dn, tl.zeros((D_NOPE,), dtype=tl.bfloat16))
        return

    q_ptr = Q + q_tok * stride_qt + pid_h * stride_qh
    qn = tl.load(q_ptr + offs_dn).to(tl.float32)
    qr = tl.load(q_ptr + D_NOPE + offs_dr).to(tl.float32)

    sink_val = tl.load(SINK + pid_h).to(tl.float32)
    m_i = sink_val
    l_i = 1.0
    acc = tl.zeros((D_NOPE,), dtype=tl.float32)

    for s in tl.static_range(SPLIT_K):
        ls = tl.load(PART_LSE + s * stride_ls + q_tok * stride_lt + pid_h)
        if ls > float("-inf"):
            m_new = tl.maximum(m_i, ls)
            a_old = tl.math.exp(m_i - m_new)
            a_s = tl.math.exp(ls - m_new)
            po = tl.load(PART_OUT + s * stride_ps + q_tok * stride_pt + pid_h * stride_ph + offs_dn).to(tl.float32)
            acc = acc * a_old + a_s * po
            l_i = l_i * a_old + a_s
            m_i = m_new

    for j in tl.static_range(MAX_QUERY_TOKENS):
        if (j >= min_valid_q) & (j <= w_idx):
            ntok = (q_base + j).to(tl.int64)
            if (ntok >= 0) & (ntok < TOTAL_TOKENS):
                k_ptr = KV_NEW + ntok * stride_kt
                kn = tl.load(k_ptr + offs_dn).to(tl.float32)
                kr = tl.load(k_ptr + D_NOPE + offs_dr).to(tl.float32)
                score = (tl.sum(qn * kn, axis=0) + tl.sum(qr * kr, axis=0)) * sm_scale
                m_new = tl.maximum(m_i, score)
                a_old = tl.math.exp(m_i - m_new)
                a_j = tl.math.exp(score - m_new)
                acc = acc * a_old + a_j * kn
                l_i = l_i * a_old + a_j
                m_i = m_new

    out = (acc / l_i).to(tl.bfloat16)
    tl.store(OUT + q_tok * stride_ot + pid_h * stride_oh + offs_dn, out)


@torch.library.custom_op("flare::swa_mla_verify", mutates_args=("out",))
def swa_mla_verify_out(
    query: torch.Tensor,
    window: torch.Tensor,
    kv_record: torch.Tensor,
    sink: torch.Tensor,
    out: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    window_size: int,
    max_query_tokens: int,
) -> None:
    tokens, heads, head_dim = query.shape
    d_nope = out.shape[2]
    d_rope = head_dim - d_nope
    rows = starts.shape[0]
    active_sms = _resolve_active_sms(query.device)
    w_pad, block_h, _, num_warps = _verify_tile_config(rows, heads, max_query_tokens, active_sms=active_sms)
    _swa_mla_verify_kernel[(heads // block_h, rows)](
        query,
        window,
        kv_record,
        sink,
        out,
        state_rows,
        starts,
        query_start_loc,
        lengths,
        query.stride(0),
        query.stride(1),
        window.stride(0),
        window.stride(1),
        kv_record.stride(0),
        out.stride(0),
        out.stride(1),
        state_rows.stride(0),
        starts.stride(0),
        query_start_loc.stride(0),
        lengths.stride(0),
        float(scale),
        TOTAL_TOKENS=tokens,
        ROWS=rows,
        WINDOW=window_size,
        MAX_QUERY_TOKENS=max_query_tokens,
        MAX_W_PAD=w_pad,
        BLOCK_H=block_h,
        BLOCK_N=_VERIFY_BLOCK_N,
        NEW_TILE=_VERIFY_NEW_TILE,
        D_NOPE=d_nope,
        D_ROPE=d_rope,
        num_warps=num_warps,
        num_stages=_VERIFY_NUM_STAGES,
    )


@swa_mla_verify_out.register_fake
def _fake_swa_mla_verify_out(
    query,
    window,
    kv_record,
    sink,
    out,
    state_rows,
    starts,
    query_start_loc,
    lengths,
    scale,
    window_size,
    max_query_tokens,
):
    pass


@torch.library.custom_op("flare::swa_mla_verify_splitk", mutates_args=("part_out", "part_lse", "out"))
def swa_mla_verify_splitk_out(
    query: torch.Tensor,
    window: torch.Tensor,
    kv_record: torch.Tensor,
    sink: torch.Tensor,
    part_out: torch.Tensor,
    part_lse: torch.Tensor,
    out: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    window_size: int,
    max_query_tokens: int,
) -> None:
    tokens, heads, head_dim = query.shape
    d_nope = out.shape[2]
    d_rope = head_dim - d_nope
    rows = starts.shape[0]
    active_sms = _resolve_active_sms(query.device)
    w_pad, block_h, split_k, num_warps = _verify_tile_config(rows, heads, max_query_tokens, active_sms=active_sms)
    _swa_mla_verify_splitk_kernel[(heads // block_h, rows, split_k)](
        query,
        window,
        part_out,
        part_lse,
        state_rows,
        starts,
        query_start_loc,
        lengths,
        query.stride(0),
        query.stride(1),
        window.stride(0),
        window.stride(1),
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        state_rows.stride(0),
        starts.stride(0),
        query_start_loc.stride(0),
        lengths.stride(0),
        float(scale),
        TOTAL_TOKENS=tokens,
        WINDOW=window_size,
        MAX_QUERY_TOKENS=max_query_tokens,
        MAX_W_PAD=w_pad,
        SPLIT_K=split_k,
        BLOCK_H=block_h,
        BLOCK_N=_VERIFY_BLOCK_N,
        D_NOPE=d_nope,
        D_ROPE=d_rope,
        num_warps=num_warps,
        num_stages=_VERIFY_NUM_STAGES,
    )
    _swa_mla_verify_reduce_kernel[(max_query_tokens, rows, heads)](
        query,
        kv_record,
        part_out,
        part_lse,
        sink,
        out,
        state_rows,
        starts,
        query_start_loc,
        lengths,
        query.stride(0),
        query.stride(1),
        kv_record.stride(0),
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        out.stride(0),
        out.stride(1),
        state_rows.stride(0),
        starts.stride(0),
        query_start_loc.stride(0),
        lengths.stride(0),
        float(scale),
        TOTAL_TOKENS=tokens,
        ROWS=rows,
        WINDOW=window_size,
        MAX_QUERY_TOKENS=max_query_tokens,
        SPLIT_K=split_k,
        SPLIT_K_PAD=triton.next_power_of_2(split_k),
        D_NOPE=d_nope,
        D_ROPE=d_rope,
        num_warps=_VERIFY_NUM_WARPS,
    )


@swa_mla_verify_splitk_out.register_fake
def _fake_swa_mla_verify_splitk_out(
    query,
    window,
    kv_record,
    sink,
    part_out,
    part_lse,
    out,
    state_rows,
    starts,
    query_start_loc,
    lengths,
    scale,
    window_size,
    max_query_tokens,
):
    pass


class PreparedSwaMlaVerify:
    """Direct-ring grouped-(query, head) BF16 sliding-window MLA decode/verify with fused FP32 sink.

    Shares one circular-ring KV read across all speculative verify positions and a head group
    per CTA, avoiding per-query KV re-reads, intermediate ring staging, and separate sink passes.
    """

    def __init__(
        self,
        query: torch.Tensor,
        window: torch.Tensor,
        kv_record: torch.Tensor,
        sink: torch.Tensor,
        output: torch.Tensor,
        metadata,
        *,
        scale: float,
        window_size: int = 512,
        max_query_tokens: int | None = None,
        session=None,
        name: str = "swa_mla_verify",
    ):
        del session, name
        resolved_max_q = int(metadata.max_query_tokens if max_query_tokens is None else max_query_tokens)
        _validate_swa_operands(
            query,
            window,
            kv_record,
            sink,
            output,
            metadata.state_rows,
            metadata.starts,
            metadata.query_start_loc,
            metadata.lengths,
            window_size=window_size,
            max_query_tokens=resolved_max_q,
        )
        tokens, heads, head_dim = query.shape
        d_nope = output.shape[2]
        d_rope = head_dim - d_nope
        rows = metadata.starts.numel()
        if tokens != rows * resolved_max_q:
            raise ValueError(
                f"SWA MLA verify requires tokens == rows * max_query_tokens ({rows} * {resolved_max_q}), got {tokens}"
            )
        active_sms = _resolve_active_sms(query.device)
        w_pad, block_h, split_k, num_warps = _verify_tile_config(rows, heads, resolved_max_q, active_sms=active_sms)
        use_nosplit_m32 = split_k == 1 and w_pad * block_h == 32

        self.query = query
        self.window = window
        self.kv_record = kv_record
        self.sink = sink
        self.output = output
        self.metadata = metadata
        self.scale = float(scale)
        self.window_size = int(window_size)
        self.max_query_tokens = resolved_max_q
        self.split_k = split_k
        self.use_nosplit_m32 = use_nosplit_m32
        self.heads = heads
        self.d_nope = d_nope
        self.tokens = tokens

        if not isinstance(query, torch._subclasses.FakeTensor):
            if use_nosplit_m32:
                compiled_main = warmup_triton(
                    _swa_mla_verify_kernel,
                    (
                        query,
                        window,
                        kv_record,
                        sink,
                        output,
                        metadata.state_rows,
                        metadata.starts,
                        metadata.query_start_loc,
                        metadata.lengths,
                        query.stride(0),
                        query.stride(1),
                        window.stride(0),
                        window.stride(1),
                        kv_record.stride(0),
                        output.stride(0),
                        output.stride(1),
                        metadata.state_rows.stride(0),
                        metadata.starts.stride(0),
                        metadata.query_start_loc.stride(0),
                        metadata.lengths.stride(0),
                        self.scale,
                        tokens,
                        rows,
                        self.window_size,
                        resolved_max_q,
                        w_pad,
                        block_h,
                        _VERIFY_BLOCK_N,
                        _VERIFY_NEW_TILE,
                        d_nope,
                        d_rope,
                    ),
                    (heads // block_h, rows),
                    num_warps=num_warps,
                    num_stages=_VERIFY_NUM_STAGES,
                )
                compiled_main._init_handles()
            else:
                part_out = torch.empty((split_k, tokens, heads, d_nope), dtype=torch.float32, device=query.device)
                part_lse = torch.empty((split_k, tokens, heads), dtype=torch.float32, device=query.device)
                compiled_split = warmup_triton(
                    _swa_mla_verify_splitk_kernel,
                    (
                        query,
                        window,
                        part_out,
                        part_lse,
                        metadata.state_rows,
                        metadata.starts,
                        metadata.query_start_loc,
                        metadata.lengths,
                        query.stride(0),
                        query.stride(1),
                        window.stride(0),
                        window.stride(1),
                        part_out.stride(0),
                        part_out.stride(1),
                        part_out.stride(2),
                        part_lse.stride(0),
                        part_lse.stride(1),
                        metadata.state_rows.stride(0),
                        metadata.starts.stride(0),
                        metadata.query_start_loc.stride(0),
                        metadata.lengths.stride(0),
                        self.scale,
                        tokens,
                        self.window_size,
                        resolved_max_q,
                        w_pad,
                        split_k,
                        block_h,
                        _VERIFY_BLOCK_N,
                        d_nope,
                        d_rope,
                    ),
                    (heads // block_h, rows, split_k),
                    num_warps=num_warps,
                    num_stages=_VERIFY_NUM_STAGES,
                )
                compiled_split._init_handles()
                compiled_reduce = warmup_triton(
                    _swa_mla_verify_reduce_kernel,
                    (
                        query,
                        kv_record,
                        part_out,
                        part_lse,
                        sink,
                        output,
                        metadata.state_rows,
                        metadata.starts,
                        metadata.query_start_loc,
                        metadata.lengths,
                        query.stride(0),
                        query.stride(1),
                        kv_record.stride(0),
                        part_out.stride(0),
                        part_out.stride(1),
                        part_out.stride(2),
                        part_lse.stride(0),
                        part_lse.stride(1),
                        output.stride(0),
                        output.stride(1),
                        metadata.state_rows.stride(0),
                        metadata.starts.stride(0),
                        metadata.query_start_loc.stride(0),
                        metadata.lengths.stride(0),
                        self.scale,
                        tokens,
                        rows,
                        self.window_size,
                        resolved_max_q,
                        split_k,
                        triton.next_power_of_2(split_k),
                        d_nope,
                        d_rope,
                    ),
                    (resolved_max_q, rows, heads),
                    num_warps=_VERIFY_NUM_WARPS,
                )
                compiled_reduce._init_handles()
                del part_out, part_lse

            if hasattr(metadata, "positions"):
                compiled_commit = warmup_triton(
                    _commit_swa_ring_kernel,
                    (
                        kv_record,
                        window,
                        metadata.state_rows,
                        metadata.starts,
                        metadata.query_start_loc,
                        metadata.positions,
                        metadata.lengths,
                        kv_record.stride(0),
                        window.stride(0),
                        window.stride(1),
                        metadata.state_rows.stride(0),
                        metadata.starts.stride(0),
                        metadata.query_start_loc.stride(0),
                        metadata.positions.stride(0),
                        metadata.lengths.stride(0),
                        tokens,
                        self.window_size,
                        head_dim,
                        triton.next_power_of_2(head_dim),
                    ),
                    (min(tokens, self.window_size), rows),
                    num_warps=4,
                )
                compiled_commit._init_handles()

        self.output_layout = None

    def functional(self, *, session=None):
        """Release declaration operands and allocate attention outputs locally per forward."""
        del session
        if self.output_layout is None:
            self.output_layout = (
                tuple(self.output.shape),
                tuple(self.output.stride()),
                self.output.dtype,
            )
            self.query_shape = tuple(self.query.shape)
            self.kv_shape = tuple(self.kv_record.shape)
            self.rows = self.metadata.starts.numel()
            self.query = self.kv_record = self.output = self.metadata = None
        return self

    def _dispatch(
        self,
        query: torch.Tensor,
        window: torch.Tensor,
        kv_record: torch.Tensor,
        output: torch.Tensor,
        metadata,
    ) -> None:
        if self.use_nosplit_m32:
            swa_mla_verify_out(
                query,
                window,
                kv_record,
                self.sink,
                output,
                metadata.state_rows,
                metadata.starts,
                metadata.query_start_loc,
                metadata.lengths,
                self.scale,
                self.window_size,
                self.max_query_tokens,
            )
            return
        part_out = torch.empty(
            (self.split_k, self.tokens, self.heads, self.d_nope),
            dtype=torch.float32,
            device=query.device,
        )
        part_lse = torch.empty(
            (self.split_k, self.tokens, self.heads),
            dtype=torch.float32,
            device=query.device,
        )
        swa_mla_verify_splitk_out(
            query,
            window,
            kv_record,
            self.sink,
            part_out,
            part_lse,
            output,
            metadata.state_rows,
            metadata.starts,
            metadata.query_start_loc,
            metadata.lengths,
            self.scale,
            self.window_size,
            self.max_query_tokens,
        )

    def __call__(
        self,
        query: torch.Tensor | None = None,
        kv_record: torch.Tensor | None = None,
        metadata=None,
        *,
        window: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.output_layout is None:
            m = self.metadata if metadata is None else metadata
            out = self.output if output is None else output
            self._dispatch(
                self.query if query is None else query,
                self.window if window is None else window,
                self.kv_record if kv_record is None else kv_record,
                out,
                m,
            )
            return out

        if query is None or kv_record is None or metadata is None:
            raise ValueError("functional SWA MLA verify requires query, kv_record, and metadata operands")
        if tuple(query.shape) != self.query_shape or tuple(kv_record.shape) != self.kv_shape:
            raise ValueError("functional SWA MLA verify operands differ from prepared geometry")
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        self._dispatch(
            query,
            self.window if window is None else window,
            kv_record,
            output,
            metadata,
        )
        return output
