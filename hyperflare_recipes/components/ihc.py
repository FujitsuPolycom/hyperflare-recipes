# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Four-stream gated residual connections with affine RMS normalization."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.linear import UnquantizedProjection
from ignition.preparation.triton import warmup_triton
from ignition.preparation.tuning import register_finalizer

IHC_MIX_SPLITS = 8
IHC_MIX_PART_COLS = 16


@triton.jit
def _ihc_mix_splitk_kernel(
    X,
    FN,
    PART,
    SQ,
    H: tl.constexpr,
    MIXES: tl.constexpr,
    PART_COLS: tl.constexpr,
    SPLITS: tl.constexpr,
    BK: tl.constexpr,
):
    """Mask-axis split-K mix projection + sum-of-squares; one program per (token, split).

    Cubin-verified on sm_121a at REG=122, STACK=0, LOCAL=0 (2.07x-3.29x decode/verify speedup).
    """
    token = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    width = 4 * H
    chunk = (width + SPLITS - 1) // SPLITS
    k_lo = split * chunk
    k_hi = tl.minimum(k_lo + chunk, width)
    mix_rows = tl.arange(0, PART_COLS)
    mix_mask = mix_rows < MIXES
    acc = tl.zeros((PART_COLS,), dtype=tl.float32)
    sq = tl.zeros((1,), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BK):
        offs = k0 + tl.arange(0, BK)
        mask = offs < k_hi
        xv = tl.load(X + token * width + offs, mask=mask, other=0.0).to(tl.float32)
        sq += tl.sum(xv * xv, axis=0)
        fnv = tl.load(
            FN + mix_rows[:, None] * width + offs[None, :],
            mask=mix_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(fnv * xv[None, :], axis=1)
    tl.store(PART + (token * SPLITS + split) * PART_COLS + mix_rows, acc)
    tl.store(SQ + token * SPLITS + split, tl.sum(sq))


@triton.jit
def _ihc_mix_merge_kernel(
    PART,
    SQ,
    SCALE,
    BASE,
    OUT,
    H: tl.constexpr,
    MIXES: tl.constexpr,
    PART_COLS: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_POST: tl.constexpr,
    RMS_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    MAGNITUDE: tl.constexpr,
):
    """Sum split-K partials and apply rms norm, scales, bias, and sigmoid (REG=32, STACK=0)."""
    token = tl.program_id(0).to(tl.int64)
    width = 4 * H
    mix_rows = tl.arange(0, PART_COLS)
    mix_mask = mix_rows < MIXES
    acc = tl.zeros((PART_COLS,), dtype=tl.float32)
    sq = tl.zeros((1,), dtype=tl.float32)
    for split in range(0, SPLITS):
        acc += tl.load(PART + (token * SPLITS + split) * PART_COLS + mix_rows)
        sq += tl.load(SQ + token * SPLITS + split)
    inv = tl.rsqrt(sq / width + RMS_EPS)
    mixes = acc * inv
    is_post = (mix_rows >= 4) & mix_mask
    scale_index = tl.where(HAS_POST & is_post, 1, 0)
    s = tl.load(SCALE + scale_index, mask=mix_mask, other=0.0).to(tl.float32)
    b = tl.load(BASE + mix_rows, mask=mix_mask, other=0.0).to(tl.float32)
    gate = tl.sigmoid(mixes * s + b)
    post = tl.where(HAS_POST & is_post, gate * MAGNITUDE, gate)
    tl.store(OUT + token * MIXES + mix_rows, post + HC_EPS, mask=mix_mask)


@triton.jit
def _warp_sum(values, SIZE: tl.constexpr, X: tl.constexpr):
    lane = tl.arange(0, SIZE)
    for level in tl.static_range(X.bit_length() - 1):
        step = X >> (level + 1)
        values += tl.gather(values, lane ^ step, 0)
    return values


@triton.jit
def _chunk(x, WIDTH: tl.constexpr, INDEX: tl.constexpr):
    size: tl.constexpr = x.shape[0]
    for n in tl.static_range((size // WIDTH).bit_length() - 1):
        left, right = tl.split(tl.trans(tl.reshape(x, (2, size >> (n + 1)))))
        if (INDEX * WIDTH) & (size >> (n + 1)):
            x = right
        else:
            x = left
    return x


@triton.jit
def row_sum_fp32(x, D: tl.constexpr, ROWS: tl.constexpr):
    """Sum a zero-padded FP32 row in ATen's vectorized reduction order."""
    Y: tl.constexpr = min(16, 1 << (ROWS.bit_length() - 1))
    X: tl.constexpr = min(512 // Y, 1 << ((D // 4).bit_length() - 1))
    SPLIT_Y: tl.constexpr = D // X >= min(Y * 16, 256)
    LANES: tl.constexpr = X * Y if SPLIT_Y else X
    values = tl.full((LANES * 4,), 0, tl.float32)
    for offset in tl.static_range(triton.cdiv(D, LANES * 4)):
        values += _chunk(x, LANES * 4, offset)
    lane = tl.arange(0, LANES)
    even, odd = tl.split(tl.reshape(values, (LANES * 2, 2)))
    a, c = tl.split(tl.reshape(even, (LANES, 2)))
    b, d = tl.split(tl.reshape(odd, (LANES, 2)))
    sums = ((a + b) + c) + d
    sums = _warp_sum(sums, LANES, X)
    if SPLIT_Y:
        for step in tl.static_range(Y.bit_length() - 1):
            sums += tl.gather(sums, lane ^ ((LANES // 2) >> step), 0)
    return tl.sum(tl.where(lane == 0, sums, 0.), 0)


@triton.jit
def _adjacent_sum(x, SIZE: tl.constexpr):
    for level in tl.static_range(SIZE.bit_length() - 1):
        lo, hi = tl.split(tl.reshape(x, (SIZE >> (level + 1), 2)))
        x = lo + hi
    return tl.sum(x, 0)


@triton.jit
def _grouped_inv(x, D: tl.constexpr, EPS: tl.constexpr):
    # b12x sums adjacent pairs within 16-byte packs. Division rounds before epsilon is added.
    limit: tl.constexpr = 64 if D // 8 <= 64 else (128 if D // 8 <= 160 else 256)
    threads: tl.constexpr = min(limit, x.shape[0] // 8)
    pairs: tl.constexpr = x.shape[0] // 2
    a, b = tl.split(tl.reshape(x, (pairs, 2)))
    squares = a * a + b * b
    even, odd = tl.split(tl.reshape(squares, (pairs // 2, 2)))
    e0, e2 = tl.split(tl.reshape(even, (pairs // 4, 2)))
    e1, e3 = tl.split(tl.reshape(odd, (pairs // 4, 2)))
    sums = tl.full((threads,), 0., tl.float32)
    for part in tl.static_range(triton.cdiv(D, 8 * threads)):
        sums += _chunk(e0, threads, part)
        sums += _chunk(e1, threads, part)
        sums += _chunk(e2, threads, part)
        sums += _chunk(e3, threads, part)
    return tl.rsqrt(tl.div_rn(_adjacent_sum(sums, threads), float(D)) + EPS)


@triton.jit
def _residual(S, Branch, Shared, Post, Gain, Updated, t, T: tl.constexpr,
             D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr, ENTRY: tl.constexpr,
             ADD: tl.constexpr, BS: tl.constexpr, SS: tl.constexpr):
    col = tl.arange(0, BLOCK)
    idx = tl.arange(0, triton.next_power_of_2(4 * D))
    if ENTRY:
        # Prior four-stream tensor and branch outputs are dead after the residual merge.
        x = tl.load(S + t * 4 * D + idx, (t < T) & (idx < 4 * D), 0, eviction_policy="evict_first").to(tl.float32)
        b = tl.load(Branch + t * BS + col, (t < T) & (col < D), 0, eviction_policy="evict_first").to(tl.float32)
        if ADD:
            b = (b + tl.load(Shared + t * SS + col, (t < T) & (col < D), 0, eviction_policy="evict_first").to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        w = tl.load(Gain + col, (t < T) & (col < D), 0).to(tl.float32)
        b = (b * _grouped_inv(b, D, EPS) * w).to(tl.bfloat16).to(tl.float32)
        ps = tl.load(Post + t * 4 + idx // D, (t < T) & (idx < 4 * D), 0)
        x = (x + ps * tl.gather(b, idx % D, 0)).to(tl.bfloat16).to(tl.float32)
        tl.store(Updated + t * 4 * D + idx, x, (t < T) & (idx < 4 * D))
    else:
        x = tl.load(S + t * 4 * D + idx, (t < T) & (idx < 4 * D), 0).to(tl.float32)
    return x


@triton.jit
def _update(S, Branch, Shared, Post, Gain, Updated, Stats, T: tl.constexpr, D: tl.constexpr,
            BLOCK: tl.constexpr, EPS: tl.constexpr, ENTRY: tl.constexpr, ADD: tl.constexpr,
            REDUCE: tl.constexpr, BS: tl.constexpr, SS: tl.constexpr):
    t = tl.program_id(0)
    row = _residual(S, Branch, Shared, Post, Gain, Updated, t, T, D, BLOCK, EPS, ENTRY, ADD, BS, SS)
    if REDUCE:
        tl.store(Stats + t, row_sum_fp32(row * row, 4 * D, T))


@triton.jit
def _prefill(S, Branch, Shared, Post, Gain, Updated, Fn, Stats, T: tl.constexpr,
             D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr, ENTRY: tl.constexpr,
             ADD: tl.constexpr, G: tl.constexpr, THREADS: tl.constexpr, PACK: tl.constexpr,
             BT: tl.constexpr, BS: tl.constexpr, SS: tl.constexpr):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    warps: tl.constexpr = THREADS // 32
    padded: tl.constexpr = triton.next_power_of_2(4 * D)
    x = tl.full((BT, padded), 0, tl.bfloat16)
    for j in tl.static_range(BT):
        t = tl.program_id(0) * BT + j
        row = _residual(S, Branch, Shared, Post, Gain, Updated, t, T,
                        D, BLOCK, EPS, ENTRY, ADD, BS, SS)
        tl.store(Stats + t * (1 + G) * warps, row_sum_fp32(row * row, 4 * D, T), t < T)
        x = tl.where((tl.arange(0, BT) == j)[:, None], row.to(tl.bfloat16)[None, :], x)
    gate = tl.arange(0, G)
    acc = tl.full((BT, G, THREADS), 0., tl.float32)
    # Reuse each FP32 weight tile across tokens while preserving the selected
    # GEMV lane's FMA sequence. The second launch combines warp totals.
    # For PACK == 8, process each thread's 8 elements as two 4-element halves
    # (offsets 0..3 then 4..7) so live weight/value tiles stay in registers
    # without spilling to CUDA local stack.
    if PACK == 8:
        tid = tl.arange(0, THREADS)
        sub = tl.arange(0, 4)
        for i in tl.static_range(triton.cdiv(4 * D, THREADS * 8)):
            values = x
            for n in tl.static_range((padded // (THREADS * 8)).bit_length() - 1):
                left, right = tl.split(tl.permute(tl.reshape(values, (BT, 2, padded >> (n + 1))), (0, 2, 1)))
                if (i * THREADS * 8) & (padded >> (n + 1)):
                    values = right
                else:
                    values = left
            lo4, hi4 = tl.split(tl.permute(tl.reshape(values, (BT, THREADS, 2, 4)), (0, 1, 3, 2)))
            for half in tl.static_range(2):
                loc = i * THREADS * 8 + tid[:, None] * 8 + half * 4 + sub[None, :]
                weight = tl.load(Fn + gate[:, None, None] * (4 * D) + loc[None, :, :], loc[None, :, :] < 4 * D, 0.)
                we, wo = tl.split(tl.reshape(weight, (G, THREADS, 2, 2)))
                w0, w2 = tl.split(we)
                w1, w3 = tl.split(wo)
                v_half = (lo4 if half == 0 else hi4).to(tl.float32)
                ve, vo = tl.split(tl.reshape(v_half, (BT, THREADS, 2, 2)))
                v0, v2 = tl.split(ve)
                v1, v3 = tl.split(vo)
                acc = tl.fma(v0[:, None, :], w0[None, :, :], acc)
                acc = tl.fma(v1[:, None, :], w1[None, :, :], acc)
                acc = tl.fma(v2[:, None, :], w2[None, :, :], acc)
                acc = tl.fma(v3[:, None, :], w3[None, :, :], acc)
    else:
        lane = tl.arange(0, THREADS * PACK)
        for i in tl.static_range(triton.cdiv(4 * D, THREADS * PACK)):
            loc = lane + i * THREADS * PACK
            weight = tl.load(Fn + gate[:, None] * (4 * D) + loc[None, :], loc[None, :] < 4 * D, 0.)
            values = x
            for n in tl.static_range((padded // (THREADS * PACK)).bit_length() - 1):
                left, right = tl.split(tl.permute(tl.reshape(values, (BT, 2, padded >> (n + 1))), (0, 2, 1)))
                if (i * THREADS * PACK) & (padded >> (n + 1)):
                    values = right
                else:
                    values = left
            vals = values.to(tl.float32)
            if PACK == 4:
                ve, vo = tl.split(tl.reshape(vals, (BT, THREADS * 2, 2)))
                v0, v2 = tl.split(tl.reshape(ve, (BT, THREADS, 2)))
                v1, v3 = tl.split(tl.reshape(vo, (BT, THREADS, 2)))
                we, wo = tl.split(tl.reshape(weight, (G, THREADS * 2, 2)))
                w0, w2 = tl.split(tl.reshape(we, (G, THREADS, 2)))
                w1, w3 = tl.split(tl.reshape(wo, (G, THREADS, 2)))
                acc = tl.fma(v0[:, None, :], w0[None, :, :], acc)
                acc = tl.fma(v1[:, None, :], w1[None, :, :], acc)
                acc = tl.fma(v2[:, None, :], w2[None, :, :], acc)
                acc = tl.fma(v3[:, None, :], w3[None, :, :], acc)
            else:
                acc = tl.fma(vals[:, None, :], weight[None, :, :], acc)
    for level in tl.static_range(5):
        lo, hi = tl.split(tl.reshape(acc, (BT, G, THREADS >> (level + 1), 2)))
        acc = lo + hi
    offsets = ((rows[:, None, None] * (G + 1) + gate[None, :, None] + 1) * warps
               + tl.arange(0, warps)[None, None, :])
    tl.store(Stats + offsets, acc, rows[:, None, None] < T)


@triton.jit
def _collapse(S, Stats, Mix, Base, Scale, Gain, Posts, Out, D: tl.constexpr,
              BLOCK: tl.constexpr, G: tl.constexpr, PARTS: tl.constexpr,
              EPS: tl.constexpr, HC_EPS: tl.constexpr, MAG: tl.constexpr,
              SPLITK: tl.constexpr = False, PART_COLS: tl.constexpr = IHC_MIX_PART_COLS):
    t = tl.program_id(0)
    if SPLITK:
        sq = 0.0
        for w_i in tl.static_range(PARTS):
            sq += tl.load(Stats + t * PARTS + w_i)
    elif PARTS:
        stats = Stats + t * (G + 1) * PARTS
        sq = tl.load(stats)
    else:
        sq = tl.load(Stats + t)
    inv = tl.rsqrt(sq * (1. / (4 * D)) + EPS)
    col = tl.arange(0, BLOCK)
    accum = tl.full((BLOCK,), 0, tl.float32)
    for s in tl.static_range(G):
        if SPLITK:
            mix = 0.0
            for w_i in tl.static_range(PARTS):
                mix += tl.load(Mix + (t * PARTS + w_i) * PART_COLS + s)
        elif PARTS:
            mix = 0.0
            for w_i in tl.static_range(PARTS):
                mix += tl.load(stats + (1 + s) * PARTS + w_i)
        else:
            mix = tl.load(Mix + t * G + s)
        logit = mix * inv * tl.load(Scale + s // 4) + tl.load(Base + s)
        gate = tl.div_rn(1., 1. + libdevice.exp(-logit))
        if s < 4:
            if PARTS and not SPLITK:
                # Prefill streams exceed L2 before the next IHC boundary after Attention/MoE.
                values = tl.load(S + (t * 4 + s) * D + col, col < D, 0, eviction_policy="evict_first").to(tl.float32)
            else:
                values = tl.load(S + (t * 4 + s) * D + col, col < D, 0).to(tl.float32)
            accum += (gate + HC_EPS) * values
        else:
            tl.store(Posts + t * 4 + s - 4, MAG * gate + HC_EPS)
    x = accum.to(tl.bfloat16).to(tl.float32)
    gain = tl.load(Gain + col, col < D, 0).to(tl.float32)
    normalized = x * _grouped_inv(x, D, EPS) * gain
    tl.store(Out + t * D + col, normalized, col < D)


@torch.library.custom_op("flare::ihc_mix_splitk", mutates_args=("part", "sq"))
def _mix_splitk_out(streams: torch.Tensor, fn: torch.Tensor, part: torch.Tensor, sq: torch.Tensor,
                    splits: int) -> None:
    _dispatch_mix_splitk(streams, fn, part, sq, splits)


@_mix_splitk_out.register_fake
def _mix_splitk_fake(streams, fn, part, sq, splits):
    return None


def _dispatch_mix_splitk(streams, fn, part, sq, splits, *, warmup=False):
    tokens, _, d = streams.shape
    mixes = fn.shape[0]
    bk = min(1024, triton.next_power_of_2(4 * d))
    args = (streams, fn, part, sq, d, mixes, IHC_MIX_PART_COLS, splits, bk)
    grid = (tokens, splits, 1)
    compiled = warmup_triton(_ihc_mix_splitk_kernel, args, grid, num_warps=4, enable_fp_fusion=False)
    if warmup:
        compiled._init_handles()
    else:
        compiled[grid](*args)


def ihc_mix_splitk(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    magnitude: float = 2.0,
    has_post: bool = True,
    splits: int = IHC_MIX_SPLITS,
) -> torch.Tensor:
    """Standalone 8-split Triton iHC gate projection (``[tokens, 4|8]`` FP32, STACK=0)."""
    tokens, count, hidden = (int(v) for v in x.shape)
    mixes = 8 if has_post else 4
    if count != 4 or tuple(fn.shape) != (mixes, 4 * hidden):
        raise ValueError(f"ihc_mix_splitk expects [T, 4, H] and [{mixes}, 4*H]")
    out = torch.empty((tokens, mixes), dtype=torch.float32, device=x.device)
    if tokens:
        part = torch.empty((tokens, splits, IHC_MIX_PART_COLS), dtype=torch.float32, device=x.device)
        sq = torch.empty((tokens, splits), dtype=torch.float32, device=x.device)
        _dispatch_mix_splitk(x, fn, part, sq, splits)
        _ihc_mix_merge_kernel[(tokens,)](
            part, sq, scale, base, out,
            H=hidden, MIXES=mixes, PART_COLS=IHC_MIX_PART_COLS,
            SPLITS=splits, HAS_POST=has_post,
            RMS_EPS=float(rms_eps), HC_EPS=float(hc_eps), MAGNITUDE=float(magnitude),
            num_warps=1,
        )
    return out


@torch.library.custom_op("flare::ihc_update", mutates_args=("updated", "stats"))
def _update_out(streams: torch.Tensor, branch: torch.Tensor | None, shared: torch.Tensor | None,
                post: torch.Tensor | None, gain: torch.Tensor | None, fn: torch.Tensor | None,
                updated: torch.Tensor | None, stats: torch.Tensor | None,
                eps: float, gates: int, threads: int, pack: int, batch: int) -> None:
    tokens, _, d = streams.shape
    if not streams.is_contiguous() or streams.shape[1] != 4 or streams.dtype != torch.bfloat16:
        raise ValueError("iHC residual storage requires contiguous BF16 rows of four streams")
    if branch is not None:
        if (branch.shape != (tokens, d) or branch.stride(1) != 1 or branch.dtype != torch.bfloat16
                or post is None or post.shape != (tokens, 4) or post.dtype != torch.float32
                or not post.is_contiguous() or gain is None or gain.shape != (d,) or not gain.is_contiguous()
                or gain.dtype not in (torch.float32, torch.bfloat16)):
            raise ValueError("iHC entry requires a BF16 branch, four FP32 post gates and an affine gain")
        if shared is not None and (shared.shape != branch.shape or shared.stride(1) != 1
                                   or shared.dtype != branch.dtype):
            raise ValueError("both iHC entry branches must have matching BF16 rows")
    elif shared is not None:
        raise ValueError("a shared iHC branch requires its routed branch")
    _dispatch_update(streams, branch, shared, post, gain, fn, updated, stats, eps, gates, threads, pack, batch)


@_update_out.register_fake
def _update_fake(streams, branch, shared, post, gain, fn, updated, stats, eps, gates, threads, pack, batch):
    return None


def _dispatch_update(streams, branch, shared, post, gain, fn, updated, stats,
                     eps, gates, threads, pack, batch, *, warmup=False):
    tokens, _, d = streams.shape
    bs = 0 if branch is None else branch.stride(0)
    ss = 0 if shared is None else shared.stride(0)
    operands = (streams, branch, shared, post, gain, updated)
    shape = (tokens, d, triton.next_power_of_2(d), eps, branch is not None, shared is not None)
    if gates:
        kernel, grid = _prefill, (triton.cdiv(tokens, batch), 1, 1)
        args = (*operands, fn, stats, *shape, gates, threads, pack, batch, bs, ss)
    else:
        kernel, grid = _update, (tokens, 1, 1)
        args = (*operands, stats, *shape, stats is not None, bs, ss)
    compiled = warmup_triton(kernel, args, grid, num_warps=8, enable_fp_fusion=False)
    if warmup:
        compiled._init_handles()
    else:
        compiled[grid](*args)


@torch.library.custom_op("flare::ihc_collapse", mutates_args=("posts", "out"))
def _collapse_out(streams: torch.Tensor, stats: torch.Tensor, mixes: torch.Tensor | None,
                  base: torch.Tensor, scale: torch.Tensor, norm: torch.Tensor,
                  posts: torch.Tensor | None, out: torch.Tensor, parts: int,
                  eps: float, hc_eps: float, magnitude: float, splitk: bool = False) -> None:
    _dispatch_collapse(streams, stats, mixes, base, scale, norm, posts, out, parts,
                       eps, hc_eps, magnitude, splitk=splitk)


@_collapse_out.register_fake
def _collapse_fake(streams, stats, mixes, base, scale, norm, posts, out, parts,
                   eps, hc_eps, magnitude, splitk=False):
    return None


def _dispatch_collapse(streams, stats, mixes, base, scale, norm, posts, out, parts,
                       eps, hc_eps, magnitude, *, splitk=False, warmup=False):
    tokens, _, d = streams.shape
    args = (streams, stats, mixes, base, scale, norm, posts, out, d, triton.next_power_of_2(d),
            base.numel(), parts, eps, hc_eps, magnitude, splitk, IHC_MIX_PART_COLS)
    if warmup:
        warmup_triton(_collapse, args, (tokens,), enable_fp_fusion=False)._init_handles()
    else:
        _collapse[(tokens,)](*args, enable_fp_fusion=False)


def post_norm(streams, branch, shared, post, gain, eps):
    """Close the residual boundary before an external stream mutation."""
    updated = torch.empty_like(streams)
    _update_out(streams, branch, shared, post, gain, None, updated, None, eps, 0, 32, 1, 1)
    return updated


class PreparedIHC:
    """Prepare stream collapse and the following branch's input normalization."""

    def __init__(self, streams, mixes, fn, base, scale, norm, *, eps, hc_eps, magnitude, session, name,
                 splitk_decode: bool = True):
        t, count, d = streams.shape
        g = fn.shape[0]
        if (count != 4 or d < 256 or d % 8 or streams.dtype != torch.bfloat16 or not streams.is_contiguous()
                or fn.shape != (g, 4 * d) or g not in (4, 8)
                or base.numel() != g or scale.numel() != g // 4 or mixes.shape != (t, g)
                or norm.shape != (d,) or norm.dtype not in (torch.bfloat16, torch.float32)
                or any(not v.is_contiguous() for v in (fn, base, scale, norm))
                or any(v.dtype != torch.float32 for v in (fn, base, scale, mixes))):
            raise ValueError("iHC requires four BF16 streams and four or eight FP32 gate rows")
        self.shape = tuple(streams.shape)
        self.fn, self.base, self.scale, self.norm = fn, base, scale, norm
        self.eps, self.hc_eps, self.magnitude = eps, hc_eps, magnitude
        self.gates = g
        self.threads, self.pack = 32, 1
        self._warmed_schedule = None
        self.prefill = t > 64
        self.splitk_decode = bool(splitk_decode) and not self.prefill
        self.splitk_splits = IHC_MIX_SPLITS
        self.batch = 4 if t >= 256 else 1
        # Prefill (t > 64) fuses the BF16xFP32 gate projection into _update_out and does not
        # invoke self.projection at replay time. Registering UnquantizedProjection lets the
        # fused kernel inherit the tuned mixed_vector/simt block geometry and thread packing
        # so its reduction order matches the standalone projection schedule.
        self.projection = UnquantizedProjection(
            streams.view(t, -1), fn, mixes, session=session, name=name,
        ).functional(session=session)
        if self.prefill:
            if self.projection.plan.selection is not None:
                self._bind_projection(streams)
            register_finalizer(session, lambda: self._bind_projection(streams))
        else:
            self._warm_kernels(streams)

    def _bind_projection(self, streams):
        config = self.projection.plan.selection.config
        if config.backend not in ("mixed_vector", "simt"):
            raise ValueError(f"unsupported FP32 iHC projection schedule {config.backend}")
        if config.backend == "mixed_vector":
            from b12x.gemm.bf16_gemv._kernel import MixedVectorGemvKernel

            k = 4 * self.shape[2]
            padded = triton.next_power_of_2(k)
            aligned32 = isinstance(self.fn, torch._subclasses.FakeTensor) or (self.fn.data_ptr() & 31) == 0
            uses_v8 = (
                hasattr(MixedVectorGemvKernel, "_mixed_v8_step")
                and k % 8 == 0
                and aligned32
                and config.block_threads * 8 <= padded
            )
            pack = 8 if uses_v8 else 4
        else:
            pack = 1
        schedule = (config.block_threads, pack)
        self.threads, self.pack = schedule
        if self._warmed_schedule != schedule:
            self._warm_kernels(streams)
            self._warmed_schedule = schedule

    def _warm_kernels(self, streams):
        if isinstance(streams, torch._subclasses.FakeTensor):
            return
        t, _, d = streams.shape
        branch = streams.view(-1, d)[:t]
        # Warmup specializes on pointer type and alignment without accessing the buffers.
        stats = self.fn
        gates = self.gates if self.prefill else 0
        for first, second in ((None, None), (branch, None), (branch, branch)):
            entry = first is not None
            operands = (streams, first, second, stats if entry else None, self.norm if entry else None)
            _dispatch_update(*operands, self.fn, streams if entry else None, stats, self.eps,
                             gates, self.threads, self.pack, self.batch, warmup=True)
            if entry and self.gates == 8:
                _dispatch_update(*operands, None, streams, None, self.eps, 0, 32, 1, 1, warmup=True)
        _dispatch_collapse(streams, stats, None if self.prefill else stats, self.base, self.scale, self.norm,
                           stats if self.gates == 8 else None, branch,
                           self.splitk_splits if self.splitk_decode else (self.threads // 32 if self.prefill else 0),
                           self.eps, self.hc_eps, self.magnitude, splitk=self.splitk_decode, warmup=True)
        if self.splitk_decode:
            _dispatch_mix_splitk(streams, self.fn, stats, stats, self.splitk_splits, warmup=True)

    def __call__(self, streams, branch=None, shared=None, post=None, gain=None):
        if streams.shape != self.shape:
            raise ValueError("iHC streams must match the prepared token count and feature width")
        t, _, d = streams.shape
        updated = torch.empty_like(streams) if branch is not None else None
        if self.splitk_decode:
            if branch is not None:
                _update_out(streams, branch, shared, post, gain, None, updated, None, self.eps,
                            0, self.threads, self.pack, self.batch)
            residual = streams if updated is None else updated
            part = streams.new_empty((t, self.splitk_splits, IHC_MIX_PART_COLS), dtype=torch.float32)
            sq = streams.new_empty((t, self.splitk_splits), dtype=torch.float32)
            _mix_splitk_out(residual, self.fn, part, sq, self.splitk_splits)
            posts = streams.new_empty((t, 4), dtype=torch.float32) if self.gates == 8 else None
            out = streams.new_empty((t, d))
            _collapse_out(residual, sq, part, self.base, self.scale, self.norm, posts, out,
                          self.splitk_splits, self.eps, self.hc_eps, self.magnitude, True)
            return residual, posts, out
        parts = self.threads // 32 if self.prefill else 0
        stats_shape = (t, self.gates + 1, parts) if self.prefill else (t,)
        stats = streams.new_empty(stats_shape, dtype=torch.float32)
        _update_out(streams, branch, shared, post, gain, self.fn, updated, stats, self.eps,
                    self.gates if self.prefill else 0, self.threads, self.pack, self.batch)
        residual = streams if updated is None else updated
        mixes = None if self.prefill else self.projection(residual.view(t, -1))
        posts = streams.new_empty((t, 4), dtype=torch.float32) if self.gates == 8 else None
        out = streams.new_empty((t, d))
        _collapse_out(residual, stats, mixes, self.base, self.scale, self.norm, posts, out,
                      parts, self.eps, self.hc_eps, self.magnitude, False)
        return residual, posts, out
