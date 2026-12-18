# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocate a fixed token budget among causal speculative prefixes.

Each submitted row starts with its pending token. Further tokens are admitted
one at a time by descending cumulative survival, then shorter prefix, then
original request slot. Confidence is FP32; sequential products and ordering use
FP64, including the distinction between positive and negative zero.
"""

import torch
import triton
import triton.language as tl

TAILSKIP_MIN_L = 2


@triton.jit
def _allocate_core(Confidence, Slots, Submitted, SourceValid, Limits, Lengths, Valid,
                   ROW_STRIDE: tl.constexpr, COLUMN_STRIDE: tl.constexpr,
                   B: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                   CAPACITY: tl.constexpr, BLOCK: tl.constexpr,
                   USE_TAILSKIP: tl.constexpr = False,
                   ConfFrameOut=None, Frame=None,
                   MIN_SURVIVAL_CUTOFF: tl.constexpr = 0.0,
                   CONF_CAP: tl.constexpr = 1,
                   CONF_OUT_D: tl.constexpr = 1):
    row = tl.arange(0, BLOCK)
    inside = row < B
    submitted = tl.load(Submitted + row, inside, other=False) != 0
    source_valid = tl.load(SourceValid + row, inside, other=False) != 0
    slot = tl.load(Slots + row, inside, other=-1)
    limit = tl.load(Limits + row, inside, other=0)
    duplicates = tl.sum((submitted[:, None] & submitted[None, :]
                         & (slot[:, None] == slot[None, :])).to(tl.int32), 1)
    bad = submitted & (~source_valid | (slot < 0) | (slot >= CAPACITY)
                       | (limit < 1) | (limit > D + 1) | (duplicates != 1))
    for position in tl.static_range(D):
        value = tl.load(Confidence + row * ROW_STRIDE + position * COLUMN_STRIDE,
                        submitted & inside, other=0.)
        bad |= submitted & (~(value >= 0.) | ~(value <= 1.))
    count = tl.sum(submitted.to(tl.int32), 0)
    good = (tl.sum(bad.to(tl.int32), 0) == 0) & (count <= P)
    length = submitted.to(tl.int32)
    survival = tl.full((BLOCK,), 1., tl.float64)
    if USE_TAILSKIP:
        eff_limit = length
        open_lane = submitted & good
        s_prob = tl.full((BLOCK,), 1.0, tl.float64)
        for d in tl.static_range(D):
            cand_l = d + 2
            can_try = open_lane & (cand_l <= limit)
            c_d = tl.load(Confidence + row * ROW_STRIDE + d * COLUMN_STRIDE,
                          can_try, other=0.0).to(tl.float64)
            s_prob = tl.where(can_try, s_prob * c_d, s_prob)
            open_lane = can_try & ((d == 0) | (s_prob >= MIN_SURVIVAL_CUTOFF))
            eff_limit = tl.where(open_lane, cand_l, eff_limit)
    else:
        eff_limit = limit
    # Only the winner's immediate frontier advances. A global sort of all
    # cumulative products would not preserve the required causal tie order.
    for _ in range(tl.minimum(tl.maximum(P - count, 0), B * D)):
        eligible = submitted & (length < eff_limit) & good
        confidence = tl.load(Confidence + row * ROW_STRIDE + (length - 1) * COLUMN_STRIDE,
                             eligible, other=0.).to(tl.float64)
        probability = survival * confidence
        bits = probability.to(tl.int64, bitcast=True)
        ordered = tl.where(bits < 0, bits ^ 0x7fffffffffffffff, bits)
        maximum = tl.max(tl.where(eligible, ordered, -9223372036854775808), 0)
        tied = eligible & (ordered == maximum)
        shortest = tl.min(tl.where(tied, length, 2147483647), 0)
        tied &= length == shortest
        first_slot = tl.min(tl.where(tied, slot, 9223372036854775807), 0)
        winner = tied & (slot == first_slot)
        survival = tl.where(winner, probability, survival)
        length += winner.to(tl.int32)
    tl.store(Lengths + row, tl.where(good, length, 0), inside)
    tl.store(Valid + row, submitted & good, inside)
    if USE_TAILSKIP:
        frame = tl.load(Frame).to(tl.int64)
        frame_valid = (frame >= 0) & (frame < 2)
        safe_frame = tl.where(frame_valid, frame, 0)
        frame_base = ConfFrameOut + safe_frame * (CONF_CAP * CONF_OUT_D)
        for d in tl.static_range(D):
            cut_d = submitted & inside & good & frame_valid & ((d + 1) >= eff_limit) & ((d + 1) < limit)
            tl.store(frame_base + row * CONF_OUT_D + d, -1.0, mask=cut_d)


@triton.jit
def _allocate(Confidence, Slots, Submitted, SourceValid, Limits, Lengths, Valid,
              ROW_STRIDE: tl.constexpr, COLUMN_STRIDE: tl.constexpr,
              B: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
              CAPACITY: tl.constexpr, BLOCK: tl.constexpr):
    _allocate_core(Confidence, Slots, Submitted, SourceValid, Limits, Lengths, Valid,
                   ROW_STRIDE, COLUMN_STRIDE, B, D, P, CAPACITY, BLOCK)


@triton.jit
def _allocate_tailskip(Confidence, Slots, Submitted, SourceValid, Limits, Lengths, Valid,
                       ConfFrameOut, Frame,
                       ROW_STRIDE: tl.constexpr, COLUMN_STRIDE: tl.constexpr,
                       B: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
                       CAPACITY: tl.constexpr, BLOCK: tl.constexpr,
                       MIN_SURVIVAL_CUTOFF: tl.constexpr = 0.0,
                       CONF_CAP: tl.constexpr = 1,
                       CONF_OUT_D: tl.constexpr = 1):
    _allocate_core(
        Confidence, Slots, Submitted, SourceValid, Limits, Lengths, Valid,
        ROW_STRIDE, COLUMN_STRIDE, B, D, P, CAPACITY, BLOCK,
        USE_TAILSKIP=True, ConfFrameOut=ConfFrameOut, Frame=Frame,
        MIN_SURVIVAL_CUTOFF=MIN_SURVIVAL_CUTOFF,
        CONF_CAP=CONF_CAP, CONF_OUT_D=CONF_OUT_D,
    )


@triton.jit
def _clear_rejected_tailskip_sentinels(ConfFrameOut, Frame, Admitted,
                                       B: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
                                       CONF_CAP: tl.constexpr, CONF_OUT_D: tl.constexpr):
    row = tl.arange(0, BLOCK)
    inside = row < B
    admitted = tl.load(Admitted + row, inside, other=False) != 0
    frame = tl.load(Frame).to(tl.int64)
    frame_valid = (frame >= 0) & (frame < 2)
    safe_frame = tl.where(frame_valid, frame, 0)
    frame_base = ConfFrameOut + safe_frame * (CONF_CAP * CONF_OUT_D)
    rejected = inside & ~admitted & frame_valid
    for d in tl.static_range(D):
        ptr = frame_base + row * CONF_OUT_D + d
        val = tl.load(ptr, mask=rejected, other=0.0)
        tl.store(ptr, 0.0, mask=rejected & (val < 0.0))


def _validate_conf_frame_out(conf_frame_out, *, device, batch: int, depth: int):
    if (
        conf_frame_out is None
        or conf_frame_out.ndim != 3
        or conf_frame_out.dtype != torch.float32
        or conf_frame_out.device != device
        or not conf_frame_out.is_contiguous()
        or conf_frame_out.shape[0] != 2
        or conf_frame_out.shape[1] < batch
        or conf_frame_out.shape[2] < depth
    ):
        raise ValueError(
            "conf_frame_out requires a contiguous [2, >=batch, >=depth] FP32 tensor on the allocator device"
        )


def _validate_frame_tensor(frame, *, device):
    if (
        frame is None
        or frame.shape != (1,)
        or frame.dtype not in (torch.int32, torch.int64)
        or frame.device != device
        or not frame.is_contiguous()
    ):
        raise ValueError("frame requires a contiguous shape-(1,) Int32 or Int64 tensor on the allocator device")


class PreparedCausalPrefixAllocation:
    """Graph-safe prefix allocation over explicit caller-owned tensors.

    ``submitted`` is the expected cohort, independent of proposal validation.
    Every submitted row must have ``source_valid`` set, a unique slot in
    ``[0, request_capacity)``, a limit in ``[1, D + 1]``, and finite confidence
    in ``[0, 1]`` at all D positions. Padding is ignored. Any invalid submitted
    row, or more pending tokens than ``token_capacity``, clears both outputs
    for the entire cohort. Successful lengths include the pending token.

    The outputs must have disjoint live storage from the inputs and each other.
    When TailSkip is disabled (default), the component runs ``_allocate``,
    mutates only the two outputs, and allocates no GPU scratch. When enabled
    via ``configure_tailskip(min_survival_cutoff)``, it runs
    ``_allocate_tailskip`` with no GPU scratch, preserving at least
    ``min(limit, TAILSKIP_MIN_L)`` draft-plus-target tokens per valid row (so
    ``limit == 1`` preserves ``1`` token) and writing exact ``-1.0``
    economic-cut sentinels into ``conf_frame_out[frame, row, d]`` for
    economically pruned suffix positions (``eff_limit <= d + 1 < limit``) on
    valid submitted rows while leaving the inactive frame and adjacent storage
    unchanged. ``__call__`` validates ``conf_frame_out`` and ``frame`` at call
    time, and ``clear_rejected`` clears any ``-1.0`` sentinels on rows rejected
    after allocation. TP callers must supply identical confidence and cohort
    inputs on every participating rank.
    """

    def __init__(self, confidence, slots, submitted, source_valid, prefix_limits,
                 output_lengths, valid_output, *, token_capacity, request_capacity,
                 min_survival_cutoff=None):
        if confidence.device.type != "cuda":
            raise ValueError("prefix allocation requires CUDA tensors")
        if confidence.ndim != 2 or confidence.dtype != torch.float32:
            raise ValueError("prefix confidence requires a two-dimensional FP32 tensor")
        batch, depth = confidence.shape
        if not 1 <= batch <= request_capacity <= 64 or not 1 <= depth < (1 << 31) - 1:
            raise ValueError("prefix allocation requires 1 <= batch <= request_capacity <= 64 and positive depth within Int32 token lengths")
        if not isinstance(token_capacity, int) or not 0 <= token_capacity <= 2147483647:
            raise ValueError("prefix token capacity must be a nonnegative Int32 value")
        if confidence.stride(0) <= 0 or confidence.stride(1) <= 0:
            raise ValueError("prefix confidence requires positive strides")
        for tensor, dtype in ((slots, torch.int64), (submitted, torch.bool),
                              (source_valid, torch.bool), (prefix_limits, torch.int32),
                              (output_lengths, torch.int32), (valid_output, torch.bool)):
            if (tensor.shape != (batch,) or tensor.dtype != dtype
                    or tensor.device != confidence.device or not tensor.is_contiguous()):
                raise ValueError("prefix allocation vectors require matching contiguous shapes, dtypes, and devices")
        self.configure_tailskip(min_survival_cutoff)
        self.args = (confidence, slots, submitted, source_valid, prefix_limits, output_lengths, valid_output,
                     confidence.stride(0), confidence.stride(1), batch, depth, token_capacity,
                     request_capacity, triton.next_power_of_2(batch))
        self.geometry = self.args[7:]

    def configure_tailskip(self, min_survival_cutoff):
        if min_survival_cutoff is None:
            self.min_survival_cutoff: float | None = None
            return
        if (
            isinstance(min_survival_cutoff, bool)
            or not isinstance(min_survival_cutoff, (int, float))
            or not (0.0 < float(min_survival_cutoff) <= 1.0)
        ):
            raise ValueError("min_survival_cutoff must be finite and in (0, 1]")
        self.min_survival_cutoff = float(min_survival_cutoff)

    def functional(self):
        self.args = None
        return self

    def clear_rejected(self, conf_frame_out, frame, admitted):
        """Clear ``-1.0`` economic-cut sentinels on rows rejected after allocation."""
        if self.min_survival_cutoff is None:
            return
        batch, depth, block = self.geometry[2], self.geometry[3], self.geometry[6]
        _validate_conf_frame_out(conf_frame_out, device=admitted.device, batch=batch, depth=depth)
        _validate_frame_tensor(frame, device=admitted.device)
        if (
            admitted.shape != (batch,)
            or admitted.dtype != torch.bool
            or not admitted.is_contiguous()
        ):
            raise ValueError("admitted requires a contiguous shape-(batch,) Bool tensor")
        torch.library.wrap_triton(_clear_rejected_tailskip_sentinels)[(1,)](
            conf_frame_out,
            frame,
            admitted,
            B=batch,
            D=depth,
            BLOCK=block,
            CONF_CAP=int(conf_frame_out.shape[1]),
            CONF_OUT_D=int(conf_frame_out.shape[2]),
            num_warps=4,
            enable_fp_fusion=False,
        )

    def __call__(self, confidence, slots, submitted, source_valid, prefix_limits, output_lengths,
                 *, conf_frame_out=None, frame=None):
        valid = torch.empty_like(submitted)
        if self.min_survival_cutoff is None:
            torch.library.wrap_triton(_allocate)[(1,)](
                confidence, slots, submitted, source_valid,
                prefix_limits, output_lengths, valid, *self.geometry,
                num_warps=4, enable_fp_fusion=False,
            )
            return valid
        batch, depth = self.geometry[2], self.geometry[3]
        _validate_conf_frame_out(conf_frame_out, device=confidence.device, batch=batch, depth=depth)
        _validate_frame_tensor(frame, device=confidence.device)
        torch.library.wrap_triton(_allocate_tailskip)[(1,)](
            confidence, slots, submitted, source_valid,
            prefix_limits, output_lengths, valid, conf_frame_out, frame,
            *self.geometry,
            MIN_SURVIVAL_CUTOFF=self.min_survival_cutoff,
            CONF_CAP=int(conf_frame_out.shape[1]),
            CONF_OUT_D=int(conf_frame_out.shape[2]),
            num_warps=4, enable_fp_fusion=False,
        )
        return valid
