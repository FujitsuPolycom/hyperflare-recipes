# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared GPU prefix allocation must match the scalar frontier oracle exactly."""

import os
import random

import pytest
import torch

from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation
from tests.components.causal_prefix_oracle import allocate

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("batch,depth", [(1, 1), (1, 7), (1, 15), (8, 15), (8, 3), (32, 1), (32, 5), (64, 7)])
@torch.no_grad()
def test_eager_captured_prefix_oracle_and_allocation_stability(batch, depth):
    rng = random.Random(batch * 100 + depth)
    # Match a sliced host-mapped confidence plane with a larger retained depth.
    backing = torch.empty((batch, depth + 3), dtype=torch.float32, device="cuda")
    confidence = backing[:, :depth]
    slots = torch.empty(batch, dtype=torch.int64, device="cuda")
    submitted = torch.empty(batch, dtype=torch.bool, device="cuda")
    source_valid = torch.empty_like(submitted)
    limits = torch.empty(batch, dtype=torch.int32, device="cuda")
    lengths = torch.empty_like(limits)
    valid = torch.empty_like(submitted)
    budget = 128 if (batch, depth) == (32, 1) else batch * (depth + 1) // 2
    operation = PreparedCausalPrefixAllocation(confidence, slots, submitted, source_valid, limits,
                                               lengths, valid, token_capacity=budget, request_capacity=64)
    confidence.fill_(1.)
    slots.copy_(torch.arange(batch, device="cuda"))
    submitted.fill_(True)
    source_valid.fill_(True)
    limits.fill_(depth + 1)
    valid.copy_(operation.functional()(confidence, slots, submitted, source_valid, limits, lengths))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        valid.copy_(operation(confidence, slots, submitted, source_valid, limits, lengths))
    values = [0., -0., 1., .5, 2. ** -149, 2. ** -126, 1. - 2. ** -24]
    for iteration in range(40):
        probabilities = [[rng.choice(values + [rng.random()]) for _ in range(depth)] for _ in range(batch)]
        identities = rng.sample(range(64), batch)
        active = [rng.random() > .2 for _ in range(batch)]
        checked = [True] * batch
        caps = [rng.randint(1, depth + 1) for _ in range(batch)]
        if iteration % 7 == 0:
            active[0] = True
            probabilities[0][-1] = float("nan")
        elif iteration % 7 == 1:
            active[0] = True
            checked[0] = False
        elif iteration % 7 == 2 and batch > 1:
            active[:2] = [True, True]
            identities[1] = identities[0]
        confidence.copy_(torch.tensor(probabilities, dtype=torch.float32, device="cuda"))
        slots.copy_(torch.tensor(identities, device="cuda"))
        submitted.copy_(torch.tensor(active, device="cuda"))
        source_valid.copy_(torch.tensor(checked, device="cuda"))
        limits.copy_(torch.tensor(caps, dtype=torch.int32, device="cuda"))
        lengths.fill_(-111)
        valid.fill_(True)
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        assert (lengths.tolist(), valid.tolist()) == allocate(confidence.cpu().tolist(), identities,
                                                               active, checked, caps, budget, 64)
    graph.reset()


@torch.no_grad()
def test_signed_zero_frontier_order_and_fp64_underflow_survival():
    confidence = torch.tensor([[-0.] * 7, [0.] * 7, [2. ** -149] * 7], device="cuda")
    slots = torch.tensor([0, 1, 2], device="cuda")
    submitted = torch.ones(3, dtype=torch.bool, device="cuda")
    limits = torch.full((3,), 8, dtype=torch.int32, device="cuda")
    lengths = torch.empty_like(limits)
    valid = torch.empty_like(submitted)
    for budget in range(3, 25):
        operation = PreparedCausalPrefixAllocation(confidence, slots, submitted, submitted, limits,
            lengths, valid, token_capacity=budget, request_capacity=3)
        valid.copy_(operation.functional()(confidence, slots, submitted, submitted, limits, lengths))
        assert (lengths.tolist(), valid.tolist()) == allocate(confidence.tolist(), slots.tolist(),
            submitted.tolist(), submitted.tolist(), limits.tolist(), budget, 3)


def test_compiler_access_analysis_preserves_read_only_prefix_inputs():
    from torch._higher_order_ops.triton_kernel_wrap import identify_accessed_tensors
    from hyperflare_recipes.components.causal_prefix import _allocate

    confidence = torch.full((4, 2), .75, device="cuda")
    slots = torch.arange(4, device="cuda", dtype=torch.int64)
    submitted = torch.ones(4, device="cuda", dtype=torch.bool)
    source_valid = torch.ones_like(submitted)
    limits = torch.full((4,), 3, device="cuda", dtype=torch.int32)
    lengths = torch.empty_like(limits)
    valid = torch.empty_like(submitted)
    operation = PreparedCausalPrefixAllocation(confidence, slots, submitted, source_valid, limits,
        lengths, valid, token_capacity=6, request_capacity=4)
    arguments = dict(zip(_allocate.arg_names, operation.args, strict=True))
    arguments.update(num_warps=4, enable_fp_fusion=False)
    accesses = identify_accessed_tensors(_allocate, arguments, {})
    assert {dependency.name for dependency in accesses.read_writes.writes} == {"Lengths", "Valid"}


@torch.no_grad()
def test_tailskip_cutoff_sidecar_separation_and_graph_stability():
    from hyperflare_recipes.components.causal_prefix import (
        _allocate_tailskip,
        _clear_rejected_tailskip_sentinels,
    )
    from torch._higher_order_ops.triton_kernel_wrap import identify_accessed_tensors

    device = torch.device("cuda")
    frame = torch.tensor([1], dtype=torch.int32, device=device)

    def _make_case(conf_rows, slot_vals, sub_vals, lim_vals, *, token_capacity, request_capacity=4, cutoff=0.15):
        conf = torch.tensor(conf_rows, dtype=torch.float32, device=device)
        batch, depth = conf.shape
        slots = torch.tensor(slot_vals, dtype=torch.int64, device=device)
        sub = torch.tensor(sub_vals, dtype=torch.bool, device=device)
        sv = torch.ones((batch,), dtype=torch.bool, device=device)
        lim = torch.tensor(lim_vals, dtype=torch.int32, device=device)
        out = torch.zeros((batch,), dtype=torch.int32, device=device)
        val = torch.zeros((batch,), dtype=torch.bool, device=device)
        cfo = torch.full((2, request_capacity, depth), 0.77, dtype=torch.float32, device=device)
        alloc = PreparedCausalPrefixAllocation(
            conf, slots, sub, sv, lim, out, val,
            token_capacity=token_capacity, request_capacity=request_capacity,
            min_survival_cutoff=cutoff,
        ).functional()
        return conf, slots, sub, sv, lim, out, val, cfo, alloc

    def _run_b1(conf_row, limit, *, cutoff=0.15, slot=0):
        conf, slots, sub, sv, lim, out, _, cfo, alloc = _make_case(
            [conf_row], [slot], [True], [limit], token_capacity=8, cutoff=cutoff
        )
        cfo[1, 0].copy_(conf[0])
        valid = alloc(conf, slots, sub, sv, lim, out, conf_frame_out=cfo, frame=frame)
        return valid, out, cfo, alloc, conf, slots, sub, sv, lim

    def _kernel_writes(kernel, values):
        args = dict(zip(kernel.arg_names, values, strict=True), num_warps=4, enable_fp_fusion=False)
        return {dep.name for dep in identify_accessed_tensors(kernel, args, {}).read_writes.writes}

    def _assert_graph_zero_alloc(capture_fn, reset_fn, check_fn, *, repeats=1):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            capture_fn()
        try:
            for _ in range(repeats):
                reset_fn()
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
                check_fn()
        finally:
            graph.reset()

    # B=1 pruning with fixed min_l=2, invalid cohorts leaving conf_frame_out unchanged, and limit=1 passthrough.
    v, out, cfo, alloc, conf, slots, sub, sv, lim = _run_b1([0.40, 0.30, 0.90, 0.90, 0.90, 0.90, 0.90], 8, slot=2)
    assert v.tolist() == [True] and out.tolist() == [2]
    assert abs(cfo[1, 0, 0].item() - 0.40) < 1e-6
    assert all(x == -1.0 for x in cfo[1, 0, 1:].tolist())
    assert torch.allclose(cfo[0, 0], torch.full((7,), 0.77, device=device))

    for bad_conf, bad_lim in (
        (conf, torch.tensor([0], dtype=torch.int32, device=device)),
        (torch.where(torch.arange(7, device=device)[None, :] == 1, float("nan"), conf), lim),
    ):
        cfo.fill_(0.66)
        v_bad = alloc(bad_conf, slots, sub, sv, bad_lim, out, conf_frame_out=cfo, frame=frame)
        assert v_bad.tolist() == [False] and out.tolist() == [0]
        assert torch.equal(cfo, torch.full((2, 4, 7), 0.66, device=device))

    cfo[1, 0].copy_(conf[0])
    v1 = alloc(conf, slots, sub, sv, torch.tensor([1], dtype=torch.int32, device=device), out, conf_frame_out=cfo, frame=frame)
    assert v1.tolist() == [True] and out.tolist() == [1] and torch.allclose(cfo[1, 0], conf[0])

    # B=3 (BLOCK=4) with submitted=False row 2, padding lane 3 (inside=False), and CUDA graph stability.
    conf3, slots3, sub3, sv3, lim3, out3, val3, cfo3, alloc3 = _make_case(
        [
            [0.80, 0.80, 0.80, 0.10, 0.90, 0.90, 0.90],
            [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
            [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
        ],
        [0, 1, 2],
        [True, True, False],
        [8, 8, 8],
        token_capacity=5,
    )
    fr0 = torch.tensor([0], dtype=torch.int32, device=device)
    cfo3[0, :3].copy_(conf3)
    val3.copy_(alloc3(conf3, slots3, sub3, sv3, lim3, out3, conf_frame_out=cfo3, frame=fr0))
    assert val3.tolist() == [True, True, False] and out3.tolist() == [1, 4, 0]
    assert all(abs(cfo3[0, 0, i].item() - 0.80) < 1e-6 for i in range(3))
    assert all(cfo3[0, 0, i].item() == -1.0 for i in range(3, 7))
    assert all(abs(x - 0.95) < 1e-6 for x in cfo3[0, 1].tolist())
    assert torch.allclose(cfo3[0, 2], conf3[2])
    assert torch.equal(cfo3[0, 3], torch.full((7,), 0.77, device=device))
    assert torch.equal(cfo3[1], torch.full((4, 7), 0.77, device=device))

    ref_out, ref_cfo = out3.clone(), cfo3[0].clone()

    def _check_b3():
        assert torch.equal(out3, ref_out) and torch.equal(cfo3[0], ref_cfo)

    _assert_graph_zero_alloc(
        lambda: val3.copy_(alloc3(conf3, slots3, sub3, sv3, lim3, out3, conf_frame_out=cfo3, frame=fr0)),
        lambda: (cfo3[0, :3].copy_(conf3), out3.fill_(-1)),
        _check_b3,
        repeats=4,
    )

    assert _kernel_writes(
        _allocate_tailskip, (conf3, slots3, sub3, sv3, lim3, out3, val3, cfo3, fr0, *alloc3.geometry, 0.15, 4, 7)
    ) == {"Lengths", "Valid", "ConfFrameOut"}
    assert _kernel_writes(
        _clear_rejected_tailskip_sentinels, (cfo3, fr0, val3, 3, 7, 4, 4, 7)
    ) == {"ConfFrameOut"}

    with pytest.raises(ValueError, match="conf_frame_out"):
        alloc3(conf3, slots3, sub3, sv3, lim3, out3, frame=fr0)
    with pytest.raises(ValueError, match="frame"):
        alloc3(conf3, slots3, sub3, sv3, lim3, out3, conf_frame_out=cfo3)
    for bad_f in (-1, 2):
        cfo_oob = torch.full((2, 4, 7), 0.55, dtype=torch.float32, device=device)
        alloc3(conf3, slots3, sub3, sv3, lim3, out3, conf_frame_out=cfo_oob, frame=torch.tensor([bad_f], dtype=torch.int32, device=device))
        assert torch.equal(cfo_oob, torch.full((2, 4, 7), 0.55, dtype=torch.float32, device=device))

    # B=1 floor boundaries: c_0 < cutoff (0.05) and natural c_0 = 0.00 preserve MIN_L=2 and raw c_0.
    for c0 in (0.05, 0.00):
        vf, ou_f, cf_f, *_ = _run_b1([c0, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95], 8)
        assert vf.tolist() == [True] and ou_f.tolist() == [2]
        assert abs(cf_f[1, 0, 0].item() - c0) < 1e-6
        assert all(x == -1.0 for x in cf_f[1, 0, 1:].tolist())
        assert torch.allclose(cf_f[0], torch.full((4, 7), 0.77, device=device))

    # Partial limit=5 with D=7: only pruned suffix depths (eff_limit <= d + 1 < limit, i.e., d=1..3) get -1.0.
    vp, ou_p, cf_p, *_ = _run_b1([0.40, 0.30, 0.90, 0.90, 0.90, 0.90, 0.90], 5)
    assert vp.tolist() == [True] and ou_p.tolist() == [2]
    assert abs(cf_p[1, 0, 0].item() - 0.40) < 1e-6
    assert all(x == -1.0 for x in cf_p[1, 0, 1:4].tolist())
    assert all(abs(x - 0.90) < 1e-6 for x in cf_p[1, 0, 4:].tolist())

    # Exact s_prob == cutoff retention (0.5 * 0.5 == 0.25 retained; 0.125 pruned).
    veq, ou_eq, cf_eq, al_eq, _, sl_eq, su_eq, sv_eq, lm_eq = _run_b1([0.5] * 7, 8, cutoff=0.25)
    assert veq.tolist() == [True] and ou_eq.tolist() == [3]
    assert all(abs(x - 0.5) < 1e-6 for x in cf_eq[1, 0, :2].tolist())
    assert all(x == -1.0 for x in cf_eq[1, 0, 2:].tolist())

    # cutoff == 1.0 acceptance in configure_tailskip() on an existing allocator and exact 1.0 retention.
    al_eq.configure_tailskip(1.0)
    assert al_eq.min_survival_cutoff == 1.0
    c_one = torch.tensor([[1.0, 1.0, 0.5, 0.9, 0.9, 0.9, 0.9]], dtype=torch.float32, device=device)
    cf_eq[1, 0].copy_(c_one[0])
    vone = al_eq(c_one, sl_eq, su_eq, sv_eq, lm_eq, ou_eq, conf_frame_out=cf_eq, frame=frame)
    assert vone.tolist() == [True] and ou_eq.tolist() == [3]
    assert all(x == 1.0 for x in cf_eq[1, 0, :2].tolist())
    assert all(x == -1.0 for x in cf_eq[1, 0, 2:].tolist())

    # clear_rejected(): B=1 graph replay, OOB frames (-1, 2), validation errors, None no-op, and B=3 (BLOCK=4) selective clear.
    cf_clr = cf_eq.clone()
    rejected_flag = torch.tensor([False], dtype=torch.bool, device=device)
    al_eq.clear_rejected(cf_clr, frame, torch.tensor([True], dtype=torch.bool, device=device))
    assert torch.equal(cf_clr, cf_eq)
    for bad_f in (-1, 2):
        al_eq.clear_rejected(cf_clr, torch.tensor([bad_f], dtype=torch.int32, device=device), rejected_flag)
        assert torch.equal(cf_clr, cf_eq)

    with pytest.raises(ValueError, match="conf_frame_out"):
        al_eq.clear_rejected(None, frame, rejected_flag)
    with pytest.raises(ValueError, match="frame"):
        al_eq.clear_rejected(cf_clr, None, rejected_flag)
    for bad_adm in (
        torch.zeros((2,), dtype=torch.bool, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device),
    ):
        with pytest.raises(ValueError, match="admitted"):
            al_eq.clear_rejected(cf_clr, frame, bad_adm)
    with pytest.raises(ValueError, match="admitted"):
        alloc3.clear_rejected(cfo3, fr0, torch.zeros((6,), dtype=torch.bool, device=device)[::2])

    def _check_clr():
        assert all(x == 1.0 for x in cf_clr[1, 0, :2].tolist())
        assert all(x == 0.0 for x in cf_clr[1, 0, 2:].tolist())
        assert torch.equal(cf_clr[0], cf_eq[0])

    _assert_graph_zero_alloc(
        lambda: al_eq.clear_rejected(cf_clr, frame, rejected_flag),
        lambda: cf_clr.copy_(cf_eq),
        _check_clr,
    )

    # Int64 frame tensor parity for both allocation and rejected sentinel clearing.
    frame_i64 = torch.tensor([1], dtype=torch.int64, device=device)
    cf_i64 = torch.full((2, 4, 7), 0.77, dtype=torch.float32, device=device)
    cf_i64[1, 0].copy_(c_one[0])
    v_i64 = al_eq(c_one, sl_eq, su_eq, sv_eq, lm_eq, ou_eq, conf_frame_out=cf_i64, frame=frame_i64)
    assert v_i64.tolist() == [True] and ou_eq.tolist() == [3] and torch.equal(cf_i64, cf_eq)
    al_eq.clear_rejected(cf_i64, frame_i64, rejected_flag)
    assert torch.equal(cf_i64, cf_clr)

    # Multi-row B=3 (BLOCK=4) selective clearing: rejected rows clear -1.0 only, admitted row & padding lane 3 & frame 1 immutable.
    cfo3_clr = cfo3.clone()
    cfo3_clr[0, 1, 6] = -1.0
    cfo3_clr[0, 2, 5] = -1.0
    cfo3_clr[0, 3].fill_(-1.0)
    alloc3.clear_rejected(cfo3_clr, fr0, torch.tensor([False, True, False], dtype=torch.bool, device=device))
    assert all(abs(cfo3_clr[0, 0, i].item() - 0.80) < 1e-6 for i in range(3))
    assert all(cfo3_clr[0, 0, i].item() == 0.0 for i in range(3, 7))
    assert cfo3_clr[0, 1, 6].item() == -1.0
    assert abs(cfo3_clr[0, 2, 0].item() - 0.10) < 1e-6 and cfo3_clr[0, 2, 5].item() == 0.0
    assert torch.equal(cfo3_clr[0, 3], torch.full((7,), -1.0, device=device))
    assert torch.equal(cfo3_clr[1], cfo3[1])

    # clear_rejected() is a no-op when min_survival_cutoff is None.
    al_eq.configure_tailskip(None)
    cf_noop = cf_eq.clone()
    al_eq.clear_rejected(cf_noop, frame, rejected_flag)
    assert torch.equal(cf_noop, cf_eq)


@torch.no_grad()
def test_tailskip_torch_compile_fullgraph_wrap_triton_parity():
    device = torch.device("cuda")
    depth, cap = 7, 4

    for batch, conf_rows, sub_vals, lim_vals, token_cap, admitted_vals, frame_dtype in (
        (
            1,
            [[0.40, 0.30, 0.90, 0.90, 0.90, 0.90, 0.90]],
            [True],
            [8],
            8,
            [False],
            torch.int32,
        ),
        (
            3,
            [
                [0.80, 0.80, 0.80, 0.10, 0.90, 0.90, 0.90],
                [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
                [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
            ],
            [True, True, False],
            [8, 8, 8],
            5,
            [False, True, False],
            torch.int64,
        ),
    ):
        conf = torch.tensor(conf_rows, dtype=torch.float32, device=device)
        slots = torch.arange(batch, dtype=torch.int64, device=device)
        sub = torch.tensor(sub_vals, dtype=torch.bool, device=device)
        sv = torch.ones((batch,), dtype=torch.bool, device=device)
        lim = torch.tensor(lim_vals, dtype=torch.int32, device=device)
        admitted = torch.tensor(admitted_vals, dtype=torch.bool, device=device)
        frame = torch.tensor([1], dtype=frame_dtype, device=device)

        dummy_out = torch.zeros((batch,), dtype=torch.int32, device=device)
        dummy_val = torch.zeros((batch,), dtype=torch.bool, device=device)
        alloc = PreparedCausalPrefixAllocation(
            conf,
            slots,
            sub,
            sv,
            lim,
            dummy_out,
            dummy_val,
            token_capacity=token_cap,
            request_capacity=cap,
            min_survival_cutoff=0.15,
        ).functional()

        def _alloc_only(c, sl, sb, s_ok, lm, out_l, cfo, fr):
            return alloc(c, sl, sb, s_ok, lm, out_l, conf_frame_out=cfo, frame=fr)

        def _clear_only(cfo, fr, adm):
            alloc.clear_rejected(cfo, fr, adm)

        def _alloc_and_clear(c, sl, sb, s_ok, lm, out_l, cfo, fr, adm):
            valid = alloc(c, sl, sb, s_ok, lm, out_l, conf_frame_out=cfo, frame=fr)
            alloc.clear_rejected(cfo, fr, adm)
            return valid

        compiled_alloc = torch.compile(_alloc_only, fullgraph=True)
        compiled_clear = torch.compile(_clear_only, fullgraph=True)
        compiled_both = torch.compile(_alloc_and_clear, fullgraph=True)

        def _fresh_state():
            out_l = torch.full((batch,), -1, dtype=torch.int32, device=device)
            cfo = torch.full((2, cap, depth), 0.77, dtype=torch.float32, device=device)
            cfo[1, :batch].copy_(conf)
            return out_l, cfo

        # 1. Compiled __call__ matches eager bit-for-bit (including -1.0 sentinels and inactive frame).
        out_e, cfo_e = _fresh_state()
        val_e = _alloc_only(conf, slots, sub, sv, lim, out_e, cfo_e, frame)
        out_c, cfo_c = _fresh_state()
        val_c = compiled_alloc(conf, slots, sub, sv, lim, out_c, cfo_c, frame)
        assert torch.equal(val_c, val_e) and torch.equal(out_c, out_e) and torch.equal(cfo_c, cfo_e)
        assert (cfo_c[1, 0] == -1.0).any()

        # 2. Compiled clear_rejected (None-returning wrap_triton) matches eager bit-for-bit.
        cfo_e_clr = cfo_e.clone()
        cfo_c_clr = cfo_c.clone()
        _clear_only(cfo_e_clr, frame, admitted)
        compiled_clear(cfo_c_clr, frame, admitted)
        assert torch.equal(cfo_c_clr, cfo_e_clr)
        assert not (cfo_c_clr[1, 0] == -1.0).any()

        # 3. Combined alloc + clear_rejected in one fullgraph=True compiled graph matches eager bit-for-bit.
        out_be, cfo_be = _fresh_state()
        val_be = _alloc_and_clear(conf, slots, sub, sv, lim, out_be, cfo_be, frame, admitted)
        out_bc, cfo_bc = _fresh_state()
        val_bc = compiled_both(conf, slots, sub, sv, lim, out_bc, cfo_bc, frame, admitted)
        assert torch.equal(val_bc, val_be) and torch.equal(out_bc, out_be) and torch.equal(cfo_bc, cfo_be)
        assert torch.equal(cfo_bc, cfo_e_clr)
