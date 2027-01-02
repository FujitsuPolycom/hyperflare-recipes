# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU policy and CUDA parity tests for Markov scoring tile selection and deferred proposal normalization."""

import os

import pytest
import torch
import triton

from hyperflare_recipes.components.markov_sampling import fp8_markov_head
from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN
from hyperflare_recipes.components import vocabulary_sampling
from hyperflare_recipes.components.vocabulary_sampling import (
    PreparedVocabularySoftmax,
    SUMMARY_WORDS,
    _finish_distribution,
    _normalize_proposal_steps,
    _resolve_proposal_step,
    _score_tiles_markov_batched,
    _softmax_records,
)
from ignition.components.sampling import DeviceRequestState, RUNNING
from ignition.preparation.aot import aot_forward

_CUDA_ONLY = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


class _DeferredVsStepFwd:
    def __init__(
        self,
        op,
        logits,
        pending,
        seeds,
        offsets,
        limits,
        probs,
        valid,
        tokens,
        masses,
        conf,
    ):
        self.op = op
        self.logits, self.pending, self.seeds, self.offsets, self.limits = (
            logits,
            pending,
            seeds,
            offsets,
            limits,
        )
        self.probs, self.valid, self.tokens, self.masses, self.conf = (
            probs,
            valid,
            tokens,
            masses,
            conf,
        )

    def __call__(self):
        self.op.run(
            self.logits,
            self.tokens,
            pending=self.pending,
            seeds=self.seeds,
            offsets=self.offsets,
            probabilities=self.probs,
            valid=self.valid,
            tokens=self.tokens,
            tile_masses=self.masses,
            token_limits=self.limits,
            confidence=self.conf,
        )


def _poison_scratch(scratch):
    """Fill both floating-point and integer scratch buffers with sentinel values."""
    for tensor in scratch.values():
        if tensor.is_floating_point():
            tensor.fill_(float("nan"))
        else:
            tensor.fill_(-1)


@pytest.mark.parametrize("sm_count", [48, 170])
@pytest.mark.parametrize(
    "local,batch,fp8,rank,expect_batched,expect_compact,expect_block,expect_rows,expect_chunk_hi_sm",
    [
        # Sharded TP4 geometry (local <= 65536): compact 128-token tiles; CHUNK=128 only on sm_count >= 64.
        (32320, 1, True, 256, False, False, 256, 1, 64),
        (32320, 2, True, 256, True, True, 128, 2, 128),
        (32320, 4, True, 256, True, True, 128, 4, 128),
        (32320, 8, True, 256, True, True, 128, 4, 128),
        (32320, 16, True, 256, True, True, 128, 4, 64),
        (32320, 8, True, 64, True, True, 128, 4, 64),
        (32320, 8, False, 256, True, True, 128, 4, 64),
        # Exact shard-size gate boundary (65536 vs 65537) for FP8 and BF16.
        (65536, 8, True, 256, True, True, 128, 4, 128),
        (65536, 8, False, 256, True, True, 128, 4, 64),
        (65537, 8, True, 256, True, False, 256, 8, 64),
        (65537, 8, False, 256, True, True, 128, 8, 64),
        # Full-vocabulary TP1 geometry (local > 65536): FP8 keeps 256-token tiles with up to 8 rows/CTA.
        (129280, 1, True, 256, False, False, 256, 1, 64),
        (129280, 2, True, 256, True, False, 256, 2, 64),
        (129280, 4, True, 256, True, False, 256, 4, 64),
        (129280, 8, True, 256, True, False, 256, 8, 64),
        (129280, 16, True, 256, True, False, 256, 8, 64),
        # Full-vocabulary BF16 keeps compact 128-token tiles with up to 8 rows/CTA (no DRAM double-read at B=8).
        (129280, 1, False, 256, True, True, 128, 1, 64),
        (129280, 8, False, 256, True, True, 128, 8, 64),
        (129280, 16, False, 256, True, True, 128, 8, 64),
    ],
)
def test_markov_tile_policy_shard_size_gate(
    monkeypatch,
    sm_count,
    local,
    batch,
    fp8,
    rank,
    expect_batched,
    expect_compact,
    expect_block,
    expect_rows,
    expect_chunk_hi_sm,
):
    """PreparedVocabularySoftmax gates compact FP8 tiles on shard size, rows/CTA on local > 65536, and CHUNK=128 on sm_count >= 64."""
    device = torch.device("cpu")
    assert vocabulary_sampling._device_sm_count(device) == 0
    monkeypatch.setattr(
        vocabulary_sampling, "_device_sm_count", lambda _dev, n=sm_count: n
    )
    expect_chunk = expect_chunk_hi_sm if sm_count >= 64 else 64
    width = 2
    state = DeviceRequestState.allocate(
        device, vocab_size=local, capacity=max(4, batch)
    )
    slots = torch.arange(batch, dtype=torch.int32)
    epochs = torch.zeros(batch, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    logits = torch.empty((batch, width, local), dtype=torch.bfloat16)
    probs = torch.empty((batch, width, local), dtype=torch.float32)
    valid = torch.empty((batch, width), dtype=torch.bool)
    tokens = torch.zeros((batch, width), dtype=torch.int64)
    emb = torch.empty((local, rank), dtype=torch.bfloat16)
    head_bf16 = torch.zeros((local, rank), dtype=torch.bfloat16)
    head = fp8_markov_head(head_bf16) if fp8 else head_bf16
    pending = torch.zeros(batch, dtype=torch.int64)
    seeds = torch.zeros(batch, dtype=torch.int64)
    offsets = torch.zeros(batch, dtype=torch.int64)

    op = PreparedVocabularySoftmax(
        logits,
        probs,
        valid,
        state,
        slots,
        epochs,
        live,
        tokens,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="markov.policy",
        embedding=emb,
        head=head,
        pending=pending,
        seeds=seeds,
        offsets=offsets,
        tokens=tokens,
        active_steps=width,
    )
    expected_blocks = triton.cdiv(local, expect_block)
    assert op.use_batched_markov is expect_batched
    assert op.compact_markov_tile is expect_compact
    assert op.score_block == expect_block
    assert op.score_blocks == expected_blocks
    assert op.markov_rows_per_cta == expect_rows
    assert op.markov_chunk == expect_chunk
    assert op.deferred_normalize is True
    assert op.scratch["partials"].shape == (batch, 6, expected_blocks)


@_CUDA_ONLY
@pytest.mark.parametrize(
    "batch,width,active_steps,rank,fp8",
    [
        (1, 7, 7, 256, True),
        (1, 7, 7, 256, False),
        (2, 7, 7, 256, True),
        (4, 7, 4, 256, True),
        (8, 7, 7, 256, True),
        (16, 7, 7, 256, True),
        (16, 7, 7, 256, False),
        (16, 7, 5, 64, False),
    ],
)
@torch.no_grad()
def test_deferred_batched_markov_matches_per_step_0ulp_and_cudagraph(
    batch, width, active_steps, rank, fp8
):
    """Deferred batched proposal normalization matches per-step run_step bit-for-bit under AOT and CUDAGraph."""
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    vocab = 1024
    blocks = (vocab + 255) // 256
    cap = max(16, batch)
    gen = torch.Generator(device="cpu").manual_seed(
        5100 + batch * 31 + active_steps * 7 + int(fp8)
    )

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    state.status.fill_(0)
    state.status[:batch].fill_(RUNNING)
    state.generation.fill_(13)
    state.seed[:batch].copy_(torch.arange(batch, dtype=torch.int64) + 4100)
    state.parameters[:batch].copy_(torch.tensor([0.9, 1.0, 0.0, 1.0, 0.0, 0.0]))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 13, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)

    emb = (torch.randn((vocab, rank), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    head_bf16 = (torch.randn((vocab, rank), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    head = fp8_markov_head(head_bf16) if fp8 else head_bf16
    logits = (torch.randn((batch, width, vocab), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(
        device
    )
    seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 64, dtype=torch.int64, device=device)
    limits = torch.full((batch,), width + 1, dtype=torch.int32, device=device)

    p_buf = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    v_buf = torch.empty((batch, width), dtype=torch.bool, device=device)
    t_buf = torch.zeros((batch, width), dtype=torch.int64, device=device)
    m_buf = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    c_buf = torch.empty((batch, width), dtype=torch.float32, device=device)

    op = PreparedVocabularySoftmax(
        logits,
        p_buf,
        v_buf,
        state,
        slots,
        epochs,
        live,
        t_buf,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="markov.deferred",
        embedding=emb,
        head=head,
        pending=pending,
        seeds=seeds,
        offsets=offsets,
        tokens=t_buf,
        tile_masses=m_buf,
        token_limits=limits,
        confidence=c_buf,
        active_steps=active_steps,
    )
    expect_batched = batch >= 2 or not fp8
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    expect_chunk = (
        128
        if (
            expect_batched
            and fp8
            and batch <= 8
            and sm_count >= 64
            and rank >= 128
            and rank % 128 == 0
        )
        else 64
    )
    assert op.use_batched_markov is expect_batched
    assert op.compact_markov_tile is expect_batched
    assert op.score_block == (128 if expect_batched else 256)
    assert op.markov_chunk == expect_chunk
    assert op.deferred_normalize
    op.prepare()

    # Poison both FP scratch (NaN) and integer step_gates (-1) before bound __call__()
    # to prove every live output and step gate is cleanly overwritten.
    _poison_scratch(op.scratch)
    op()
    torch.cuda.synchronize()
    gates_after = op.scratch["step_gates"]
    assert gates_after[:active_steps, 0].tolist() == [1] * active_steps
    assert (gates_after[:, 1:] == -1).all()
    bound_p, bound_v, bound_t = p_buf.clone(), v_buf.clone(), t_buf.clone()
    bound_m, bound_c = m_buf.clone(), c_buf.clone()

    # Verify FP32 mathematical accuracy against float64 reference on active steps.
    prev = pending
    for step in range(active_steps):
        w = (
            head.values.double() * head.scale.double()[:, None]
            if fp8
            else head.double()
        )
        exact = (logits[:, step].double() + emb[prev].double() @ w.T) / 0.9
        torch.testing.assert_close(
            bound_p[:, step].double(), exact.softmax(-1), rtol=3e-6, atol=1e-9
        )
        prev = bound_t[:, step]

    op.functional(session=None)

    # Run functional AOT + CUDAGraph with varying dynamic limits and compare 0-ULP against per-step run_step().
    def_p = torch.empty_like(p_buf)
    def_v = torch.empty_like(v_buf)
    def_t = torch.empty_like(t_buf)
    def_m = torch.empty_like(m_buf)
    def_c = torch.empty_like(c_buf)

    fwd = _DeferredVsStepFwd(
        op, logits, pending, seeds, offsets, limits, def_p, def_v, def_t, def_m, def_c
    )
    compiled = aot_forward(fwd)
    compiled(fwd)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(fwd)
    try:
        schedules = [
            (batch, [1] * batch),
            (batch, [min(width + 1, 1 + (r % 5)) for r in range(batch)]),
            (
                max(1, batch - 1),
                [width + 1] * batch,
            ),  # includes inactive padded tail row with stale nonzero limit
            (batch, [width + 1] * batch),
        ]
        for live_n, sched in schedules:
            live.fill_(live_n)
            limits.copy_(torch.tensor(sched, dtype=torch.int32, device=device))

            # Per-step reference via run_step (uses _finish_distribution directly)
            ref_p = torch.full_like(p_buf, -77.0)
            ref_v = torch.ones_like(v_buf)
            ref_t = torch.full_like(t_buf, -9)
            ref_m = torch.full_like(m_buf, -55.0)
            ref_c = torch.full_like(c_buf, -33.0)
            gates = op.prepare_proposal_step_gates(
                limits, valid=ref_v, tokens=ref_t, confidence=ref_c
            )
            for s in range(active_steps):
                op.run_step(
                    s,
                    logits,
                    ref_t,
                    pending=pending,
                    seeds=seeds,
                    offsets=offsets,
                    probabilities=ref_p,
                    valid=ref_v,
                    tokens=ref_t,
                    tile_masses=ref_m,
                    token_limits=limits,
                    confidence=ref_c,
                    step_gates=gates,
                )

            def_p.fill_(-77.0)
            def_v.fill_(True)
            def_t.fill_(-9)
            def_m.fill_(-55.0)
            def_c.fill_(-33.0)
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

            assert torch.equal(def_v, ref_v)
            assert torch.equal(def_t, ref_t)
            assert torch.equal(def_c.view(torch.int32), ref_c.view(torch.int32))
            assert torch.equal(def_m.view(torch.int32), ref_m.view(torch.int32))
            assert torch.equal(def_p.view(torch.int32), ref_p.view(torch.int32))

            if live_n == batch and all(x == width + 1 for x in sched):
                assert torch.equal(def_v[:, :active_steps], bound_v[:, :active_steps])
                assert torch.equal(def_t[:, :active_steps], bound_t[:, :active_steps])
                assert torch.equal(
                    def_p[:, :active_steps].view(torch.int32),
                    bound_p[:, :active_steps].view(torch.int32),
                )
                assert torch.equal(
                    def_m[:, :active_steps].view(torch.int32),
                    bound_m[:, :active_steps].view(torch.int32),
                )
                assert torch.equal(
                    def_c[:, :active_steps].view(torch.int32),
                    bound_c[:, :active_steps].view(torch.int32),
                )
    finally:
        graph.reset()


@_CUDA_ONLY
@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize("gated", [True, False])
@torch.no_grad()
def test_deferred_batched_markov_tail_ungated_and_pathological_cuda(fp8, gated):
    """Non-multiple vocab tail, ungated mode, all--inf/NaN fallback, and poisoned step_gates match 0-ULP."""
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    vocab = 1000  # Not a multiple of 128 or 256.
    batch, width, active_steps, rank = 4, 7, 7, 128
    blocks = triton.cdiv(vocab, 256)
    gen = torch.Generator(device="cpu").manual_seed(6200 + int(fp8) * 13 + int(gated))

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=8)
    state.status.fill_(0)
    state.status[:batch].fill_(RUNNING)
    state.generation.fill_(19)
    state.seed[:batch].copy_(torch.arange(batch, dtype=torch.int64) + 5200)
    state.parameters[:batch].copy_(torch.tensor([0.9, 1.0, 0.0, 1.0, 0.0, 0.0]))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 19, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)

    emb = (torch.randn((vocab, rank), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    head_bf16 = (torch.randn((vocab, rank), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    head = fp8_markov_head(head_bf16) if fp8 else head_bf16
    logits = (torch.randn((batch, width, vocab), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    # Row 0: finite; Row 1: all -inf; Row 2: NaN; Row 3: mixed finite, -inf (step 3), NaN (step 4).
    logits[1].fill_(float("-inf"))
    logits[2].fill_(float("nan"))
    logits[3, 3].fill_(float("-inf"))
    logits[3, 4].fill_(float("nan"))

    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(
        device
    )
    seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 64, dtype=torch.int64, device=device)
    limits = (
        torch.full((batch,), width + 1, dtype=torch.int32, device=device)
        if gated
        else None
    )

    p_buf = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    v_buf = torch.empty((batch, width), dtype=torch.bool, device=device)
    t_buf = torch.zeros((batch, width), dtype=torch.int64, device=device)
    m_buf = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    c_buf = torch.empty((batch, width), dtype=torch.float32, device=device)

    op = PreparedVocabularySoftmax(
        logits,
        p_buf,
        v_buf,
        state,
        slots,
        epochs,
        live,
        t_buf,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="markov.tail.edge",
        embedding=emb,
        head=head,
        pending=pending,
        seeds=seeds,
        offsets=offsets,
        tokens=t_buf,
        tile_masses=m_buf,
        token_limits=limits,
        confidence=c_buf,
        active_steps=active_steps,
    )
    assert op.step_gated is gated
    assert op.compact_markov_tile is True
    assert op.score_block == 128
    assert op.deferred_normalize is True
    op.prepare()

    # Poison both FP scratch (NaN) and integer step_gates (-1 when gated) before bound op().
    _poison_scratch(op.scratch)
    op()
    torch.cuda.synchronize()
    if gated:
        gates_after = op.scratch["step_gates"]
        assert gates_after[:active_steps, 0].tolist() == [1] * active_steps
        assert (gates_after[:, 1:] == -1).all()

    # Verify one-hot token-0 fallback on all--inf / NaN rows and steps.
    for r, bad_steps in (
        (1, range(active_steps)),
        (2, range(active_steps)),
        (3, (3, 4)),
    ):
        for s in bad_steps:
            assert not bool(v_buf[r, s].item())
            assert int(t_buf[r, s].item()) == 0
            assert float(c_buf[r, s].item()) == 0.0
            assert float(p_buf[r, s, 0].item()) == 1.0
            assert (p_buf[r, s, 1:] == 0.0).all()
            assert float(m_buf[r, s, 0].item()) == 1.0
            assert (m_buf[r, s, 1:] == 0.0).all()
    assert bool(v_buf[0].all().item())
    assert bool(v_buf[3, 0].item()) and bool(v_buf[3, 5].item())

    # When gated, also capture bound op() outputs on partially and fully gated-off
    # schedules after explicit integer (-1) step_gates and floating-point (NaN) scratch poisoning.
    bound_gated_results = []
    if gated:
        for gated_sched, expect_gates in (
            ([0, 3, 0, 6], [1, 1, 1, 1, 1, 0, 0]),
            ([1, 1, 1, 1], [0] * active_steps),
        ):
            limits.copy_(torch.tensor(gated_sched, dtype=torch.int32, device=device))
            p_buf.fill_(-77.0)
            v_buf.fill_(True)
            t_buf.fill_(-9)
            m_buf.fill_(-55.0)
            c_buf.fill_(-33.0)
            _poison_scratch(op.scratch)
            op()
            torch.cuda.synchronize()
            gates_after = op.scratch["step_gates"]
            assert gates_after[:active_steps, 0].tolist() == expect_gates
            assert (gates_after[:, 1:] == -1).all()
            bound_gated_results.append(
                (
                    gated_sched,
                    p_buf.clone(),
                    v_buf.clone(),
                    t_buf.clone(),
                    m_buf.clone(),
                    c_buf.clone(),
                )
            )
        limits.fill_(width + 1)

    op.functional(session=None)

    for gated_sched, bp, bv, bt, bm, bc in bound_gated_results:
        limits.copy_(torch.tensor(gated_sched, dtype=torch.int32, device=device))
        ref_p = torch.full_like(p_buf, -77.0)
        ref_v = torch.ones_like(v_buf)
        ref_t = torch.full_like(t_buf, -9)
        ref_m = torch.full_like(m_buf, -55.0)
        ref_c = torch.full_like(c_buf, -33.0)
        ref_gates = op.prepare_proposal_step_gates(
            limits, valid=ref_v, tokens=ref_t, confidence=ref_c
        )
        for s in range(active_steps):
            op.run_step(
                s,
                logits,
                ref_t,
                pending=pending,
                seeds=seeds,
                offsets=offsets,
                probabilities=ref_p,
                valid=ref_v,
                tokens=ref_t,
                tile_masses=ref_m,
                token_limits=limits,
                confidence=ref_c,
                step_gates=ref_gates,
            )
        torch.cuda.synchronize()
        assert torch.equal(bv, ref_v)
        assert torch.equal(bt, ref_t)
        assert torch.equal(bc.view(torch.int32), ref_c.view(torch.int32))
        assert torch.equal(bm.view(torch.int32), ref_m.view(torch.int32))
        assert torch.equal(bp.view(torch.int32), ref_p.view(torch.int32))
    if gated:
        limits.fill_(width + 1)

    def_p = torch.empty_like(p_buf)
    def_v = torch.empty_like(v_buf)
    def_t = torch.empty_like(t_buf)
    def_m = torch.empty_like(m_buf)
    def_c = torch.empty_like(c_buf)

    fwd = _DeferredVsStepFwd(
        op, logits, pending, seeds, offsets, limits, def_p, def_v, def_t, def_m, def_c
    )
    compiled = aot_forward(fwd)
    compiled(fwd)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(fwd)
    try:
        schedules = (
            [(batch, [8, 8, 8, 8]), (batch, [4, 6, 2, 7]), (batch, [0, 3, 0, 6])]
            if gated
            else [(batch, None)]
        )
        for live_n, sched in schedules:
            live.fill_(live_n)
            if gated:
                limits.copy_(torch.tensor(sched, dtype=torch.int32, device=device))

            ref_p = torch.full_like(p_buf, -77.0)
            ref_v = torch.ones_like(v_buf)
            ref_t = torch.full_like(t_buf, -9)
            ref_m = torch.full_like(m_buf, -55.0)
            ref_c = torch.full_like(c_buf, -33.0)
            gates = (
                op.prepare_proposal_step_gates(
                    limits, valid=ref_v, tokens=ref_t, confidence=ref_c
                )
                if gated
                else None
            )
            for s in range(active_steps):
                op.run_step(
                    s,
                    logits,
                    ref_t,
                    pending=pending,
                    seeds=seeds,
                    offsets=offsets,
                    probabilities=ref_p,
                    valid=ref_v,
                    tokens=ref_t,
                    tile_masses=ref_m,
                    token_limits=limits,
                    confidence=ref_c,
                    step_gates=gates,
                )

            def_p.fill_(-77.0)
            def_v.fill_(True)
            def_t.fill_(-9)
            def_m.fill_(-55.0)
            def_c.fill_(-33.0)
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

            assert torch.equal(def_v, ref_v)
            assert torch.equal(def_t, ref_t)
            assert torch.equal(def_c.view(torch.int32), ref_c.view(torch.int32))
            assert torch.equal(def_m.view(torch.int32), ref_m.view(torch.int32))
            assert torch.equal(def_p.view(torch.int32), ref_p.view(torch.int32))
    finally:
        graph.reset()


@_CUDA_ONLY
@pytest.mark.parametrize(
    "vocab,local,start,world",
    [
        (550, 300, 300, 2),
        (1000, 300, 300, 4),
        (1000, 300, 900, 4),
    ],
)
@torch.no_grad()
def test_deferred_norm_nonzero_offset_shard_tail_cuda(vocab, local, start, world):
    """Non-zero VocabularyOffset and non-multiple shard tails match _finish_distribution 0-ULP on CUDA."""
    device = torch.device("cuda:0")
    batch, width, active_steps, rank = 4, 5, 5, 128
    score_block = 128
    score_blocks = triton.cdiv(local, score_block)
    tile_blocks = triton.cdiv(local, 256)
    gen = torch.Generator(device="cpu").manual_seed(7300 + vocab + start + world)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=8)
    state.status.fill_(0)
    state.status[:batch].fill_(RUNNING)
    state.generation.fill_(7)
    state.seed[:batch].copy_(torch.arange(batch, dtype=torch.int64) + 6300)
    state.parameters[:batch].copy_(torch.tensor([0.9, 1.0, 0.0, 1.0, 0.0, 0.0]))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 7, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)

    vocab_offset = torch.tensor([start], dtype=torch.int32, device=device)
    emb = (torch.randn((vocab, rank), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    head = fp8_markov_head(
        (torch.randn((local, rank), generator=gen) * 0.1).to(
            device=device, dtype=torch.bfloat16
        )
    )
    logits = (torch.randn((batch, width, local), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    # Row 1: all -inf; Row 2: NaN; verifies off-rank token-0 fallback produces zero local mass.
    logits[1].fill_(float("-inf"))
    logits[2].fill_(float("nan"))

    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(
        device
    )
    seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 32, dtype=torch.int64, device=device)
    limits = torch.tensor([6, 6, 6, 3], dtype=torch.int32, device=device)
    step_gates = torch.full((width, 4), -1, dtype=torch.int32, device=device)
    step_gates[:, 0] = 1

    # Shared scoring outputs per step into identical unnormalized probability buffers.
    def_p = torch.full((batch, width, local), -77.0, dtype=torch.float32, device=device)
    ref_p = torch.full_like(def_p, -77.0)
    def_v = torch.ones((batch, width), dtype=torch.bool, device=device)
    ref_v = torch.ones_like(def_v)
    def_t = torch.full((batch, width), -9, dtype=torch.int64, device=device)
    ref_t = torch.full_like(def_t, -9)
    def_m = torch.full(
        (batch, width, tile_blocks), -55.0, dtype=torch.float32, device=device
    )
    ref_m = torch.full_like(def_m, -55.0)
    def_c = torch.full((batch, width), -33.0, dtype=torch.float32, device=device)
    ref_c = torch.full_like(def_c, -33.0)

    partials = torch.full(
        (batch, 6, score_blocks), float("nan"), dtype=torch.float32, device=device
    )
    summary = torch.full(
        (batch, SUMMARY_WORDS), float("nan"), dtype=torch.float32, device=device
    )
    step_max = torch.full(
        (batch, active_steps), float("nan"), dtype=torch.float32, device=device
    )
    step_total = torch.full(
        (batch, active_steps), float("nan"), dtype=torch.float32, device=device
    )

    my_rank = start // local
    rank_pad = triton.next_power_of_2(world)

    for step in range(active_steps):
        gate = step_gates[step, :1]
        _score_tiles_markov_batched[(score_blocks, 1, 1)](
            vocab_offset,
            logits,
            def_p,
            partials,
            emb,
            head.values,
            head.scale,
            pending,
            def_t,
            state.histogram,
            slots,
            epochs,
            live,
            state.generation,
            state.status,
            state.parameters,
            state.top_k,
            state.grammar_mask,
            state.grammar_enabled,
            seeds,
            offsets,
            limits,
            gate,
            logits.stride(0),
            logits.stride(1),
            state.histogram.stride(0),
            state.grammar_mask.stride(0),
            LOCAL=local,
            VOCAB=vocab,
            WIDTH=width,
            DRAFTS=width,
            PREFIX=step,
            BLOCKS=score_blocks,
            CAPACITY=state.capacity,
            BATCH=batch,
            RUNNING=RUNNING,
            MARKOV=True,
            RANK=rank,
            FP8=True,
            SAMPLE=True,
            STEP=step,
            BLOCK=score_block,
            ROWS_PER_CTA=4,
            CHUNK=128,
            HAS_LIMITS=True,
            HAS_GATE=True,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _softmax_records[(batch, 1, 1)](
            partials,
            summary,
            gate,
            BLOCKS=score_blocks,
            PAD=triton.next_power_of_2(score_blocks),
            HAS_GATE=True,
            num_warps=4,
        )
        # Copy unnormalized scores for the reference _finish_distribution path.
        ref_p[:, step].copy_(def_p[:, step])

        # Build deterministic multi-rank gathered summaries with this rank at my_rank
        # and finite peer summaries on other ranks (all--inf/NaN rows remain invalid across ranks).
        gathered = torch.zeros(
            (batch, world * SUMMARY_WORDS), dtype=torch.float32, device=device
        )
        for r in range(world):
            base = r * SUMMARY_WORDS
            if r == my_rank:
                gathered[:, base : base + SUMMARY_WORDS] = summary
            else:
                gathered[:, base + 0] = -float("inf")
                gathered[:, base + 1] = 0.0
                gathered[:, base + 2] = -float("inf")
                gathered[:, base + 3] = 0.0
                gathered[:, base + 4] = 0.0
                gathered[:, base + 5] = 0.0
                # Give row 0 a finite peer rank contribution so cross-rank normalization is exercised.
                gathered[0, base + 0] = 0.25 * (r + 1)
                gathered[0, base + 1] = 2.0
                gathered[0, base + 2] = -10.0
                gathered[0, base + 3] = float(min(r * local, vocab - 1))
                gathered[0, base + 5] = 0.5

        _resolve_proposal_step[(batch, 1, 1)](
            gathered,
            def_v,
            def_t,
            def_c,
            step_max,
            step_total,
            limits,
            slots,
            epochs,
            live,
            state.generation,
            state.status,
            gate,
            WIDTH=width,
            ACTIVE_STEPS=active_steps,
            STEP=step,
            WORLD=world,
            CAPACITY=state.capacity,
            BATCH=batch,
            RUNNING=RUNNING,
            RANK_PAD=rank_pad,
            HAS_LIMITS=True,
            HAS_CONFIDENCE=True,
            HAS_GATE=True,
            num_warps=1,
            enable_fp_fusion=False,
        )
        _finish_distribution[(tile_blocks, batch, 1)](
            vocab_offset,
            ref_p,
            gathered,
            ref_v,
            ref_t,
            ref_m,
            ref_c,
            limits,
            slots,
            epochs,
            live,
            state.generation,
            state.status,
            state.parameters,
            None,
            None,
            gate,
            LOCAL=local,
            VOCAB=vocab,
            WIDTH=width,
            STEP=step,
            WORLD=world,
            CAPACITY=state.capacity,
            BATCH=batch,
            RUNNING=RUNNING,
            SAMPLE=True,
            BLOCK=256,
            BLOCKS=tile_blocks,
            RANK_PAD=rank_pad,
            HAS_MASSES=True,
            HAS_LIMITS=True,
            HAS_CONFIDENCE=True,
            HAS_INDICES=False,
            HAS_GATE=True,
            num_warps=4,
            enable_fp_fusion=False,
        )

    _normalize_proposal_steps[(tile_blocks, batch * active_steps, 1)](
        vocab_offset,
        def_p,
        step_max,
        step_total,
        def_v,
        def_m,
        limits,
        step_gates,
        LOCAL=local,
        WIDTH=width,
        ACTIVE_STEPS=active_steps,
        BLOCK=256,
        BLOCKS=tile_blocks,
        HAS_MASSES=True,
        HAS_LIMITS=True,
        HAS_GATE=True,
        num_warps=4,
        enable_fp_fusion=False,
    )
    torch.cuda.synchronize()

    # Exact 0-ULP parity between deferred batched normalization and per-step _finish_distribution.
    assert torch.equal(def_v, ref_v)
    assert torch.equal(def_t, ref_t)
    assert torch.equal(def_c.view(torch.int32), ref_c.view(torch.int32))
    assert torch.equal(def_m.view(torch.int32), ref_m.view(torch.int32))
    assert torch.equal(def_p.view(torch.int32), ref_p.view(torch.int32))

    # Since start > 0, global token 0 lives off-rank: all--inf / NaN rows must have 0.0 local prob & mass.
    for r in (1, 2):
        assert not bool(def_v[r].any().item())
        assert (def_t[r] == 0).all()
        assert (def_p[r] == 0.0).all()
        assert (def_m[r] == 0.0).all()
    # Out-of-vocab tail slots (start + idx >= vocab) must be 0.0 on active finite rows.
    valid_local = max(0, min(local, vocab - start))
    if valid_local < local:
        assert (def_p[0, :, valid_local:] == 0.0).all()


@_CUDA_ONLY
@torch.no_grad()
def test_deferred_batched_markov_large_shard_noncompact_fp8_cuda():
    """Large FP8 shards (local=65537, compact_markov_tile=False) keep BLOCK=256/CHUNK=64 and match run_step 0-ULP."""
    torch._dynamo.reset()
    device = torch.device("cuda:0")
    local, batch, width, active_steps, rank = 65537, 2, 2, 2, 128
    blocks = triton.cdiv(local, 256)
    gen = torch.Generator(device="cpu").manual_seed(8401)

    state = DeviceRequestState.allocate(device, vocab_size=local, capacity=4)
    state.status.fill_(0)
    state.status[:batch].fill_(RUNNING)
    state.generation.fill_(19)
    state.seed[:batch].copy_(torch.arange(batch, dtype=torch.int64) + 7400)
    state.parameters[:batch].copy_(torch.tensor([0.85, 1.0, 0.0, 1.0, 0.0, 0.0]))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 19, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)

    emb = (torch.randn((local, rank), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    head = fp8_markov_head(
        (torch.randn((local, rank), generator=gen) * 0.1).to(
            device=device, dtype=torch.bfloat16
        )
    )
    logits = (torch.randn((batch, width, local), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    pending = torch.randint(0, local, (batch,), generator=gen, dtype=torch.int64).to(
        device
    )
    seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 16, dtype=torch.int64, device=device)
    limits = torch.full((batch,), width + 1, dtype=torch.int32, device=device)

    p_buf = torch.empty((batch, width, local), dtype=torch.float32, device=device)
    v_buf = torch.empty((batch, width), dtype=torch.bool, device=device)
    t_buf = torch.zeros((batch, width), dtype=torch.int64, device=device)
    m_buf = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    c_buf = torch.empty((batch, width), dtype=torch.float32, device=device)

    op = PreparedVocabularySoftmax(
        logits,
        p_buf,
        v_buf,
        state,
        slots,
        epochs,
        live,
        t_buf,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="markov.noncompact.fp8",
        embedding=emb,
        head=head,
        pending=pending,
        seeds=seeds,
        offsets=offsets,
        tokens=t_buf,
        tile_masses=m_buf,
        token_limits=limits,
        confidence=c_buf,
        active_steps=active_steps,
    )
    assert op.use_batched_markov is True
    assert op.compact_markov_tile is False
    assert op.score_block == 256
    assert op.score_blocks == blocks
    assert op.markov_rows_per_cta == batch
    assert op.markov_chunk == 64
    assert op.deferred_normalize is True
    op.prepare()

    bound_results = []
    for sched, expect_gates in (([3, 3], [1, 1]), ([2, 1], [1, 0]), ([1, 1], [0, 0])):
        limits.copy_(torch.tensor(sched, dtype=torch.int32, device=device))
        p_buf.fill_(-77.0)
        v_buf.fill_(True)
        t_buf.fill_(-9)
        m_buf.fill_(-55.0)
        c_buf.fill_(-33.0)
        _poison_scratch(op.scratch)
        op()
        torch.cuda.synchronize()
        gates_after = op.scratch["step_gates"]
        assert gates_after[:active_steps, 0].tolist() == expect_gates
        assert (gates_after[:, 1:] == -1).all()
        bound_results.append(
            (
                sched,
                p_buf.clone(),
                v_buf.clone(),
                t_buf.clone(),
                m_buf.clone(),
                c_buf.clone(),
            )
        )

    op.functional(session=None)

    for sched, bp, bv, bt, bm, bc in bound_results:
        limits.copy_(torch.tensor(sched, dtype=torch.int32, device=device))
        ref_p = torch.full_like(p_buf, -77.0)
        ref_v = torch.ones_like(v_buf)
        ref_t = torch.full_like(t_buf, -9)
        ref_m = torch.full_like(m_buf, -55.0)
        ref_c = torch.full_like(c_buf, -33.0)
        ref_gates = op.prepare_proposal_step_gates(
            limits, valid=ref_v, tokens=ref_t, confidence=ref_c
        )
        for s in range(active_steps):
            op.run_step(
                s,
                logits,
                ref_t,
                pending=pending,
                seeds=seeds,
                offsets=offsets,
                probabilities=ref_p,
                valid=ref_v,
                tokens=ref_t,
                tile_masses=ref_m,
                token_limits=limits,
                confidence=ref_c,
                step_gates=ref_gates,
            )
        torch.cuda.synchronize()
        assert torch.equal(bv, ref_v)
        assert torch.equal(bt, ref_t)
        assert torch.equal(bc.view(torch.int32), ref_c.view(torch.int32))
        assert torch.equal(bp.view(torch.int32), ref_p.view(torch.int32))
        # On odd-stride local=65537, Triton may choose different vector layouts for
        # tl.sum(masked_prob, 0), causing <=2-ULP reduction-order rounding on TileMass
        # even while every normalized probability in bp is 0-ULP bit-identical.
        torch.testing.assert_close(bm, ref_m, rtol=1e-6, atol=1e-8)
        assert (
            int((bm.view(torch.int32) - ref_m.view(torch.int32)).abs().max().item())
            <= 4
        )
