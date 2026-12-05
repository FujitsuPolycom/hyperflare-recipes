# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU parity, torch.compile(fullgraph=True), and CUDA-graph tests for fused Q/KV norm, RoPE, and SWA cache write."""

from __future__ import annotations

import os
import struct

import pytest
import torch

from b12x.attention import compressed_sparse_mla as csm_mla
from b12x.attention.compressed_sparse_mla import cache_writer as csm_cw
from b12x.preparation import PreparationSession, PreparedCall
from hyperflare_recipes.components.fused_norm_rope_kv import (
    fused_q_kv_norm_rope_swa_write,
)
from hyperflare_recipes.recipes.deepseek41.attention import _q_kv_norm_rope

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 on assigned CUDA GPU",
)


def _reference_q_kv_swa_write(
    proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    angles: torch.Tensor,
    cache_r: torch.Tensor,
    slots: torch.Tensor,
    *,
    eps: float,
    page_size: int,
    name: str,
) -> torch.Tensor:
    q_r, kv_r = _q_kv_norm_rope(proj, qw, kw, angles, eps)
    slot_dtype = "int32" if slots.dtype == torch.int32 else "int64"
    cw_plan = csm_cw.plan(
        csm_cw.CacheWriterQuery(
            max_rows=int(proj.shape[0]),
            page_size=page_size,
            cache_kind="swa",
            cache_format="deepseek_v41",
            slot_dtype=slot_dtype,
        ),
        device=proj.device,
    )
    with PreparationSession(
        device=proj.device, autotune=False, compile_workers=1
    ) as sess:
        sess.prepare(
            (
                cw_plan.request(
                    name=name,
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(kv_r, cache_r, slots)
                    ),
                ),
            )
        )
        csm_mla.write_cache(kv_r, cache_r, slots, plan=cw_plan)
    return q_r


@pytest.mark.parametrize("rows", [1, 3, 7, 16, 64, 512])
def test_fused_q_kv_norm_rope_swa_write_bit_exact(rows: int):
    torch.manual_seed(400 + rows)
    device = torch.device("cuda:0")
    page_size, num_pages = 128, 8
    slot_capacity = num_pages * page_size
    proj = (
        torch.randn(rows, 1792, device=device, dtype=torch.bfloat16) * 1.2
    ).contiguous()
    qw = (
        torch.randn(1280, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    ).contiguous()
    kw = (
        torch.randn(512, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    ).contiguous()
    theta = torch.randn(rows, 32, device=device, dtype=torch.float32)
    angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()
    slots = torch.arange(rows, device=device, dtype=torch.int64) % slot_capacity
    if rows >= 3:
        slots[0] = slot_capacity - 1
        slots[1] = -1
        slots[2] = slot_capacity
    if rows >= 7:
        slots[3] = slot_capacity + 7

    cache_f = torch.full(
        (num_pages, page_size * 528), 0xA5, dtype=torch.uint8, device=device
    )
    q_f = fused_q_kv_norm_rope_swa_write(
        proj, qw, kw, angles, cache_f, slots, 1e-20, page_size=page_size
    )

    cache_r = torch.full(
        (num_pages, page_size * 528), 0xA5, dtype=torch.uint8, device=device
    )
    q_r = _reference_q_kv_swa_write(
        proj,
        qw,
        kw,
        angles,
        cache_r,
        slots,
        eps=1e-20,
        page_size=page_size,
        name=f"swa_ref_{rows}",
    )

    assert torch.equal(q_f, q_r)
    assert torch.equal(cache_f, cache_r)


def test_fused_q_kv_norm_rope_swa_write_zero_rows():
    device = torch.device("cuda:0")
    page_size, num_pages = 128, 2
    proj = torch.empty((0, 1792), device=device, dtype=torch.bfloat16)
    qw = torch.ones(1280, device=device, dtype=torch.bfloat16)
    kw = torch.ones(512, device=device, dtype=torch.bfloat16)
    angles = torch.empty((0, 64), device=device, dtype=torch.float32)
    slots = torch.empty((0,), device=device, dtype=torch.int64)
    cache = torch.full(
        (num_pages, page_size * 528), 0xA5, dtype=torch.uint8, device=device
    )
    q_out = fused_q_kv_norm_rope_swa_write(
        proj, qw, kw, angles, cache, slots, 1e-20, page_size=page_size
    )
    assert q_out.shape == (0, 1280)
    assert q_out.dtype == torch.bfloat16
    assert q_out.device == device
    assert torch.all(cache == 0xA5)


@pytest.mark.parametrize("slot_dtype", [torch.int64, torch.int32])
def test_fused_q_kv_norm_rope_swa_write_strided_cache_and_edge_rows(
    slot_dtype: torch.dtype,
):
    torch.manual_seed(450)
    device = torch.device("cuda:0")
    page_size, num_pages = 128, 4
    row_bytes = page_size * 528
    trailing_sentinel_bytes = 1024
    slot_capacity = num_pages * page_size
    rows = 6

    proj = torch.randn(rows, 1792, device=device, dtype=torch.bfloat16)
    # Row 0: all-zero row exercising eps=1e-20 and MIN_AMAX clamp.
    proj[0].zero_()
    # Row 1: unit RMS with exact power-of-2 amax/448 (mant == 0) and +/-448.0 boundary values.
    proj[1, :1280] = 1.0
    proj[1, 1280:] = 1.0
    proj[1, 1281] = -1.0
    # Row 2: large-magnitude values exercising high-exponent scaling and clamping.
    proj[2, :1280] = 64.0
    proj[2, 1280:] = 1.0
    proj[2, 1280 + 32] = 512.0
    proj[2, 1280 + 33] = -512.0
    proj[2, 1280 + 448] = 512.0
    proj[2, 1280 + 449] = -512.0
    proj = proj.contiguous()

    qw = torch.ones(1280, device=device, dtype=torch.bfloat16)
    kw = torch.full((512,), 1.75, device=device, dtype=torch.bfloat16)
    kw[0] = 448.0
    kw[1] = 448.0
    kw[32] = 64.0
    kw[33] = 64.0
    kw[448] = 64.0
    kw[449] = 64.0
    kw = kw.contiguous()

    # Verify float32(1.75) * float32(1/448) and float32(448.0) * float32(1/448) hit mant == 0.
    inv448 = struct.unpack("f", struct.pack("f", 1.0 / 448.0))[0]
    for amax in (1.75, 448.0):
        prod_bits = struct.unpack("I", struct.pack("f", amax * inv448))[0]
        assert (prod_bits & 0x007FFFFF) == 0

    theta = torch.randn(rows, 32, device=device, dtype=torch.float32)
    theta[1].zero_()
    angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()
    slots = torch.tensor(
        [0, slot_capacity - 1, 128, slot_capacity, -1, 255],
        device=device,
        dtype=slot_dtype,
    )

    backing_f = torch.full(
        (num_pages, row_bytes + trailing_sentinel_bytes),
        0xA5,
        dtype=torch.uint8,
        device=device,
    )
    cache_f = backing_f[:, :row_bytes]
    assert cache_f.stride(0) == row_bytes + trailing_sentinel_bytes
    assert cache_f.stride(1) == 1

    q_f = fused_q_kv_norm_rope_swa_write(
        proj, qw, kw, angles, cache_f, slots, 1e-20, page_size=page_size
    )

    backing_r = torch.full_like(backing_f, 0xA5)
    cache_r = backing_r[:, :row_bytes]
    q_r = _reference_q_kv_swa_write(
        proj,
        qw,
        kw,
        angles,
        cache_r,
        slots,
        eps=1e-20,
        page_size=page_size,
        name=f"swa_strided_{slot_dtype}",
    )

    assert torch.equal(q_f, q_r)
    assert torch.equal(cache_f, cache_r)
    assert torch.all(backing_f[:, row_bytes:] == 0xA5)
    # Boundary slot slot_capacity - 1 must have been written (no longer all 0xA5).
    last_slot_offset = (page_size - 1) * 528
    assert not torch.all(
        cache_f[num_pages - 1, last_slot_offset : last_slot_offset + 528] == 0xA5
    )


def test_fullgraph_compile_and_cuda_graph_replay():
    torch.manual_seed(500)
    device = torch.device("cuda:0")
    rows, page_size, num_pages = 7, 128, 4
    slot_capacity = num_pages * page_size
    proj = torch.randn(rows, 1792, device=device, dtype=torch.bfloat16).contiguous()
    qw = (
        torch.randn(1280, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    ).contiguous()
    kw = (
        torch.randn(512, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    ).contiguous()
    theta = torch.randn(rows, 32, device=device, dtype=torch.float32)
    ang = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()
    slots = torch.tensor(
        [0, 1, -1, 130, 255, slot_capacity - 1, slot_capacity],
        device=device,
        dtype=torch.int64,
    )
    kv_init = torch.full(
        (num_pages, page_size * 528), 0xA5, dtype=torch.uint8, device=device
    )

    def _run_fused(proj_, qw_, kw_, ang_, kv_, slots_):
        return fused_q_kv_norm_rope_swa_write(
            proj_, qw_, kw_, ang_, kv_, slots_, 1e-20, page_size=page_size
        )

    compiled = torch.compile(_run_fused, fullgraph=True)

    kv_c = kv_init.clone()
    compiled(proj, qw, kw, ang, kv_c, slots)

    kv_g = kv_init.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = compiled(proj, qw, kw, ang, kv_g, slots)

    replay_slots = (
        torch.tensor(
            [slot_capacity - 1, 5, 127, -1, slot_capacity, 256, 384],
            device=device,
            dtype=torch.int64,
        ),
        torch.tensor(
            [12, slot_capacity, 200, 300, -1, 0, slot_capacity - 1],
            device=device,
            dtype=torch.int64,
        ),
    )
    try:
        for next_slots in replay_slots:
            proj.copy_(torch.randn_like(proj))
            next_theta = torch.randn(rows, 32, device=device, dtype=torch.float32)
            ang.copy_(
                torch.cat(
                    [torch.cos(next_theta), torch.sin(next_theta)], dim=-1
                ).contiguous()
            )
            slots.copy_(next_slots)
            kv_g.fill_(0xA5)
            g_out.fill_(float("nan"))
            torch.cuda.synchronize()

            before_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
            g.replay()
            torch.cuda.synchronize()
            after_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
            assert after_alloc == before_alloc

            kv_e = torch.full_like(kv_g, 0xA5)
            e_out = _run_fused(proj, qw, kw, ang, kv_e, slots)
            assert torch.equal(e_out.view(torch.uint8), g_out.view(torch.uint8))
            assert torch.equal(kv_e, kv_g)
    finally:
        g.reset()


@torch.no_grad()
def test_prepared_attention_decode_fused_swa_aot_and_cuda_graph_parity():
    from b12x.gemm import wo_projection
    from b12x.gemm.blockscaled import pack_weight
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
    from hyperflare_recipes.recipes.deepseek41 import config as ds_config
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
    from tests.recipes.test_deepseek41_packed_verification_cuda import Forward

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    cfg = ds_config.ModelConfig(
        {
            **ds_config.TEXT_GEOMETRY,
            **ds_config.QUALIFIED_ENCODER_SCHEDULE,
            "rms_norm_eps": 1e-20,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40.0,
            },
        },
        {},
    )
    gen = torch.Generator(device=device).manual_seed(20261205)

    def _pack_mxfp8(rows: int, cols: int):
        vals = (
            torch.randn(
                (rows, cols), dtype=torch.bfloat16, device=device, generator=gen
            )
            * 0.02
        ).to(torch.float8_e4m3fn)
        scales = torch.full((rows, cols // 32), 127, dtype=torch.uint8, device=device)
        return pack_weight(vals, scales, recipe="mxfp8")

    woa_vals = (
        torch.randn((2048, 4096), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.02
    ).to(torch.float8_e4m3fn)
    woa_s = torch.full((64, 128), 127, dtype=torch.uint8, device=device).view(
        torch.float8_e8m0fnu
    )
    wob_vals = (
        torch.randn((5120, 2048), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.02
    ).to(torch.float8_e4m3fn)
    wob_s = torch.full((160, 64), 127, dtype=torch.uint8, device=device).view(
        torch.float8_e8m0fnu
    )
    weights = {
        "qkv_a": _pack_mxfp8(1792, 5120),
        "q_b": _pack_mxfp8(8192, 1280),
        "output": wo_projection.pack_weights(
            woa_vals,
            woa_s,
            wob_vals,
            wob_s,
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
            block_size=(32, 32),
        ),
        "q_norm": torch.ones(1280, dtype=torch.bfloat16, device=device),
        "kv_norm": torch.ones(512, dtype=torch.bfloat16, device=device),
        "sink": torch.linspace(-1.5, 1.5, 16, dtype=torch.float32, device=device),
    }

    tokens = 1
    pool = ContinuationPool.allocate(cfg, 2, 3, device, dspark=False)
    metadata = Metadata.allocate(tokens, 1, 1, device, max_query_tokens=1)
    scratch = ds_attention.AttentionScratch.allocate(tokens, 4, device)
    source = torch.randn((tokens, 5120), dtype=torch.bfloat16, device=device) * 0.1
    starts = torch.tensor([125], dtype=torch.int64, device=device)
    counts = torch.tensor([1], dtype=torch.int32, device=device)
    states = torch.tensor([1], dtype=torch.int64, device=device)
    pages = torch.ones((1, 1), dtype=torch.int32, device=device)
    inputs = torch.zeros((1, 1), dtype=torch.int64, device=device)
    live = torch.tensor([1], dtype=torch.int32, device=device)
    metadata.set(starts, counts, states, pages, inputs, live)

    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint="ds41-synthetic-decode-swa",
        workload_schema="decode-swa-fusion",
        numerical_policy="checkpoint",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        attention = ds_attention.PreparedAttention(
            0,
            weights,
            source,
            scratch,
            metadata,
            pool,
            ds_attention.Rotary(cfg, device),
            mode="decode",
            world=4,
            session=session,
            name="attention",
            workspace=arena,
        )
        assert attention.fused_qkv_norm_rope is True
        assert attention.concurrent_query is None
        session.tune(show_progress=False)

        forward = Forward(attention, None, source, metadata, scratch)
        compiled = aot_forward(forward)
        compiled(forward)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled(forward)

        try:
            source.normal_(std=0.1)
            pool.clear_for_preparation()
            saved = pool.backing.clone()

            # Baseline unfused eager run on the same prepared attention (identity window_gather forces unfused path).
            selected = torch.full_like(scratch.selected, -1)
            attention.window_gather = lambda values: values
            try:
                ref_out, _, _, ref_obs = attention._run(
                    source, metadata, (selected, None, None)
                )
                assert ref_obs["window_values"] is not None
                ref_query = ref_obs["query"].clone()
                ref_attended = ref_obs["attended"].clone()
                ref_output = ref_out.clone()
                ref_backing = pool.backing.clone()
            finally:
                attention.window_gather = None

            # Eager fused run confirms observations["window_values"] is None.
            pool.backing.copy_(saved)
            _, _, _, fused_obs = attention._run(
                source, metadata, (selected, None, None)
            )
            assert fused_obs["window_values"] is None

            # Captured AOT + CUDAGraph replay matches unfused baseline bit-for-bit with zero allocations.
            for _ in range(2):
                pool.backing.copy_(saved)
                scratch.query.fill_(float("nan"))
                scratch.attended.fill_(float("nan"))
                scratch.output.fill_(float("nan"))
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                after = torch.cuda.memory_stats()["allocation.all.allocated"]
                assert after == before
                assert torch.equal(scratch.query, ref_query)
                assert torch.equal(scratch.attended, ref_attended)
                assert torch.equal(scratch.output, ref_output)
                assert torch.equal(pool.backing, ref_backing)
        finally:
            graph.reset()
