# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA parity tests for Kimi K3.1 DSpark V <= 65,536 softmax gating."""

from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.recipes.kimi31.dspark import (
    FUSED_SOFTMAX_MAX_VOCAB,
    draft_step_softmax_gated,
)

MAX_VRAM_BYTES = int(1.50 * (1 << 30))


def _reference_softmax_top_p(
    logits: torch.Tensor, *, temperature: float, top_p: float
) -> tuple[torch.Tensor, torch.Tensor]:
    f = logits.to(dtype=torch.float32)
    bad = torch.isnan(f).any(dim=-1) | torch.isposinf(f).any(dim=-1) | torch.isneginf(f).all(dim=-1)
    safe = torch.where(bad.unsqueeze(-1), torch.zeros_like(f), f)
    scaled = torch.where(torch.isneginf(safe), safe, safe / float(temperature))
    probs = torch.softmax(scaled, dim=-1)
    if float(top_p) < 1.0:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cdf = torch.cumsum(sp, dim=-1)
        remove = (cdf - sp) >= float(top_p)
        remove[..., 0] = False
        filt = torch.where(remove, torch.zeros_like(sp), sp)
        filt = filt / filt.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        out = torch.zeros_like(probs)
        out.scatter_(-1, si, filt)
        return out, bad
    return probs, bad


def test_draft_step_softmax_gated_validation_errors() -> None:
    logits = torch.randn((2, 64), dtype=torch.bfloat16)

    for bad_temp in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            draft_step_softmax_gated(logits, temperature=bad_temp, top_p=1.0)

    for bad_top_p in (0.0, -0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="top_p"):
            draft_step_softmax_gated(logits, temperature=0.6, top_p=bad_top_p)

    with pytest.raises(ValueError, match="fused_softmax_max_vocab"):
        draft_step_softmax_gated(logits, temperature=0.6, top_p=1.0, fused_softmax_max_vocab=0)

    for bad_shape in (torch.randn((64,)), torch.empty((0, 64)), torch.empty((2, 0))):
        with pytest.raises(ValueError, match="non-empty 2D"):
            draft_step_softmax_gated(bad_shape, temperature=0.6, top_p=1.0)


@pytest.mark.parametrize(
    ("vocab", "expected_tag"),
    [
        (32768, "shortlist_v_le_65536"),
        (FUSED_SOFTMAX_MAX_VOCAB, "shortlist_v_le_65536"),
        (163840, "large_vocab_gt_65536"),
    ],
)
@pytest.mark.parametrize(
    ("temperature", "top_p"),
    [(0.6, 1.0), (1.0, 0.95)],
    ids=["T0.6_top_p1.0", "T1.0_top_p0.95"],
)
def test_draft_step_softmax_gated_cpu_fallback_and_bad_rows(
    vocab: int, expected_tag: str, temperature: float, top_p: float
) -> None:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1234 + vocab)
    logits = torch.randn((5, vocab), generator=gen, dtype=torch.bfloat16) * 1.5
    logits[0, -64:] = -float("inf")  # valid masked tail
    logits[1, 17] = float("nan")
    logits[2, vocab - 1] = float("inf")
    logits[3, :] = -float("inf")

    probs, bad, tag = draft_step_softmax_gated(logits, temperature=temperature, top_p=top_p)
    ref_probs, ref_bad = _reference_softmax_top_p(logits, temperature=temperature, top_p=top_p)

    assert tag == expected_tag
    assert torch.equal(bad, ref_bad)
    assert bad.tolist() == [False, True, True, True, False]
    assert torch.equal(probs, ref_probs)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(5, dtype=torch.float32), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize(
    ("vocab", "expected_tag"),
    [
        (32768, "shortlist_v_le_65536"),
        (FUSED_SOFTMAX_MAX_VOCAB, "shortlist_v_le_65536"),
        (163840, "large_vocab_gt_65536"),
    ],
)
@pytest.mark.parametrize(
    ("temperature", "top_p"),
    [(0.6, 1.0), (1.0, 0.95)],
    ids=["T0.6_top_p1.0", "T1.0_top_p0.95"],
)
def test_draft_step_softmax_gated_cuda_parity_and_bad_rows(
    vocab: int, expected_tag: str, temperature: float, top_p: float
) -> None:
    torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cuda")
    gen.manual_seed(2026 + vocab)
    logits = torch.randn((5, vocab), generator=gen, device="cuda", dtype=torch.bfloat16) * 2.0
    logits[0, -64:] = -float("inf")  # valid masked tail
    logits[1, 7] = float("nan")
    logits[2, vocab - 3] = float("inf")
    logits[3, :] = -float("inf")

    probs, bad, tag = draft_step_softmax_gated(logits, temperature=temperature, top_p=top_p)
    ref_probs, ref_bad = _reference_softmax_top_p(logits, temperature=temperature, top_p=top_p)

    assert tag == expected_tag
    assert torch.equal(bad, ref_bad)
    assert bad.cpu().tolist() == [False, True, True, True, False]
    max_err = float(torch.max(torch.abs(probs - ref_probs)).item())
    assert max_err == 0.0, f"vocab={vocab} max_abs_err={max_err:.3e} != 0.0"
    assert torch.isfinite(probs).all()
    assert torch.cuda.max_memory_allocated() <= MAX_VRAM_BYTES


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize(
    ("vocab", "expected_tag"),
    [(32768, "shortlist_v_le_65536"), (163840, "large_vocab_gt_65536")],
)
def test_draft_step_softmax_gated_cudagraph_zero_alloc_replay(
    vocab: int, expected_tag: str
) -> None:
    torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cuda")
    gen.manual_seed(777 + vocab)
    logits_buf = torch.randn((4, vocab), generator=gen, device="cuda", dtype=torch.bfloat16)
    logits_buf[0, -32:] = -float("inf")

    # Warm up Triton compilation and allocator outside capture.
    p_warm, bad_warm, tag_warm = draft_step_softmax_gated(logits_buf, temperature=1.0, top_p=0.95)
    assert tag_warm == expected_tag
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        p_out, bad_out, _ = draft_step_softmax_gated(logits_buf, temperature=1.0, top_p=0.95)
    torch.cuda.synchronize()

    mem_before = torch.cuda.memory_allocated()
    for step in range(20):
        logits_buf.copy_(
            torch.randn((4, vocab), generator=gen, device="cuda", dtype=torch.bfloat16) * (1.0 + 0.01 * step)
        )
        logits_buf[1, 5] = float("nan")
        graph.replay()
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated()

    assert mem_after - mem_before == 0, f"CUDAGraph replay allocated +{mem_after - mem_before} B"
    ref_p, ref_bad = _reference_softmax_top_p(logits_buf, temperature=1.0, top_p=0.95)
    assert torch.equal(bad_out, ref_bad)
    assert float(torch.max(torch.abs(p_out - ref_p)).item()) == 0.0
    assert torch.cuda.max_memory_allocated() <= MAX_VRAM_BYTES
    del p_warm, bad_warm
