# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, capture, and real-checkpoint tests for the Hy4-flash TP=1 recipe."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from hyperflare_recipes.recipes.hy4_flash.attention import (
    AttentionScratch,
    MLA_SCALE,
    PreparedSlidingAttention,
    PreparedSparseAttention,
    pack_glm_nsa_records,
)
from hyperflare_recipes.recipes.hy4_flash.config import (
    HIDDEN_SIZE,
    INDEX_HEAD_DIM,
    INDEX_HEADS,
    INDEX_KPOOL,
    KV_LORA_RANK,
    ModelConfig,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    Q_LORA_RANK,
    SPARSE_HEADS,
    SWA_HEADS,
    SWA_WINDOW,
    V_HEAD_DIM,
)
from hyperflare_recipes.recipes.hy4_flash.dfly import DFlyScratch, PreparedDFlyLayer
from tests.recipes._hy4_ihc_ref import ihc_post, ihc_pre
from hyperflare_recipes.recipes.hy4_flash.moe import MoEScratch, PreparedDenseMLP, PreparedLatentMoE
from hyperflare_recipes.recipes.hy4_flash.pool import ContinuationPool, PAGE_TOKENS
from hyperflare_recipes.recipes.hy4_flash.rotary import InterleavedMRoPE
from hyperflare_recipes.recipes.hy4_flash.vision import (
    VISION_HIDDEN,
    VISION_INTERMEDIATE,
    VISION_LAYERS,
    VISION_PIXEL_WIDTH,
    PreparedVision,
    VisionInputs,
    VisionScratch,
)
from hyperflare_recipes.recipes.hy4_flash.weights import Hy4WeightLoader

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required",
)

def _quant_snapshot() -> Path:
    raw = os.environ.get("FLARE_HY4_FLASH_SNAPSHOT")
    if not raw:
        pytest.skip("set FLARE_HY4_FLASH_SNAPSHOT to run real-checkpoint Hy4-flash CUDA tests")
    path = Path(raw)
    if not (path / "model.safetensors.index.json").is_file():
        pytest.skip(f"quantized Hy4-flash checkpoint not present at {path}")
    return path


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    denom = expected.float().norm().clamp_min(1e-12)
    return float((actual.float() - expected.float()).norm() / denom)


def _synthetic_config(tmp_path: Path) -> ModelConfig:
    engram_hvs = {
        str(lid): [[101, 103, 107, 109, 113, 127, 131, 137], [139, 149, 151, 157, 163, 167, 173, 179]]
        for lid in (2, 12, 22, 32)
    }
    layer_types = [
        "indexed_attention" if i < 2 or (i - 1) % 4 == 0 else "sliding_attention"
        for i in range(42)
    ]
    cfg = {
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [25, 29, 33, 37, 41],
        "dfly_target_index_layer": [25, 29, 33, 37, 41],
        "dfly_target_index_topk": 2048,
        "dfly_mask_token_id": 120009,
        "text_config": {
            "vocab_size": 120832,
            "hidden_size": HIDDEN_SIZE,
            "num_hidden_layers": 42,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "rms_norm_eps": 1e-5,
            "q_lora_rank": Q_LORA_RANK,
            "kv_lora_rank": KV_LORA_RANK,
            "qk_nope_head_dim": QK_NOPE_HEAD_DIM,
            "qk_rope_head_dim": QK_ROPE_HEAD_DIM,
            "v_head_dim": V_HEAD_DIM,
            "num_attention_heads": SPARSE_HEADS,
            "swa_num_attention_heads": SWA_HEADS,
            "sliding_window": SWA_WINDOW,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "routed_expert_hidden_size": 1536,
            "moe_intermediate_size": 1536,
            "intermediate_size": 13824,
            "routed_scaling_factor": 3.998,
            "norm_topk_prob": True,
            "swiglu_limit": 10.0,
            "eos_token_id": 120025,
            "pad_token_id": 120002,
            "engram_pad_id": 120002,
            "engram_seed": 0,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_layer_head_vocab_sizes": engram_hvs,
            "layer_types": layer_types,
            "rope_parameters": {
                "indexed_attention": {"rope_theta": 10000000.0, "mrope_section": [12, 10, 10]},
                "sliding_attention": {"rope_theta": 10000.0, "mrope_section": [12, 10, 10]},
            },
        },
        "vision_config": {
            "hidden_size": VISION_HIDDEN,
            "intermediate_size": VISION_INTERMEDIATE,
            "num_hidden_layers": VISION_LAYERS,
            "num_attention_heads": 16,
            "patch_size": 16,
            "num_channels": 3,
            "max_image_size": 2048,
            "spatial_merge_size": 2,
            "out_hidden_size": HIDDEN_SIZE,
            "layer_norm_eps": 1e-6,
            "rms_norm_eps": 1e-5,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return ModelConfig.load(tmp_path)


def _single_request_metadata(positions: list[int], *, start: int, state_row: int, pages: int, device: torch.device):
    tokens = len(positions)
    m = Metadata.allocate(tokens, 1, pages, device)
    pos_t = torch.tensor(positions, dtype=torch.int64, device=device)
    live_count = int((pos_t >= 0).sum().item())
    m.positions.copy_(pos_t)
    m.requests.zero_()
    m.starts.fill_(start)
    m.state_rows.fill_(state_row)
    m.lengths.fill_(live_count)
    m.query_start_loc[0] = 0
    m.query_start_loc[1] = live_count
    m.page_table[0].copy_(torch.arange(pages, dtype=torch.int32, device=device))
    m.token_page_table.copy_(m.page_table[0].unsqueeze(0).expand(tokens, -1))
    return m


def _random_attention_weights(heads: int, device: torch.device, seed: int) -> dict:
    gen = torch.Generator(device=device).manual_seed(seed)
    bf16 = lambda *s: (torch.randn(s, generator=gen, device=device, dtype=torch.float32) * 0.03).to(torch.bfloat16)
    return {
        "qkv_a": bf16(Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM, HIDDEN_SIZE),
        "q_b": bf16(heads * (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM), Q_LORA_RANK),
        "kv_b": bf16(heads * (QK_NOPE_HEAD_DIM + V_HEAD_DIM), KV_LORA_RANK),
        "gate": bf16(heads * V_HEAD_DIM, HIDDEN_SIZE),
        "o_proj": bf16(HIDDEN_SIZE, heads * V_HEAD_DIM),
        "q_norm": torch.ones(Q_LORA_RANK, dtype=torch.bfloat16, device=device),
        "kv_norm": torch.ones(KV_LORA_RANK, dtype=torch.bfloat16, device=device),
        "post_proj_norm": torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        "sink": torch.randn(heads, generator=gen, device=device, dtype=torch.float32) * 0.5,
    }


def _random_indexer_weights(device: torch.device, seed: int) -> dict:
    gen = torch.Generator(device=device).manual_seed(seed)
    bf16 = lambda *s: (torch.randn(s, generator=gen, device=device, dtype=torch.float32) * 0.04).to(torch.bfloat16)
    fp32 = lambda *s: torch.randn(s, generator=gen, device=device, dtype=torch.float32) * 0.04
    return {
        "query_projection": bf16(INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK),
        "head_weight_projection": bf16(INDEX_HEADS, HIDDEN_SIZE),
        "token_key_projection": bf16(INDEX_HEAD_DIM, HIDDEN_SIZE),
        "token_key_norm": torch.ones(INDEX_HEAD_DIM, dtype=torch.bfloat16, device=device),
        "key_value_projection": fp32(INDEX_HEAD_DIM, INDEX_HEAD_DIM),
        "key_gate_projection": fp32(INDEX_HEAD_DIM, INDEX_HEAD_DIM),
        "intra_group_ape": fp32(INDEX_KPOOL, INDEX_HEAD_DIM),
        "key_norm": torch.ones(INDEX_HEAD_DIM, dtype=torch.float32, device=device),
    }


def _dequantize_glm_nsa_records(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize 656-byte GLM_NSA records into FP32 NoPE ``[T, 512]`` and RoPE ``[T, 64]``."""
    tokens = packed.shape[0]
    nope_q = packed[:, :KV_LORA_RANK].contiguous().view(torch.float8_e4m3fn).float().view(tokens, 4, 128)
    scales = packed[:, KV_LORA_RANK : KV_LORA_RANK + 16].contiguous().view(torch.float32).view(tokens, 4, 1)
    rope = packed[:, KV_LORA_RANK + 16 :].contiguous().view(torch.bfloat16).float().view(tokens, QK_ROPE_HEAD_DIM)
    return (nope_q * scales).reshape(tokens, KV_LORA_RANK), rope


def _reference_mla_attention(
    x: torch.Tensor,
    weights: dict,
    rotary: InterleavedMRoPE,
    *,
    heads: int,
    indexed: bool,
    window: int | None,
    eps: float = 1e-5,
    quantize_glm_nsa: bool = False,
) -> torch.Tensor:
    tokens = x.shape[0]
    device = x.device
    rms = lambda t, w: (
        (t.float() * torch.rsqrt(t.float().square().mean(-1, keepdim=True) + eps)).to(t.dtype) * w
    )
    proj = F.linear(x, weights["qkv_a"])
    q_r = rms(proj[:, :Q_LORA_RANK], weights["q_norm"])
    kv_nope = rms(proj[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK], weights["kv_norm"])
    k_rope = proj[:, Q_LORA_RANK + KV_LORA_RANK :]

    q_raw = F.linear(q_r, weights["q_b"]).view(tokens, heads, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    q_nope, q_rope = q_raw.split((QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM), dim=-1)
    pos = torch.arange(tokens, dtype=torch.int64, device=device)
    cos, sin = rotary.cos_sin(pos, indexed=indexed, dtype=x.dtype)
    q_rope = rotary.apply(q_rope, cos, sin)
    k_rope = rotary.apply(k_rope, cos, sin)

    if quantize_glm_nsa:
        kv_nope_f, k_rope_f = _dequantize_glm_nsa_records(pack_glm_nsa_records(kv_nope, k_rope))
    else:
        kv_nope_f, k_rope_f = kv_nope.float(), k_rope.float()

    kv_b = weights["kv_b"].view(heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
    k_nope = torch.einsum("td,hnd->thn", kv_nope_f, kv_b[:, :QK_NOPE_HEAD_DIM].float())
    v = torch.einsum("td,hvd->thv", kv_nope_f, kv_b[:, QK_NOPE_HEAD_DIM:].float())
    q = torch.cat((q_nope.float(), q_rope.float()), dim=-1).transpose(0, 1)  # [H, T, 256]
    k = torch.cat((k_nope, k_rope_f[:, None, :].expand(-1, heads, -1)), dim=-1).transpose(0, 1)
    v = v.transpose(0, 1)  # [H, T, 256]

    scores = torch.matmul(q, k.transpose(-2, -1)) * MLA_SCALE
    dist = pos[:, None] - pos[None, :]
    valid = dist >= 0 if window is None else (dist >= 0) & (dist < window)
    scores = scores.masked_fill(~valid[None, :, :], float("-inf"))
    sink = weights["sink"].float()[:, None, None].expand(-1, tokens, 1)
    probs = F.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
    out = torch.matmul(probs, v).transpose(0, 1).reshape(tokens, -1).to(x.dtype)
    gate = F.linear(x, weights["gate"])
    gated = out * torch.sigmoid(gate)
    return rms(F.linear(gated, weights["o_proj"]), weights["post_proj_norm"])


def _reference_dfly_layer(
    hidden: torch.Tensor,
    hist_cache_records: torch.Tensor,
    dfly_w,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary: InterleavedMRoPE,
    *,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact FP32 reference for one DFly2 layer attending over dequantized target history + causal draft block."""
    w = hidden.shape[0]
    rms = lambda t, weight: (
        (t.float() * torch.rsqrt(t.float().square().mean(-1, keepdim=True) + eps)).to(t.dtype) * weight
    )
    a = dfly_w.attention
    normed = rms(hidden, dfly_w.input_norm)
    proj = F.linear(normed, a["qkv_a"])
    q_r = rms(proj[:, :Q_LORA_RANK], a["q_norm"])
    kv_nope = rms(proj[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK], a["kv_norm"])
    k_rope = rotary.apply(proj[:, Q_LORA_RANK + KV_LORA_RANK :], cos, sin)

    q_raw = F.linear(q_r, a["q_b"]).view(w, SPARSE_HEADS, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    q_nope, q_rope = q_raw.split((QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM), dim=-1)
    q_rope = rotary.apply(q_rope, cos, sin)
    kv_b = a["kv_b"].view(SPARSE_HEADS, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK).float()
    q_abs_nope = torch.einsum("thn,hnd->thd", q_nope.float(), kv_b[:, :QK_NOPE_HEAD_DIM])
    q_abs = torch.cat((q_abs_nope, q_rope.float()), dim=-1).transpose(0, 1)  # [H, W, 576]

    hist_nope, hist_rope = _dequantize_glm_nsa_records(hist_cache_records)
    k_all = torch.cat(
        (torch.cat((hist_nope, hist_rope), dim=-1), torch.cat((kv_nope.float(), k_rope.float()), dim=-1)),
        dim=0,
    )  # [H_len + W, 576]
    v_all = torch.cat((hist_nope, kv_nope.float()), dim=0)  # [H_len + W, 512]
    h_len = hist_nope.shape[0]

    scores = torch.matmul(q_abs, k_all.T.unsqueeze(0)) * MLA_SCALE  # [H, W, H_len + W]
    causal = torch.ones((w, h_len + w), dtype=torch.bool, device=hidden.device)
    causal[:, h_len:] = torch.tril(torch.ones((w, w), dtype=torch.bool, device=hidden.device))
    scores = scores.masked_fill(~causal[None, :, :], float("-inf"))
    sink = a["sink"].float()[:, None, None].expand(-1, w, 1)
    probs = F.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
    attended = torch.matmul(probs, v_all.unsqueeze(0))  # [H, W, 512]
    expanded = torch.einsum("htd,hvd->thv", attended, kv_b[:, QK_NOPE_HEAD_DIM:]).reshape(w, -1).to(hidden.dtype)
    gated = expanded * torch.sigmoid(F.linear(normed, a["gate"]))
    hidden = hidden + rms(F.linear(gated, a["o_proj"]), a["post_proj_norm"])
    m_in = rms(hidden, dfly_w.post_attn_norm)
    gate_up = F.linear(m_in, dfly_w.mlp.gate_up)
    g, u = gate_up.chunk(2, dim=-1)
    return hidden + F.linear((F.silu(g.float()) * u.float()).to(hidden.dtype), dfly_w.mlp.down)


@torch.no_grad()
def test_swa_512_ring_wrap_and_post_hoc_sink_cuda(tmp_path):
    """Verify SWA-512 ring wraparound, post-hoc sink scaling, Inductor compile, and graph capture."""
    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    weights = _random_attention_weights(SWA_HEADS, device, seed=101)

    total_tokens = 640  # Exceeds 512 so ring buffer wraps around 128 positions.
    chunk = 160
    torch.manual_seed(202)
    x_full = (torch.randn(total_tokens, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16)
    expected = _reference_mla_attention(x_full, weights, rotary, heads=SWA_HEADS, indexed=False, window=SWA_WINDOW)

    pool = ContinuationPool.allocate(cfg, 3, 4, device, dfly=False)
    scratch = AttentionScratch.allocate(chunk, 1, chunk, device)
    meta = _single_request_metadata(list(range(chunk)), start=0, state_row=1, pages=4, device=device)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device, checkpoint="hy4-swa-unit", workload_schema="swa-ring", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        attn = PreparedSlidingAttention(
            layer=2,
            weights=weights,
            source=x_full[:chunk],
            scratch=scratch,
            metadata=meta,
            pool=pool,
            rotary=rotary,
            mode="prefill",
            eps=1e-5,
            session=session,
            name="swa2",
            workspace=arena,
        )
        session.tune()

        # 1. Eager chunked prefill across ring wraparound (4 x 160 = 640 > 512).
        pool.clear_for_preparation()
        outputs = []
        for c in range(4):
            s = c * chunk
            m = _single_request_metadata(list(range(s, s + chunk)), start=s, state_row=1, pages=4, device=device)
            out, _, _ = attn(x_full[s : s + chunk], m)
            outputs.append(out.clone())
        eager_out = torch.cat(outputs, dim=0)
        assert _relative_error(eager_out, expected) < 0.015
        # Inactive rows 0 and 2 must remain untouched.
        ring = pool.window(2)
        assert not ring[0].any() and not ring[2].any()

        # 2. Captured CUDA graph + zeroed-scratch replay on the wrapped final chunk.
        pool.clear_for_preparation()
        for c in range(3):
            s = c * chunk
            m = _single_request_metadata(list(range(s, s + chunk)), start=s, state_row=1, pages=4, device=device)
            attn(x_full[s : s + chunk], m)
        saved_ring = ring.clone()

        static_x = x_full[3 * chunk : 4 * chunk].clone()
        static_m = _single_request_metadata(list(range(3 * chunk, 4 * chunk)), start=3 * chunk, state_row=1, pages=4, device=device)
        static_out = torch.empty_like(outputs[3])

        def step():
            o, _, _ = attn(static_x, static_m)
            static_out.copy_(o)

        compiled = compile_forward(step)
        ring.copy_(saved_ring)
        compiled()
        assert _relative_error(static_out, expected[3 * chunk : 4 * chunk]) < 0.015

        ring.copy_(saved_ring)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        # Zero all scratch buffers before graph replay to verify no stale state dependencies.
        for tensor in scratch.__dict__.values():
            if isinstance(tensor, torch.Tensor):
                tensor.zero_()
        ring.copy_(saved_ring)
        graph.replay()
        torch.cuda.synchronize(device)
        assert _relative_error(static_out, expected[3 * chunk : 4 * chunk]) < 0.015


@torch.no_grad()
def test_sparse_attention_c4_indexer_and_dfly_zero_target_mutation_cuda(tmp_path):
    """Verify 656B GLM_NSA sparse MLA, C4 indexer chunk boundaries, and DFly2 3-way LSE reuse."""
    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    attn_w = _random_attention_weights(SPARSE_HEADS, device, seed=303)
    idx_w = _random_indexer_weights(device, seed=404)
    dfly_w = type(
        "DFlyLayerW",
        (),
        {
            "attention": _random_attention_weights(SPARSE_HEADS, device, seed=505),
            "mlp": type(
                "MLPW",
                (),
                {
                    "gate_up": (torch.randn(2 * 1024, HIDDEN_SIZE, device=device) * 0.02).to(torch.bfloat16),
                    "down": (torch.randn(HIDDEN_SIZE, 1024, device=device) * 0.02).to(torch.bfloat16),
                },
            )(),
            "input_norm": torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
            "post_attn_norm": torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        },
    )()

    # Prefill 33 tokens in irregular chunks crossing C4 group boundaries (3, 2, 6, 9, 13).
    chunks = (3, 2, 6, 9, 13)
    total_tokens = sum(chunks)
    max_chunk = max(chunks)
    torch.manual_seed(606)
    x_full = (torch.randn(total_tokens, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16)
    expected = _reference_mla_attention(
        x_full, attn_w, rotary, heads=SPARSE_HEADS, indexed=True, window=None, quantize_glm_nsa=True
    )
    expected_fp32 = _reference_mla_attention(
        x_full, attn_w, rotary, heads=SPARSE_HEADS, indexed=True, window=None, quantize_glm_nsa=False
    )

    pool = ContinuationPool.allocate(cfg, 3, 4, device, dfly=True)
    scratch = AttentionScratch.allocate(max_chunk, 1, max_chunk, device)
    meta_cap = _single_request_metadata(list(range(max_chunk)), start=0, state_row=1, pages=4, device=device)
    arena = ScratchArena(device)
    draft_width = 6
    dfly_scratch = DFlyScratch.allocate(
        1, draft_width, 1024, HIDDEN_SIZE, 2048, device, shard=TensorParallelShard(0, 1)
    )

    with RecordedPreparationSession(
        device=device, checkpoint="hy4-sparse-dfly-unit", workload_schema="sparse-dfly", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        sparse_attn = PreparedSparseAttention(
            layer=25,
            weights=attn_w,
            indexer_weights=idx_w,
            source=x_full[:max_chunk],
            scratch=scratch,
            metadata=meta_cap,
            pool=pool,
            rotary=rotary,
            mode="prefill",
            eps=1e-5,
            session=session,
            name="sparse25",
            workspace=arena,
        )
        dfly_layer = PreparedDFlyLayer(
            draft_index=0,
            target_kv_layer=25,
            weights=dfly_w,
            scratch=dfly_scratch,
            pool=pool,
            rotary=rotary,
            batch=1,
            width=draft_width,
            topk=2048,
            eps=1e-5,
            session=session,
            name="dfly0",
            workspace=arena,
        )
        session.tune()

        pool.clear_for_preparation()
        start = 0
        outputs = []
        last_physical = None
        for count in chunks:
            padded_pos = list(range(start, start + count)) + [-1] * (max_chunk - count)
            padded_x = torch.zeros((max_chunk, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            padded_x[:count].copy_(x_full[start : start + count])
            m = _single_request_metadata(padded_pos, start=start, state_row=1, pages=4, device=device)
            out, _, physical = sparse_attn(padded_x, m)
            outputs.append(out[:count].clone())
            last_physical = physical[count - 1].clone()
            start += count
        actual = torch.cat(outputs, dim=0)
        # Match exact dequantized GLM_NSA cache reference tightly (verifies base-2 LSE * ln(2) sink;
        # ~1.5% is BF16/FP8 kernel vs FP32 einsum tolerance) and stay within E4M3 noise vs FP32 ref.
        assert _relative_error(actual, expected) < 0.02
        assert _relative_error(actual, expected_fp32) < 0.035
        # Verify C4 pending key state for token 32 (33 % 4 == 1) and clean inactive rows 0 & 2.
        pending = pool.region("layer25.pending_keys")
        assert not pending[0].any() and not pending[2].any()
        assert pending[1, 0].abs().sum().item() > 0.0

        # Snapshot target KV cache before DFly2 draft execution and verify exact 3-way LSE merge + zero mutation.
        target_kv_before = pool.latent_cache(25).clone()
        dfly_in = (torch.randn(draft_width, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16)
        pos_draft = torch.arange(total_tokens, total_tokens + draft_width, dtype=torch.int64, device=device)
        cos_d, sin_d = rotary.cos_sin(pos_draft, indexed=True, dtype=torch.bfloat16)
        sel_slots = torch.full((draft_width, 2048), -1, dtype=torch.int32, device=device)
        sel_slots[:, :total_tokens] = torch.arange(total_tokens, dtype=torch.int32, device=device)[None, :]
        visible = torch.full((draft_width,), total_tokens, dtype=torch.int32, device=device)
        sel_lens = torch.full((draft_width,), total_tokens, dtype=torch.int32, device=device)
        causal_mask = torch.tril(torch.ones((draft_width, draft_width), dtype=torch.bool, device=device))

        dfly_out = dfly_layer(dfly_in, cos_d, sin_d, sel_slots, visible, sel_lens, causal_mask)
        dfly_ref = _reference_dfly_layer(
            dfly_in, target_kv_before.view(-1, 656)[:total_tokens], dfly_w, cos_d, sin_d, rotary
        )
        assert torch.isfinite(dfly_out).all()
        assert _relative_error(dfly_out, dfly_ref) < 0.02
        assert torch.equal(pool.latent_cache(25), target_kv_before), "DFly2 mutated target KV cache!"


def _row_newline_interp_axis(size: int, side: int = 128) -> tuple[list[tuple[int, int]], list[tuple[float, float]]]:
    """Match Helios RowNewlineProcessor::interpolation_axis bilinear sampling coordinates."""
    indices: list[tuple[int, int]] = []
    weights: list[tuple[float, float]] = []
    scale = float(side / (size + 0.1))
    for index in range(size):
        if size == side:
            indices.append((index, index))
            weights.append((1.0, 0.0))
            continue
        source = max(0.0, scale * (index + 0.5) - 0.5)
        lo = min(int(source), side - 1)
        if lo >= side - 1:
            indices.append((side - 1, side - 1))
            weights.append((1.0, 0.0))
        else:
            frac = source - lo
            indices.append((lo, lo + 1))
            weights.append((1.0 - frac, frac))
    return indices, weights


def _row_newline_interp_grid(grid_h: int, grid_w: int, *, side: int = 128, device: torch.device):
    """Build RowNewline bilinear position indices [P, 4] and weights [P, 4] for a patch grid."""
    y_idx, y_w = _row_newline_interp_axis(grid_h, side)
    x_idx, x_w = _row_newline_interp_axis(grid_w, side)
    interp_idx = []
    interp_w = []
    for (y0, y1), (wy0, wy1) in zip(y_idx, y_w, strict=True):
        for (x0, x1), (wx0, wx1) in zip(x_idx, x_w, strict=True):
            interp_idx.append([y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1])
            interp_w.append([wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1])
    return (
        torch.tensor(interp_idx, dtype=torch.int64, device=device),
        torch.tensor(interp_w, dtype=torch.float32, device=device),
    )


def _reference_siglip2_vision(
    pixels: torch.Tensor,
    grid_h: int,
    grid_w: int,
    vit_w: dict[str, torch.Tensor],
    cfg: ModelConfig,
    *,
    uniform_pos0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch Conv2d + 27-layer SigLIP2 + Conv2d vit.perceive reference."""
    v_patches = grid_h * grid_w
    pix_4d = pixels.to(torch.bfloat16).view(v_patches, 3, 16, 16)
    ref_h = F.conv2d(
        pix_4d,
        vit_w["vit.embeddings.patch_embedding.weight"],
        vit_w["vit.embeddings.patch_embedding.bias"],
        stride=16,
    ).flatten(1)
    if uniform_pos0:
        pos = vit_w["vit.embeddings.position_embedding.weight"][1:2]
    else:
        pos_grid = (
            vit_w["vit.embeddings.position_embedding.weight"][1:]
            .reshape(1, 128, 128, VISION_HIDDEN)
            .permute(0, 3, 1, 2)
            .float()
        )
        pos = (
            F.interpolate(
                pos_grid,
                scale_factor=((grid_h + 0.1) / 128.0, (grid_w + 0.1) / 128.0),
                mode="bilinear",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .reshape(v_patches, VISION_HIDDEN)
            .to(ref_h.dtype)
        )
    ref_h = ref_h + pos
    for i in range(VISION_LAYERS):
        p = f"vit.layers.{i}"
        n1 = F.layer_norm(
            ref_h,
            (VISION_HIDDEN,),
            vit_w[f"{p}.input_layernorm.weight"],
            vit_w[f"{p}.input_layernorm.bias"],
            eps=cfg.vision.layer_norm_eps,
        )
        q = F.linear(n1, vit_w[f"{p}.self_attn.q_proj.weight"], vit_w[f"{p}.self_attn.q_proj.bias"]).view(v_patches, 16, 72).transpose(0, 1)
        k = F.linear(n1, vit_w[f"{p}.self_attn.k_proj.weight"], vit_w[f"{p}.self_attn.k_proj.bias"]).view(v_patches, 16, 72).transpose(0, 1)
        v = F.linear(n1, vit_w[f"{p}.self_attn.v_proj.weight"], vit_w[f"{p}.self_attn.v_proj.bias"]).view(v_patches, 16, 72).transpose(0, 1)
        a = (
            F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=False)
            .squeeze(0)
            .transpose(0, 1)
            .reshape(v_patches, VISION_HIDDEN)
        )
        o_w = vit_w[f"{p}.self_attn.o_proj.weight"]
        if o_w.dtype == torch.float8_e4m3fn:
            o_s = vit_w[f"{p}.self_attn.o_proj.weight_scale"].view(torch.uint8).to(torch.float32) - 127.0
            o_w = (o_w.float().view(VISION_HIDDEN, -1, 32) * torch.exp2(o_s).unsqueeze(-1)).reshape(VISION_HIDDEN, VISION_HIDDEN).to(torch.bfloat16)
        ref_h = ref_h + F.linear(a, o_w, vit_w[f"{p}.self_attn.o_proj.bias"])
        n2 = F.layer_norm(
            ref_h,
            (VISION_HIDDEN,),
            vit_w[f"{p}.post_attention_layernorm.weight"],
            vit_w[f"{p}.post_attention_layernorm.bias"],
            eps=cfg.vision.layer_norm_eps,
        )
        ff = F.gelu(F.linear(n2, vit_w[f"{p}.mlp.dense_h_to_4h.weight"], vit_w[f"{p}.mlp.dense_h_to_4h.bias"]))
        ref_h = ref_h + F.linear(ff, vit_w[f"{p}.mlp.dense_4h_to_h.weight"], vit_w[f"{p}.mlp.dense_4h_to_h.bias"])
    rf = ref_h.float()
    ref_n = (rf * torch.rsqrt(rf.square().mean(-1, keepdim=True) + cfg.vision.rms_norm_eps)).to(ref_h.dtype) * vit_w["vit.perceive.norm.weight"]
    ref_4d = ref_n.view(1, grid_h, grid_w, VISION_HIDDEN).permute(0, 3, 1, 2).contiguous()
    ref_p = F.conv2d(ref_4d, vit_w["vit.perceive.proj.0.weight"], vit_w["vit.perceive.proj.0.bias"], stride=2)
    ref_p = F.gelu(ref_p)
    ref_p = F.conv2d(ref_p, vit_w["vit.perceive.proj.2.weight"], vit_w["vit.perceive.proj.2.bias"], stride=1)
    ref_out = ref_p.permute(0, 2, 3, 1).reshape(v_patches // 4, HIDDEN_SIZE)
    return ref_n, ref_out


@torch.no_grad()
def test_real_checkpoint_layers_and_vision_cuda():
    """Verify real Hy4-flash-NVFP4 layers (0 dense, 1 sparse LatentMoE+CSF, 2 SWA, ViT) on SM120."""
    snapshot = _quant_snapshot()

    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    manifest = inspect_indexed_checkpoint(snapshot)
    cfg = ModelConfig.load(manifest.metadata_path, manifest=manifest)
    rotary = InterleavedMRoPE(cfg, device)

    # Load layers 0, 1, 2 and ViT via Hy4WeightLoader with CSF expert scale compression.
    with Hy4WeightLoader(
        manifest,
        device,
        config=cfg,
        shard=shard,
        dfly=False,
        vision=True,
        expert_scale_compression="csf",
    ) as loader:
        l0 = loader.load_layer(0)
        l1 = loader.load_layer(1)
        l2 = loader.load_layer(2)
        vit_packed = loader.load_vision()
        vit_w = {name: loader.load_tensor(name) for name in sorted(loader._sources) if name.startswith("vit.")}
        scale_scratch = loader.scale_scratch

    tokens = 64
    pool = ContinuationPool.allocate(cfg, 2, 4, device, dfly=False)
    attn_scratch = AttentionScratch.allocate(tokens, 1, tokens, device)
    moe_scratch = MoEScratch.allocate(tokens, device)
    meta = _single_request_metadata(list(range(tokens)), start=0, state_row=1, pages=4, device=device)
    arena = ScratchArena(device)
    torch.manual_seed(909)
    streams = (torch.randn(tokens, 4, HIDDEN_SIZE, device=device) * 0.2).to(torch.bfloat16)
    proto_x = streams[:, 0].contiguous()
    hc_mixes = torch.zeros(tokens, 8, dtype=torch.float32, device=device)

    with RecordedPreparationSession(
        device=device, checkpoint="hy4-real-layers", workload_schema="real-layers", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        hc_projs = {}
        for idx, lw in ((0, l0), (1, l1), (2, l2)):
            hc_projs[(idx, "attn")] = UnquantizedProjection(
                streams.view(tokens, -1), lw.residual["attn_fn"], hc_mixes,
                session=session, name=f"l{idx}.hc_attn",
            ).functional(session=session)
            hc_projs[(idx, "mlp")] = UnquantizedProjection(
                streams.view(tokens, -1), lw.residual["mlp_fn"], hc_mixes,
                session=session, name=f"l{idx}.hc_mlp",
            ).functional(session=session)
        attn0 = PreparedSparseAttention(
            0, l0.attention, l0.indexer, proto_x, attn_scratch, meta, pool, rotary,
            mode="prefill", eps=1e-5, session=session, name="l0.attn", workspace=arena,
        )
        mlp0 = PreparedDenseMLP(l0.mlp, proto_x, moe_scratch, eps=1e-5, session=session, name="l0.mlp", workspace=arena)
        attn1 = PreparedSparseAttention(
            1, l1.attention, l1.indexer, proto_x, attn_scratch, meta, pool, rotary,
            mode="prefill", eps=1e-5, session=session, name="l1.attn", workspace=arena,
        )
        moe1 = PreparedLatentMoE(l1.mlp, proto_x, moe_scratch, config=cfg, mode="prefill", session=session, name="l1.moe", workspace=arena)
        attn2 = PreparedSlidingAttention(
            2, l2.attention, proto_x, attn_scratch, meta, pool, rotary,
            mode="prefill", eps=1e-5, session=session, name="l2.attn", workspace=arena,
        )
        moe2 = PreparedLatentMoE(l2.mlp, proto_x, moe_scratch, config=cfg, mode="prefill", session=session, name="l2.moe", workspace=arena)
        session.tune()

        def run_three_layers(x_streams: torch.Tensor) -> torch.Tensor:
            h = x_streams
            for idx, layer_w, attn_mod, ffn_mod in ((0, l0, attn0, mlp0), (1, l1, attn1, moe1), (2, l2, attn2, moe2)):
                r = layer_w.residual
                attn_mix = hc_projs[(idx, "attn")](h.reshape(tokens, -1))
                post_a, x_a = ihc_pre(h, r["attn_fn"], r["attn_base"], r["attn_scale"], rms_eps=1e-5, hc_eps=1e-6, hc_magnitude=2.0, mixes=attn_mix)
                x_a = (x_a.float() * torch.rsqrt(x_a.float().square().mean(-1, keepdim=True) + 1e-5)).to(x_a.dtype) * r["input_norm"]
                out_a = attn_mod(x_a, meta)[0]
                h = ihc_post(h, out_a, post_a)
                mlp_mix = hc_projs[(idx, "mlp")](h.reshape(tokens, -1))
                post_m, x_m = ihc_pre(h, r["mlp_fn"], r["mlp_base"], r["mlp_scale"], rms_eps=1e-5, hc_eps=1e-6, hc_magnitude=2.0, mixes=mlp_mix)
                x_m = (x_m.float() * torch.rsqrt(x_m.float().square().mean(-1, keepdim=True) + 1e-5)).to(x_m.dtype) * r["post_attn_norm"]
                out_m = ffn_mod(x_m)
                h = ihc_post(h, out_m, post_m)
            return h

        pool.clear_for_preparation()
        eager_out = run_three_layers(streams).clone()
        assert torch.isfinite(eager_out).all()
        assert eager_out.abs().mean().item() > 0.01

        # Measure native top-16 MoE atomic-add repeatability on a fresh pool so compiled and
        # captured graph checks enforce parity within the hardware reduction noise floor.
        pool.clear_for_preparation()
        eager_repeat = run_three_layers(streams).clone()
        repeat_err = _relative_error(eager_repeat, eager_out)
        bound = max(0.005, 2.0 * repeat_err + 0.002)

        compiled = compile_forward(lambda: run_three_layers(streams))
        pool.clear_for_preparation()
        compiled_out = compiled().clone()
        assert _relative_error(compiled_out, eager_out) < bound

        static_out = torch.empty_like(eager_out)
        pool.clear_for_preparation()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out.copy_(compiled())
        for t in scale_scratch:
            t.zero_()
        pool.clear_for_preparation()
        graph.replay()
        torch.cuda.synchronize(device)
        assert _relative_error(static_out, eager_out) < bound

    # Verify real SigLIP2 vision encoder + vit.perceive projector against direct Conv2d reference.
    v_patches = 64  # 8 x 8 patch grid -> 4 x 4 = 16 merged features
    v_inputs = VisionInputs.allocate(device, patches=v_patches)
    v_scratch = VisionScratch.allocate(v_patches, device)
    torch.manual_seed(1111)
    pixels = torch.randn(v_patches, VISION_PIXEL_WIDTH, dtype=torch.float32, device=device) * 0.2
    v_inputs.vision_pixel_values.copy_(pixels)
    # 8x8 grid with index-0 learned position weights exercising PreparedVision against Conv2d reference.
    v_inputs.vision_interpolation_indices.zero_()
    v_inputs.vision_interpolation_weights[:, 0].fill_(1.0)
    v_inputs.vision_cu_seqlens[0] = 0
    v_inputs.vision_cu_seqlens[1] = v_patches
    v_inputs.vision_num_patches.fill_(v_patches)
    v_inputs.vision_num_features.fill_(v_patches // 4)
    # 2x2 merge groups over an 8x8 spatial patch grid
    merge = []
    for r in range(0, 8, 2):
        for c in range(0, 8, 2):
            merge.append([r * 8 + c, r * 8 + c + 1, (r + 1) * 8 + c, (r + 1) * 8 + c + 1])
    v_inputs.vision_merge_indices.copy_(torch.tensor(merge, dtype=torch.int32, device=device))

    arena_v = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="hy4-real-vision", workload_schema="real-vision", numerical_policy="default"
    ) as session:
        session.register_scratch(arena_v)
        vis = PreparedVision(vit_packed, v_scratch, v_inputs, config=cfg, session=session, workspace=arena_v, name="vis64")
        session.tune()
        vis_out = vis(
            v_inputs.vision_pixel_values,
            v_inputs.vision_interpolation_indices,
            v_inputs.vision_interpolation_weights,
            v_inputs.vision_cu_seqlens,
            v_inputs.vision_merge_indices,
            v_inputs.vision_num_features,
        )
        assert vis_out.shape == (16, HIDDEN_SIZE) and torch.isfinite(vis_out).all()
        assert vis_out.abs().mean().item() > 0.01

        # Exact PyTorch Conv2d + 27-layer SigLIP2 + Conv2d vit.perceive reference.
        ref_n, ref_out = _reference_siglip2_vision(pixels, 8, 8, vit_w, cfg, uniform_pos0=True)
        # Isolated vit.perceive Linear equivalence to Conv2d(k=2, s=2) -> GELU -> Conv2d(k=1).
        iso_merged = ref_n[v_inputs.vision_merge_indices.long()].transpose(1, 2).reshape(16, 4 * VISION_HIDDEN).contiguous()
        iso_out = vis.perceive_conv2(F.gelu(vis.perceive_conv0(iso_merged)))
        assert _relative_error(iso_out, ref_out) < 0.01
        # End-to-end 27-layer SigLIP2 + perceive parity against BF16 Conv2d reference.
        # Over 27 BF16 blocks on low-variance uniform-pos0 noise, BF16 vs FP32 itself is ~0.016-0.019;
        # allow 0.03 for BF16 kernel rounding while staying well below online-MXFP8 drift (~0.08).
        has_fp8_vit = any(t.dtype == torch.float8_e4m3fn for t in vit_w.values())
        cos_sim = float(F.cosine_similarity(vis_out.flatten().float(), ref_out.flatten().float(), dim=0))
        assert cos_sim > (0.995 if has_fp8_vit else 0.999)
        assert _relative_error(vis_out, ref_out) < (0.08 if has_fp8_vit else 0.03)


@torch.no_grad()
def test_online_mxfp8_loader_scopes_and_vision_cuda():
    snapshot = _quant_snapshot()

    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    manifest = inspect_indexed_checkpoint(snapshot)
    cfg = ModelConfig.load(manifest.metadata_path, manifest=manifest)

    # scope='draft' converts DFly2 dense weights to MXFP8 while leaving target and vision BF16.
    with Hy4WeightLoader(
        manifest,
        device,
        config=cfg,
        shard=shard,
        dfly=True,
        vision=True,
        expert_scale_compression="csf",
        online_mxfp8=True,
        online_mxfp8_scope="draft",
    ) as loader:
        l0_draft = loader.load_layer(0)
        dfly_draft = loader.load_dfly()
        assert isinstance(l0_draft.attention["qkv_a"], torch.Tensor)
        assert isinstance(l0_draft.mlp.mlp.gate_up, torch.Tensor)
        assert isinstance(dfly_draft.layers[0].attention["qkv_a"], MXFP8LinearWeight)
        assert isinstance(dfly_draft.layers[0].attention["kv_b"], torch.Tensor)
        assert isinstance(dfly_draft.layers[0].mlp.gate_up, MXFP8LinearWeight)
        assert isinstance(dfly_draft.mtp_eh_proj, MXFP8LinearWeight)
        assert isinstance(dfly_draft.hc_gate_up, MXFP8LinearWeight)
    del l0_draft, dfly_draft
    torch.cuda.empty_cache()

    # scope='all' converts eligible target, Engram, and DFly2 dense weights while preserving
    # kv_b_proj, sparse indexer projections, and all SigLIP2 vision blocks at checkpoint precision.
    with Hy4WeightLoader(
        manifest,
        device,
        config=cfg,
        shard=shard,
        dfly=False,
        vision=True,
        expert_scale_compression="csf",
        online_mxfp8=True,
        online_mxfp8_scope="all",
    ) as loader:
        l0 = loader.load_layer(0)
        l1 = loader.load_layer(1)
        vis_loaded = loader.load_vision()
        vit_w = {name: loader.load_tensor(name) for name in sorted(loader._sources) if name.startswith("vit.")}
        assert isinstance(l0.attention["qkv_a"], MXFP8LinearWeight)
        assert l0.attention["fused_gate"] is True
        assert isinstance(l0.attention["kv_b"], torch.Tensor)
        assert l0.attention["fused_indexer_projs"] is False
        assert isinstance(l0.indexer["token_key_head_weight_proj"], torch.Tensor)
        assert l0.indexer["token_key_head_weight_proj"].shape == (144, 3072)
        assert isinstance(l0.mlp.mlp.gate_up, MXFP8LinearWeight)
        assert isinstance(l1.mlp.down_proj, MXFP8LinearWeight)
        assert isinstance(l1.mlp.shared.gate_up, MXFP8LinearWeight)
        assert l1.mlp.experts_a4_prefill is True
        assert l1.mlp.experts_a4_prefill_terms == 2
        assert isinstance(l1.engram["kv_proj"], MXFP8LinearWeight)
        for i, block in enumerate(vis_loaded["blocks"]):
            p = f"vit.layers.{i}"
            assert isinstance(block["qkv_w"], torch.Tensor if vit_w[f"{p}.self_attn.q_proj.weight"].dtype == torch.bfloat16 else MXFP8LinearWeight)
            assert isinstance(block["o_w"], torch.Tensor if vit_w[f"{p}.self_attn.o_proj.weight"].dtype == torch.bfloat16 else MXFP8LinearWeight)
            assert isinstance(block["fc1_w"], torch.Tensor if vit_w[f"{p}.mlp.dense_h_to_4h.weight"].dtype == torch.bfloat16 else MXFP8LinearWeight)
            assert isinstance(block["fc2_w"], torch.Tensor if vit_w[f"{p}.mlp.dense_4h_to_h.weight"].dtype == torch.bfloat16 else MXFP8LinearWeight)
    del l0, l1

    # Verify PreparedVision parity on a rectangular, non-tile-aligned padded grid (18x22 = 396 live
    # patches inside a 512-patch graph) with RowNewline bilinear position interpolation and structured
    # [-1, 1] pixel inputs that exercise deep SigLIP2 activation outliers and b12x varlen partial tiles.
    grid_h, grid_w = 18, 22
    v_patches = grid_h * grid_w  # 396: not divisible by 64 or 128
    v_features = v_patches // 4  # 99 merged features (9 x 11)
    cap_patches = 512
    v_inputs = VisionInputs.allocate(device, patches=cap_patches)
    v_scratch = VisionScratch.allocate(cap_patches, device)

    torch.manual_seed(2026)
    ys = torch.linspace(-1.0, 1.0, grid_h * 16, device=device)[:, None]
    xs = torch.linspace(-1.0, 1.0, grid_w * 16, device=device)[None, :]
    img = torch.stack(
        (
            ys.expand(grid_h * 16, grid_w * 16),
            xs.expand(grid_h * 16, grid_w * 16),
            torch.sin(ys * 6.0) * torch.cos(xs * 6.0),
        ),
        dim=0,
    )
    img = (img + torch.randn_like(img) * 0.15).clamp(-1.0, 1.0)
    pixels = (
        img.view(3, grid_h, 16, grid_w, 16)
        .permute(1, 3, 0, 2, 4)
        .reshape(v_patches, VISION_PIXEL_WIDTH)
        .contiguous()
    )
    interp_idx, interp_w = _row_newline_interp_grid(grid_h, grid_w, device=device)
    merge = [
        [r * grid_w + c, r * grid_w + c + 1, (r + 1) * grid_w + c, (r + 1) * grid_w + c + 1]
        for r in range(0, grid_h, 2)
        for c in range(0, grid_w, 2)
    ]

    v_inputs.vision_pixel_values[:v_patches].copy_(pixels)
    v_inputs.vision_interpolation_indices[:v_patches].copy_(interp_idx)
    v_inputs.vision_interpolation_weights[:v_patches].copy_(interp_w)
    v_inputs.vision_cu_seqlens[0] = 0
    v_inputs.vision_cu_seqlens[1] = v_patches
    v_inputs.vision_num_patches.fill_(v_patches)
    v_inputs.vision_num_features.fill_(v_features)
    v_inputs.vision_merge_indices.fill_(-1)
    v_inputs.vision_merge_indices[:v_features].copy_(torch.tensor(merge, dtype=torch.int32, device=device))

    arena_v = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="hy4-online-mxfp8-vision", workload_schema="online-mxfp8-vision", numerical_policy="default"
    ) as session:
        session.register_scratch(arena_v)
        vis = PreparedVision(vis_loaded, v_scratch, v_inputs, config=cfg, session=session, workspace=arena_v, name="vis512_rect")
        session.tune()
        vis_out = vis(
            v_inputs.vision_pixel_values,
            v_inputs.vision_interpolation_indices,
            v_inputs.vision_interpolation_weights,
            v_inputs.vision_cu_seqlens,
            v_inputs.vision_merge_indices,
            v_inputs.vision_num_features,
        )
        assert vis_out.shape == (cap_patches // 4, HIDDEN_SIZE) and torch.isfinite(vis_out).all()
        assert torch.equal(vis_out[v_features:], torch.zeros_like(vis_out[v_features:]))
        _, ref_out = _reference_siglip2_vision(pixels, grid_h, grid_w, vit_w, cfg, uniform_pos0=False)
        live_out = vis_out[:v_features]
        has_fp8_vit = any(t.dtype == torch.float8_e4m3fn for t in vit_w.values())
        cos_sim = float(F.cosine_similarity(live_out.flatten().float(), ref_out.flatten().float(), dim=0))
        min_tok_cos = float(F.cosine_similarity(live_out.float(), ref_out.float(), dim=-1).min())
        assert cos_sim > (0.995 if has_fp8_vit else 0.999)
        assert min_tok_cos > (0.98 if has_fp8_vit else 0.998)
        assert _relative_error(live_out, ref_out) < (0.08 if has_fp8_vit else 0.02)


@torch.no_grad()
def test_c4_indexer_above_2048_and_dfly_page_relocation_cuda(tmp_path):
    """Verify >2,048-token C4 top-k selection, _save_dfly_indices handoff, and DFly2 page relocation on CUDA."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.hy4_flash.decoder import PreparedDecoder
    from hyperflare_recipes.recipes.hy4_flash.dfly import resolve_logical_slots

    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    attn_w = _random_attention_weights(SPARSE_HEADS, device, seed=707)
    idx_w = _random_indexer_weights(device, seed=808)
    dfly_w = type(
        "DFlyLayerW",
        (),
        {
            "attention": _random_attention_weights(SPARSE_HEADS, device, seed=909),
            "mlp": type(
                "MLPW",
                (),
                {
                    "gate_up": (torch.randn(2 * 1024, HIDDEN_SIZE, device=device) * 0.02).to(torch.bfloat16),
                    "down": (torch.randn(HIDDEN_SIZE, 1024, device=device) * 0.02).to(torch.bfloat16),
                },
            )(),
            "input_norm": torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
            "post_attn_norm": torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        },
    )()

    # 2,115 tokens = 528 complete C4 groups (> 511 top-k pool cap) + 3-token partial tail.
    total_tokens = 2115
    chunk_size = 512
    num_pages_needed = (total_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS  # 9 pages
    total_pages = num_pages_needed * 2 + 2  # room for original pages + disjoint relocated pages
    torch.manual_seed(1234)
    x_full = (torch.randn(total_tokens, HIDDEN_SIZE, device=device) * 0.2).to(torch.bfloat16)

    pool = ContinuationPool.allocate(cfg, 3, total_pages, device, dfly=True)
    scratch = AttentionScratch.allocate(chunk_size, 1, chunk_size, device)
    meta_cap = _single_request_metadata(list(range(chunk_size)), start=0, state_row=1, pages=total_pages, device=device)
    arena = ScratchArena(device)
    draft_width = 4
    dfly_scratch = DFlyScratch.allocate(
        2, draft_width, 1024, HIDDEN_SIZE, 2048, device, shard=TensorParallelShard(0, 1)
    )

    with RecordedPreparationSession(
        device=device, checkpoint="hy4-c4-2048-reloc", workload_schema="c4-2048-reloc", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        sparse_attn = PreparedSparseAttention(
            layer=25,
            weights=attn_w,
            indexer_weights=idx_w,
            source=x_full[:chunk_size],
            scratch=scratch,
            metadata=meta_cap,
            pool=pool,
            rotary=rotary,
            mode="prefill",
            eps=1e-5,
            session=session,
            name="sparse25_long",
            workspace=arena,
        )
        dfly_layer = PreparedDFlyLayer(
            draft_index=0,
            target_kv_layer=25,
            weights=dfly_w,
            scratch=dfly_scratch,
            pool=pool,
            rotary=rotary,
            batch=2,
            width=draft_width,
            topk=2048,
            eps=1e-5,
            session=session,
            name="dfly0_long",
            workspace=arena,
        )
        session.tune()

        pool.clear_for_preparation()
        start = 0
        last_pools = None
        last_meta = None
        last_count = 0
        while start < total_tokens:
            count = min(chunk_size, total_tokens - start)
            padded_pos = list(range(start, start + count)) + [-1] * (chunk_size - count)
            padded_x = torch.zeros((chunk_size, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            padded_x[:count].copy_(x_full[start : start + count])
            m = _single_request_metadata(padded_pos, start=start, state_row=1, pages=total_pages, device=device)
            out, _, pools = sparse_attn(padded_x, m)
            assert torch.isfinite(out[:count]).all()
            last_pools = pools.clone()
            last_meta = m
            last_count = count
            start += count

        # Save logical token indices via PreparedDecoder._save_dfly_indices for the committed prefix.
        dec = object.__new__(PreparedDecoder)
        dec.dfly_index_layers = (25, 25, 25, 25, 25)
        dec.dfly_topk = 2048
        dec.pool = pool
        save_meta = SimpleNamespace(
            starts=last_meta.starts,
            query_start_loc=last_meta.query_start_loc,
            positions=last_meta.positions,
            state_rows=last_meta.state_rows,
        )
        dec._save_dfly_indices(torch.tensor([last_count], dtype=torch.int32, device=device), {25: last_pools}, save_meta)

        saved_logical = pool.region("dfly_target_indices")[1, 0].clone()  # [2048]
        # >2,048 tokens crosses top-k cap: at most 511*4 + 3 = 2,047 valid logical indices, including partial tail.
        valid_logical = saved_logical[saved_logical >= 0]
        assert valid_logical.numel() == 2047
        assert valid_logical[-3:].tolist() == [2112, 2113, 2114]

        # Resolve through original contiguous page table [0..num_pages_needed-1] alongside an inactive row.
        orig_pages = torch.full((2, num_pages_needed), -1, dtype=torch.int32, device=device)
        orig_pages[0] = torch.arange(num_pages_needed, dtype=torch.int32, device=device)
        active = torch.tensor([True, False], device=device)
        logical_batch = torch.stack((saved_logical, saved_logical), dim=0)
        orig_slots = resolve_logical_slots(logical_batch, orig_pages, active)
        assert torch.equal(orig_slots[0, :2047], valid_logical)
        assert torch.all(orig_slots[1] == -1)

        # Run DFly2 draft on original pages.
        torch.manual_seed(4321)
        dfly_in = (torch.randn(2 * draft_width, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16)
        pos_draft = torch.arange(total_tokens, total_tokens + draft_width, dtype=torch.int64, device=device)
        pos_batch = torch.cat((pos_draft, torch.zeros_like(pos_draft)), dim=0)
        cos_d, sin_d = rotary.cos_sin(pos_batch, indexed=True, dtype=torch.bfloat16)
        visible = torch.tensor([total_tokens] * draft_width + [0] * draft_width, dtype=torch.int32, device=device)
        causal_mask = torch.tril(torch.ones((draft_width, draft_width), dtype=torch.bool, device=device))

        orig_sel_len = (orig_slots >= 0).sum(dim=-1, dtype=torch.int32)[:, None].expand(2, draft_width).reshape(-1)
        orig_slots_rep = orig_slots[:, None, :].expand(2, draft_width, 2048).reshape(2 * draft_width, 2048).contiguous()
        out_uninterrupted = dfly_layer(dfly_in, cos_d, sin_d, orig_slots_rep, visible, orig_sel_len, causal_mask).clone()

        # Relocate every 256-token KV page onto disjoint reversed physical page IDs and clear original pages.
        reloc_map = torch.arange(total_pages - 1, total_pages - 1 - num_pages_needed, -1, dtype=torch.int32, device=device)
        kv_pages = pool.pages["layer25.latent_page"]
        kv_records = kv_pages.view(-1, pool.latent_cache(25).shape[-1])
        expected_selected_kv = kv_records[orig_slots[0, :2047].long()].clone()
        for logical_page in range(num_pages_needed):
            kv_pages[int(reloc_map[logical_page].item())].copy_(kv_pages[logical_page])
            kv_pages[logical_page].zero_()

        reloc_pages = torch.full((2, num_pages_needed), -1, dtype=torch.int32, device=device)
        reloc_pages[0] = reloc_map
        reloc_slots = resolve_logical_slots(logical_batch, reloc_pages, active)
        assert torch.all(reloc_slots[1] == -1)
        assert torch.equal(kv_records[reloc_slots[0, :2047].long()], expected_selected_kv)
        reloc_sel_len = (reloc_slots >= 0).sum(dim=-1, dtype=torch.int32)[:, None].expand(2, draft_width).reshape(-1)
        reloc_slots_rep = reloc_slots[:, None, :].expand(2, draft_width, 2048).reshape(2 * draft_width, 2048).contiguous()
        out_relocated = dfly_layer(dfly_in, cos_d, sin_d, reloc_slots_rep, visible, reloc_sel_len, causal_mask).clone()

        assert torch.isfinite(out_relocated[:draft_width]).all()
        assert _relative_error(out_relocated[:draft_width], out_uninterrupted[:draft_width]) < 1e-4


@torch.no_grad()
def test_swa_decode_multistream_inactive_leading_lane_ring_commit_cuda(tmp_path):
    """Verify width-1 SWA decode ring staging under B>1 when an earlier lane is inactive."""
    from hyperflare_recipes.components.ring_commit import PreparedRingCommit

    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    weights = _random_attention_weights(SWA_HEADS, device, seed=2101)

    # Three distinct streams (one past 512-token ring wraparound) on distinct continuation rows 1, 2, 3.
    prefix_lens = (19, 520, 67)
    max_prefill = max(prefix_lens)
    torch.manual_seed(2102)
    prefixes = [
        (torch.randn(n, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16) for n in prefix_lens
    ]
    step_x = [
        (torch.randn(2, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16) for _ in prefix_lens
    ]

    def _run_isolated(req_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = prefix_lens[req_idx]
        pool = ContinuationPool.allocate(cfg, 3, 4, device, dfly=False)
        arena = ScratchArena(device)
        p_scratch = AttentionScratch.allocate(n, 1, n, device)
        d_scratch = AttentionScratch.allocate(1, 1, 1, device)
        p_meta = _single_request_metadata(list(range(n)), start=0, state_row=1, pages=4, device=device)
        d_meta = Metadata.pack(
            starts=torch.tensor([n], dtype=torch.int64, device=device),
            lengths=torch.tensor([1], dtype=torch.int32, device=device),
            state_rows=torch.tensor([1], dtype=torch.int64, device=device),
            pages=torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0),
            tokens=torch.ones((1, 1), dtype=torch.int64, device=device),
            live_rows=torch.tensor([1], dtype=torch.int32, device=device),
            token_capacity=1,
            sample_count=1,
            max_query_tokens=1,
        )
        with RecordedPreparationSession(
            device=device, checkpoint=f"hy4-swa-iso-{req_idx}", workload_schema="swa-iso", numerical_policy="default"
        ) as session:
            session.register_scratch(arena)
            prefill = PreparedSlidingAttention(
                2, weights, prefixes[req_idx], p_scratch, p_meta, pool, rotary,
                mode="prefill", eps=1e-5, session=session, name="p", workspace=arena,
            )
            decode = PreparedSlidingAttention(
                2, weights, step_x[req_idx][:1], d_scratch, d_meta, pool, rotary,
                mode="decode", eps=1e-5, session=session, name="d", workspace=arena,
            )
            ring_commit = PreparedRingCommit(
                pool.reserved_backing,
                [pool.layout.region("layer2.window").offset],
                d_meta.state_rows,
                d_meta.starts,
                token_capacity=1,
                window_tokens=SWA_WINDOW,
                record_bytes=576 * 2,
            )
            staging_shape = tuple(ring_commit.staging.shape)
            ring_commit.functional()
            session.tune()

            pool.clear_for_preparation()
            prefill(prefixes[req_idx], p_meta)
            # Step 1: decode + ring commit
            staging = torch.empty(staging_shape, dtype=torch.uint8, device=device)
            decode(step_x[req_idx][:1], d_meta, window_cache=staging[0])
            ring_commit(d_meta.lengths, staging=staging, rows=d_meta.state_rows, starts=d_meta.starts)
            ring_after_step1 = pool.window(2)[1].clone()
            # Step 2: verify next-step attention observes the committed ring
            d_meta2 = Metadata.pack(
                starts=torch.tensor([n + 1], dtype=torch.int64, device=device),
                lengths=torch.tensor([1], dtype=torch.int32, device=device),
                state_rows=torch.tensor([1], dtype=torch.int64, device=device),
                pages=torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0),
                tokens=torch.ones((1, 1), dtype=torch.int64, device=device),
                live_rows=torch.tensor([1], dtype=torch.int32, device=device),
                token_capacity=1,
                sample_count=1,
                max_query_tokens=1,
            )
            out_step2, _, _ = decode(step_x[req_idx][1:2], d_meta2, window_cache=staging[0])
            return ring_after_step1, out_step2.clone()

    iso_rings, iso_out2 = zip(*(_run_isolated(i) for i in range(3)), strict=True)

    # Multi-stream B=3 width-1 decode with lane 0 inactive ([0, 1, 1]) and then ([0, 1, 0]),
    # testing both eager and CUDA-graph-captured execution.
    pool = ContinuationPool.allocate(cfg, 5, 12, device, dfly=False)
    arena = ScratchArena(device)
    p_scratch = AttentionScratch.allocate(max_prefill, 1, max_prefill, device)
    d_scratch = AttentionScratch.allocate(3, 3, 1, device)
    pages_b3 = torch.arange(12, dtype=torch.int32, device=device).view(3, 4)
    d_meta_cap = Metadata.pack(
        starts=torch.tensor(prefix_lens, dtype=torch.int64, device=device),
        lengths=torch.tensor([1, 1, 1], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1, 2, 3], dtype=torch.int64, device=device),
        pages=pages_b3,
        tokens=torch.ones((3, 1), dtype=torch.int64, device=device),
        live_rows=torch.tensor([3], dtype=torch.int32, device=device),
        token_capacity=3,
        sample_count=3,
        max_query_tokens=1,
    )
    p_meta_cap = _single_request_metadata(list(range(max_prefill)), start=0, state_row=1, pages=4, device=device)
    with RecordedPreparationSession(
        device=device, checkpoint="hy4-swa-b3-decode", workload_schema="swa-b3-decode", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        prefill = PreparedSlidingAttention(
            2, weights, torch.zeros((max_prefill, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            p_scratch, p_meta_cap, pool, rotary,
            mode="prefill", eps=1e-5, session=session, name="p3", workspace=arena,
        )
        decode = PreparedSlidingAttention(
            2, weights, torch.zeros((3, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            d_scratch, d_meta_cap, pool, rotary,
            mode="decode", eps=1e-5, session=session, name="d3", workspace=arena,
        )
        ring_commit = PreparedRingCommit(
            pool.reserved_backing,
            [pool.layout.region("layer2.window").offset],
            d_meta_cap.state_rows,
            d_meta_cap.starts,
            token_capacity=1,
            window_tokens=SWA_WINDOW,
            record_bytes=576 * 2,
        )
        staging_shape = tuple(ring_commit.staging.shape)
        ring_commit.functional()
        session.tune()

        def _seed_prefixes():
            pool.clear_for_preparation()
            for r, n in enumerate(prefix_lens):
                padded_x = torch.zeros((max_prefill, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
                padded_x[:n].copy_(prefixes[r])
                padded_pos = list(range(n)) + [-1] * (max_prefill - n)
                pm = _single_request_metadata(padded_pos, start=0, state_row=r + 1, pages=4, device=device)
                prefill(padded_x, pm)

        for use_graph in (False, True):
            _seed_prefixes()
            lane0_ring_before = pool.window(2)[1].clone()
            # Packed decode step with lengths=[0, 1, 1]: packed idx 0 is req 1, packed idx 1 is req 2, idx 2 is dead.
            packed_x1 = torch.zeros((3, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            packed_x1[0].copy_(step_x[1][0])
            packed_x1[1].copy_(step_x[2][0])
            m1 = Metadata.pack(
                starts=torch.tensor(prefix_lens, dtype=torch.int64, device=device),
                lengths=torch.tensor([0, 1, 1], dtype=torch.int32, device=device),
                state_rows=torch.tensor([1, 2, 3], dtype=torch.int64, device=device),
                pages=pages_b3,
                tokens=torch.ones((3, 1), dtype=torch.int64, device=device),
                live_rows=torch.tensor([2], dtype=torch.int32, device=device),
                token_capacity=3,
                sample_count=3,
                max_query_tokens=1,
            )
            if use_graph:
                saved_backing = pool.backing.clone()

                def _step():
                    staging = torch.empty(staging_shape, dtype=torch.uint8, device=device)
                    decode(packed_x1, m1, window_cache=staging[0])
                    ring_commit(m1.lengths, staging=staging, rows=m1.state_rows, starts=m1.starts)

                compiled = compile_forward(_step)
                pool.backing.copy_(saved_backing)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    compiled()
                pool.backing.copy_(saved_backing)
                graph.replay()
                torch.cuda.synchronize(device)
            else:
                staging = torch.empty(staging_shape, dtype=torch.uint8, device=device)
                decode(packed_x1, m1, window_cache=staging[0])
                ring_commit(m1.lengths, staging=staging, rows=m1.state_rows, starts=m1.starts)

            # Inactive lane 0 and null row 0 must remain untouched; lanes 1 & 2 must match isolated rings.
            assert not pool.window(2)[0].any()
            assert torch.equal(pool.window(2)[1], lane0_ring_before)
            assert _relative_error(pool.window(2)[2], iso_rings[1]) < 1e-3
            assert _relative_error(pool.window(2)[3], iso_rings[2]) < 1e-3

            # Step 2: run lengths=[0, 1, 0] and confirm lane 1's output matches isolated step 2.
            packed_x2 = torch.zeros((3, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            packed_x2[0].copy_(step_x[1][1])
            m2 = Metadata.pack(
                starts=torch.tensor([prefix_lens[0], prefix_lens[1] + 1, prefix_lens[2] + 1], dtype=torch.int64, device=device),
                lengths=torch.tensor([0, 1, 0], dtype=torch.int32, device=device),
                state_rows=torch.tensor([1, 2, 3], dtype=torch.int64, device=device),
                pages=pages_b3,
                tokens=torch.ones((3, 1), dtype=torch.int64, device=device),
                live_rows=torch.tensor([1], dtype=torch.int32, device=device),
                token_capacity=3,
                sample_count=3,
                max_query_tokens=1,
            )
            staging2 = torch.empty(staging_shape, dtype=torch.uint8, device=device)
            out2, _, _ = decode(packed_x2, m2, window_cache=staging2[0])
            # Same M=3 kernel run on the clean isolated ring must match identically; M=1 vs M=3 BF16 stays within 1 ULP.
            pool.window(2)[2].copy_(iso_rings[1])
            out2_iso_ring, _, _ = decode(packed_x2, m2, window_cache=staging2[0])
            assert _relative_error(out2[0:1], out2_iso_ring[0:1]) < 1e-3
            assert _relative_error(out2[0:1], iso_out2[1]) < 0.01


@torch.no_grad()
def test_c4_indexer_physical_tail_and_b1_vs_b2_score_eviction_cuda(tmp_path):
    """Verify >2,048-token physical tail compaction and score-based eviction across fused (M=6) and tiled (M=12)."""
    from hyperflare_recipes.recipes.hy4_flash.indexer import expand_pooled_topk_to_logical_tokens

    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    attn_w = _random_attention_weights(SPARSE_HEADS, device, seed=3101)
    idx_w = _random_indexer_weights(device, seed=3102)

    # 2,060 tokens = 515 complete C4 groups (> 512) so positions 2047..2059 exercise pre-cap,
    # exact-cap (512 prior groups), and post-cap partial/completing boundaries.
    prefix_tokens = 2047
    verify_width = 6
    chunk = 512
    pages_per_req = (prefix_tokens + verify_width + PAGE_TOKENS - 1) // PAGE_TOKENS  # 9 pages
    total_pages = pages_per_req * 2 + 2

    torch.manual_seed(3103)
    x_req0 = (torch.randn(prefix_tokens + verify_width, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16)
    x_req1 = (torch.randn(prefix_tokens + verify_width, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16)

    pool = ContinuationPool.allocate(cfg, 4, total_pages, device, dfly=True)
    arena = ScratchArena(device)
    p_scratch = AttentionScratch.allocate(chunk, 1, chunk, device)
    v1_scratch = AttentionScratch.allocate(verify_width, 1, verify_width, device)
    v2_scratch = AttentionScratch.allocate(2 * verify_width, 2, verify_width, device)

    # Disjoint shuffled physical pages for request 0 and request 1.
    pages_r0 = torch.tensor([1, 3, 5, 7, 9, 11, 13, 15, 17], dtype=torch.int32, device=device)
    pages_r1 = torch.tensor([18, 16, 14, 12, 10, 8, 6, 4, 2], dtype=torch.int32, device=device)
    assert pages_r0.numel() == pages_per_req and pages_r1.numel() == pages_per_req

    p_meta_cap = _single_request_metadata(list(range(chunk)), start=0, state_row=1, pages=pages_per_req, device=device)
    v1_meta = Metadata.pack(
        starts=torch.tensor([prefix_tokens], dtype=torch.int64, device=device),
        lengths=torch.tensor([verify_width], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        pages=pages_r0.unsqueeze(0),
        tokens=torch.ones((1, verify_width), dtype=torch.int64, device=device),
        live_rows=torch.tensor([1], dtype=torch.int32, device=device),
        token_capacity=verify_width,
        sample_count=verify_width,
        max_query_tokens=verify_width,
    )
    v2_meta = Metadata.pack(
        starts=torch.tensor([prefix_tokens, prefix_tokens], dtype=torch.int64, device=device),
        lengths=torch.tensor([verify_width, verify_width], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1, 2], dtype=torch.int64, device=device),
        pages=torch.stack((pages_r0, pages_r1), dim=0),
        tokens=torch.ones((2, verify_width), dtype=torch.int64, device=device),
        live_rows=torch.tensor([2], dtype=torch.int32, device=device),
        token_capacity=2 * verify_width,
        sample_count=2 * verify_width,
        max_query_tokens=verify_width,
    )

    with RecordedPreparationSession(
        device=device, checkpoint="hy4-c4-b1-b2", workload_schema="c4-b1-b2", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        prefill = PreparedSparseAttention(
            25, attn_w, idx_w, torch.zeros((chunk, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            p_scratch, p_meta_cap, pool, rotary,
            mode="prefill", eps=1e-5, session=session, name="sp_p", workspace=arena,
        )
        # B=1 verify (6 rows -> paged_fused) vs B=2 verify (12 rows -> paged_tiled)
        verify1 = PreparedSparseAttention(
            25, attn_w, idx_w, torch.zeros((verify_width, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            v1_scratch, v1_meta, pool, rotary,
            mode="verify", eps=1e-5, session=session, name="sp_v1", workspace=arena,
        )
        verify2 = PreparedSparseAttention(
            25, attn_w, idx_w, torch.zeros((2 * verify_width, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            v2_scratch, v2_meta, pool, rotary,
            mode="verify", eps=1e-5, session=session, name="sp_v2", workspace=arena,
        )
        session.tune()

        pool.clear_for_preparation()
        for r_idx, (x_seq, p_map) in enumerate(((x_req0, pages_r0), (x_req1, pages_r1))):
            start = 0
            while start < prefix_tokens:
                n = min(chunk, prefix_tokens - start)
                padded_x = torch.zeros((chunk, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
                padded_x[:n].copy_(x_seq[start : start + n])
                padded_pos = list(range(start, start + n)) + [-1] * (chunk - n)
                pm = _single_request_metadata(padded_pos, start=start, state_row=r_idx + 1, pages=pages_per_req, device=device)
                pm.page_table[0].copy_(p_map)
                prefill(padded_x, pm)
                start += n

        # Inspect physical slots and selected_lengths directly for positions [2047, 2048, 2049, 2050, 2051, 2052].
        q_res1 = verify1.q_norm(verify1.qkv_a(x_req0[prefix_tokens:])[:, :Q_LORA_RANK].contiguous())
        phys1, len1, _, pools1 = verify1.indexer(x_req0[prefix_tokens:], q_res1, v1_meta)
        x_b2 = torch.cat((x_req0[prefix_tokens:], x_req1[prefix_tokens:]), dim=0)
        q_res2 = verify2.q_norm(verify2.qkv_a(x_b2)[:, :Q_LORA_RANK].contiguous())
        phys2, len2, _, pools2 = verify2.indexer(x_b2, q_res2, v2_meta)

        expected_lens = [2048, 2045, 2046, 2047, 2048, 2045]
        assert len1.tolist() == expected_lens
        assert len2[:verify_width].tolist() == expected_lens
        assert len2[verify_width:].tolist() == expected_lens

        for tok_i, (pos, exp_len) in enumerate(zip(range(prefix_tokens, prefix_tokens + verify_width), expected_lens, strict=True)):
            for label, phys_row, pool_row in (("fused", phys1[tok_i], pools1[tok_i]), ("tiled", phys2[tok_i], pools2[tok_i])):
                # Zero -1 holes before exp_len; all -1 from exp_len onward.
                assert torch.all(phys_row[:exp_len] >= 0), f"{label} hole at pos={pos}"
                assert torch.all(phys_row[exp_len:] == -1), f"{label} trailing slot at pos={pos}"
                # Current token and its full partial/completing group must be present in physical slots.
                group_start = (pos // INDEX_KPOOL) * INDEX_KPOOL
                expected_tail_phys = [
                    int(pages_r0[t // PAGE_TOKENS].item()) * PAGE_TOKENS + (t % PAGE_TOKENS)
                    for t in range(group_start, pos + 1)
                ]
                assert phys_row[exp_len - len(expected_tail_phys) : exp_len].tolist() == expected_tail_phys, (
                    f"{label} missing partial tail at pos={pos}"
                )
                # Logical expansion (DFly2) and physical expansion (target sparse MLA) must represent the exact same slots.
                logical = expand_pooled_topk_to_logical_tokens(
                    pool_row.unsqueeze(0), torch.tensor([pos], dtype=torch.int64, device=device)
                )[0]
                valid_log = logical[logical >= 0]
                assert valid_log.numel() == exp_len
                resolved_log = [
                    int(pages_r0[t // PAGE_TOKENS].item()) * PAGE_TOKENS + (t % PAGE_TOKENS)
                    for t in valid_log.tolist()
                ]
                assert resolved_log == phys_row[:exp_len].tolist()

            # Fused (M=6) and tiled (M=12) must select the same set of physical slots for request 0.
            set_fused = set(phys1[tok_i, :exp_len].tolist())
            set_tiled = set(phys2[tok_i, :exp_len].tolist())
            assert set_fused == set_tiled, f"fused vs tiled pool mismatch at pos={pos}: diff={set_fused ^ set_tiled}"

        # End-to-end sparse attention output for request 0 must match between B=1 (M=6) and B=2 (M=12).
        out1, _, _ = verify1(x_req0[prefix_tokens:], v1_meta)
        out2, _, _ = verify2(x_b2, v2_meta)
        assert _relative_error(out2[:verify_width], out1) < 0.01


@torch.no_grad()
def test_real_checkpoint_multistream_layers_b1_vs_b2_b4_b8_cuda():
    """Verify real Hy4-flash-NVFP4 online-MXFP8 + CSF LatentMoE + stream_overlap layers match B=1 across B=2,4,8."""
    snapshot = _quant_snapshot()

    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    manifest = inspect_indexed_checkpoint(snapshot)
    cfg = ModelConfig.load(manifest.metadata_path, manifest=manifest)
    rotary = InterleavedMRoPE(cfg, device)

    with Hy4WeightLoader(
        manifest,
        device,
        config=cfg,
        shard=shard,
        dfly=False,
        vision=False,
        expert_scale_compression="csf",
        online_mxfp8=True,
        online_mxfp8_scope="all",
    ) as loader:
        l0 = loader.load_layer(0)  # sparse + dense FFN
        l1 = loader.load_layer(1)  # sparse + LatentMoE (CSF)
        l2 = loader.load_layer(2)  # SWA + LatentMoE (CSF)

    from hyperflare_recipes.components.ring_commit import PreparedRingCommit

    verify_w = 6
    max_b = 8
    prefix_lens = tuple(37 + 4 * i for i in range(max_b))  # distinct lengths crossing C4 boundaries
    max_prefill = max(prefix_lens)
    total_pages = max_b * 2 + 2

    torch.manual_seed(4101)
    prefill_streams = [
        (torch.randn(n, 4, HIDDEN_SIZE, device=device) * 0.2).to(torch.bfloat16) for n in prefix_lens
    ]
    verify_streams = [
        (torch.randn(verify_w, 4, HIDDEN_SIZE, device=device) * 0.2).to(torch.bfloat16) for _ in range(max_b)
    ]
    # Disjoint shuffled physical pages (2 pages per request).
    req_pages = torch.randperm(max_b * 2, generator=torch.Generator().manual_seed(4102), dtype=torch.int32).to(device).view(max_b, 2)

    pool = ContinuationPool.allocate(cfg, max_b + 2, total_pages, device, dfly=False)
    arena = ScratchArena(device, overlap=True)
    p_attn_scratch = AttentionScratch.allocate(max_prefill, 1, max_prefill, device)
    p_moe_scratch = MoEScratch.allocate(max_prefill, device)
    p_meta_cap = _single_request_metadata(list(range(max_prefill)), start=0, state_row=1, pages=2, device=device)

    batch_sizes = (1, 2, 4, 8)
    v_scratches = {
        b: (AttentionScratch.allocate(b * verify_w, b, verify_w, device), MoEScratch.allocate(b * verify_w, device))
        for b in batch_sizes
    }
    v_metas_cap = {
        b: Metadata.pack(
            starts=torch.tensor(prefix_lens[:b], dtype=torch.int64, device=device),
            lengths=torch.full((b,), verify_w, dtype=torch.int32, device=device),
            state_rows=torch.arange(1, b + 1, dtype=torch.int64, device=device),
            pages=req_pages[:b],
            tokens=torch.ones((b, verify_w), dtype=torch.int64, device=device),
            live_rows=torch.tensor([b], dtype=torch.int32, device=device),
            token_capacity=b * verify_w,
            sample_count=b * verify_w,
            max_query_tokens=verify_w,
        )
        for b in batch_sizes
    }

    def _build_three_layers(session, *, tokens, mode, attn_scratch, moe_scratch, meta, tag):
        proto_streams = torch.zeros((tokens, 4, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        proto_x = proto_streams[:, 0].contiguous()
        hc_mixes = torch.zeros((tokens, 8), dtype=torch.float32, device=device)
        hc_projs = {}
        for idx, lw in ((0, l0), (1, l1), (2, l2)):
            hc_projs[(idx, "attn")] = UnquantizedProjection(
                proto_streams.view(tokens, -1), lw.residual["attn_fn"], hc_mixes,
                session=session, name=f"{tag}.l{idx}.hc_attn",
            ).functional(session=session)
            hc_projs[(idx, "mlp")] = UnquantizedProjection(
                proto_streams.view(tokens, -1), lw.residual["mlp_fn"], hc_mixes,
                session=session, name=f"{tag}.l{idx}.hc_mlp",
            ).functional(session=session)
        a0 = PreparedSparseAttention(
            0, l0.attention, l0.indexer, proto_x, attn_scratch, meta, pool, rotary,
            mode=mode, eps=1e-5, session=session, name=f"{tag}.l0.attn", workspace=arena,
        )
        m0 = PreparedDenseMLP(l0.mlp, proto_x, moe_scratch, eps=1e-5, session=session, name=f"{tag}.l0.mlp", workspace=arena)
        a1 = PreparedSparseAttention(
            1, l1.attention, l1.indexer, proto_x, attn_scratch, meta, pool, rotary,
            mode=mode, eps=1e-5, session=session, name=f"{tag}.l1.attn", workspace=arena,
        )
        m1 = PreparedLatentMoE(l1.mlp, proto_x, moe_scratch, config=cfg, mode=mode, session=session, name=f"{tag}.l1.moe", workspace=arena)
        a2 = PreparedSlidingAttention(
            2, l2.attention, proto_x, attn_scratch, meta, pool, rotary,
            mode=mode, eps=1e-5, session=session, name=f"{tag}.l2.attn", workspace=arena,
        )
        m2 = PreparedLatentMoE(l2.mlp, proto_x, moe_scratch, config=cfg, mode=mode, session=session, name=f"{tag}.l2.moe", workspace=arena)
        ring_commit = None
        staging_shape = None
        if mode == "verify":
            ring_commit = PreparedRingCommit(
                pool.reserved_backing,
                [pool.layout.region("layer2.window").offset],
                meta.state_rows,
                meta.starts,
                token_capacity=verify_w,
                window_tokens=SWA_WINDOW,
                record_bytes=576 * 2,
            )
            staging_shape = tuple(ring_commit.staging.shape)
            ring_commit.functional()
        return hc_projs, ((0, l0, a0, m0), (1, l1, a1, m1), (2, l2, a2, m2)), ring_commit, staging_shape

    def _run_stack(x_streams, meta, bundle, *, capture_trace: bool = False):
        hc_projs, layers, _, staging_shape = bundle
        tokens = x_streams.shape[0]
        h = x_streams
        ring_staging = None if staging_shape is None else torch.empty(staging_shape, dtype=torch.uint8, device=device)
        trace = {}
        for idx, lw, attn_mod, ffn_mod in layers:
            r = lw.residual
            attn_mix = hc_projs[(idx, "attn")](h.reshape(tokens, -1))
            post_a, x_a = ihc_pre(h, r["attn_fn"], r["attn_base"], r["attn_scale"], rms_eps=1e-5, hc_eps=1e-6, hc_magnitude=2.0, mixes=attn_mix)
            x_a = (x_a.float() * torch.rsqrt(x_a.float().square().mean(-1, keepdim=True) + 1e-5)).to(x_a.dtype) * r["input_norm"]
            if isinstance(attn_mod, PreparedSlidingAttention) and ring_staging is not None:
                out_a = attn_mod(x_a, meta, window_cache=ring_staging[0])[0]
            else:
                out_a = attn_mod(x_a, meta)[0]
            h = ihc_post(h, out_a, post_a)
            mlp_mix = hc_projs[(idx, "mlp")](h.reshape(tokens, -1))
            post_m, x_m = ihc_pre(h, r["mlp_fn"], r["mlp_base"], r["mlp_scale"], rms_eps=1e-5, hc_eps=1e-6, hc_magnitude=2.0, mixes=mlp_mix)
            x_m = (x_m.float() * torch.rsqrt(x_m.float().square().mean(-1, keepdim=True) + 1e-5)).to(x_m.dtype) * r["post_attn_norm"]
            out_m = ffn_mod(x_m)
            h = ihc_post(h, out_m, post_m)
            if capture_trace:
                trace[f"l{idx}.attn"] = out_a.clone()
                trace[f"l{idx}.mlp"] = out_m.clone()
                trace[f"l{idx}.h"] = h.clone()
        return h, trace

    with RecordedPreparationSession(
        device=device, checkpoint="hy4-real-multistream", workload_schema="real-multistream", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        prefill_bundle = _build_three_layers(
            session, tokens=max_prefill, mode="prefill",
            attn_scratch=p_attn_scratch, moe_scratch=p_moe_scratch, meta=p_meta_cap, tag="p",
        )
        verify_bundles = {
            b: _build_three_layers(
                session, tokens=b * verify_w, mode="verify",
                attn_scratch=v_scratches[b][0], moe_scratch=v_scratches[b][1], meta=v_metas_cap[b], tag=f"v{b}",
            )
            for b in batch_sizes
        }
        session.tune()

        # Prefill all 8 distinct streams into disjoint continuation rows (1..8) and pages.
        pool.clear_for_preparation()
        for r, n in enumerate(prefix_lens):
            padded_s = torch.zeros((max_prefill, 4, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            padded_s[:n].copy_(prefill_streams[r])
            padded_pos = list(range(n)) + [-1] * (max_prefill - n)
            pm = _single_request_metadata(padded_pos, start=0, state_row=r + 1, pages=2, device=device)
            pm.page_table[0].copy_(req_pages[r])
            _run_stack(padded_s, pm, prefill_bundle)
        saved_backing = pool.backing.clone()
        saved_pages = {k: v.clone() for k, v in pool.pages.items()}

        def _restore_pool():
            pool.backing.copy_(saved_backing)
            for k, v in saved_pages.items():
                pool.pages[k].copy_(v)

        # Baseline isolated B=1 (M=6) outputs + measured MoE reduction repeatability for each request.
        iso_out = []
        iso_traces = []
        max_repeat = 0.0
        for r in range(max_b):
            m1 = Metadata.pack(
                starts=torch.tensor([prefix_lens[r]], dtype=torch.int64, device=device),
                lengths=torch.tensor([verify_w], dtype=torch.int32, device=device),
                state_rows=torch.tensor([r + 1], dtype=torch.int64, device=device),
                pages=req_pages[r : r + 1],
                tokens=torch.ones((1, verify_w), dtype=torch.int64, device=device),
                live_rows=torch.tensor([1], dtype=torch.int32, device=device),
                token_capacity=verify_w,
                sample_count=verify_w,
                max_query_tokens=verify_w,
            )
            _restore_pool()
            h1, tr1 = _run_stack(verify_streams[r], m1, verify_bundles[1], capture_trace=True)
            _restore_pool()
            h1_rep, _ = _run_stack(verify_streams[r], m1, verify_bundles[1])
            max_repeat = max(max_repeat, _relative_error(h1_rep, h1))
            iso_out.append(h1.clone())
            iso_traces.append(tr1)

        bound = max(0.01, 3.0 * max_repeat + 0.005)

        # Compare B=2 (M=12), B=4 (M=24), and B=8 (M=48) — both eager and CUDA-graph captured — against B=1.
        for b in (2, 4, 8):
            x_b = torch.cat(verify_streams[:b], dim=0).contiguous()
            mb = v_metas_cap[b]
            _restore_pool()
            h_b, tr_b = _run_stack(x_b, mb, verify_bundles[b], capture_trace=True)
            for r in range(b):
                sl = slice(r * verify_w, (r + 1) * verify_w)
                for key in ("l0.attn", "l0.mlp", "l1.attn", "l1.mlp", "l2.attn", "l2.mlp", "l2.h"):
                    err = _relative_error(tr_b[key][sl], iso_traces[r][key])
                    assert err < bound, f"B={b} req={r} {key} diverged from B=1: rel_err={err:.5f} (bound={bound:.5f})"
                assert _relative_error(h_b[sl], iso_out[r]) < bound

            # Compiled + CUDA-graph captured replay at B=2 (M=12) and B=8 (M=48).
            if b in (2, 8):
                static_out = torch.empty_like(h_b)
                compiled = compile_forward(lambda: _run_stack(x_b, mb, verify_bundles[b])[0])
                _restore_pool()
                compiled()
                _restore_pool()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out.copy_(compiled())
                _restore_pool()
                graph.replay()
                torch.cuda.synchronize(device)
                for r in range(b):
                    sl = slice(r * verify_w, (r + 1) * verify_w)
                    assert _relative_error(static_out[sl], iso_out[r]) < bound

        # Also test B=2 with unequal offered lengths [2, 6] and inactive leading lane [0, 6].
        for lengths_pair in ((2, 6), (0, 6)):
            x_packed = torch.zeros((2 * verify_w, 4, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            off = 0
            for r, ln in enumerate(lengths_pair):
                if ln > 0:
                    x_packed[off : off + ln].copy_(verify_streams[r][:ln])
                    off += ln
            m_var = Metadata.pack(
                starts=torch.tensor(prefix_lens[:2], dtype=torch.int64, device=device),
                lengths=torch.tensor(lengths_pair, dtype=torch.int32, device=device),
                state_rows=torch.tensor([1, 2], dtype=torch.int64, device=device),
                pages=req_pages[:2],
                tokens=torch.ones((2, verify_w), dtype=torch.int64, device=device),
                live_rows=torch.tensor([sum(1 for ln in lengths_pair if ln > 0)], dtype=torch.int32, device=device),
                token_capacity=2 * verify_w,
                sample_count=2 * verify_w,
                max_query_tokens=verify_w,
            )
            _restore_pool()
            h_var, _ = _run_stack(x_packed, m_var, verify_bundles[2])
            off = 0
            for r, ln in enumerate(lengths_pair):
                if ln > 0:
                    assert _relative_error(h_var[off : off + ln], iso_out[r][:ln]) < bound
                    off += ln


@torch.no_grad()
def test_multistream_mixed_rotary_offsets_and_interleaved_dead_rows_cuda(tmp_path):
    """Verify B=4 (M=24) and B=8 (M=48) sparse + SWA verify with mixed rotary offsets and dead rows."""
    from dataclasses import replace
    from hyperflare_recipes.components.ring_commit import PreparedRingCommit

    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    sp_w = _random_attention_weights(SPARSE_HEADS, device, seed=5101)
    idx_w = _random_indexer_weights(device, seed=5102)
    swa_w = _random_attention_weights(SWA_HEADS, device, seed=5103)

    # Stream 0: short text (< 2048), rotary_offset=0
    # Stream 1: long text at exact C4 cap (pos=2048, partial tail), rotary_offset=0
    # Stream 2: multimodal image+text (> 2048, 3D M-RoPE prefill, negative rotary_offset=-759)
    # Stream 3: inactive row (length=0, state_row=0, page_table=-1)
    prefix_lens = (45, 2048, 2055, 0)
    rot_offsets = (0, 0, -759, 0)
    verify_w = 6
    chunk = 512
    pages_per_req = (max(prefix_lens) + verify_w + PAGE_TOKENS - 1) // PAGE_TOKENS  # 9
    total_pages = 3 * pages_per_req + 2

    torch.manual_seed(5104)
    seqs = [
        (torch.randn(n + verify_w, HIDDEN_SIZE, device=device) * 0.25).to(torch.bfloat16) if n > 0 else None
        for n in prefix_lens
    ]
    page_maps = [
        torch.arange(1 + i * pages_per_req, 1 + (i + 1) * pages_per_req, dtype=torch.int32, device=device)
        for i in range(3)
    ]
    page_maps.append(torch.full((pages_per_req,), -1, dtype=torch.int32, device=device))

    pool = ContinuationPool.allocate(cfg, 6, total_pages, device, dfly=True)
    arena = ScratchArena(device, overlap=True)
    p_scratch = AttentionScratch.allocate(chunk, 1, chunk, device)
    v1_scratch = AttentionScratch.allocate(verify_w, 1, verify_w, device)
    v4_scratch = AttentionScratch.allocate(4 * verify_w, 4, verify_w, device)
    v8_scratch = AttentionScratch.allocate(8 * verify_w, 8, verify_w, device)

    p_meta_cap = _single_request_metadata(list(range(chunk)), start=0, state_row=1, pages=pages_per_req, device=device)
    v1_meta_cap = Metadata.pack(
        starts=torch.tensor([prefix_lens[1]], dtype=torch.int64, device=device),
        lengths=torch.tensor([verify_w], dtype=torch.int32, device=device),
        state_rows=torch.tensor([2], dtype=torch.int64, device=device),
        pages=page_maps[1].unsqueeze(0),
        tokens=torch.ones((1, verify_w), dtype=torch.int64, device=device),
        live_rows=torch.tensor([1], dtype=torch.int32, device=device),
        token_capacity=verify_w,
        sample_count=verify_w,
        max_query_tokens=verify_w,
        rotary_offset=torch.tensor([0], dtype=torch.int64, device=device),
    )
    v4_meta = Metadata.pack(
        starts=torch.tensor(prefix_lens, dtype=torch.int64, device=device),
        lengths=torch.tensor([verify_w, verify_w, verify_w, 0], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=device),
        pages=torch.stack(page_maps, dim=0),
        tokens=torch.ones((4, verify_w), dtype=torch.int64, device=device),
        live_rows=torch.tensor([3], dtype=torch.int32, device=device),
        token_capacity=4 * verify_w,
        sample_count=4 * verify_w,
        max_query_tokens=verify_w,
        rotary_offset=torch.tensor(rot_offsets, dtype=torch.int64, device=device),
    )
    v8_meta = Metadata.pack(
        starts=torch.tensor([0, prefix_lens[0], 0, prefix_lens[1], prefix_lens[2], 0, 0, 0], dtype=torch.int64, device=device),
        lengths=torch.tensor([0, verify_w, 0, verify_w, verify_w, 0, 0, 0], dtype=torch.int32, device=device),
        state_rows=torch.tensor([0, 1, 0, 2, 3, 0, 0, 0], dtype=torch.int64, device=device),
        pages=torch.stack(
            [page_maps[3], page_maps[0], page_maps[3], page_maps[1], page_maps[2], page_maps[3], page_maps[3], page_maps[3]],
            dim=0,
        ),
        tokens=torch.ones((8, verify_w), dtype=torch.int64, device=device),
        live_rows=torch.tensor([5], dtype=torch.int32, device=device),
        token_capacity=8 * verify_w,
        sample_count=8 * verify_w,
        max_query_tokens=verify_w,
        rotary_offset=torch.tensor([0, 0, 0, 0, -759, 0, 0, 0], dtype=torch.int64, device=device),
    )

    with RecordedPreparationSession(
        device=device, checkpoint="hy4-mixed-rope-dead", workload_schema="mixed-rope-dead", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        sp_p = PreparedSparseAttention(
            25, sp_w, idx_w, torch.zeros((chunk, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            p_scratch, p_meta_cap, pool, rotary, mode="prefill", eps=1e-5, session=session, name="sp_p", workspace=arena,
        )
        sp_v1 = PreparedSparseAttention(
            25, sp_w, idx_w, torch.zeros((verify_w, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            v1_scratch, v1_meta_cap, pool, rotary, mode="verify", eps=1e-5, session=session, name="sp_v1", workspace=arena,
        )
        sp_v4 = PreparedSparseAttention(
            25, sp_w, idx_w, torch.zeros((4 * verify_w, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            v4_scratch, v4_meta, pool, rotary, mode="verify", eps=1e-5, session=session, name="sp_v4", workspace=arena,
        )
        sp_v8 = PreparedSparseAttention(
            25, sp_w, idx_w, torch.zeros((8 * verify_w, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            v8_scratch, v8_meta, pool, rotary, mode="verify", eps=1e-5, session=session, name="sp_v8", workspace=arena,
        )
        swa_p = PreparedSlidingAttention(
            2, swa_w, torch.zeros((chunk, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            p_scratch, p_meta_cap, pool, rotary, mode="prefill", eps=1e-5, session=session, name="swa_p", workspace=arena,
        )
        swa_v1 = PreparedSlidingAttention(
            2, swa_w, torch.zeros((verify_w, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            v1_scratch, v1_meta_cap, pool, rotary, mode="verify", eps=1e-5, session=session, name="swa_v1", workspace=arena,
        )
        swa_v4 = PreparedSlidingAttention(
            2, swa_w, torch.zeros((4 * verify_w, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            v4_scratch, v4_meta, pool, rotary, mode="verify", eps=1e-5, session=session, name="swa_v4", workspace=arena,
        )
        swa_v8 = PreparedSlidingAttention(
            2, swa_w, torch.zeros((8 * verify_w, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            v8_scratch, v8_meta, pool, rotary, mode="verify", eps=1e-5, session=session, name="swa_v8", workspace=arena,
        )
        rc1 = PreparedRingCommit(
            pool.reserved_backing, [pool.layout.region("layer2.window").offset],
            v1_meta_cap.state_rows, v1_meta_cap.starts,
            token_capacity=verify_w, window_tokens=SWA_WINDOW, record_bytes=576 * 2,
        )
        rc4 = PreparedRingCommit(
            pool.reserved_backing, [pool.layout.region("layer2.window").offset],
            v4_meta.state_rows, v4_meta.starts,
            token_capacity=verify_w, window_tokens=SWA_WINDOW, record_bytes=576 * 2,
        )
        rc8 = PreparedRingCommit(
            pool.reserved_backing, [pool.layout.region("layer2.window").offset],
            v8_meta.state_rows, v8_meta.starts,
            token_capacity=verify_w, window_tokens=SWA_WINDOW, record_bytes=576 * 2,
        )
        rc1_shape, rc4_shape, rc8_shape = tuple(rc1.staging.shape), tuple(rc4.staging.shape), tuple(rc8.staging.shape)
        rc1.functional()
        rc4.functional()
        rc8.functional()
        session.tune()

        pool.clear_for_preparation()
        for r in range(3):
            n = prefix_lens[r]
            start = 0
            while start < n:
                cnt = min(chunk, n - start)
                px = torch.zeros((chunk, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
                px[:cnt].copy_(seqs[r][start : start + cnt])
                ppos = list(range(start, start + cnt)) + [-1] * (chunk - cnt)
                pm = _single_request_metadata(ppos, start=start, state_row=r + 1, pages=pages_per_req, device=device)
                pm.page_table[0].copy_(page_maps[r])
                if r == 2:
                    rope3 = torch.full((chunk, 3), -1, dtype=torch.int64, device=device)
                    for k in range(cnt):
                        p_abs = start + k
                        if 10 <= p_abs < 802:
                            rel = p_abs - 10
                            rope3[k, 0] = 10
                            rope3[k, 1] = 10 + rel // 33
                            rope3[k, 2] = 10 + rel % 33
                        else:
                            rope3[k] = p_abs if p_abs < 10 else p_abs - 759
                    pm = replace(pm, rotary_positions=rope3)
                sp_p(px, pm)
                swa_p(px, pm)
                start += cnt

        saved_backing = pool.backing.clone()
        saved_pages = {k: v.clone() for k, v in pool.pages.items()}

        def _restore():
            pool.backing.copy_(saved_backing)
            for k, v in saved_pages.items():
                pool.pages[k].copy_(v)

        iso_sp, iso_swa, iso_rings = [], [], []
        for r in range(3):
            _restore()
            m1 = Metadata.pack(
                starts=torch.tensor([prefix_lens[r]], dtype=torch.int64, device=device),
                lengths=torch.tensor([verify_w], dtype=torch.int32, device=device),
                state_rows=torch.tensor([r + 1], dtype=torch.int64, device=device),
                pages=page_maps[r].unsqueeze(0),
                tokens=torch.ones((1, verify_w), dtype=torch.int64, device=device),
                live_rows=torch.tensor([1], dtype=torch.int32, device=device),
                token_capacity=verify_w,
                sample_count=verify_w,
                max_query_tokens=verify_w,
                rotary_offset=torch.tensor([rot_offsets[r]], dtype=torch.int64, device=device),
            )
            o_sp, _, _ = sp_v1(seqs[r][prefix_lens[r] :], m1)
            st1 = torch.empty(rc1_shape, dtype=torch.uint8, device=device)
            o_swa, _, _ = swa_v1(seqs[r][prefix_lens[r] :], m1, window_cache=st1[0])
            rc1(m1.lengths, staging=st1, rows=m1.state_rows, starts=m1.starts)
            iso_sp.append(o_sp.clone())
            iso_swa.append(o_swa.clone())
            iso_rings.append(pool.window(2)[r + 1].clone())

        # B=4 verify (M=24, 3 active + 1 trailing dead row) + ring commit.
        _restore()
        x4 = torch.zeros((4 * verify_w, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        for r in range(3):
            x4[r * verify_w : (r + 1) * verify_w].copy_(seqs[r][prefix_lens[r] :])
        o4_sp, _, _ = sp_v4(x4, v4_meta)
        st4 = torch.empty(rc4_shape, dtype=torch.uint8, device=device)
        o4_swa, _, _ = swa_v4(x4, v4_meta, window_cache=st4[0])
        rc4(v4_meta.lengths, staging=st4, rows=v4_meta.state_rows, starts=v4_meta.starts)
        assert torch.isfinite(o4_sp).all() and torch.isfinite(o4_swa).all()
        assert not pool.window(2)[0].any()
        for r in range(3):
            sl = slice(r * verify_w, (r + 1) * verify_w)
            assert _relative_error(o4_sp[sl], iso_sp[r]) < 0.01
            assert _relative_error(o4_swa[sl], iso_swa[r]) < 0.01
            assert _relative_error(pool.window(2)[r + 1], iso_rings[r]) < 1e-3

        # B=8 verify (M=48, leading dead + middle dead + 3 trailing dead) + ring commit.
        _restore()
        x8 = torch.zeros((8 * verify_w, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        for r in range(3):
            x8[r * verify_w : (r + 1) * verify_w].copy_(seqs[r][prefix_lens[r] :])
        o8_sp, _, _ = sp_v8(x8, v8_meta)
        st8 = torch.empty(rc8_shape, dtype=torch.uint8, device=device)
        o8_swa, _, _ = swa_v8(x8, v8_meta, window_cache=st8[0])
        rc8(v8_meta.lengths, staging=st8, rows=v8_meta.state_rows, starts=v8_meta.starts)
        assert torch.isfinite(o8_sp).all() and torch.isfinite(o8_swa).all()
        assert not pool.window(2)[0].any()
        for r in range(3):
            sl = slice(r * verify_w, (r + 1) * verify_w)
            assert _relative_error(o8_sp[sl], iso_sp[r]) < 0.01
            assert _relative_error(o8_swa[sl], iso_swa[r]) < 0.01
            assert _relative_error(pool.window(2)[r + 1], iso_rings[r]) < 1e-3


@torch.no_grad()
def test_mxfp8_target_head_and_prompt_scoring_cuda():
    """Verify MXFP8 target lm_head with BF16 logits and A16 prompt-logprob scoring on SM120."""
    from b12x.gemm._shared.wo_mxfp8 import dequantize_mxfp8_rows_torch
    from b12x.preparation.types import require_prepared
    from hyperflare_recipes.components.prompt_logprobs import PromptScoring
    from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection, mxfp8_draft_head
    from hyperflare_recipes.recipes.hy4_flash.config import VOCABULARY
    from hyperflare_recipes.recipes.hy4_flash.decoder import Scratch

    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    torch.manual_seed(20261126)
    head_bf16 = (torch.randn(VOCABULARY, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.04).to(torch.bfloat16)
    head_mx = mxfp8_draft_head(head_bf16)
    head_dequant = dequantize_mxfp8_rows_torch(
        head_mx.weight.values, head_mx.weight.scale_rows
    )[:, : head_mx.in_features].float()

    scratch_v = Scratch.allocate(6, 1, 6, 6, device, shard=shard, logits_dtype=torch.bfloat16)
    assert scratch_v.local_logits.dtype == torch.bfloat16
    assert scratch_v.logits.dtype == torch.bfloat16

    h_verify = (torch.randn(6, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    h_prompt = (torch.randn(64, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    scoring = PromptScoring(64, device, frame=frame)
    targets = torch.randint(0, VOCABULARY, (64,), dtype=torch.int32, device=device)
    scoring.outputs.targets.copy_(targets)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="hy4-mxfp8-head-unit", workload_schema="mxfp8-head", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        vocab_proj = PreparedVocabularyProjection(
            scratch_v.hidden,
            head_mx,
            scratch_v.local_logits,
            scratch_v.logits,
            runtime=None,
            coordinator=None,
            session=session,
            name="target_head",
            workspace=arena,
        ).functional(session=session)
        prompt_op = scoring.prepare(
            h_prompt,
            head_mx,
            vocabulary=VOCABULARY,
            session=session,
            coordinator=None,
            name="target_prompt",
            logits_dtype=torch.bfloat16,
            activation_mode="a16",
        )
        session.tune()

        # Verify both target generation and T=64 prompt scoring prepared in A16 mode (not A8).
        for proj, src in ((vocab_proj.projection, h_verify), (prompt_op.parts[0][2], h_prompt)):
            state = require_prepared(proj.plan, "gemm.blockscaled_precision", device)
            if hasattr(state, "resolve"):
                state = state.resolve(src)
            assert state.config.mode == "a16", state.config.mode

        # Verify generation logits (BF16 output, A16 activation mode) against dequantized MXFP8 and BF16 refs.
        logits = vocab_proj(h_verify)
        assert logits.dtype == torch.bfloat16 and logits.shape == (6, VOCABULARY)
        assert torch.isfinite(logits).all()
        ref_v_mx = F.linear(h_verify.float(), head_dequant)
        ref_v_bf16 = F.linear(h_verify.float(), head_bf16.float())
        assert _relative_error(logits, ref_v_mx) < 0.008
        assert _relative_error(logits, ref_v_bf16) < 0.035
        p_ref = F.softmax(ref_v_bf16, dim=-1)
        kl = float((p_ref * (F.log_softmax(ref_v_bf16, dim=-1) - F.log_softmax(logits.float(), dim=-1))).sum(-1).mean())
        assert kl < 0.005
        assert torch.equal(logits.argmax(dim=-1), ref_v_mx.argmax(dim=-1))

        # Verify blocked prompt scoring at T=64 against exact dequantized MXFP8 log-softmax.
        prompt_op(h_prompt)
        torch.cuda.synchronize(device)
        out = scoring.outputs.values[0]
        assert torch.equal(out[:, 0], targets)
        actual_lp = out[:, 1].view(torch.float32)
        actual_top1_id = out[:, 3]
        actual_top1_lp = out[:, 4].view(torch.float32)
        assert torch.isfinite(actual_lp).all() and torch.isfinite(actual_top1_lp).all()

        ref_p_mx = F.log_softmax(F.linear(h_prompt.float(), head_dequant), dim=-1)
        ref_target_lp = ref_p_mx[torch.arange(64, device=device), targets.long()]
        ref_top1_lp, ref_top1_id = ref_p_mx.max(dim=-1)
        assert float((actual_lp - ref_target_lp).abs().max()) < 0.02
        assert float((actual_top1_lp - ref_top1_lp).abs().max()) < 0.02
        # Every selected top-1 token must match the FP32 dequantized maximum within BF16 logit rounding.
        actual_top1_ref_lp = ref_p_mx[torch.arange(64, device=device), actual_top1_id.long()]
        assert float((ref_top1_lp - actual_top1_ref_lp).abs().max()) < 0.02


@torch.no_grad()
def test_dense_mxfp8_defaults_to_a16_at_prefill_width_cuda(tmp_path):
    """Verify selective prefill-only W8A8 on large MXFP8 shapes (>= 14M weights) while small shapes and decode stay A16."""
    from b12x.preparation.types import require_prepared
    from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.hy4_flash.weights import DenseMLPWeights

    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    bf16_attn = _random_attention_weights(SWA_HEADS, device, seed=6101)
    mx_attn = dict(bf16_attn)
    mx_attn["qkv_a"] = quantize_bf16_linear_as_mxfp8(
        torch.cat((bf16_attn["qkv_a"], bf16_attn["gate"]), dim=0), retain_scale_rows=False
    )
    mx_attn["gate"] = None
    mx_attn["fused_gate"] = True
    mx_attn["q_b"] = quantize_bf16_linear_as_mxfp8(bf16_attn["q_b"], retain_scale_rows=False)
    mx_attn["o_proj"] = quantize_bf16_linear_as_mxfp8(bf16_attn["o_proj"], retain_scale_rows=False)

    gen = torch.Generator(device=device).manual_seed(6102)
    bf16_gu = (torch.randn(2 * 1536, HIDDEN_SIZE, generator=gen, device=device) * 0.03).to(torch.bfloat16)
    bf16_dn = (torch.randn(HIDDEN_SIZE, 1536, generator=gen, device=device) * 0.03).to(torch.bfloat16)
    mx_mlp = DenseMLPWeights(
        mlp=MLPWeights(
            quantize_bf16_linear_as_mxfp8(bf16_gu, retain_scale_rows=False),
            quantize_bf16_linear_as_mxfp8(bf16_dn, retain_scale_rows=False),
        ),
        post_fc2_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
    )

    tokens = 256
    x = (torch.randn(tokens, HIDDEN_SIZE, generator=gen, device=device) * 0.25).to(torch.bfloat16)
    x_dec = x[:1].contiguous()
    pool = ContinuationPool.allocate(cfg, 2, 2, device, dfly=False)
    attn_scratch = AttentionScratch.allocate(tokens, 1, tokens, device)
    dec_scratch = AttentionScratch.allocate(1, 1, 1, device)
    moe_scratch = MoEScratch.allocate(tokens, device, dense_width=1536)
    meta = _single_request_metadata(list(range(tokens)), start=0, state_row=1, pages=2, device=device)
    meta_dec = _single_request_metadata([tokens], start=tokens, state_row=1, pages=2, device=device)

    for native, expected_small, expected_dec in ((False, "a16", "a16"), (True, "quantized", "quantized")):
        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"hy4-dense-mode-{native}",
            workload_schema="dense-mode",
            numerical_policy="default",
            autotune_effort="off",
            native_dense_activations=native,
        ) as session:
            session.register_scratch(arena)
            attn = PreparedSlidingAttention(
                2, mx_attn, x, attn_scratch, meta, pool, rotary,
                mode="prefill", eps=1e-5, session=session, name=f"swa_pre_{native}", workspace=arena,
            )
            attn_dec = PreparedSlidingAttention(
                2, mx_attn, x_dec, dec_scratch, meta_dec, pool, rotary,
                mode="decode", eps=1e-5, session=session, name=f"swa_dec_{native}", workspace=arena,
            )
            mlp = PreparedDenseMLP(
                mx_mlp, x, moe_scratch, eps=1e-5, session=session, name=f"mlp_{native}", workspace=arena, mode="prefill",
            )
            session.tune()
            # Large prefill projections (>= 14M weights) always use quantized W8A8 on prefill.
            for proj, src, expected_mode in (
                (attn.qkv_a, x, "quantized"),
                (attn.q_b, attn_scratch.q_resid, "quantized"),
                (attn.o_proj, attn_scratch.expanded_swa.view(tokens, -1), "quantized"),
                # Decode projections stay A16 unless --native-dense-activations is explicitly set.
                (attn_dec.qkv_a, x_dec, expected_dec),
                (attn_dec.q_b, dec_scratch.q_resid, expected_dec),
                (attn_dec.o_proj, dec_scratch.expanded_swa.view(1, -1), expected_dec),
                # Small MXFP8 projections (< 14M weights) stay A16 even on prefill unless native is set.
                (mlp.mlp.up_projection, x, expected_small),
                (mlp.mlp.down_projection, moe_scratch.dense_mlp.intermediate, expected_small),
            ):
                if getattr(proj, "is_fused_swiglu_down", False) or getattr(
                    proj, "is_fused_sigmoid_mul_proj", False
                ):
                    assert expected_mode == "quantized"
                    require_prepared(proj.plan, proj.plan.component_id, device)
                    continue
                assert proj.activation_mode == expected_mode
                state = require_prepared(proj.plan, "gemm.blockscaled_precision", device)
                if hasattr(state, "resolve"):
                    state = state.resolve(src)
                assert state.config.mode == expected_mode, (proj.activation_mode, state.config.mode)
            pool.clear_for_preparation()
            out_a, _, _ = attn(x, meta)
            out_d, _, _ = attn_dec(x_dec, meta_dec)
            out_m = mlp(x)
            assert torch.isfinite(out_a).all() and torch.isfinite(out_d).all() and torch.isfinite(out_m).all()


@torch.no_grad()
def test_dfly21_fuse012_sample_from_anchor_and_logit_correction_cuda(tmp_path):
    """Verify full 5-layer DFly2.1 (fuse012, query_width=7, batched head, logit_correction + slot_scale) on CUDA."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.hy4_flash.dfly import PreparedDFlyDraft
    from hyperflare_recipes.recipes.hy4_flash.weights import DFlyLayerWeights, DFlyWeights

    device = torch.device("cuda:0")
    engram_hvs = {
        str(lid): [[101, 103, 107, 109, 113, 127, 131, 137], [139, 149, 151, 157, 163, 167, 173, 179]]
        for lid in (2, 12, 22, 32)
    }
    layer_types = [
        "indexed_attention" if i < 2 or (i - 1) % 4 == 0 else "sliding_attention"
        for i in range(42)
    ]
    raw = {
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [25, 29, 33, 37, 41],
        "dfly_target_index_layer": [25, 29, 33, 37, 41],
        "dfly_target_index_topk": 2048,
        "dfly_mask_token_id": 120009,
        "dfly_intermediate_size": 1024,
        "dfly_block_size": 8,
        "dfly_attn_causal": True,
        "dfly_attn_post_proj_norm": True,
        "dfly_mtp_fusion": "fuse012",
        "dfly_use_mtp_fuse012": True,
        "dfly_enable_hidden_correction": False,
        "dfly_enable_logit_correction": True,
        "dfly_logit_correction_rank": 128,
        "dfly_logit_correction_intermediate_size": 1024,
        "dfly_logit_correction_num_slots": 7,
        "dfly_sample_from_anchor": True,
        "dfly_rms_norm_eps": 1e-5,
        "dfly_has_own_lm_head": False,
        "dfly_mlp_type": "dense",
        "dfly_enable_ihc": False,
        "text_config": {
            "vocab_size": 120832,
            "hidden_size": HIDDEN_SIZE,
            "num_hidden_layers": 42,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "rms_norm_eps": 1e-5,
            "q_lora_rank": Q_LORA_RANK,
            "kv_lora_rank": KV_LORA_RANK,
            "qk_nope_head_dim": QK_NOPE_HEAD_DIM,
            "qk_rope_head_dim": QK_ROPE_HEAD_DIM,
            "v_head_dim": V_HEAD_DIM,
            "num_attention_heads": SPARSE_HEADS,
            "swa_num_attention_heads": SWA_HEADS,
            "sliding_window": SWA_WINDOW,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "routed_expert_hidden_size": 1536,
            "moe_intermediate_size": 1536,
            "intermediate_size": 13824,
            "routed_scaling_factor": 3.998,
            "norm_topk_prob": True,
            "swiglu_limit": 10.0,
            "eos_token_id": 120025,
            "pad_token_id": 120002,
            "engram_pad_id": 120002,
            "engram_seed": 0,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_layer_head_vocab_sizes": engram_hvs,
            "layer_types": layer_types,
            "rope_parameters": {
                "indexed_attention": {"rope_theta": 10000000.0, "mrope_section": [12, 10, 10]},
                "sliding_attention": {"rope_theta": 10000.0, "mrope_section": [12, 10, 10]},
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    cfg = ModelConfig.load(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)

    gen = torch.Generator(device=device).manual_seed(4100)
    bf16 = lambda *s, scale=0.02: (torch.randn(s, generator=gen, device=device) * scale).to(torch.bfloat16)

    dfly_layers = tuple(
        DFlyLayerWeights(
            attention=_random_attention_weights(SPARSE_HEADS, device, seed=4110 + i),
            mlp=MLPWeights(gate_up=bf16(2 * 1024, HIDDEN_SIZE), down=bf16(HIDDEN_SIZE, 1024)),
            input_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
            post_attn_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        )
        for i in range(5)
    )
    draft_w = DFlyWeights(
        layers=dfly_layers,
        final_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_enorm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_hnorm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_eh_proj=bf16(HIDDEN_SIZE, 2 * HIDDEN_SIZE),
        mtp_gate=bf16(HIDDEN_SIZE, scale=0.3),
        mtp_gate1=bf16(HIDDEN_SIZE, scale=0.2),
        mtp_gate2=bf16(HIDDEN_SIZE, scale=0.1),
        lc_hidden_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        lc_embed_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        lc_gate_up=bf16(2 * 1024, 2 * HIDDEN_SIZE),
        lc_down=bf16(128, 1024),
        lc_out_proj=bf16(120832, 128),
        lc_slot_scale=torch.linspace(0.6, 1.3, 7, dtype=torch.bfloat16, device=device),
    )
    embedding = bf16(120832, HIDDEN_SIZE, scale=0.1)
    head = bf16(120832, HIDDEN_SIZE, scale=0.02)
    weights = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=embedding,
        head=head,
        draft=draft_w,
    )

    pool = ContinuationPool.allocate(cfg, 3, 4, device, dfly=True)
    hist_len = 16
    # Populate target KV caches for the 5 reused sparse layers (25, 29, 33, 37, 41) for request state_row=1.
    hist_records = {}
    for d, kv_layer in enumerate(cfg.draft.target_kv_layers):
        kn = bf16(hist_len, KV_LORA_RANK, scale=0.5)
        kr = bf16(hist_len, QK_ROPE_HEAD_DIM, scale=0.5)
        recs = pack_glm_nsa_records(kn, kr)
        hist_records[kv_layer] = recs
        cache = pool.latent_cache(kv_layer).view(-1, recs.shape[-1])
        # Place logical tokens 0..hist_len-1 on physical page 1 (slots PAGE_TOKENS .. PAGE_TOKENS + hist_len - 1).
        cache[PAGE_TOKENS : PAGE_TOKENS + hist_len].copy_(recs)
    target_h = bf16(HIDDEN_SIZE, scale=0.3)
    pool.last_hidden[1].copy_(target_h)
    saved_idx = torch.full((5, 2048), -1, dtype=torch.int32, device=device)
    saved_idx[:, :hist_len] = torch.arange(hist_len, dtype=torch.int32, device=device)[None, :]
    pool.region("dfly_target_indices")[1].copy_(saved_idx)

    batch, verify_width = 2, 8
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="hy41-dfly21-unit", workload_schema="dfly21", numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        draft = PreparedDFlyDraft(
            weights,
            pool,
            batch=batch,
            width=verify_width,
            session=session,
            name="dfly21",
            workspace=arena,
            max_cache_pages=4,
        )
        assert draft.query_width == 7 and draft.num_steps == 7 and draft.slot_offset == 0
        session.tune()

        anchors = torch.tensor([42, 0], dtype=torch.int64, device=device)
        before = torch.tensor([hist_len, 0], dtype=torch.int64, device=device)
        state_rows = torch.tensor([1, 0], dtype=torch.int64, device=device)
        page_tables = torch.full((batch, 4), -1, dtype=torch.int32, device=device)
        page_tables[0, 0] = 1
        active = torch.tensor([True, False], dtype=torch.bool, device=device)

        kv_snapshots = {l: pool.latent_cache(l).clone() for l in cfg.draft.target_kv_layers}
        block_h = draft.encode_block(anchors, before, None, state_rows, page_tables, active)
        assert block_h.shape == (batch, 7, HIDDEN_SIZE)
        # Verify zero mutation of target KV caches.
        for l, snap in kv_snapshots.items():
            assert torch.equal(pool.latent_cache(l), snap)

        step_h, base_logits = draft.compute_base_logits(block_h)
        assert step_h.shape == (7, batch, HIDDEN_SIZE)
        assert base_logits.shape == (7, batch, 120832)

        # Independent exact FP32 PyTorch reference for row 0 (active request).
        rms = lambda t, w: (t.float() * torch.rsqrt(t.float().square().mean(-1, keepdim=True) + 1e-5)).to(t.dtype) * w
        ref_ids = torch.full((7,), cfg.draft.mask_token_id, dtype=torch.int64, device=device)
        ref_ids[0] = anchors[0]
        ref_embeds = embedding[ref_ids].clone()
        ref_fused = F.linear(
            torch.cat((rms(ref_embeds[0:1], draft_w.mtp_enorm), rms(target_h[None], draft_w.mtp_hnorm)), dim=-1),
            draft_w.mtp_eh_proj,
        )[0]
        ref_embeds[0] = ref_embeds[0] + draft_w.mtp_gate * ref_fused
        ref_embeds[1] = ref_embeds[1] + draft_w.mtp_gate1 * ref_fused
        ref_embeds[2] = ref_embeds[2] + draft_w.mtp_gate2 * ref_fused
        ref_pos = torch.arange(hist_len, hist_len + 7, dtype=torch.int64, device=device)
        ref_cos, ref_sin = rotary.cos_sin(ref_pos, indexed=True, dtype=ref_embeds.dtype)
        ref_h = ref_embeds
        for d, kv_layer in enumerate(cfg.draft.target_kv_layers):
            ref_h = _reference_dfly_layer(ref_h, hist_records[kv_layer], dfly_layers[d], ref_cos, ref_sin, rotary)
        ref_h = rms(ref_h, draft_w.final_norm)
        assert _relative_error(block_h[0], ref_h) < 0.02

        prev = anchors.clone()
        for step in range(7):
            actual_logits = draft.correct_step_logits(base_logits[step], step_h[step], prev, step)
            ref_base = F.linear(ref_h[step : step + 1].float(), head.float())[0]
            ref_comb = torch.cat(
                (rms(ref_h[step : step + 1], draft_w.lc_hidden_norm), rms(embedding[prev[0:1]], draft_w.lc_embed_norm)),
                dim=-1,
            )
            rg, ru = F.linear(ref_comb, draft_w.lc_gate_up).chunk(2, dim=-1)
            rlow = F.linear((F.silu(rg.float()) * ru.float()).to(torch.bfloat16), draft_w.lc_down)
            rlow = rlow * draft_w.lc_slot_scale[step].to(rlow.dtype)
            ref_logits = ref_base + F.linear(rlow.float(), draft_w.lc_out_proj.float())[0]
            assert _relative_error(actual_logits[0], ref_logits) < 0.025
            prev = actual_logits.argmax(dim=-1)


@torch.no_grad()
def test_bf12_csr_lm_head_and_dfly21_parity_cuda(tmp_path):
    """Verify bit-exact BF12+CSR target lm_head, prompt scoring, and full 5-layer DFly2.1 on SM120."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.bf12_csr import (
        pack_bf12_csr_head,
        with_bf12_csr_compilation_variant,
    )
    from hyperflare_recipes.components.prompt_logprobs import PromptScoring
    from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.hy4_flash.config import VOCABULARY
    from hyperflare_recipes.recipes.hy4_flash.decoder import Scratch
    from hyperflare_recipes.recipes.hy4_flash.dfly import PreparedDFlyDraft
    from hyperflare_recipes.recipes.hy4_flash.weights import DFlyLayerWeights, DFlyWeights

    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    torch.manual_seed(20261224)

    # 1. Target lm_head + blocked prompt scoring parity vs FP32 reference.
    head_bf16 = (torch.randn(VOCABULARY, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.04).to(torch.bfloat16)
    head_bf12 = pack_bf12_csr_head(head_bf16)
    h_verify = (torch.randn(8, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    h_prompt = (torch.randn(64, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    scratch_v = Scratch.allocate(8, 1, 8, 8, device, shard=shard, logits_dtype=torch.float32)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    scoring = PromptScoring(64, device, frame=frame)
    targets = torch.randint(0, VOCABULARY, (64,), dtype=torch.int32, device=device)
    scoring.outputs.targets.copy_(targets)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="hy41-bf12-head", workload_schema="bf12-head", numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        vocab_proj = PreparedVocabularyProjection(
            scratch_v.hidden,
            head_bf12,
            scratch_v.local_logits,
            scratch_v.logits,
            runtime=None,
            coordinator=None,
            session=session,
            name="bf12_target_head",
            workspace=arena,
        ).functional(session=session)
        prompt_op = scoring.prepare(
            h_prompt,
            head_bf12,
            vocabulary=VOCABULARY,
            session=session,
            coordinator=None,
            name="bf12_target_prompt",
            logits_dtype=torch.float32,
            activation_mode="a16",
        )
        session.tune()

        assert with_bf12_csr_compilation_variant("shared", vocab_proj).startswith("shared.bf12.")
        logits = vocab_proj(h_verify)
        assert logits.dtype == torch.float32 and logits.shape == (8, VOCABULARY)
        ref_v = F.linear(h_verify.float(), head_bf16.float())
        assert _relative_error(logits, ref_v) < 1e-4
        assert torch.equal(logits.argmax(dim=-1), ref_v.argmax(dim=-1))

        prompt_op(h_prompt)
        torch.cuda.synchronize(device)
        out = scoring.outputs.values[0]
        actual_lp = out[:, 1].view(torch.float32)
        actual_top1_id = out[:, 3]
        actual_top1_lp = out[:, 4].view(torch.float32)
        ref_p = F.log_softmax(F.linear(h_prompt.float(), head_bf16.float()), dim=-1)
        ref_target_lp = ref_p[torch.arange(64, device=device), targets.long()]
        ref_top1_lp, ref_top1_id = ref_p.max(dim=-1)
        assert float((actual_lp - ref_target_lp).abs().max()) < 1e-3
        assert float((actual_top1_lp - ref_top1_lp).abs().max()) < 1e-3
        assert torch.equal(actual_top1_id, ref_top1_id.to(torch.int32))

    # 2. Full 5-layer DFly2.1 BF12+CSR body + head parity vs BF16 DFly2.1 on identical weights.
    engram_hvs = {
        str(lid): [[101, 103, 107, 109, 113, 127, 131, 137], [139, 149, 151, 157, 163, 167, 173, 179]]
        for lid in (2, 12, 22, 32)
    }
    layer_types = ["indexed_attention" if i < 2 or (i - 1) % 4 == 0 else "sliding_attention" for i in range(42)]
    raw = {
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [25, 29, 33, 37, 41],
        "dfly_target_index_layer": [25, 29, 33, 37, 41],
        "dfly_target_index_topk": 2048,
        "dfly_mask_token_id": 120009,
        "dfly_intermediate_size": 1024,
        "dfly_block_size": 8,
        "dfly_attn_causal": True,
        "dfly_attn_post_proj_norm": True,
        "dfly_mtp_fusion": "fuse012",
        "dfly_use_mtp_fuse012": True,
        "dfly_enable_hidden_correction": False,
        "dfly_enable_logit_correction": True,
        "dfly_logit_correction_rank": 128,
        "dfly_logit_correction_intermediate_size": 1024,
        "dfly_logit_correction_num_slots": 7,
        "dfly_sample_from_anchor": True,
        "dfly_rms_norm_eps": 1e-5,
        "dfly_has_own_lm_head": False,
        "dfly_mlp_type": "dense",
        "dfly_enable_ihc": False,
        "text_config": {
            "vocab_size": 120832,
            "hidden_size": HIDDEN_SIZE,
            "num_hidden_layers": 42,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "rms_norm_eps": 1e-5,
            "q_lora_rank": Q_LORA_RANK,
            "kv_lora_rank": KV_LORA_RANK,
            "qk_nope_head_dim": QK_NOPE_HEAD_DIM,
            "qk_rope_head_dim": QK_ROPE_HEAD_DIM,
            "v_head_dim": V_HEAD_DIM,
            "num_attention_heads": SPARSE_HEADS,
            "swa_num_attention_heads": SWA_HEADS,
            "sliding_window": SWA_WINDOW,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "routed_expert_hidden_size": 1536,
            "moe_intermediate_size": 1536,
            "intermediate_size": 13824,
            "routed_scaling_factor": 3.998,
            "norm_topk_prob": True,
            "swiglu_limit": 10.0,
            "eos_token_id": 120025,
            "pad_token_id": 120002,
            "engram_pad_id": 120002,
            "engram_seed": 0,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_layer_head_vocab_sizes": engram_hvs,
            "layer_types": layer_types,
            "rope_parameters": {
                "indexed_attention": {"rope_theta": 10000000.0, "mrope_section": [12, 10, 10]},
                "sliding_attention": {"rope_theta": 10000.0, "mrope_section": [12, 10, 10]},
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    cfg = ModelConfig.load(tmp_path)

    gen = torch.Generator(device=device).manual_seed(4200)
    bf16 = lambda *s, scale=0.02: (torch.randn(s, generator=gen, device=device) * scale).to(torch.bfloat16)

    bf16_layers = tuple(
        DFlyLayerWeights(
            attention=_random_attention_weights(SPARSE_HEADS, device, seed=4210 + i),
            mlp=MLPWeights(gate_up=bf16(2 * 1024, HIDDEN_SIZE), down=bf16(HIDDEN_SIZE, 1024)),
            input_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
            post_attn_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        )
        for i in range(5)
    )
    bf16_draft_w = DFlyWeights(
        layers=bf16_layers,
        final_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_enorm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_hnorm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_eh_proj=bf16(HIDDEN_SIZE, 2 * HIDDEN_SIZE),
        mtp_gate=bf16(HIDDEN_SIZE, scale=0.3),
        mtp_gate1=bf16(HIDDEN_SIZE, scale=0.2),
        mtp_gate2=bf16(HIDDEN_SIZE, scale=0.1),
        lc_hidden_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        lc_embed_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        lc_gate_up=bf16(2 * 1024, 2 * HIDDEN_SIZE),
        lc_down=bf16(128, 1024),
        lc_out_proj=bf16(120832, 128),
        lc_slot_scale=torch.linspace(0.6, 1.3, 7, dtype=torch.bfloat16, device=device),
    )

    def _pack_attn(a):
        packed = dict(a)
        for key in ("qkv_a", "q_b", "gate", "o_proj"):
            if packed.get(key) is not None:
                packed[key] = pack_bf12_csr_head(packed[key])
        return packed

    bf12_layers = tuple(
        DFlyLayerWeights(
            attention=_pack_attn(l.attention),
            mlp=MLPWeights(gate_up=pack_bf12_csr_head(l.mlp.gate_up), down=pack_bf12_csr_head(l.mlp.down)),
            input_norm=l.input_norm,
            post_attn_norm=l.post_attn_norm,
        )
        for l in bf16_layers
    )
    bf12_draft_w = DFlyWeights(
        layers=bf12_layers,
        final_norm=bf16_draft_w.final_norm,
        mtp_enorm=bf16_draft_w.mtp_enorm,
        mtp_hnorm=bf16_draft_w.mtp_hnorm,
        mtp_eh_proj=pack_bf12_csr_head(bf16_draft_w.mtp_eh_proj),
        mtp_gate=bf16_draft_w.mtp_gate,
        mtp_gate1=bf16_draft_w.mtp_gate1,
        mtp_gate2=bf16_draft_w.mtp_gate2,
        lc_hidden_norm=bf16_draft_w.lc_hidden_norm,
        lc_embed_norm=bf16_draft_w.lc_embed_norm,
        lc_gate_up=pack_bf12_csr_head(bf16_draft_w.lc_gate_up),
        lc_down=pack_bf12_csr_head(bf16_draft_w.lc_down),
        lc_out_proj=pack_bf12_csr_head(bf16_draft_w.lc_out_proj),
        lc_slot_scale=bf16_draft_w.lc_slot_scale,
    )

    embedding = bf16(120832, HIDDEN_SIZE, scale=0.1)
    pool = ContinuationPool.allocate(cfg, 3, 4, device, dfly=True)
    hist_len = 16
    for kv_layer in cfg.draft.target_kv_layers:
        recs = pack_glm_nsa_records(bf16(hist_len, KV_LORA_RANK, scale=0.5), bf16(hist_len, QK_ROPE_HEAD_DIM, scale=0.5))
        pool.latent_cache(kv_layer).view(-1, recs.shape[-1])[PAGE_TOKENS : PAGE_TOKENS + hist_len].copy_(recs)
    pool.last_hidden[1].copy_(bf16(HIDDEN_SIZE, scale=0.3))
    saved_idx = torch.full((5, 2048), -1, dtype=torch.int32, device=device)
    saved_idx[:, :hist_len] = torch.arange(hist_len, dtype=torch.int32, device=device)[None, :]
    pool.region("dfly_target_indices")[1].copy_(saved_idx)

    anchors = torch.tensor([42, 0], dtype=torch.int64, device=device)
    before = torch.tensor([hist_len, 0], dtype=torch.int64, device=device)
    state_rows = torch.tensor([1, 0], dtype=torch.int64, device=device)
    page_tables = torch.full((2, 4), -1, dtype=torch.int32, device=device)
    page_tables[0, 0] = 1
    active = torch.tensor([True, False], dtype=torch.bool, device=device)

    def _run_draft(head_w, draft_w, tag, shared_bh=None):
        weights = SimpleNamespace(config=cfg, shard=shard, embedding=embedding, head=head_w, draft=draft_w)
        a = ScratchArena(device)
        with RecordedPreparationSession(
            device=device, checkpoint=f"hy41-{tag}", workload_schema=tag, numerical_policy="default",
            autotune_effort="off",
        ) as sess:
            sess.register_scratch(a)
            draft = PreparedDFlyDraft(weights, pool, batch=2, width=8, session=sess, name=tag, workspace=a, max_cache_pages=4)
            sess.tune()
            bh = draft.encode_block(anchors, before, None, state_rows, page_tables, active)
            # Also evaluate logit-correction head on a shared block_hidden so head parity is isolated
            # from 5-layer chaotic BF16 ULP amplification.
            head_bh = bh if shared_bh is None else shared_bh
            sh, bl = draft.compute_base_logits(head_bh)
            step_logits = []
            prev = anchors.clone()
            for step in range(7):
                lg = draft.correct_step_logits(bl[step], sh[step], prev, step)
                step_logits.append(lg[0].float().clone())
                prev = lg.argmax(dim=-1)
            return bh.clone(), step_logits, with_bf12_csr_compilation_variant("shared", *draft.bf12_targets())

    bh_bf16, lg_bf16, var_bf16 = _run_draft(head_bf16, bf16_draft_w, "dfly21-bf16")
    bh_bf12, lg_bf12, var_bf12 = _run_draft(head_bf12, bf12_draft_w, "dfly21-bf12", shared_bh=bh_bf16)
    assert var_bf16 == "shared"
    assert var_bf12.startswith("shared.bf12.")
    # 5 stacked nonlinear BF16 layers amplify single-ULP FMA-order differences to ~1.3% relative L2.
    assert _relative_error(bh_bf12[0], bh_bf16[0]) < 0.02
    for step, (a_lg, b_lg) in enumerate(zip(lg_bf12, lg_bf16, strict=True)):
        assert _relative_error(a_lg, b_lg) < 2e-3, f"step {step} BF12 vs BF16 rel_err={_relative_error(a_lg, b_lg)}"
        assert int(a_lg.argmax()) == int(b_lg.argmax()), f"step {step} top-1 mismatch"


@torch.no_grad()
def test_swa_unabsorbed_prefill_parity_split_mxfp8_and_cuda_graph(tmp_path):
    """Verify unabsorbed SWA-512 varlen prefill across start_pos, partial tails, inactive rows,
    split MXFP8 kv_b shared with decode, and compiled CUDA graph capture/replay."""
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    weights = _random_attention_weights(SWA_HEADS, device, seed=314)
    # Build split-layout BF16 and MXFP8 kv_b sharing exact weights with decode.
    kv_b_raw = weights["kv_b"]
    kv_b_view = kv_b_raw.view(SWA_HEADS, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
    kv_b_split = torch.cat(
        (
            kv_b_view[:, :QK_NOPE_HEAD_DIM].reshape(SWA_HEADS * QK_NOPE_HEAD_DIM, KV_LORA_RANK),
            kv_b_view[:, QK_NOPE_HEAD_DIM:].reshape(SWA_HEADS * V_HEAD_DIM, KV_LORA_RANK),
        ),
        dim=0,
    ).contiguous()
    w_bf16_split = {**weights, "kv_b": kv_b_split, "kv_b_split_layout": True}
    w_mxfp8_split = {
        **weights,
        "kv_b": quantize_bf16_linear_as_mxfp8(kv_b_split, retain_scale_rows=True),
        "kv_b_split_layout": True,
    }

    total_len = 800
    chunk = 512
    torch.manual_seed(99)
    x_full = (torch.randn(total_len, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    ref_full = _reference_mla_attention(x_full, weights, rotary, heads=SWA_HEADS, indexed=False, window=SWA_WINDOW)

    for label, w_cur, tol in (("bf16", w_bf16_split, 0.015), ("mxfp8", w_mxfp8_split, 0.05)):
        pool = ContinuationPool.allocate(cfg, 3, 4, device, dfly=False)
        arena = ScratchArena(device)
        examples: dict = {}
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"swa-unabs-{label}",
            workload_schema=f"swa-unabs-{label}",
            numerical_policy="default",
            autotune_effort="off",
        ) as sess:
            sess.register_scratch(arena)
            m_pre = Metadata.allocate(chunk, 1, 4, device, max_query_tokens=chunk)
            sc_pre = AttentionScratch.allocate(chunk, 1, chunk, device)
            prefill = PreparedSlidingAttention(
                2,
                w_cur,
                torch.zeros(chunk, HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
                sc_pre,
                m_pre,
                pool,
                rotary,
                mode="prefill",
                eps=1e-5,
                session=sess,
                name=f"swa_{label}_pre",
                workspace=arena,
                examples=examples,
            )
            assert prefill.use_unabsorbed is True

            m_dec = Metadata.allocate(1, 1, 4, device, max_query_tokens=1)
            sc_dec = AttentionScratch.allocate(1, 1, 1, device)
            decode = PreparedSlidingAttention(
                2,
                w_cur,
                torch.zeros(1, HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
                sc_dec,
                m_dec,
                pool,
                rotary,
                mode="decode",
                eps=1e-5,
                session=sess,
                name=f"swa_{label}_dec",
                workspace=arena,
            )
            sess.tune()

            # Chunk 1: start=0, full 512 tokens.
            m1 = _single_request_metadata(list(range(chunk)), start=0, state_row=1, pages=4, device=device)
            out1, _, _ = prefill(x_full[:chunk], m1)
            assert _relative_error(out1, ref_full[:chunk]) < tol

            # Chunk 2: start=512, partial 287 live tokens + 225 padding rows (<0) inside 512 graph.
            live2 = total_len - chunk - 1
            x2 = torch.zeros(chunk, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
            x2[:live2].copy_(x_full[chunk : chunk + live2])
            m2 = _single_request_metadata(
                list(range(chunk, chunk + live2)) + [-1] * (chunk - live2),
                start=chunk,
                state_row=1,
                pages=4,
                device=device,
            )
            out2, _, _ = prefill(x2, m2)
            assert _relative_error(out2[:live2], ref_full[chunk : chunk + live2]) < tol
            assert torch.all(out2[live2:] == 0)

            # Decode step at pos=799 sharing the same split kv_b and committed ring.
            md = _single_request_metadata([total_len - 1], start=total_len - 1, state_row=1, pages=4, device=device)
            out_d, _, _ = decode(x_full[total_len - 1 : total_len], md)
            assert _relative_error(out_d[0], ref_full[total_len - 1]) < tol

            # Inactive request row (state_row=0, length=0): must return exact zeros and not mutate ring row 1.
            ring_before = pool.window(2)[1].clone()
            m_dead = _single_request_metadata([-1] * chunk, start=0, state_row=0, pages=4, device=device)
            out_dead, _, _ = prefill(x2, m_dead)
            assert torch.all(out_dead == 0)
            assert torch.equal(pool.window(2)[1], ring_before)

            # Compiled CUDA graph capture and replay with changing start_pos / lengths (both BF16 and MXFP8 split).
            pool.clear_for_preparation()
            x_buf = x_full[:chunk].clone()
            y_buf = torch.empty(chunk, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
            m_buf = _single_request_metadata(list(range(chunk)), start=0, state_row=1, pages=4, device=device)

            def _step():
                y_buf.copy_(prefill(x_buf, m_buf)[0])

            compiled_fn = compile_forward(_step)
            # Warmup compiled forward before graph capture.
            compiled_fn()
            pool.clear_for_preparation()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                compiled_fn()
            # Replay chunk 1 (start=0, len=512).
            pool.clear_for_preparation()
            g.replay()
            assert _relative_error(y_buf, ref_full[:chunk]) < tol
            # Replay chunk 2 (start=512, len=live2) in the same captured CUDA graph.
            x_buf.copy_(x2)
            m_buf.positions.copy_(m2.positions)
            m_buf.starts.copy_(m2.starts)
            m_buf.lengths.copy_(m2.lengths)
            m_buf.query_start_loc.copy_(m2.query_start_loc)
            g.replay()
            assert _relative_error(y_buf[:live2], ref_full[chunk : chunk + live2]) < tol
            assert torch.all(y_buf[live2:] == 0)


@torch.no_grad()
def test_swa_verify_64head_strided_mxfp8_and_direct_verify_cuda(tmp_path):
    """Verify 64-head single-launch strided MXFP8 BMM and direct-ring PreparedSwaMlaVerify on SWA verify graphs."""
    from hyperflare_recipes.components.swa_mla_prefill import PreparedSwaMlaVerify
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

    device = torch.device("cuda:0")
    cfg = _synthetic_config(tmp_path)
    rotary = InterleavedMRoPE(cfg, device)
    weights = _random_attention_weights(SWA_HEADS, device, seed=707)
    kv_b_raw = weights["kv_b"]
    kv_b_view = kv_b_raw.view(SWA_HEADS, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
    kv_b_split = torch.cat(
        (
            kv_b_view[:, :QK_NOPE_HEAD_DIM].reshape(SWA_HEADS * QK_NOPE_HEAD_DIM, KV_LORA_RANK),
            kv_b_view[:, QK_NOPE_HEAD_DIM:].reshape(SWA_HEADS * V_HEAD_DIM, KV_LORA_RANK),
        ),
        dim=0,
    ).contiguous()
    w_mxfp8 = {
        **weights,
        "kv_b": quantize_bf16_linear_as_mxfp8(kv_b_split, retain_scale_rows=True),
        "kv_b_split_layout": True,
    }

    hist = 520
    width = 8
    batch = 4
    total_tokens = batch * width
    torch.manual_seed(708)
    x_seq = (torch.randn(hist + width, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    ref_seq = _reference_mla_attention(x_seq, weights, rotary, heads=SWA_HEADS, indexed=False, window=SWA_WINDOW)

    pool = ContinuationPool.allocate(cfg, 6, 8, device, dfly=False)
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="swa-verify-64h-mxfp8",
        workload_schema="swa-verify-64h",
        numerical_policy="default",
        autotune_effort="off",
    ) as sess:
        sess.register_scratch(arena)
        m_pre = Metadata.allocate(hist, 1, 8, device, max_query_tokens=hist)
        sc_pre = AttentionScratch.allocate(hist, 1, hist, device)
        prefill = PreparedSlidingAttention(
            2, w_mxfp8, torch.zeros(hist, HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
            sc_pre, m_pre, pool, rotary, mode="prefill", eps=1e-5, session=sess, name="swa_pre", workspace=arena,
        )
        m_ver = Metadata.allocate(total_tokens, batch, 8, device, max_query_tokens=width)
        sc_ver = AttentionScratch.allocate(total_tokens, batch, width, device)
        verify = PreparedSlidingAttention(
            2, w_mxfp8, torch.zeros(total_tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
            sc_ver, m_ver, pool, rotary, mode="verify", eps=1e-5, session=sess, name="swa_ver", workspace=arena,
        )
        assert not isinstance(verify.query_absorption, tuple)
        assert not isinstance(verify.value_expansion, tuple)
        assert verify.use_direct_verify is True
        assert isinstance(verify.attention, PreparedSwaMlaVerify)
        sess.tune()

        # Seed ring history for active rows 1 and 2 via prefill.
        for state_row in (1, 2):
            m_seed = _single_request_metadata(list(range(hist)), start=0, state_row=state_row, pages=8, device=device)
            prefill(x_seq[:hist], m_seed)

        # Build a 4-row verify batch: rows 0 & 1 active (state_rows 1 & 2), rows 2 & 3 inactive (state_row 0).
        m_run = Metadata.allocate(total_tokens, batch, 8, device, max_query_tokens=width)
        m_run.state_rows.copy_(torch.tensor([1, 2, 0, 0], dtype=torch.int32, device=device))
        m_run.starts.copy_(torch.tensor([hist, hist, 0, 0], dtype=torch.int32, device=device))
        m_run.lengths.copy_(torch.tensor([width, width, 0, 0], dtype=torch.int32, device=device))
        m_run.query_start_loc.copy_(torch.tensor([0, width, 2 * width, 2 * width, 2 * width], dtype=torch.int32, device=device))
        pos = torch.full((total_tokens,), -1, dtype=torch.int64, device=device)
        pos[:width] = torch.arange(hist, hist + width, dtype=torch.int64, device=device)
        pos[width : 2 * width] = torch.arange(hist, hist + width, dtype=torch.int64, device=device)
        m_run.positions.copy_(pos)
        req = torch.zeros((total_tokens,), dtype=torch.int32, device=device)
        req[width : 2 * width] = 1
        m_run.requests.copy_(req)
        m_run.live_counts.fill_(2 * width)

        x_ver = torch.zeros(total_tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
        x_ver[:width].copy_(x_seq[hist:])
        x_ver[width : 2 * width].copy_(x_seq[hist:])

        out_v, _, _ = verify(x_ver, m_run)
        assert _relative_error(out_v[:width], ref_seq[hist:]) < 0.05
        assert _relative_error(out_v[width : 2 * width], ref_seq[hist:]) < 0.05
        assert torch.all(out_v[2 * width :] == 0)

        # Verify compiled CUDA graph capture and replay.
        y_buf = torch.empty_like(x_ver)

        def _step():
            y_buf.copy_(verify(x_ver, m_run)[0])

        compiled_fn = compile_forward(_step)
        compiled_fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            compiled_fn()
        y_buf.zero_()
        g.replay()
        assert _relative_error(y_buf[:width], ref_seq[hist:]) < 0.05
        assert _relative_error(y_buf[width : 2 * width], ref_seq[hist:]) < 0.05
        assert torch.all(y_buf[2 * width :] == 0)


@torch.no_grad()
def test_dfly21_split_lc_gate_up_parity_bf16_and_mxfp8_cuda(tmp_path):
    """Verify hoisted split lc_gate_up_hidden + lc_gate_up_embed matches monolithic lc_gate_up across 7 steps."""
    from dataclasses import replace
    from types import SimpleNamespace
    from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.hy4_flash.dfly import PreparedDFlyDraft
    from hyperflare_recipes.recipes.hy4_flash.weights import DFlyLayerWeights, DFlyWeights

    device = torch.device("cuda:0")
    raw = {
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 5,
        "dfly_intermediate_size": 1024,
        "dfly_block_size": 8,
        "dfly_rms_norm_eps": 1e-5,
        "dfly_mask_token_id": 120009,
        "dfly_target_kv_layers": [25, 29, 33, 37, 41],
        "dfly_target_index_layer": [25, 29, 33, 37, 41],
        "dfly_target_index_topk": 2048,
        "dfly_mtp_fusion": "fuse012",
        "dfly_use_mtp_fuse012": True,
        "dfly_enable_hidden_correction": False,
        "dfly_enable_logit_correction": True,
        "dfly_logit_correction_rank": 128,
        "dfly_logit_correction_intermediate_size": 1024,
        "dfly_logit_correction_num_slots": 7,
        "dfly_sample_from_anchor": True,
        "dfly_has_own_lm_head": False,
        "dfly_mlp_type": "dense",
        "dfly_enable_ihc": False,
        "dfly_attn_post_proj_norm": True,
        "text_config": {
            "vocab_size": 120832,
            "hidden_size": HIDDEN_SIZE,
            "num_hidden_layers": 42,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "rms_norm_eps": 1e-5,
            "q_lora_rank": Q_LORA_RANK,
            "kv_lora_rank": KV_LORA_RANK,
            "qk_nope_head_dim": QK_NOPE_HEAD_DIM,
            "qk_rope_head_dim": QK_ROPE_HEAD_DIM,
            "v_head_dim": V_HEAD_DIM,
            "num_attention_heads": SPARSE_HEADS,
            "swa_num_attention_heads": SWA_HEADS,
            "sliding_window": SWA_WINDOW,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "routed_expert_hidden_size": 1536,
            "moe_intermediate_size": 1536,
            "intermediate_size": 13824,
            "routed_scaling_factor": 3.998,
            "norm_topk_prob": True,
            "swiglu_limit": 10.0,
            "eos_token_id": 120025,
            "pad_token_id": 120002,
            "engram_pad_id": 120002,
            "engram_seed": 0,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_layer_head_vocab_sizes": {
                "2": [[16] * 8, [16] * 8],
                "12": [[16] * 8, [16] * 8],
                "22": [[16] * 8, [16] * 8],
                "32": [[16] * 8, [16] * 8],
            },
            "layer_types": ["indexed_attention", "indexed_attention"]
            + ["sliding_attention", "sliding_attention", "sliding_attention", "indexed_attention"] * 10,
            "rope_parameters": {
                "indexed_attention": {"rope_theta": 10000000.0, "mrope_section": [12, 10, 10]},
                "sliding_attention": {"rope_theta": 10000.0, "mrope_section": [12, 10, 10]},
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    cfg = ModelConfig.load(tmp_path)
    gen = torch.Generator(device=device).manual_seed(4242)
    bf16 = lambda *s, scale=0.05: (torch.randn(s, generator=gen, device=device) * scale).to(torch.bfloat16)

    layer0 = DFlyLayerWeights(
        attention=_random_attention_weights(SPARSE_HEADS, device, seed=4243),
        mlp=MLPWeights(gate_up=bf16(2 * 1024, HIDDEN_SIZE), down=bf16(HIDDEN_SIZE, 1024)),
        input_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        post_attn_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
    )
    lc_full = bf16(2 * 1024, 2 * HIDDEN_SIZE)
    lc_h = lc_full[:, :HIDDEN_SIZE].contiguous()
    lc_e = lc_full[:, HIDDEN_SIZE:].contiguous()

    base_draft_w = DFlyWeights(
        layers=(layer0,) * 5,
        final_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_enorm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_hnorm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        mtp_eh_proj=bf16(HIDDEN_SIZE, 2 * HIDDEN_SIZE),
        mtp_gate=bf16(HIDDEN_SIZE, scale=0.3),
        mtp_gate1=bf16(HIDDEN_SIZE, scale=0.2),
        mtp_gate2=bf16(HIDDEN_SIZE, scale=0.1),
        lc_hidden_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        lc_embed_norm=torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device),
        lc_gate_up=lc_full,
        lc_down=bf16(128, 1024),
        lc_out_proj=bf16(120832, 128),
        lc_slot_scale=torch.linspace(0.6, 1.3, 7, dtype=torch.bfloat16, device=device),
    )
    embedding = bf16(120832, HIDDEN_SIZE, scale=0.1)
    head = bf16(120832, HIDDEN_SIZE, scale=0.02)
    pool = ContinuationPool.allocate(cfg, 3, 4, device, dfly=True)

    batch, verify_width = 4, 8
    step_hiddens = bf16(7, batch, HIDDEN_SIZE, scale=0.3)
    base_logits = bf16(7, batch, 120832, scale=0.2)
    prev_toks = torch.randint(0, 1000, (7, batch), device=device, dtype=torch.int64)

    for label, w_mono, w_split, tol in (
        (
            "bf16",
            base_draft_w,
            replace(base_draft_w, lc_gate_up=None, lc_gate_up_hidden=lc_h, lc_gate_up_embed=lc_e),
            1e-2,
        ),
        (
            "mxfp8",
            replace(base_draft_w, lc_gate_up=quantize_bf16_linear_as_mxfp8(lc_full, retain_scale_rows=False)),
            replace(
                base_draft_w,
                lc_gate_up=None,
                lc_gate_up_hidden=quantize_bf16_linear_as_mxfp8(lc_h, retain_scale_rows=False),
                lc_gate_up_embed=quantize_bf16_linear_as_mxfp8(lc_e, retain_scale_rows=False),
            ),
            1e-2,
        ),
    ):
        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"dfly-split-lc-{label}",
            workload_schema="dfly-split-lc",
            numerical_policy="default",
            autotune_effort="off",
        ) as sess:
            sess.register_scratch(arena)
            d_mono = PreparedDFlyDraft(
                SimpleNamespace(config=cfg, shard=TensorParallelShard(0, 1), embedding=embedding, head=head, draft=w_mono),
                pool, batch=batch, width=verify_width, session=sess, name=f"mono_{label}", workspace=arena, max_cache_pages=4,
            )
            d_split = PreparedDFlyDraft(
                SimpleNamespace(config=cfg, shard=TensorParallelShard(0, 1), embedding=embedding, head=head, draft=w_split),
                pool, batch=batch, width=verify_width, session=sess, name=f"split_{label}", workspace=arena, max_cache_pages=4,
            )
            sess.tune()
            gu_h = d_split.prepare_logit_correction_hidden(step_hiddens)
            assert gu_h is not None and gu_h.shape == (7, batch, 2 * 1024)
            for s in range(7):
                ref_lg = d_mono.correct_step_logits(base_logits[s], step_hiddens[s], prev_toks[s], s)
                got_lg = d_split.correct_step_logits(base_logits[s], step_hiddens[s], prev_toks[s], s, gu_hidden=gu_h[s])
                assert _relative_error(got_lg, ref_lg) < tol, f"{label} step {s} rel={_relative_error(got_lg, ref_lg)}"


@torch.no_grad()
def test_swa_direct_verify_splitk_and_edge_cases_cuda():
    """Verify PreparedSwaMlaVerify across split-K modes (1/2/8), non-pow2 width, empty/wrapped rings, and CUDA graphs."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.swa_mla_prefill import PreparedSwaMlaVerify, stage_swa_ring

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(7777)

    def _ref_fp32(q, win, kv_new, sink, state_rows, starts, cu_q, q_lens, max_w):
        rows = starts.numel()
        tokens, heads, d_qk = q.shape
        d_nope = KV_LORA_RANK
        stage_len = ((SWA_WINDOW - 1 + max_w + 63) // 64) * 64
        staged = torch.empty((rows, stage_len, d_qk), dtype=torch.bfloat16, device=device)
        stage_swa_ring(win, kv_new, staged, state_rows, starts, cu_q, q_lens, SWA_WINDOW)
        out = torch.zeros((tokens, heads, d_nope), dtype=torch.float32, device=device)
        for b in range(rows):
            sr = int(state_rows[b].item())
            ql = int(q_lens[b].item())
            if sr <= 0 or ql <= 0:
                continue
            c0 = int(cu_q[b].item())
            st = int(starts[b].item())
            hl = max(0, min(st, SWA_WINDOW - 1))
            kv_b = staged[b, : hl + ql].float()
            for wi in range(ql):
                key_end = hl + wi
                key_start = max(0, key_end - (SWA_WINDOW - 1))
                scores = (q[c0 + wi].float() @ kv_b[key_start : key_end + 1].T) * MLA_SCALE
                m_val = torch.maximum(scores.amax(dim=-1, keepdim=True), sink[:, None])
                e_s = torch.exp(scores - m_val)
                e_sink = torch.exp(sink[:, None] - m_val)
                probs = e_s / (e_s.sum(dim=-1, keepdim=True) + e_sink)
                out[c0 + wi] = probs @ kv_b[key_start : key_end + 1, :d_nope]
        return out

    # Cover split_k=8 (B=1 W=8), split_k=2 (B=4 W=8), split_k=1 (B=8 W=8), and non-pow2 W=6 (B=3 W=6).
    cases = (
        (1, 8, [8], [1], [1024], 1.2, 8),
        (4, 8, [8, 0, 5, 8], [1, 2, 3, 0], [1024, 500, 0, 511], 1.5, 2),
        (8, 8, [8, 0, 6, 8, 3, 8, 0, 8], [1, 2, 3, 0, 5, 6, 7, 8], [1024, 10, 0, 512, 17, 511, 0, 2048], 1.2, 1),
        (3, 6, [6, 0, 4], [1, 2, 3], [0, 100, 777], 1.0, 2),
    )
    for rows, max_w, q_lens_list, state_rows_list, starts_list, std, expected_sk in cases:
        tokens = rows * max_w
        q = (torch.randn((tokens, SWA_HEADS, SWA_WINDOW + QK_ROPE_HEAD_DIM), generator=gen, device=device) * std).to(torch.bfloat16)
        win = (torch.randn((rows + 2, SWA_WINDOW, SWA_WINDOW + QK_ROPE_HEAD_DIM), generator=gen, device=device) * std).to(torch.bfloat16)
        kv_new = (torch.randn((tokens, SWA_WINDOW + QK_ROPE_HEAD_DIM), generator=gen, device=device) * std).to(torch.bfloat16)
        sink = torch.randn((SWA_HEADS,), generator=gen, dtype=torch.float32, device=device) * 2.0 + 2.0

        q_lens = torch.tensor(q_lens_list, dtype=torch.int32, device=device)
        state_rows = torch.tensor(state_rows_list, dtype=torch.int64, device=device)
        starts = torch.tensor(starts_list, dtype=torch.int64, device=device)
        cu_q = torch.zeros(rows + 1, dtype=torch.int32, device=device)
        cu_q[1:] = torch.cumsum(q_lens, dim=0)
        meta = SimpleNamespace(
            state_rows=state_rows,
            starts=starts,
            query_start_loc=cu_q,
            lengths=q_lens,
            max_query_tokens=max_w,
        )
        out_decl = torch.empty((tokens, SWA_HEADS, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
        op = PreparedSwaMlaVerify(
            q, win, kv_new, sink, out_decl, meta, scale=MLA_SCALE, window_size=SWA_WINDOW
        ).functional()
        assert op.split_k == expected_sk

        ref = _ref_fp32(q, win, kv_new, sink, state_rows, starts, cu_q, q_lens, max_w)
        got_eager = op(q, kv_new, meta, window=win)
        assert torch.isfinite(got_eager).all()
        assert _relative_error(got_eager, ref) < 0.005, f"eager B={rows} W={max_w} rel={_relative_error(got_eager, ref)}"
        # Verify dead / null-state_row tokens are exact zero.
        for b in range(rows):
            if state_rows_list[b] <= 0 and q_lens_list[b] > 0:
                c0 = int(cu_q[b].item())
                assert torch.all(got_eager[c0 : c0 + q_lens_list[b]] == 0)
        live_tot = int(cu_q[rows].item())
        assert torch.all(got_eager[live_tot:] == 0)

        # Verify compiled CUDA graph capture + replay parity.
        buf = torch.full_like(got_eager, float("nan"))

        def _step():
            buf.copy_(op(q, kv_new, meta, window=win))

        compiled = compile_forward(_step)
        compiled()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            compiled()
        buf.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(buf).all()
        assert _relative_error(buf, ref) < 0.005, f"graph B={rows} W={max_w} rel={_relative_error(buf, ref)}"
        assert torch.all(buf[live_tot:] == 0)



def test_hy4_flash_rotary_tail_inplace_and_pack_swa_k_bit_exact():
    from hyperflare_recipes.components.swa_mla_prefill import (
        pack_swa_unabsorbed_k,
        warmup_pack_swa_unabsorbed_k,
    )
    from hyperflare_recipes.recipes.hy4_flash.rotary import (
        InterleavedMRoPE,
        rotary_tail_inplace,
        warmup_rotary_tail_inplace,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(77)

    # In-place tail-64 rotary parity (both eager and compiled CUDA graph).
    q_orig = torch.randn((512, 64, 256), generator=gen, device=device, dtype=torch.bfloat16)
    cos = torch.randn((512, 64), generator=gen, device=device, dtype=torch.bfloat16)
    sin = torch.randn((512, 64), generator=gen, device=device, dtype=torch.bfloat16)
    q_nope, q_rope = q_orig.split((192, 64), dim=-1)
    ref_q = torch.cat((q_nope, InterleavedMRoPE.apply(q_rope, cos, sin)), dim=-1).contiguous()

    q_ip = q_orig.clone()
    warmup_rotary_tail_inplace(q_ip, cos, sin, offset=192)
    rotary_tail_inplace(q_ip, cos, sin, 192)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(q_ip, ref_q, rtol=0, atol=0)

    # Vectorized 2D SWA K-pack bit-exact parity.
    kv_tot, heads = 640, 64
    k_nope = torch.randn((kv_tot, heads * 192), generator=gen, device=device, dtype=torch.bfloat16)
    k_rope = torch.randn((kv_tot, 64), generator=gen, device=device, dtype=torch.bfloat16)
    k_out = torch.empty((kv_tot, heads, 256), device=device, dtype=torch.bfloat16)
    warmup_pack_swa_unabsorbed_k(k_nope, k_rope, k_out)
    pack_swa_unabsorbed_k(k_nope, k_rope, k_out)
    torch.cuda.synchronize(device)
    k_ref = torch.cat((k_nope.view(kv_tot, heads, 192), k_rope[:, None, :].expand(-1, heads, -1)), dim=-1)
    torch.testing.assert_close(k_out, k_ref, rtol=0, atol=0)


def test_hy4_flash_fused_sigmoid_mul_proj_parity_and_cudagraph():
    from b12x.preparation import PreparationSession
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components.dense_epilogues import (
        PreparedFusedSigmoidMulProj,
        supports_fused_sigmoid_mul_mxfp8_proj,
    )
    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

    if not getattr(mxfp8, "SUPPORTS_FUSED_SIGMOID_MUL_MXFP8", False):
        pytest.skip("b12x lacks SUPPORTS_FUSED_SIGMOID_MUL_MXFP8")

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(99)
    tokens, width, out_dim = 64, 1024, 512
    x = torch.randn((tokens, width), generator=gen, device=device, dtype=torch.bfloat16)
    proj_buf = torch.randn((tokens, 256 + width), generator=gen, device=device, dtype=torch.bfloat16)
    gate = proj_buf[:, 256 : 256 + width]  # Strided view (16B aligned)
    pos = torch.arange(tokens, device=device, dtype=torch.int64)
    pos[-9:] = -1
    w = quantize_bf16_linear_as_mxfp8(
        torch.randn((out_dim, width), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    )
    out_decl = torch.empty((tokens, out_dim), device=device, dtype=torch.bfloat16)
    ws = torch.empty(32 << 20, dtype=torch.uint8, device=device)

    assert supports_fused_sigmoid_mul_mxfp8_proj(x, w, out_decl, activation_mode="quantized")

    ps = PreparationSession(device=device)
    fused = PreparedFusedSigmoidMulProj(
        x, gate, w, out_decl, positions=pos, session=ps, name="test_sigmul_o", workspace=ws
    ).functional(session=ps)
    ref_proj = QuantizedProjection(
        x, w, out_decl, session=ps, name="test_ref_o", workspace=ws, activation_mode="quantized"
    ).functional(session=ps)

    ref_gated = (torch.where((pos >= 0)[:, None], x, 0).float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    ref_gated = torch.where((pos >= 0)[:, None], ref_gated, 0).contiguous()
    ref_out = ref_proj(ref_gated)

    out_buf = torch.empty_like(ref_out)

    def _step():
        out_buf.copy_(fused(x, gate, positions=pos))

    compiled = compile_forward(_step)
    compiled()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        compiled()
    out_buf.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_buf, ref_out, rtol=0, atol=0)
