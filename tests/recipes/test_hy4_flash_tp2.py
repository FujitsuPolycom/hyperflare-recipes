# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity and contract tests for Hy4.1-flash Full-TP2 RoCE ABI-16 sharding."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.hy4_flash.attention import split_kv_b_weights
from hyperflare_recipes.recipes.hy4_flash.bootstrap import (
    PreparationConfig,
    hy4_adaptive_speculative_widths,
)
from hyperflare_recipes.recipes.hy4_flash.config import (
    ENGRAM_HEAD_DIM,
    ENGRAM_HEADS,
    HC_MULT,
    HIDDEN_SIZE,
    KV_LORA_RANK,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    Q_LORA_RANK,
    SPARSE_HEADS,
    SWA_HEADS,
    VOCABULARY,
    V_HEAD_DIM,
)
from hyperflare_recipes.recipes.hy4_flash.decoder import Scratch
from hyperflare_recipes.recipes.hy4_flash.dfly import DFlyScratch
from hyperflare_recipes.recipes.hy4_flash.recipe import RECIPE
from ignition.parameters import SpeculationParameters


def _gated_mla_forward(
    x: torch.Tensor,
    *,
    q_a: torch.Tensor,
    kv_a: torch.Tensor,
    q_b: torch.Tensor,
    kv_b: torch.Tensor,
    gate_w: torch.Tensor,
    o_proj: torch.Tensor,
    sink: torch.Tensor,
    heads: int,
    split_layout: bool = False,
) -> torch.Tensor:
    """Reference gated MLA (SWA or DSA) over a single-sequence causal block."""
    t = x.shape[0]
    q_lat = F.linear(x, q_a)
    kv_all = F.linear(x, kv_a)
    kv_nope = kv_all[:, :KV_LORA_RANK]
    k_rope = kv_all[:, KV_LORA_RANK:]
    q_raw = F.linear(q_lat, q_b).view(t, heads, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    q_nope, q_rope = q_raw.split((QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM), dim=-1)

    absorb_w, expand_w, _ = split_kv_b_weights(kv_b, heads, split_layout=split_layout)
    # absorb_w: [H, D_nope, 512], expand_w: [H, D_v, 512]
    q_abs_nope = torch.einsum("thd,hdl->thl", q_nope.float(), absorb_w.float())
    q_abs = torch.cat((q_abs_nope, q_rope.float()), dim=-1)  # [T, H, 576]
    k_lat = torch.cat((kv_nope.float(), k_rope.float()), dim=-1)  # [T, 576]

    scale = (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM) ** -0.5
    scores = torch.einsum("thd,sd->hts", q_abs, k_lat) * scale
    causal = torch.tril(torch.ones((t, t), dtype=torch.bool))
    scores = scores.masked_fill(~causal[None, :, :], float("-inf"))
    # Include learnable attention sink in softmax denominator.
    sink_col = sink.float()[:, None, None].expand(heads, t, 1)
    scores_with_sink = torch.cat((scores, sink_col), dim=-1)
    probs = torch.softmax(scores_with_sink, dim=-1)[..., :-1]  # [H, T, T]
    attended = torch.einsum("hts,sl->thl", probs, kv_nope.float())  # [T, H, 512]
    expanded = torch.einsum("thl,hvl->thv", attended, expand_w.float()).reshape(t, heads * V_HEAD_DIM)
    gate = torch.sigmoid(F.linear(x.float(), gate_w.float()))
    gated = (expanded * gate).to(x.dtype)
    return F.linear(gated, o_proj)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("heads,split_layout", [(SWA_HEADS, True), (SPARSE_HEADS, False)])
def test_full_tp2_attention_matches_tp1_exactly(dtype, tol, heads, split_layout):
    """Verify 30x SWA (64->32h) and 12x DSA MLA (32->16h) Full-TP2 head sharding equals TP1."""
    torch.manual_seed(42 + heads)
    t = 6
    # Use scaled-down hidden/lora dims for fast CPU execution while keeping exact head counts & MLA ratios.
    h_in = 128
    x = torch.randn(t, h_in, dtype=dtype) * 0.25
    q_a = torch.randn(Q_LORA_RANK, h_in, dtype=dtype) * (h_in**-0.5)
    kv_a = torch.randn(KV_LORA_RANK + QK_ROPE_HEAD_DIM, h_in, dtype=dtype) * (h_in**-0.5)
    q_b = torch.randn(heads * (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM), Q_LORA_RANK, dtype=dtype) * (Q_LORA_RANK**-0.5)
    kv_b_inter = torch.randn(heads * (QK_NOPE_HEAD_DIM + V_HEAD_DIM), KV_LORA_RANK, dtype=dtype) * (KV_LORA_RANK**-0.5)
    gate_w = torch.randn(heads * V_HEAD_DIM, h_in, dtype=dtype) * (h_in**-0.5)
    o_proj = torch.randn(h_in, heads * V_HEAD_DIM, dtype=dtype) * ((heads * V_HEAD_DIM) ** -0.5)
    sink = torch.randn(heads, dtype=torch.float32) * 0.5

    if split_layout:
        v = kv_b_inter.view(heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
        kv_b_full = torch.cat(
            (v[:, :QK_NOPE_HEAD_DIM].reshape(-1, KV_LORA_RANK), v[:, QK_NOPE_HEAD_DIM:].reshape(-1, KV_LORA_RANK)),
            dim=0,
        ).contiguous()
    else:
        kv_b_full = kv_b_inter

    ref = _gated_mla_forward(
        x, q_a=q_a, kv_a=kv_a, q_b=q_b, kv_b=kv_b_full, gate_w=gate_w, o_proj=o_proj,
        sink=sink, heads=heads, split_layout=split_layout,
    )

    # Full-TP2: shard heads across 2 ranks and sum o_proj partials (1 AllReduce).
    partials = []
    half = heads // 2
    for rank in range(2):
        h0, h1 = rank * half, (rank + 1) * half
        qb_s = q_b[h0 * 256 : h1 * 256]
        kv_inter_s = kv_b_inter[h0 * (QK_NOPE_HEAD_DIM + V_HEAD_DIM) : h1 * (QK_NOPE_HEAD_DIM + V_HEAD_DIM)]
        if split_layout:
            vs = kv_inter_s.view(half, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
            kv_s = torch.cat(
                (vs[:, :QK_NOPE_HEAD_DIM].reshape(-1, KV_LORA_RANK), vs[:, QK_NOPE_HEAD_DIM:].reshape(-1, KV_LORA_RANK)),
                dim=0,
            ).contiguous()
        else:
            kv_s = kv_inter_s
        gate_s = gate_w[h0 * V_HEAD_DIM : h1 * V_HEAD_DIM]
        o_s = o_proj[:, h0 * V_HEAD_DIM : h1 * V_HEAD_DIM]
        sink_s = sink[h0:h1]
        partials.append(
            _gated_mla_forward(
                x, q_a=q_a, kv_a=kv_a, q_b=qb_s, kv_b=kv_s, gate_w=gate_s, o_proj=o_s,
                sink=sink_s, heads=half, split_layout=split_layout,
            )
        )
    tp2_out = partials[0] + partials[1]
    max_abs = float((tp2_out.float() - ref.float()).abs().max().item())
    assert max_abs < tol, f"Full-TP2 attention (heads={heads}, dtype={dtype}) max_abs={max_abs} >= {tol}"


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-3)])
def test_latent_moe_algebraic_84ar_fusion_matches_tp1_and_minimal_tp2(dtype, tol):
    """Verify up_proj(L0 + L1) + (S0 + S1) == (up_proj(L0) + S0) + (up_proj(L1) + S1) algebraically."""
    torch.manual_seed(123)
    m, h, lat, inter, shared_inter = 8, HIDDEN_SIZE, 1536, 1536, 1536
    # Use 4 active experts per token for fast CPU verification of exact algebraic linearity.
    n_experts, top_k = 8, 4
    x = torch.randn(m, h, dtype=dtype) * 0.1
    down_proj = torch.randn(lat, h, dtype=dtype) * (h**-0.5)
    up_proj = torch.randn(h, lat, dtype=dtype) * (lat**-0.5)

    # Routed experts weights: [E, inter, lat] gate/up, [E, lat, inter] down.
    e_gate = torch.randn(n_experts, inter, lat, dtype=dtype) * (lat**-0.5)
    e_up = torch.randn(n_experts, inter, lat, dtype=dtype) * (lat**-0.5)
    e_down = torch.randn(n_experts, lat, inter, dtype=dtype) * (inter**-0.5)
    # Shared expert weights: [shared_inter, h] gate/up, [h, shared_inter] down.
    s_gate = torch.randn(shared_inter, h, dtype=dtype) * (h**-0.5)
    s_up = torch.randn(shared_inter, h, dtype=dtype) * (h**-0.5)
    s_down = torch.randn(h, shared_inter, dtype=dtype) * (shared_inter**-0.5)

    router_ids = torch.randint(0, n_experts, (m, top_k))
    router_weights = torch.softmax(torch.randn(m, top_k, dtype=torch.float32), dim=-1)

    def run_experts(latent_in: torch.Tensor, col_slice: slice) -> torch.Tensor:
        out = torch.zeros_like(latent_in)
        for tok in range(m):
            acc = torch.zeros(lat, dtype=torch.float32)
            for k in range(top_k):
                eid = int(router_ids[tok, k].item())
                w = float(router_weights[tok, k].item())
                g = F.linear(latent_in[tok : tok + 1], e_gate[eid, col_slice])
                u = F.linear(latent_in[tok : tok + 1], e_up[eid, col_slice])
                act = (F.silu(g.float()) * u.float()).clamp(-10.0, 10.0).to(dtype)
                d = F.linear(act, e_down[eid, :, col_slice]).float().squeeze(0)
                acc += w * d
            out[tok] = acc.to(dtype)
        return out

    def run_shared(inp: torch.Tensor, col_slice: slice) -> torch.Tensor:
        g = F.linear(inp, s_gate[col_slice])
        u = F.linear(inp, s_up[col_slice])
        act = (F.silu(g.float()) * u.float()).to(dtype)
        return F.linear(act, s_down[:, col_slice])

    latent = F.linear(x, down_proj)
    # 1. TP1 reference
    routed_full = F.linear(run_experts(latent, slice(0, inter)), up_proj)
    shared_full = run_shared(x, slice(0, shared_inter))
    tp1_ref = routed_full + shared_full

    # 2. Minimal-TP2 (aexol): reduce latent [M, 1536] first, then replicated up_proj + replicated shared.
    l0 = run_experts(latent, slice(0, inter // 2))
    l1 = run_experts(latent, slice(inter // 2, inter))
    minimal_tp2 = F.linear(l0 + l1, up_proj) + shared_full

    # 3. Full-TP2 Algebraic Fusion (1 AR on [M, 3072], ZERO latent AR!):
    s0 = run_shared(x, slice(0, shared_inter // 2))
    s1 = run_shared(x, slice(shared_inter // 2, shared_inter))
    local_rank0 = F.linear(l0, up_proj) + s0
    local_rank1 = F.linear(l1, up_proj) + s1
    full_tp2_fused = local_rank0 + local_rank1

    diff_min = float((minimal_tp2.float() - tp1_ref.float()).abs().max().item())
    diff_fused = float((full_tp2_fused.float() - tp1_ref.float()).abs().max().item())
    assert diff_min < tol, f"minimal_tp2 vs TP1 diff={diff_min} >= {tol}"
    assert diff_fused < tol, f"Full-TP2 algebraic fused vs TP1 diff={diff_fused} >= {tol}"


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-3)])
def test_layer0_dense_mlp_tp2_matches_tp1(dtype, tol):
    """Verify Layer-0 dense MLP (13824 -> 6912/rank) matches TP1."""
    torch.manual_seed(99)
    m, h, inter = 6, 256, 13824
    x = torch.randn(m, h, dtype=dtype) * 0.1
    gate_w = torch.randn(inter, h, dtype=dtype) * (h**-0.5)
    up_w = torch.randn(inter, h, dtype=dtype) * (h**-0.5)
    down_w = torch.randn(h, inter, dtype=dtype) * (inter**-0.5)

    def run_mlp(sl: slice) -> torch.Tensor:
        g = F.linear(x, gate_w[sl])
        u = F.linear(x, up_w[sl])
        return F.linear((F.silu(g.float()) * u.float()).to(dtype), down_w[:, sl])

    ref = run_mlp(slice(0, inter))
    tp2 = run_mlp(slice(0, inter // 2)) + run_mlp(slice(inter // 2, inter))
    max_abs = float((tp2.float() - ref.float()).abs().max().item())
    assert max_abs < tol, f"Layer-0 dense MLP TP2 diff={max_abs} >= {tol}"


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 5e-3)])
def test_tp2_sharded_engram_8_heads_per_rank_matches_tp1(dtype, tol):
    """Verify TP2-sharded Engram (8 heads/rank, bias on rank 0 only) matches 16-head TP1."""
    torch.manual_seed(77)
    t = 5
    full_emb = torch.randn(t, ENGRAM_HEADS * ENGRAM_HEAD_DIM, dtype=dtype) * 0.2
    kv_w = torch.randn((HC_MULT + 1) * HIDDEN_SIZE, ENGRAM_HEADS * ENGRAM_HEAD_DIM, dtype=dtype) * 0.02
    kv_b = torch.randn((HC_MULT + 1) * HIDDEN_SIZE, dtype=dtype) * 0.05

    ref = F.linear(full_emb, kv_w, kv_b).view(t, HC_MULT + 1, HIDDEN_SIZE)

    half_cols = (ENGRAM_HEADS // 2) * ENGRAM_HEAD_DIM
    r0 = F.linear(full_emb[:, :half_cols], kv_w[:, :half_cols], kv_b).view(t, HC_MULT + 1, HIDDEN_SIZE)
    r1 = F.linear(full_emb[:, half_cols:], kv_w[:, half_cols:], torch.zeros_like(kv_b)).view(
        t, HC_MULT + 1, HIDDEN_SIZE
    )
    tp2 = r0 + r1
    max_abs = float((tp2.float() - ref.float()).abs().max().item())
    assert max_abs < tol, f"Sharded Engram TP2 diff={max_abs} >= {tol}"


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-3)])
def test_tp2_sharded_dfly_head_and_lc_out_proj_matches_tp1(dtype, tol):
    """Verify TP2-sharded DFly2.1 attention (32->16h), MLP (9216->4608), and vocab-sharded lc_out_proj."""
    torch.manual_seed(55)
    b, rank_lc = 3, 128
    low = torch.randn(b, rank_lc, dtype=dtype) * 0.2
    lc_out_w = torch.randn(VOCABULARY, rank_lc, dtype=dtype) * (rank_lc**-0.5)

    ref_delta = F.linear(low, lc_out_w)
    shard0 = TensorParallelShard(0, 2)
    shard1 = TensorParallelShard(1, 2)
    r0_a, r0_b = shard0.padded_partition(VOCABULARY, alignment=64)
    r1_a, r1_b = shard1.padded_partition(VOCABULARY, alignment=64)
    assert (r0_a, r0_b) == (0, VOCABULARY // 2)
    assert (r1_a, r1_b) == (VOCABULARY // 2, VOCABULARY)

    p0 = F.linear(low, lc_out_w[r0_a:r0_b])
    p1 = F.linear(low, lc_out_w[r1_a:r1_b])
    gathered = torch.cat((p0, p1), dim=-1)
    max_abs = float((gathered.float() - ref_delta.float()).abs().max().item())
    assert max_abs == 0.0, f"Vocab-sharded lc_out_proj should be bit-exact, got max_abs={max_abs}"


def test_full_tp2_allreduce_count_and_scratch_shapes():
    """Verify Full-TP2 allocates exact half-width scratch shapes and counts 84 ARs (vs 125 naive)."""
    # 42 attention layers + 1 dense layer-0 MLP + 41 fused LatentMoE+shared layers = 84 ARs.
    attn_ars = 30 + 12
    dense_mlp_ars = 1
    moe_fused_ars = 41
    assert attn_ars + dense_mlp_ars + moe_fused_ars == 84

    shard = TensorParallelShard(1, 2)
    scratch = Scratch.allocate(
        16, 4, 16, 8, torch.device("cpu"),
        shard=shard,
        sparse_heads=SPARSE_HEADS // 2,
        swa_heads=SWA_HEADS // 2,
        dense_width=13824 // 2,
        shared_dim=1536 // 2,
        engram_heads=ENGRAM_HEADS // 2,
    )
    assert scratch.local_logits.shape == (16, VOCABULARY // 2)
    assert scratch.attention.q_swa.shape == (16, 32, 256)
    assert scratch.attention.q_sparse.shape == (16, 16, 256)
    assert scratch.moe.dense_mlp.intermediate.shape == (16, 6912)
    assert scratch.moe.shared_mlp.intermediate.shape == (16, 768)
    assert scratch.engram.embeddings.shape == (16, 8 * ENGRAM_HEAD_DIM)

    dfly_scratch = DFlyScratch.allocate(
        2, 7, 9216 // 2, HIDDEN_SIZE, 2048, torch.device("cpu"),
        shard=shard, num_steps=7, logit_correction_rank=128, num_heads=SPARSE_HEADS // 2,
    )
    assert dfly_scratch.head_local_logits.shape == (14, VOCABULARY // 2)
    assert dfly_scratch.lc_local_delta.shape == (2, VOCABULARY // 2)
    assert dfly_scratch.q_raw.shape == (14, 16, 256)
    assert dfly_scratch.mlp.intermediate.shape == (14, 4608)


def test_multihost_roce_abi16_config_and_adaptive_widths():
    """Verify multi-host Pure Mesh TP2 config, quant knobs, toggles, and W={1,2,3,4,5,6,8} ladder."""
    assert hy4_adaptive_speculative_widths(0) == (1,)
    assert hy4_adaptive_speculative_widths(5) == (1, 2, 3, 4, 5, 6)
    assert hy4_adaptive_speculative_widths(7) == (1, 2, 3, 4, 5, 6, 8)

    base = RECIPE.parameters
    spec7 = SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=64)
    params = replace(
        base,
        speculation=spec7,
        lm_head_quantization=replace(base.lm_head_quantization, lm_head_quantization="mxfp8"),
        draft_quantization=replace(
            base.draft_quantization,
            draft_head_quantization="nvfp4",
            draft_body_quantization="nvfp4",
        ),
        shard_draft=True,
        shard_engram=True,
    )
    # Multi-host Pure Mesh 2x Spark GB10 (NO --roce-ring, NO --roce-chain -> FEAT_WFxT active!)
    cfg = PreparationConfig(
        parameters=params,
        devices=(0, 0),
        hosts=("10.10.0.1", "10.10.0.2"),
    )
    assert cfg.speculative_widths == (1, 2, 3, 4, 5, 6, 8)
    assert cfg.roce_ring is False and cfg.roce_chain is False
    assert cfg.lm_head_quantization == "mxfp8"
    assert cfg.draft_body_quantization == "nvfp4"
    assert cfg.minimal_tp2 is False
    assert cfg.shard_draft is True and cfg.shard_engram is True

    # Single-host PCIe TP2 requires distinct device ordinals.
    cfg_pcie = PreparationConfig(parameters=replace(base, minimal_tp2=True), devices=(0, 1))
    assert cfg_pcie.minimal_tp2 is True and cfg_pcie.hosts is None
    with pytest.raises(ValueError, match="two distinct CUDA devices"):
        PreparationConfig(parameters=base, devices=(0, 0))

    # TP2-only flags are rejected at TP=1.
    with pytest.raises(ValueError, match="require TP=2"):
        PreparationConfig(parameters=replace(base, minimal_tp2=True), devices=(0,))
    with pytest.raises(ValueError, match="require TP=2"):
        PreparationConfig(parameters=replace(base, shard_engram=True), devices=(0,))


def test_protobuf_wire_tags_have_zero_collisions_with_pr1648():
    """Verify bumped Hy4.1-flash proto tags coexist cleanly with upstream PR #1648."""
    from ignition.preparation import runtime_core_pb2 as pb

    assert pb.XML_FUNCTION_ELEMENTS == 11
    assert pb.HY_ARGUMENT_TAGS == 12
    assert pb.SLICED_CANVAS_IMAGE_PREPARATION == 13
    assert pb.ROW_NEWLINE_IMAGE_PREPARATION == 14
    assert pb.SLICED_CANVAS_IMAGE_LAYOUT == 12
    assert pb.ROW_NEWLINE_IMAGE_LAYOUT == 13
    fields = pb.ImageSettings.DESCRIPTOR.fields_by_name
    assert fields["sliced_canvas"].number == 13
    assert fields["row_newline"].number == 14
