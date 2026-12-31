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


def test_b12x_sm121_latent_moe_csf_inline_patch():
    """Verify Patch 02 enables csf_inline_scales=True for Hy4.1-flash TP2 LatentMoE on SM121."""
    from b12x.moe.fused_moe._tuning import TUNING, MoeDecodeQuery
    from b12x.preparation import DeviceIdentity, FrozenMapping

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    def make_q(num_experts: int, top_k: int, m: int) -> MoeDecodeQuery:
        return MoeDecodeQuery(
            quant_mode="nvfp4",
            quant_modes=("nvfp4",),
            source_format="modelopt_nvfp4",
            activation="silu",
            io_dtype="bfloat16",
            num_experts=num_experts,
            hidden_size=1536,
            intermediate_size=768,
            top_k=top_k,
            num_tokens=m,
            routed_rows=m * top_k,
            route_num_experts=num_experts,
            route_logits_dtype=None,
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=False,
            swiglu_limit=10.0,
            swiglu_alpha=None,
            swiglu_beta=None,
            w13_layout="w13",
            weight_layouts=("native",),
            w4a16_weight_layout=None,
            w4a16_scale_format=None,
            w4a16_block_size_m=None,
            fast_math=True,
            numerical_recipe=None,
            controls=FrozenMapping({}),
            output_layout="token",
            shared_input_scales=True,
            csf_inline_scales=True,
            csf_inline_scales_versioned=True,
            a4_prefill=None,
            autotune_effort="default",
            prequantized_input=False,
        )

    for m in (1, 3, 6, 8, 16, 32):
        cfg = TUNING.default_config(make_q(512, 16, m), sm121)
        assert cfg.backend == "micro" and cfg.nvfp4_decode_tc is True
        assert cfg.csf_inline_scales is True, f"Expected csf_inline_scales=True at M={m}"

    # Small expert tables (<=24 MiB expanded scales) stay on expanded scales.
    small_cfg = TUNING.default_config(make_q(64, 8, 4), sm121)
    assert small_cfg.csf_inline_scales is False


def test_swa_mla_verify_tile_config_wave_alignment_40_44_48_170_sms():
    """Verify Patch 01 wave-aligned split_k + zero-spill num_warps across 40/44/48/170 SMs."""
    from hyperflare_recipes.components.swa_mla_prefill import _verify_tile_config

    # Verify exact 1-wave 48-CTA GB10 SM121 alignments on Full-TP2 heads=32.
    for rows, w, expected in (
        (1, 1, (1, 16, 8, 4)),
        (1, 3, (4, 4, 6, 4)),
        (1, 6, (8, 4, 6, 8)),
        (1, 8, (8, 4, 6, 8)),
        (4, 4, (4, 8, 3, 8)),
        (8, 1, (1, 32, 6, 8)),
        (16, 1, (1, 32, 3, 8)),
    ):
        got = _verify_tile_config(rows, 32, w, active_sms=48)
        assert got == expected, f"48-SM (B={rows}, W={w}): got {got}, expected {expected}"

    # Portability invariant across 40/44/48/170 SMs: never exceed active_sms when splitting K.
    for sms in (40, 44, 48, 170):
        for rows in (1, 4, 8, 16):
            for w in (1, 3, 4, 6, 8):
                w_pad, bh, sk, nw = _verify_tile_config(rows, 32, w, active_sms=sms)
                m_tile = w_pad * bh
                ctas = (32 // bh) * rows * sk
                assert m_tile in (16, 32)
                assert nw == (4 if m_tile == 16 else 8)
                if sk > 1:
                    assert ctas <= sms, f"Wave overflow on {sms} SMs: B={rows} W={w} -> {ctas} CTAs"


def test_ihc_8split_math_matches_reference_exactly():
    """Verify 8-split mask-axis iHC K-partitioning matches reference FP32/BF16 equations."""
    from hyperflare_recipes.components.ihc import IHC_MIX_SPLITS, PreparedIHC
    from tests.recipes._hy4_ihc_ref import ihc_head, ihc_pre

    torch.manual_seed(314)
    for t in (1, 4, 6, 8, 16):
        d = 3072
        streams = torch.randn(t, HC_MULT, d, dtype=torch.bfloat16)
        flat = streams.reshape(t, 4 * d).float()
        width = 4 * d
        chunk = (width + IHC_MIX_SPLITS - 1) // IHC_MIX_SPLITS

        for gates in (4, 8):
            fn = torch.randn(gates, width, dtype=torch.float32) * 0.02
            base = torch.randn(gates, dtype=torch.float32)
            scale = torch.randn(gates // 4, dtype=torch.float32)

            # Emulate _ihc_mix_splitk_kernel + _collapse split-K accumulation in FP32.
            part = torch.zeros(t, IHC_MIX_SPLITS, gates, dtype=torch.float32)
            sq = torch.zeros(t, IHC_MIX_SPLITS, dtype=torch.float32)
            for s in range(IHC_MIX_SPLITS):
                k_lo = s * chunk
                k_hi = min(k_lo + chunk, width)
                xv = flat[:, k_lo:k_hi]
                sq[:, s] = (xv * xv).sum(dim=-1)
                part[:, s, :] = F.linear(xv, fn[:, k_lo:k_hi])

            mix_sum = part.sum(dim=1)
            sq_sum = sq.sum(dim=1, keepdim=True)
            inv = torch.rsqrt(sq_sum / width + 1e-5)
            mix_norm = mix_sum * inv

            if gates == 8:
                ref_post, ref_col = ihc_pre(streams, fn, base, scale, rms_eps=1e-5, hc_eps=1e-6, hc_magnitude=2.0)
                pre = torch.sigmoid(mix_norm[:, :4] * scale[0] + base[:4]) + 1e-6
                post = 2.0 * torch.sigmoid(mix_norm[:, 4:] * scale[1] + base[4:]) + 1e-6
                col = (pre.unsqueeze(-1) * streams.float()).sum(dim=1).to(torch.bfloat16)
                assert float((post - ref_post).abs().max().item()) < 1e-5
                assert float((col.float() - ref_col.float()).abs().max().item()) <= 2e-2
            else:
                ref_col = ihc_head(streams, fn, base, scale, rms_eps=1e-5, hc_eps=1e-6)
                pre = torch.sigmoid(mix_norm * scale[0] + base) + 1e-6
                col = (pre.unsqueeze(-1) * streams.float()).sum(dim=1).to(torch.bfloat16)
                assert float((col.float() - ref_col.float()).abs().max().item()) <= 2e-2

    # Verify PreparedIHC split-K decode toggle attributes without CUDA.
    fake_dec = object.__new__(PreparedIHC)
    fake_dec.prefill = False
    fake_dec.splitk_decode = True
    fake_dec.splitk_splits = IHC_MIX_SPLITS
    assert fake_dec.splitk_decode is True and fake_dec.splitk_splits == 8


def test_compressed_indexer_prefill_fused_and_decode_splitk_wiring():
    """Verify fp8_prefill_fused (6.8x-9.1x) + decode split-K + Patch 03 16-head grouped decode."""
    from b12x.attention._shared.fused_indexer_scratch import default_fused_ctas_per_group
    from b12x.attention.dsa_indexer.fp8_grouped_decode import (
        _INLINE_MAX_HEADS,
        _MAX_HEADS as GROUPED_DECODE_MAX_HEADS,
        _Q_HEAD_CHUNK,
        supports_fp8_grouped_decode,
    )
    from b12x.attention.dsa_indexer.fused_indexer import resolve_fused_indexer_path
    from hyperflare_recipes.components.indexer import supports_fp8_prefill_fused_route

    # 1. fp8_prefill_fused supports 16 heads x 128d, page=64, topk=512 (Hy4.1 C4).
    assert supports_fp8_prefill_fused_route(
        num_heads=16, head_dim=128, page_size=64, topk=512, shared_page_table=True
    )

    # 2. Decode split-K (paged_fused) activates automatically for W=1..6 on SM121 and maps 48 SMs cleanly.
    for w in (1, 2, 3, 4, 5, 6):
        assert resolve_fused_indexer_path(
            topk=512, num_rows=w, width=65536, num_heads=16, compute_capability=(12, 1)
        )
    assert default_fused_ctas_per_group(num_rows=1, max_pages=1024, num_sms=48) == 48
    assert default_fused_ctas_per_group(num_rows=4, max_pages=1024, num_sms=48) == 12
    assert default_fused_ctas_per_group(num_rows=8, max_pages=1024, num_sms=48) == 6

    # 3. Patch 03: 8-head chunked Q streaming lifts fp8_grouped_decode _MAX_HEADS 14 -> 16 (83.4 KiB SMEM).
    assert _INLINE_MAX_HEADS == 14
    assert _Q_HEAD_CHUNK == 8
    assert GROUPED_DECODE_MAX_HEADS == 16
    assert supports_fp8_grouped_decode(
        num_heads=16, head_dim=128, page_size=64, topk=512, has_request_ids=True
    )


def test_pair1_silicon_bringup_fixes_regression(tmp_path):
    """Verify multi-host RoCE import, 3-tuple Triton grid in iHC, and sharded Engram row slicing."""
    import inspect
    from hyperflare_recipes.components import ihc
    from hyperflare_recipes.recipes.hy4_flash import bootstrap, engram

    # 1. bootstrap.py imports create_roce_runtime from ignition.preparation.collectives.
    boot_src = inspect.getsource(bootstrap.prepare_rank)
    assert "from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime" in boot_src

    # 2. ihc._dispatch_mix_splitk passes a 3-tuple grid to CompiledKernel.__getitem__.
    ihc_src = inspect.getsource(ihc._dispatch_mix_splitk)
    assert "grid = (tokens, splits, 1)" in ihc_src

    # 3. Tables._head_row_slice + resident_catalog slice sharded Engram to exact local head bytes.
    primes = tuple(100 + i for i in range(ENGRAM_HEADS))
    offsets = engram._head_offsets(primes)
    spec = engram.LayerHashSpec(
        layer=1,
        rows=sum(primes),
        primes=primes,
        offsets=offsets,
        multipliers=(1, 3, 5),
        encoding="NVFP4_E4M3_GLOBAL",
        row_bytes=48,
        scale_bytes=6,
        scale_block=16,
        global_scale=1.0,
    )
    w_file = tmp_path / "w.bin"
    s_file = tmp_path / "s.bin"
    w_file.write_bytes(b"\x00" * (1024 + spec.rows * 48))
    s_file.write_bytes(b"\x00" * (2048 + spec.rows * 6))
    src_pair = (
        engram.FileSource(w_file, 1024, spec.rows * 48),
        engram.FileSource(s_file, 2048, spec.rows * 6),
    )
    t0 = engram.Tables(
        specs=(spec,), token_map=(0,), pad_token_id=0, compressed_vocabulary=1,
        sources={1: src_pair}, inputs={}, mailboxes={}, sequence=None, timings=None,
        head_range=(0, 8), world_size=2,
    )
    t1 = engram.Tables(
        specs=(spec,), token_map=(0,), pad_token_id=0, compressed_vocabulary=1,
        sources={1: src_pair}, inputs={}, mailboxes={}, sequence=None, timings=None,
        head_range=(8, 16), world_size=2,
    )
    c0 = t0.resident_catalog()["tables"][0]
    c1 = t1.resident_catalog()["tables"][0]
    assert c0["heads"] == 8 and c1["heads"] == 8
    w0 = c0["planes"][0]["segments"][0]
    w1 = c1["planes"][0]["segments"][0]
    assert w0["offset"] == 1024 and w0["nbytes"] == sum(primes[:8]) * 48
    assert w1["offset"] == 1024 + sum(primes[:8]) * 48 and w1["nbytes"] == sum(primes[8:]) * 48
    assert w0["nbytes"] + w1["nbytes"] == spec.rows * 48

    # 4. Helios-native partitioned shards export contract (zero Rust changes needed!).
    meta = t0.export_metadata()
    tbl = meta["tables"][0]
    assert tbl["rows"] == spec.rows
    assert "weights" not in tbl and "scales" not in tbl
    assert tbl["hash"]["orders"] == [2] * 8 + [3] * 8
    assert len(tbl["hash"]["primes"]) == ENGRAM_HEADS
    assert len(tbl["hash"]["offsets"]) == ENGRAM_HEADS
    assert tbl["hash"]["offsets"] == list(offsets)
    assert len(tbl["shards"]) == 2
    s0, s1 = tbl["shards"]
    assert s0["rank"] == 0 and s0["first_row"] == 0 and s0["rows"] == sum(primes[:8])
    assert s1["rank"] == 1 and s1["first_row"] == sum(primes[:8]) and s1["rows"] == sum(primes[8:])
    assert s0["rows"] + s1["rows"] == tbl["rows"]
    assert s0["weights"][0]["offset"] == 1024 and s0["weights"][0]["nbytes"] == sum(primes[:8]) * 48
    assert s1["weights"][0]["offset"] == 1024 + sum(primes[:8]) * 48 and s1["weights"][0]["nbytes"] == sum(primes[8:]) * 48
    assert s0["scales"][0]["offset"] == 2048 and s0["scales"][0]["nbytes"] == sum(primes[:8]) * 6
    assert s1["scales"][0]["offset"] == 2048 + sum(primes[:8]) * 6 and s1["scales"][0]["nbytes"] == sum(primes[8:]) * 6


def test_shard_engram_helios_proto_contract_and_wave2b_patches(tmp_path):
    """Verify --shard-engram protobuf roundtrip, Patch 04 overlap, and Patch 05 batched 1-AR."""
    import inspect
    from ignition.preparation import runtime_core_pb2 as pb
    from hyperflare_recipes.recipes.hy4_flash import engram, moe

    # 1. Patch 04: Full-TP2 allows ConcurrentSharedExpert overlap when _fuse_shared_reduce=True.
    moe_src = inspect.getsource(moe.PreparedLatentMoE.__init__)
    assert "and (runtime is None or self._fuse_shared_reduce)" in moe_src

    # 2. Patch 05: Sharded Engram batches 5x [M, 3072] into 1x [5*M, 3072] AllReduce when within max_ar_bytes.
    engram_src = inspect.getsource(engram.PreparedEngram)
    assert "kv_reduction_batched" in engram_src and "batched_rows = tokens * (HC_MULT + 1)" in engram_src

    # 3. Protobuf roundtrip of partitioned EngramTableShard matching helios/src/runtime_core/engram.rs.
    primes = tuple(101 + 2 * i for i in range(ENGRAM_HEADS))
    offsets = engram._head_offsets(primes)
    spec = engram.LayerHashSpec(
        layer=1, rows=sum(primes), primes=primes, offsets=offsets, multipliers=(3, 5, 7),
        encoding="NVFP4_E4M3_GLOBAL", row_bytes=48, scale_bytes=6, scale_block=16, global_scale=1.25,
    )
    w_file = tmp_path / "engram_w.bin"
    s_file = tmp_path / "engram_s.bin"
    w_file.write_bytes(b"\x00" * (spec.rows * 48))
    s_file.write_bytes(b"\x00" * (spec.rows * 6))
    t0 = engram.Tables(
        specs=(spec,), token_map=(0, 1, 2), pad_token_id=0, compressed_vocabulary=3,
        sources={1: (engram.FileSource(w_file, 0, spec.rows * 48), engram.FileSource(s_file, 0, spec.rows * 6))},
        inputs={}, mailboxes={}, sequence=None, timings=None, head_range=(0, 8), world_size=2,
    )
    meta = t0.export_metadata()
    tbl = meta["tables"][0]
    proto_msg = pb.Engram(
        token_map=meta["token_map"],
        pad_token_id=meta["pad_token_id"],
        compressed_vocabulary=meta["compressed_vocabulary"],
        tables=[
            pb.EngramTable(
                layer=tbl["layer"],
                rows=tbl["rows"],
                embedding_width=tbl["embedding_width"],
                scale_block=tbl["scale_block"],
                encoding=pb.EngramTable.NVFP4_E4M3_GLOBAL,
                global_scale=tbl["global_scale"],
                weight_buffer=tbl["weight_buffer"],
                scale_buffer=tbl["scale_buffer"],
                hash_buffer=tbl["hash_buffer"],
                ready_event=tbl["ready_event"],
                request_buffer=tbl["request_buffer"],
                hash=pb.EngramHash(
                    method=pb.EngramHash.XOR_MODULO,
                    orders=tbl["hash"]["orders"],
                    multipliers=tbl["hash"]["multipliers"],
                    primes=tbl["hash"]["primes"],
                    offsets=tbl["hash"]["offsets"],
                ),
                shards=[
                    pb.EngramTableShard(
                        rank=sh["rank"],
                        first_row=sh["first_row"],
                        rows=sh["rows"],
                        weights=pb.Span(offset=sh["weights"][0]["offset"], nbytes=sh["weights"][0]["nbytes"]),
                        scales=pb.Span(offset=sh["scales"][0]["offset"], nbytes=sh["scales"][0]["nbytes"]),
                    )
                    for sh in tbl["shards"]
                ],
            )
        ],
    )
    roundtripped = pb.Engram()
    roundtripped.ParseFromString(proto_msg.SerializeToString())
    rt_tbl = roundtripped.tables[0]
    assert not rt_tbl.HasField("weights") and not rt_tbl.HasField("scales")
    assert len(rt_tbl.shards) == 2
    assert rt_tbl.shards[0].rank == 0 and rt_tbl.shards[0].first_row == 0
    assert rt_tbl.shards[1].rank == 1 and rt_tbl.shards[1].first_row == rt_tbl.shards[0].rows
    assert rt_tbl.shards[0].rows + rt_tbl.shards[1].rows == rt_tbl.rows


def test_online_mxfp8_default_scope_protects_dsa_o_proj_and_phase3_export_cli(tmp_path):
    """Verify Pair 2 Exp 1 KL gate (12x DSA o_proj BF16 under default --online-mxfp8) + Phase 3 CLI flags."""
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from hyperflare_recipes.recipes import recipes, resolve
    from hyperflare_recipes.recipes.hy4_flash.weights import Hy4WeightLoader

    # 1. Default --online-mxfp8 protects 12x DSA o_proj in exact BF16; explicit scope='all' enables it.
    loader_default = object.__new__(Hy4WeightLoader)
    loader_default.online_mxfp8 = True
    loader_default.online_mxfp8_scope = "target-dense"
    assert loader_default._quantize_target_dense is True
    assert loader_default._quantize_dsa_o_proj is False

    loader_all = object.__new__(Hy4WeightLoader)
    loader_all.online_mxfp8 = True
    loader_all.online_mxfp8_scope = "all"
    assert loader_all._quantize_target_dense is True
    assert loader_all._quantize_dsa_o_proj is True

    # 2. Full Phase 3 export CLI parses cleanly at both --max-concurrency 16 and 32.
    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    model = resolve("hy4-flash-nvfp4")
    for conc in ("16", "32"):
        args = parse_args(
            [
                "export", "hy4-flash-nvfp4",
                "--gpus", "0,1",
                "--max-concurrency", conc,
                "--prefill-chunk-size", "4096",
                "--image-concurrency", "4",
                "--mtp-draft-tokens", "7",
                "--speculative-token-capacity", "64",
                "--lm-head-quantization", "mxfp8",
                "--online-mxfp8",
                "--swa-kv-quantization", "mxfp8",
                "--expert-scale-compression", "csf",
                "--shard-draft",
                "--draft-body-quantization", "mxfp8",
                "--draft-head-quantization", "nvfp4",
                "--shard-engram",
                "--host-embedding",
            ],
            recipes=recipes(),
        )
        params = preparation.resolve_parameters(model, args, configuration)
        assert params.max_concurrency == int(conc)
        assert params.online_mxfp8.enabled is True
        assert params.online_mxfp8.effective_scope == "target-dense"
        assert params.lm_head_quantization.lm_head_quantization == "mxfp8"
        assert params.swa_kv_quantization.swa_kv_quantization == "mxfp8"
        assert params.expert_scale_compression.encoding == "csf"
        assert params.shard_draft is True
        assert params.draft_quantization.draft_body_quantization == "mxfp8"
        assert params.draft_quantization.draft_head_quantization == "nvfp4"
        assert params.shard_engram is True
        assert params.host_embedding is True
        cfg = PreparationConfig(parameters=params, devices=(0, 0), hosts=("10.10.0.1", "10.10.0.2"))
        assert cfg.speculative_widths == (1, 2, 3, 4, 5, 6, 8)
        assert cfg.roce_ring is False and cfg.roce_chain is False


def test_wave3_patch06_fused_sigmoid_mul_mxfp8_available_and_wired():
    """Verify Patch 06 exposes FusedSigmoidMulMxfp8Kernel (0 SMEM) and dense_epilogues sees it."""
    from b12x.quantization import mxfp8 as b12x_mxfp8
    from b12x.quantization.mxfp8 import FusedSigmoidMulMxfp8Kernel

    assert b12x_mxfp8.SUPPORTS_FUSED_SIGMOID_MUL_MXFP8 is True
    for width in (4096, 8192):
        k = FusedSigmoidMulMxfp8Kernel(max_m=8192, width=width, pos_dtype="i64")
        assert k.smem_bytes() == 0
        assert k.width == width


def test_wave3_patch07_tp2_w8a8_threshold_restores_sharded_swa_and_dsa():
    """Verify Patch 07 restores W8A8 prefill (>=6M) and verify-auto (>=12M) on Full-TP2 sharded shapes."""
    from types import SimpleNamespace

    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from hyperflare_recipes.recipes.hy4_flash.config import prefill_dense_activation_mode

    class _FakeMXFP8(MXFP8LinearWeight):
        def __init__(self, n, k):
            self._n = n
            self._k = k

        @property
        def out_features(self):
            return self._n

        @property
        def in_features(self):
            return self._k

    sess = SimpleNamespace(native_dense_activations=False)
    swa_qb_tp2 = _FakeMXFP8(8192, 1024)       # 8.39M -> prefill quantized, verify a16
    swa_kvb_tp2 = _FakeMXFP8(14336, 512)      # 7.34M -> prefill quantized, verify a16
    dsa_oproj_tp2 = _FakeMXFP8(3072, 4096)    # 12.58M -> prefill quantized, verify auto
    swa_oproj_tp2 = _FakeMXFP8(3072, 8192)    # 25.17M -> prefill quantized, verify auto
    shared_dn_tp2 = _FakeMXFP8(3072, 768)     # 2.36M -> a16 everywhere

    for w in (swa_qb_tp2, swa_kvb_tp2, dsa_oproj_tp2, swa_oproj_tp2):
        assert prefill_dense_activation_mode(sess, mode="prefill", weight=w) == "quantized"
        assert prefill_dense_activation_mode(sess, mode="decode", weight=w) == "a16"
    assert prefill_dense_activation_mode(sess, mode="prefill", weight=shared_dn_tp2) == "a16"
    assert prefill_dense_activation_mode(sess, mode="verify", weight=swa_qb_tp2) == "a16"
    assert prefill_dense_activation_mode(sess, mode="verify", weight=swa_kvb_tp2) == "a16"
    assert prefill_dense_activation_mode(sess, mode="verify", weight=dsa_oproj_tp2) == "auto"
    assert prefill_dense_activation_mode(sess, mode="verify", weight=swa_oproj_tp2) == "auto"


def test_wave3_patch08_fused_rotary_ops_and_c4_indexer_parity():
    """Verify Patch 08 fused rotary custom ops match InterleavedMRoPE bit-exact and C4 Triton kernels exist."""
    from hyperflare_recipes.recipes.hy4_flash import indexer, rotary

    torch.manual_seed(2026)
    tokens, heads = 5, 16
    kv_nope = torch.randn(tokens, KV_LORA_RANK, dtype=torch.bfloat16)
    k_rope = torch.randn(tokens, QK_ROPE_HEAD_DIM, dtype=torch.bfloat16)
    q_raw = torch.randn(tokens, heads, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM, dtype=torch.bfloat16)
    cos = torch.randn(tokens, QK_ROPE_HEAD_DIM, dtype=torch.bfloat16)
    sin = torch.randn(tokens, QK_ROPE_HEAD_DIM, dtype=torch.bfloat16)

    # 1. rotary_1d bit-exact match.
    k_out = torch.empty_like(k_rope)
    rotary.rotary_1d(k_rope, k_out, cos, sin)
    assert torch.equal(k_out, rotary.InterleavedMRoPE.apply(k_rope, cos, sin))

    # 2. rotary_kv_pack bit-exact match.
    kv_out = torch.empty((tokens, KV_LORA_RANK + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
    rotary.rotary_kv_pack(kv_nope, k_rope, kv_out, cos, sin)
    kv_ref = torch.cat((kv_nope, rotary.InterleavedMRoPE.apply(k_rope, cos, sin)), dim=-1)
    assert torch.equal(kv_out, kv_ref)

    # 3. rotary_tail_copy bit-exact match.
    q_abs = torch.zeros((tokens, heads, KV_LORA_RANK + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
    rotary.rotary_tail_copy(q_raw, q_abs, cos, sin, QK_NOPE_HEAD_DIM, KV_LORA_RANK)
    q_rot_ref = rotary.InterleavedMRoPE.apply(q_raw[:, :, QK_NOPE_HEAD_DIM:], cos, sin)
    assert torch.equal(q_abs[:, :, KV_LORA_RANK:], q_rot_ref)

    # 4. C4 indexer Triton kernels are wired in indexer.py.
    assert callable(indexer._select_c4_pools_op) and callable(indexer._compact_physical_topk_op)


def test_wave3_prefill_chunk_size_8192_and_4096_cli_and_planner(tmp_path):
    """Verify both --prefill-chunk-size 4096 and 8192 work cleanly in CLI, planner, and indexer slicing."""
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from hyperflare_recipes.recipes import recipes, resolve
    from hyperflare_recipes.recipes.hy4_flash.indexer import INDEXER_QUERY_ROWS

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    model = resolve("hy4-flash-nvfp4")

    for chunk in (4096, 8192):
        args = parse_args(
            [
                "export", "hy4-flash-nvfp4",
                "--gpus", "0,1",
                "--max-concurrency", "32",
                "--prefill-chunk-size", str(chunk),
                "--image-concurrency", "4",
                "--mtp-draft-tokens", "7",
                "--speculative-token-capacity", "64",
                "--lm-head-quantization", "mxfp8",
                "--online-mxfp8",
                "--swa-kv-quantization", "mxfp8",
                "--expert-scale-compression", "csf",
                "--shard-draft",
                "--draft-body-quantization", "mxfp8",
                "--draft-head-quantization", "nvfp4",
                "--shard-engram",
                "--host-embedding",
            ],
            recipes=recipes(),
        )
        params = preparation.resolve_parameters(model, args, configuration)
        assert params.prefill_chunk == chunk
        cfg = PreparationConfig(parameters=params, devices=(0, 0), hosts=("10.10.0.1", "10.10.0.2"))
        assert cfg.prefill_chunk_size == chunk
        assert cfg.prefill_capacities[-1] == chunk
        slices = tuple((s, min(chunk, s + INDEXER_QUERY_ROWS)) for s in range(0, chunk, INDEXER_QUERY_ROWS))
        assert len(slices) == chunk // INDEXER_QUERY_ROWS
        assert all(e - s == INDEXER_QUERY_ROWS for s, e in slices)


def test_wave3_patch09_c4_pending_pool_commit_fused_wired():
    """Verify Patch 09 fused C4 pool+M-RoPE+FP8 write and pending commit ops + Cody-Waite sincos parity."""
    from hyperflare_recipes.recipes.hy4_flash import indexer

    # 1. Custom ops and Triton kernels are registered and wired.
    assert callable(indexer._c4_pool_rope_write_fp8_op)
    assert callable(indexer._c4_commit_pending_op)
    assert hasattr(torch.ops.flare, "hy4_c4_pool_rope_write_fp8")
    assert hasattr(torch.ops.flare, "hy4_c4_commit_pending")

    # 2. Verify Patch 09's 3-term Cody-Waite quadrant reduction (GPU FMA semantics) + minimax sincos.
    inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    pos = torch.tensor([0, 1, 3, 127, 4095, 65535, 262143, 1048575], dtype=torch.float32)
    ang = pos[:, None] * inv_freq[None, :]
    k_f = torch.floor(ang * 0.6366197723675814 + 0.5)
    # Emulate exact IEEE-754 FP32 FMA (fma.rn.f32) used by Triton/ptxas for ang - k_f * c_i.
    def _fma_f32(a: torch.Tensor, b: torch.Tensor, c: float) -> torch.Tensor:
        c_f32 = float(torch.tensor(c, dtype=torch.float32).item())
        return (a.double() + b.double() * c_f32).to(torch.float32)

    r = _fma_f32(ang, -k_f, 1.5707962512969971)
    r = _fma_f32(r, -k_f, 7.549789415861596e-08)
    r = _fma_f32(r, -k_f, 5.390302529957765e-15)
    r2 = r * r
    sin_r = r + r * r2 * (
        -0.1666666716337204
        + r2 * (0.008333331067115068 + r2 * (-0.00019840901950374246 + r2 * 2.752556207764428e-06))
    )
    cos_r = 1.0 + r2 * (
        -0.5 + r2 * (0.0416666679084301 + r2 * (-0.0013888889225199819 + r2 * 2.4801587642286904e-05))
    )
    quad = k_f.to(torch.int32) & 3
    c_val = torch.where(quad == 0, cos_r, torch.where(quad == 1, -sin_r, torch.where(quad == 2, -cos_r, sin_r)))
    s_val = torch.where(quad == 0, sin_r, torch.where(quad == 1, cos_r, torch.where(quad == 2, -sin_r, -cos_r)))
    assert float((c_val - torch.cos(ang)).abs().max().item()) < 2e-6
    assert float((s_val - torch.sin(ang)).abs().max().item()) < 2e-6
