# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for fused RMSNorm + MXFP8 quantization into Mistral 5 routed MoE up-projection."""

from __future__ import annotations

import os
from types import SimpleNamespace

from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
from b12x.quantization import mxfp8
import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components import linear, sm103_projection
from hyperflare_recipes.recipes.mistral5 import moe as m5_moe
from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights, UngatedMLPWeights
from hyperflare_recipes.recipes.mistral5.wide_residual import allocate_mxfp8_activation
from ignition.preparation.scratch import ScratchArena


def _fake_mxfp8_weight(out_features: int, in_features: int, *, padded_in_features: int | None = None) -> MXFP8LinearWeight:
    padded_k = in_features if padded_in_features is None else padded_in_features
    v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(out_features, padded_k)
    packed = mxfp8.MXFP8Rows(
        values=torch.zeros(v_shape, dtype=torch.float8_e4m3fn),
        scale_rows=torch.full(r_shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        scale_mma=torch.full(m_shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
    )
    weight = object.__new__(MXFP8LinearWeight)
    object.__setattr__(weight, "weight", packed)
    object.__setattr__(weight, "in_features", in_features)
    object.__setattr__(weight, "padded_in_features", padded_k)
    object.__setattr__(weight, "out_features", out_features)
    return weight


def _fake_nvfp4_weight(out_features: int, in_features: int) -> NVFP4LinearWeight:
    weight = object.__new__(NVFP4LinearWeight)
    object.__setattr__(weight, "in_features", in_features)
    object.__setattr__(weight, "out_features", out_features)
    return weight


def _moe_cfg(*, latent: int = 768, rms_norm: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=8,
        num_experts_per_tok=2,
        expert_latent_dim=latent,
        shared_intermediate_dim=128,
        routed_scale=1.0,
        renorm_strategy="NORMALIZED_SIGMOID",
        router_bias_space="score",
        expert_latent_rms_norm=rms_norm,
    )


def _moe_weights(*, dim: int, latent: int, up_weight, rms_norm: bool = True) -> LatentMoEWeights:
    experts = SimpleNamespace(
        num_experts=8,
        has_csf_blocks=False,
        representation=None,
        nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="tensor")),
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        _impl=SimpleNamespace(w1_fp4=None, w2_fp4=None),
    )
    return LatentMoEWeights(
        shortcut_read_logit=None,
        shortcut_norm=None,
        gate=torch.zeros((8, dim), dtype=torch.bfloat16),
        router_biases=torch.zeros((8,), dtype=torch.float32),
        routed_expert_down_proj=torch.zeros((latent, dim), dtype=torch.bfloat16),
        routed_expert_norm=torch.ones((latent,), dtype=torch.bfloat16) if rms_norm else None,
        routed_expert_up_proj=up_weight,
        experts=experts,
        shared_experts=UngatedMLPWeights(
            w1=torch.zeros((128, dim), dtype=torch.bfloat16),
            w2=torch.zeros((dim, 128), dtype=torch.bfloat16),
        ),
    )


@pytest.mark.parametrize("hidden", [768, 1536])
@pytest.mark.parametrize("tokens", [29, 96, 128, 512])
def test_mxfp8_activation_from_bf16_scratch_aliasing_and_fallback_cpu(hidden: int, tokens: int) -> None:
    """MXFP8 routed_up planes carve cleanly out of unused BF16 normed_latent with zero extra bytes and disjoint spans."""
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    normed = torch.full((tokens, hidden), 1.0, dtype=torch.bfloat16)
    mx = m5_moe._mxfp8_activation_from_bf16_scratch(normed, source, tokens, hidden)

    v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(tokens, hidden)
    assert mx.values.shape == v_shape
    assert mx.scale_rows.shape == r_shape
    assert mx.scale_mma.shape == m_shape
    assert mx.values.untyped_storage().data_ptr() == normed.untyped_storage().data_ptr()
    assert mx.scale_rows.untyped_storage().data_ptr() == normed.untyped_storage().data_ptr()
    assert mx.scale_mma.untyped_storage().data_ptr() == normed.untyped_storage().data_ptr()

    # Check non-overlapping byte intervals and 256-byte relative offsets inside normed_latent.
    base = normed.data_ptr()
    spans = sorted((t.data_ptr() - base, t.data_ptr() - base + t.nbytes) for t in mx.bases)
    for (lo, hi), (next_lo, _) in zip(spans, spans[1:], strict=False):
        assert hi <= next_lo
        assert lo % 256 == 0 and next_lo % 256 == 0
    assert spans[-1][1] <= normed.nbytes
    if tokens % 128 != 0:
        assert int(mx.scale_mma.sum().item()) == 0

    # Tiny tokens (where scale_mma exceeds BF16 normed_latent) and aliased source fall back cleanly.
    tiny_src = torch.zeros((1, hidden), dtype=torch.bfloat16)
    tiny_buf = torch.zeros((1, hidden), dtype=torch.bfloat16)
    tiny_mx = m5_moe._mxfp8_activation_from_bf16_scratch(tiny_buf, tiny_src, 1, hidden)
    assert tiny_mx.values.untyped_storage().data_ptr() != tiny_buf.untyped_storage().data_ptr()

    aliased_mx = m5_moe._mxfp8_activation_from_bf16_scratch(source, source, tokens, hidden)
    assert aliased_mx.values.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()


class _RecordingQuantizedProjection:
    def __init__(self, source, weight, output, *, session, name, workspace=None, activation_mode="quantized", encoded=None, **kw):
        self.source = source
        self.weight = weight
        self.output = output
        self.name = name
        self.workspace = workspace
        self.activation_mode = activation_mode
        self.encoded = encoded
        self.calls: list[tuple[torch.Tensor, object, bool]] = []
        self.plan = SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=4096))

    def functional(self, **kw):
        return self

    def __call__(self, source, output=None, *, encoded_bases=None, prequantized=False, **kw):
        self.calls.append((source, encoded_bases, bool(prequantized)))
        return self.output if output is None else output


class _RecordingUnquantizedProjection:
    def __init__(self, source, weight, output, *, session, name, bias=None, **kw):
        self.source = source
        self.weight = weight
        self.output = output
        self.name = name
        self.calls: list[torch.Tensor] = []

    def functional(self, **kw):
        return self

    def __call__(self, source, output=None, **kw):
        self.calls.append(source)
        return self.output if output is None else output


def _cpu_dense_rows_from_bases(values, scale_rows, scale_mma, *, k_alignment: int = 128):
    expected = mxfp8.dense_rows_storage_shapes(int(values.shape[0]), int(values.shape[1]), k_alignment=k_alignment)
    assert (tuple(values.shape), tuple(scale_rows.shape), tuple(scale_mma.shape)) == expected
    return mxfp8.MXFP8Rows(
        values=values,
        scale_rows=scale_rows.view(torch.float8_e8m0fnu),
        scale_mma=scale_mma.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
    )


@pytest.mark.parametrize(
    ("tokens", "activation_mode", "native_dense", "up_kind", "rms_norm", "is_sm103", "expect_fused"),
    [
        (64, "auto", False, "mxfp8", True, False, True),
        (16, "auto", False, "mxfp8", True, False, False),
        (16, "auto", True, "mxfp8", True, False, True),
        (16, "quantized", False, "mxfp8", True, False, True),
        (64, "a16", False, "mxfp8", True, False, False),
        (64, "auto", False, "mxfp8", True, True, False),
        (64, "auto", False, "bf16", True, False, False),
        (64, "auto", False, "nvfp4", True, False, False),
        (64, "auto", False, "mxfp8", False, False, False),
    ],
)
def test_prepared_latent_moe_fuses_routed_norm_mxfp8_gating_and_execution_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
    activation_mode: str,
    native_dense: bool,
    up_kind: str,
    rms_norm: bool,
    is_sm103: bool,
    expect_fused: bool,
) -> None:
    """PreparedLatentMoE fuses routed_norm + MXFP8 quant only for eligible MXFP8 up-projections and preserves all fallbacks."""
    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", _cpu_dense_rows_from_bases)
    rmsnorm_inits: list[str] = []
    triton_prepares: list[dict[str, object]] = []
    triton_launches: list[tuple[object, tuple]] = []

    class _CallableStub:
        def __init__(self, result, *, plan=None):
            self._result = result
            self.plan = plan
            self._is_tiered_routed_experts = False

        def functional(self, **kw):
            return self

        def __call__(self, *a, **kw):
            return self._result

    def _fake_torch_rmsnorm(*a, **kw):
        rmsnorm_inits.append(kw["name"])
        return _CallableStub(a[2])

    def _fake_prepare_triton(kernel, args, grid, **options):
        triton_prepares.append({"kernel": kernel, "grid": grid, "options": options})
        return SimpleNamespace(compiled=object())

    def _fake_launch_triton(kernel, compiled, args, grid, **options):
        triton_launches.append((kernel, args))

    monkeypatch.setattr(linear, "QuantizedProjection", _RecordingQuantizedProjection)
    monkeypatch.setattr(linear, "UnquantizedProjection", _RecordingUnquantizedProjection)
    monkeypatch.setattr(m5_moe, "UnquantizedProjection", _RecordingUnquantizedProjection)
    monkeypatch.setattr(m5_moe, "PreparedRMSNorm", _fake_torch_rmsnorm)
    monkeypatch.setattr(m5_moe, "prepare_triton", _fake_prepare_triton)
    monkeypatch.setattr(m5_moe, "launch_triton", _fake_launch_triton)
    monkeypatch.setattr(m5_moe, "PreparedRouter", lambda *a, **kw: _CallableStub(a[1]))
    monkeypatch.setattr(m5_moe, "PreparedUngatedMLP", lambda *a, **kw: _CallableStub(a[5]))
    monkeypatch.setattr(
        m5_moe,
        "PreparedRoutedExperts",
        lambda *a, **kw: _CallableStub(
            a[4], plan=SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=1024))
        ),
    )
    monkeypatch.setattr(m5_moe, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _dev: is_sm103)
    monkeypatch.setattr(
        m5_moe,
        "weight_supports_fused_mxfp8",
        lambda w, _dev, k: isinstance(w, MXFP8LinearWeight) and int(w.padded_in_features) == k and k % 128 == 0,
    )

    dim, latent = 256, 768
    if up_kind == "mxfp8":
        up_w = _fake_mxfp8_weight(dim, latent)
    elif up_kind == "nvfp4":
        up_w = _fake_nvfp4_weight(dim, latent)
    else:
        up_w = torch.zeros((dim, latent), dtype=torch.bfloat16)

    moe_cfg = _moe_cfg(latent=latent, rms_norm=rms_norm)
    weights = _moe_weights(dim=dim, latent=latent, up_weight=up_w, rms_norm=rms_norm)
    scratch = m5_moe.LatentMoEScratch.allocate(tokens, dim, moe_cfg, "cpu", world_size=1)
    src = torch.zeros((tokens, dim), dtype=torch.bfloat16)
    ws = ScratchArena("cpu")

    layer = m5_moe.PreparedLatentMoE(
        weights,
        moe_cfg,
        src,
        src,
        scratch,
        session=SimpleNamespace(native_dense_activations=native_dense),
        name="block3.moe",
        routed_workspace=ws,
        shared_workspace=ws,
        activation_mode=activation_mode,
    )

    assert layer._fuse_routed_up_mxfp8 is expect_fused
    if expect_fused:
        assert layer.routed_norm is None
        assert rmsnorm_inits == []
        assert len(triton_prepares) == 1
        assert triton_prepares[0]["kernel"] is m5_moe.rms_norm_mxfp8_kernel
        assert triton_prepares[0]["grid"] == (((tokens + 127) // 128) * 128, 1, 1)
        assert triton_prepares[0]["options"]["DIM"] == latent
        assert triton_prepares[0]["options"]["K_TILES"] == latent // 128
        assert isinstance(layer.proj_up, _RecordingQuantizedProjection)
        assert layer.proj_up.encoded is not None
        assert layer.proj_up.activation_mode == "quantized"
        assert layer._routed_up_mx is not None
        assert layer._routed_up_mx.values.untyped_storage().data_ptr() == scratch.normed_latent.untyped_storage().data_ptr()

        layer.finish_routed(scratch.expert_out)
        assert len(triton_launches) == 1
        assert triton_launches[0][0] is m5_moe.rms_norm_mxfp8_kernel
        assert triton_launches[0][1][0] is scratch.expert_out
        assert triton_launches[0][1][2] is layer._routed_up_mx.values
        assert len(layer.proj_up.calls) == 1
        assert layer.proj_up.calls[0] == (scratch.expert_out, layer._routed_up_mx.bases, True)

        # Functional mode drops bound scratch and allocates per-invocation MXFP8 bases.
        layer.functional(session=SimpleNamespace())
        assert layer._routed_up_mx is None
        layer.finish_routed(scratch.expert_out)
        assert len(triton_launches) == 2
        assert len(layer.proj_up.calls) == 2
        assert layer.proj_up.calls[1][2] is True
        assert layer.proj_up.calls[1][1] is not None
    else:
        assert triton_prepares == []
        if rms_norm:
            assert layer.routed_norm is not None
            assert rmsnorm_inits == ["block3.moe.routed_norm"]
        else:
            assert layer.routed_norm is None
        if isinstance(layer.proj_up, _RecordingQuantizedProjection):
            assert layer.proj_up.encoded is None
        layer.finish_routed(scratch.expert_out)
        assert triton_launches == []


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@pytest.mark.parametrize("latent", [768, 1536])
@pytest.mark.parametrize("tokens", [29, 32, 96, 128, 256])
def test_rms_norm_mxfp8_kernel_parity_and_poison_cuda(latent: int, tokens: int) -> None:
    """Fused rms_norm_mxfp8_kernel matches Torch RMSNorm + b12x MXFP8 quantizer under poisoned M-tail scale_mma."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.recipes.mistral5.weights import quantize_bf16_linear_as_mxfp8

    device = torch.device("cuda", 0)
    dim = 512
    eps = 1e-5
    torch.manual_seed(202613)
    x = torch.randn((tokens, latent), dtype=torch.bfloat16, device=device) * 2.0
    x[0].zero_()
    norm_w = torch.randn((latent,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    up_bf16 = torch.randn((dim, latent), dtype=torch.bfloat16, device=device) * 0.04
    up_mx = quantize_bf16_linear_as_mxfp8(up_bf16, allocate=None, rows_per_chunk=256)

    ref_bf16 = F.rms_norm(x.float(), (latent,), norm_w.float(), eps=eps).to(torch.bfloat16)
    ref_mx = allocate_mxfp8_activation(tokens, latent, device)
    ref_mx.values.view(torch.uint8).fill_(0xA5)
    ref_mx.scale_rows.fill_(0xFF)
    ref_mx.scale_mma.fill_(0xFF)
    mxfp8.quantize_mxfp8_rows_cute(ref_bf16, ref_mx.values, ref_mx.scale_rows, ref_mx.scale_mma)

    fused_mx = allocate_mxfp8_activation(tokens, latent, device)
    fused_mx.values.view(torch.uint8).fill_(0xA5)
    fused_mx.scale_rows.fill_(0xFF)
    fused_mx.scale_mma.fill_(0xFF)
    compiled, grid, options = m5_moe.prepare_rms_norm_mxfp8(x, norm_w, fused_mx, tokens, eps=eps)
    m5_moe.launch_rms_norm_mxfp8(compiled, x, norm_w, fused_mx, tokens, grid, options)

    assert torch.equal(fused_mx.scale_rows, ref_mx.scale_rows)
    assert torch.equal(fused_mx.scale_mma, ref_mx.scale_mma)
    assert not (fused_mx.scale_mma == 0xFF).any()
    assert (fused_mx.scale_rows[0, 0] == 127).all()
    assert (fused_mx.values[0].view(torch.uint8) == 0).all()

    y_ref = torch.empty((tokens, dim), dtype=torch.bfloat16, device=device)
    y_fused = torch.empty((tokens, dim), dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device)
    arena.reserve(16 << 20)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        proj_ref = QuantizedProjection(
            ref_bf16,
            up_mx,
            y_ref,
            session=session,
            name="test.up_ref",
            workspace=arena,
            activation_mode="quantized",
        )
        proj_fused = QuantizedProjection(
            x,
            up_mx,
            y_fused,
            session=session,
            name="test.up_fused",
            workspace=arena,
            activation_mode="quantized",
            encoded=fused_mx.as_mxfp8_rows(),
        )
        session.freeze()
        arena.finalize()
        arena.freeze()

        proj_ref(ref_bf16)
        proj_fused(x, encoded_bases=fused_mx.bases, prequantized=True)
        cos = float(F.cosine_similarity(y_fused.float().reshape(1, -1), y_ref.float().reshape(1, -1)).item())
        assert cos > 0.99999
