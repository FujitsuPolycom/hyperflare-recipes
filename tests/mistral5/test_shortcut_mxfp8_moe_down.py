# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for fused wide-residual MXFP8 shortcut activation emission into Mistral 5 routed down-projection."""

from __future__ import annotations

import os
from types import SimpleNamespace

from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
from b12x.quantization import mxfp8
import pytest
import torch

from hyperflare_recipes.components import linear, moe as moe_component, side_streams, sm103_projection
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder
from hyperflare_recipes.recipes.mistral5 import moe as m5_moe
from hyperflare_recipes.recipes.mistral5.bootstrap import _decoder_scratch_tensors
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
    decoder_weights_support_shortcut_mxfp8,
)
from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.weights import (
    BlockWeights,
    GDPWeights,
    LatentMoEWeights,
    Mistral5Weights,
    UngatedMLPWeights,
    WideResidualWeights,
)
from hyperflare_recipes.recipes.mistral5.wide_residual import (
    MXFP8Activation,
    allocate_mxfp8_activation,
)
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


def _tiny_config(*, dim: int = 256, latent: int = 128) -> Mistral5Config:
    return Mistral5Config.from_dict(
        {
            "dim": dim,
            "n_layers": 4,
            "head_dim": 128,
            "hidden_dim": 256,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 512,
            "tied_embeddings": False,
            "max_position_embeddings": 1024,
            "nope": "nope",
            "hybrid_layer_pattern": "M-ME",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 64,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 1,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 64,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,off,off,off",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": latent,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
        }
    )


def _fake_experts():
    return SimpleNamespace(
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


def _fake_weights(cfg: Mistral5Config, *, down_weight) -> Mistral5Weights:
    dim = cfg.dim
    latent = cfg.moe.expert_latent_dim
    conv_dim = cfg.gdp.conv_dim
    qkv_gate_rows = conv_dim + cfg.gdp.v_dim

    def _wide_conn() -> WideResidualWeights:
        return WideResidualWeights(
            read_logit=torch.zeros((3,), dtype=torch.float32),
            write_logit=torch.zeros((3,), dtype=torch.float32),
            retention_logit=torch.zeros((3,), dtype=torch.float32),
        )

    def _gdp_weights() -> GDPWeights:
        return GDPWeights(
            wqkv_gate=torch.zeros((qkv_gate_rows, dim), dtype=torch.bfloat16),
            w_decay_beta=torch.zeros((2 * cfg.gdp.n_v_heads, dim), dtype=torch.bfloat16),
            wo=torch.zeros((dim, cfg.gdp.v_dim), dtype=torch.bfloat16),
            conv1d=torch.zeros((conv_dim, cfg.gdp.conv_kernel_size), dtype=torch.bfloat16),
            A_log=torch.zeros((cfg.gdp.n_v_heads,), dtype=torch.float32),
            dt_bias=torch.zeros((cfg.gdp.n_v_heads,), dtype=torch.float32),
            o_norm=torch.ones((cfg.gdp.v_dim,), dtype=torch.bfloat16),
            q_dim=cfg.gdp.q_dim,
            k_dim=cfg.gdp.k_dim,
            v_dim=cfg.gdp.v_dim,
            output_dim=cfg.gdp.v_dim,
            local_heads=cfg.gdp.n_v_heads,
        )

    block0 = BlockWeights(
        spec=cfg.blocks[0],
        attention_norm=torch.ones((dim,), dtype=torch.bfloat16),
        attention_connection=_wide_conn(),
        mixer=_gdp_weights(),
        ffn_norm=torch.ones((dim,), dtype=torch.bfloat16),
        ffn_connection=_wide_conn(),
        ffn=UngatedMLPWeights(
            w1=torch.zeros((cfg.hidden_dim, dim), dtype=torch.bfloat16),
            w2=torch.zeros((dim, cfg.hidden_dim), dtype=torch.bfloat16),
        ),
    )
    block1 = BlockWeights(
        spec=cfg.blocks[1],
        attention_norm=torch.ones((dim,), dtype=torch.bfloat16),
        attention_connection=_wide_conn(),
        mixer=_gdp_weights(),
        ffn_norm=torch.ones((dim,), dtype=torch.bfloat16),
        ffn_connection=_wide_conn(),
        ffn=LatentMoEWeights(
            shortcut_read_logit=torch.zeros((3,), dtype=torch.float32),
            shortcut_norm=torch.ones((dim,), dtype=torch.bfloat16),
            gate=torch.zeros((cfg.moe.num_experts, dim), dtype=torch.bfloat16),
            router_biases=torch.zeros((cfg.moe.num_experts,), dtype=torch.float32),
            routed_expert_down_proj=down_weight,
            routed_expert_norm=torch.ones((latent,), dtype=torch.bfloat16),
            routed_expert_up_proj=torch.zeros((dim, latent), dtype=torch.bfloat16),
            experts=_fake_experts(),
            shared_experts=UngatedMLPWeights(
                w1=torch.zeros((cfg.moe.shared_intermediate_dim, dim), dtype=torch.bfloat16),
                w2=torch.zeros((dim, cfg.moe.shared_intermediate_dim), dtype=torch.bfloat16),
            ),
        ),
    )
    return Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        readout_logit=torch.zeros((3,), dtype=torch.float32),
        norm=torch.ones((dim,), dtype=torch.bfloat16),
        lm_head=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        blocks=(block0, block1),
        mtp=None,
        allocated_bytes=0,
    )


def test_decoder_scratch_shortcut_mxfp8_allocation_and_rows_cpu() -> None:
    """DecoderScratch omits shortcut_mx by default, allocates it disjointly when requested, and slices at offset 0."""
    cfg = _tiny_config(dim=256, latent=128)
    sc_default = DecoderScratch.allocate(256, cfg, "cpu", compute_logits=False)
    assert sc_default.shortcut_mx is None

    sc_enabled = DecoderScratch.allocate(
        256, cfg, "cpu", compute_logits=False, allocate_mxfp8=True, allocate_shortcut_mxfp8=True
    )
    assert isinstance(sc_enabled.shortcut_mx, MXFP8Activation)
    assert sc_enabled.mixer_mx is not None and sc_enabled.ffn_mx is not None
    # shortcut_mx must be disjoint from mixer_mx, ffn_mx, and overlay_slab because it is read on the MoE side stream.
    shortcut_ptrs = {t.data_ptr() for t in sc_enabled.shortcut_mx.bases}
    main_ptrs = {
        *(t.data_ptr() for t in sc_enabled.mixer_mx.bases),
        *(t.data_ptr() for t in sc_enabled.ffn_mx.bases),
        sc_enabled.overlay_slab.data_ptr(),
    }
    assert shortcut_ptrs.isdisjoint(main_ptrs)

    sub = sc_enabled.rows(96)
    assert sub.shortcut_mx is not None
    v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(96, cfg.dim)
    assert sub.shortcut_mx.values.shape == v_shape
    assert sub.shortcut_mx.scale_rows.shape == r_shape
    assert sub.shortcut_mx.scale_mma.shape == m_shape
    assert sub.shortcut_mx.values.data_ptr() == sc_enabled.shortcut_mx.values.data_ptr()
    assert sub.shortcut_mx.scale_rows.data_ptr() == sc_enabled.shortcut_mx.scale_rows.data_ptr()
    assert sub.shortcut_mx.scale_mma.data_ptr() == sc_enabled.shortcut_mx.scale_mma.data_ptr()
    # Non-CUDA tensors are skipped by _decoder_scratch_tensors, while dataclass traversal visits shortcut_mx cleanly.
    assert _decoder_scratch_tensors(sc_enabled) == []


def test_decoder_weights_support_shortcut_mxfp8_gating_cpu() -> None:
    """Shortcut MXFP8 detection accepts MXFP8LinearWeight on CUDA and rejects BF16, NVFP4, CPU, and misaligned weights."""
    cfg = _tiny_config(dim=256, latent=128)
    mx_w = _fake_weights(cfg, down_weight=_fake_mxfp8_weight(128, 256))
    bf16_w = _fake_weights(cfg, down_weight=torch.zeros((128, 256), dtype=torch.bfloat16))
    nvfp4_w = _fake_weights(cfg, down_weight=_fake_nvfp4_weight(128, 256))
    misaligned_w = _fake_weights(cfg, down_weight=_fake_mxfp8_weight(128, 256, padded_in_features=384))

    assert decoder_weights_support_shortcut_mxfp8(mx_w, "cuda:0") is True
    assert decoder_weights_support_shortcut_mxfp8(mx_w, "cpu") is False
    assert decoder_weights_support_shortcut_mxfp8(mx_w, "meta") is False
    assert decoder_weights_support_shortcut_mxfp8(bf16_w, "cuda:0") is False
    assert decoder_weights_support_shortcut_mxfp8(nvfp4_w, "cuda:0") is False
    assert decoder_weights_support_shortcut_mxfp8(misaligned_w, "cuda:0") is False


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


class _CallableStub:
    def __init__(self, result, *, plan=None, tiered=False):
        self._result = result
        self.plan = plan
        self._is_tiered_routed_experts = tiered

    def functional(self, **kw):
        return self

    def __call__(self, *a, **kw):
        return self._result


def test_prepared_latent_moe_shortcut_encoded_bound_and_functional_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """PreparedLatentMoE wires shortcut_encoded into proj_down and forwards prequantized bases in bound and functional modes."""
    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", _cpu_dense_rows_from_bases)
    monkeypatch.setattr(linear, "QuantizedProjection", _RecordingQuantizedProjection)
    monkeypatch.setattr(linear, "UnquantizedProjection", _RecordingUnquantizedProjection)
    monkeypatch.setattr(m5_moe, "UnquantizedProjection", _RecordingUnquantizedProjection)
    monkeypatch.setattr(m5_moe, "PreparedRouter", lambda *a, **kw: _CallableStub(a[1]))
    monkeypatch.setattr(m5_moe, "PreparedRMSNorm", lambda *a, **kw: _CallableStub(a[2]))
    monkeypatch.setattr(m5_moe, "PreparedUngatedMLP", lambda *a, **kw: _CallableStub(a[5]))
    monkeypatch.setattr(m5_moe, "record_numeric_tensor", lambda tensor: None)
    def _expert_stub(*a, **kw):
        return _CallableStub(
            a[4], plan=SimpleNamespace(memory_requirements=lambda: SimpleNamespace(scratch_nbytes=1024))
        )

    monkeypatch.setattr(moe_component, "PreparedRoutedExperts", _expert_stub)
    monkeypatch.setattr(m5_moe, "PreparedRoutedExperts", _expert_stub)

    cfg = _tiny_config(dim=256, latent=128)
    weights = _fake_weights(cfg, down_weight=_fake_mxfp8_weight(128, 256)).blocks[1].ffn
    assert isinstance(weights, LatentMoEWeights)
    tokens = 64
    scratch = m5_moe.LatentMoEScratch.allocate(tokens, cfg.dim, cfg.moe, "cpu", world_size=1)
    src = torch.zeros((tokens, cfg.dim), dtype=torch.bfloat16)
    shortcut_mx = allocate_mxfp8_activation(tokens, cfg.dim, "cpu")
    shortcut_rows = shortcut_mx.as_mxfp8_rows()
    ws = ScratchArena("cpu")

    layer = m5_moe.PreparedLatentMoE(
        weights,
        cfg.moe,
        src,
        src,
        scratch,
        session=SimpleNamespace(),
        name="block1.moe",
        routed_workspace=ws,
        shared_workspace=ws,
        shortcut_encoded=shortcut_rows,
        activation_mode="auto",
    )
    assert isinstance(layer.proj_down, _RecordingQuantizedProjection)
    assert layer.proj_down.encoded is shortcut_rows

    layer.run_routed(src, shortcut_encoded_bases=shortcut_mx.bases)
    assert len(layer.proj_down.calls) == 1
    called_src, called_bases, called_preq = layer.proj_down.calls[0]
    assert called_src is src
    assert called_bases == shortcut_mx.bases
    assert called_preq is True

    layer.functional(session=SimpleNamespace())
    layer.run_routed_local(src, shortcut_encoded_bases=shortcut_mx.bases)
    assert len(layer.proj_down.calls) == 2
    assert layer.proj_down.calls[1] == (src, shortcut_mx.bases, True)


@pytest.mark.parametrize(
    ("tokens", "activation_mode", "down_kind", "stream_overlap", "expect_fused"),
    [
        (64, "auto", "mxfp8", False, True),
        (64, "auto", "mxfp8", True, True),
        (16, "auto", "mxfp8", False, False),
        (64, "a16", "mxfp8", False, False),
        (64, "auto", "bf16", False, False),
        (64, "auto", "nvfp4", False, False),
    ],
)
def test_prepared_decoder_wires_wide_residual_emit_mxfp8_2_and_side_stream_inputs_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
    activation_mode: str,
    down_kind: str,
    stream_overlap: bool,
    expect_fused: bool,
) -> None:
    """PreparedMistral5Decoder enables wide_residual emit_mxfp8_2 and passes shortcut_mx bases across serial and side-stream paths."""
    wide_inits: list[dict[str, object]] = []
    wide_calls: list[dict[str, object]] = []
    moe_inits: list[dict[str, object]] = []
    moe_calls: list[tuple[str, object]] = []
    side_launches: list[list[torch.Tensor]] = []
    side_joins: list[list[torch.Tensor]] = []

    class _FakeWideOp:
        def __init__(self, streams, read_logit_1, norm_weight_1, **kw):
            self.emit_mxfp8_1 = bool(kw.get("emit_mxfp8_1", False))
            self.emit_mxfp8_2 = bool(kw.get("emit_mxfp8_2", False))
            self.store_normed_2 = bool(kw.get("store_normed_2", True))
            self.read2 = kw.get("read_logit_2") is not None
            wide_inits.append(
                {
                    "read2": self.read2,
                    "store_normed_2": self.store_normed_2,
                    "emit_mxfp8_2": self.emit_mxfp8_2,
                }
            )

        def __call__(self, streams, update=None, **kw):
            wide_calls.append(
                {
                    "read2": self.read2,
                    "emit_mxfp8_2": self.emit_mxfp8_2,
                    "mxfp8_out_2": kw.get("mxfp8_out_2"),
                }
            )
            out_1 = kw.get("out_1")
            mx_1 = kw.get("mxfp8_out_1") if self.emit_mxfp8_1 else None
            out_2 = kw.get("out_2") if self.read2 else None
            mx_2 = kw.get("mxfp8_out_2") if (self.read2 and self.emit_mxfp8_2) else None
            return streams, (out_1, mx_1), ((out_2, mx_2) if self.read2 else None)

    class _FakeGDP:
        def __init__(self, *a, **kw):
            self.all_reduce = None
            self.recurrent_plan = None

        def __call__(self, x, **kw):
            return x

    class _FakeMLP:
        def __init__(self, *a, **kw):
            self.output = a[5]

        def __call__(self, x, **kw):
            return self.output

    class _FakeMoE:
        def __init__(self, *a, **kw):
            self.scratch = a[4]
            self.has_routed_collective = False
            self.shared_all_reduce = None
            self.experts = SimpleNamespace(plan=SimpleNamespace())
            self.shortcut_encoded = kw.get("shortcut_encoded")
            moe_inits.append({"shortcut_encoded": self.shortcut_encoded})

        def run_routed(self, shortcut_source, *, shortcut_encoded_bases=None, output=None, **kw):
            moe_calls.append(("run_routed", shortcut_encoded_bases))
            return self.scratch.routed_output if output is None else output

        def run_routed_local(self, shortcut_source, *, shortcut_encoded_bases=None, output=None, **kw):
            moe_calls.append(("run_routed_local", shortcut_encoded_bases))
            return self.scratch.expert_out if output is None else output

        def run_shared(self, ffn_source, **kw):
            return self.scratch.reduced_shared_output

    class _FakeTask:
        def __init__(self, run):
            self.run = run

        def launch(self, anchor, inputs, outputs):
            side_launches.append(list(inputs))
            self.run(inputs, outputs)
            return outputs

        def join(self, dep, inputs, outputs):
            side_joins.append(list(inputs))
            return outputs

        def close(self):
            return None

    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", _cpu_dense_rows_from_bases)
    monkeypatch.setattr(m5_decoder, "PreparedWideWriteDualRead", _FakeWideOp)
    monkeypatch.setattr(m5_decoder, "PreparedGDP", _FakeGDP)
    monkeypatch.setattr(m5_decoder, "PreparedUngatedMLP", _FakeMLP)
    monkeypatch.setattr(m5_decoder, "PreparedLatentMoE", _FakeMoE)
    monkeypatch.setattr(m5_decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace(__call__=lambda: a[2]))
    monkeypatch.setattr(m5_decoder, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(m5_decoder, "launch_triton", lambda *a, **kw: None)
    monkeypatch.setattr(side_streams, "register", lambda run, purpose, device: _FakeTask(run))
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _dev: False)
    # Allow weight_supports_fused_mxfp8 to test real MXFP8LinearWeight vs BF16/NVFP4 logic on CPU tensors.
    monkeypatch.setattr(
        m5_decoder,
        "weight_supports_fused_mxfp8",
        lambda w, _dev, k: isinstance(w, MXFP8LinearWeight) and int(w.padded_in_features) == k and k % 128 == 0,
    )

    cfg = _tiny_config(dim=256, latent=128)
    if down_kind == "mxfp8":
        down_w = _fake_mxfp8_weight(128, 256)
    elif down_kind == "nvfp4":
        down_w = _fake_nvfp4_weight(128, 256)
    else:
        down_w = torch.zeros((128, 256), dtype=torch.bfloat16)

    weights = _fake_weights(cfg, down_weight=down_w)
    pool = Mistral5StatePool.for_model(cfg, slots=2, pages=2, device="cpu", speculative_tokens=1)
    meta = Mistral5Metadata.allocate(tokens, 1, 2, "cpu", shared_page_table=True)
    ws = DecoderWorkspaces.create("cpu", stream_overlap=stream_overlap)

    dec = PreparedMistral5Decoder(
        weights,
        pool,
        meta,
        mode="prefill" if tokens >= 29 else "decode",
        session=SimpleNamespace(native_dense_activations=False),
        workspace=ws.main,
        moe_workspace=ws.moe,
        stream_overlap=stream_overlap,
        compute_logits=False,
        activation_mode=activation_mode,
    )

    # Block 0's end_write_next_read feeds Block 1 (the Shortcut MoE block).
    shortcut_wide_inits = [entry for entry in wide_inits if entry["read2"]]
    assert len(shortcut_wide_inits) == 1
    assert shortcut_wide_inits[0]["store_normed_2"] is True
    assert shortcut_wide_inits[0]["emit_mxfp8_2"] is expect_fused

    assert len(moe_inits) == 1
    if expect_fused:
        assert dec.scratch.shortcut_mx is not None
        assert moe_inits[0]["shortcut_encoded"] is not None
    else:
        assert dec.scratch.shortcut_mx is None
        assert moe_inits[0]["shortcut_encoded"] is None

    dec.forward_embeddings(torch.zeros((tokens, cfg.dim), dtype=torch.bfloat16))
    shortcut_wide_calls = [entry for entry in wide_calls if entry["read2"]]
    assert len(shortcut_wide_calls) == 1
    if expect_fused:
        assert shortcut_wide_calls[0]["mxfp8_out_2"] is dec.scratch.shortcut_mx
        assert len(moe_calls) == 1
        assert moe_calls[0][1] == dec.scratch.shortcut_mx.bases
        if stream_overlap:
            assert len(side_launches) == 1 and len(side_joins) == 1
            assert side_launches[0][2:5] == list(dec.scratch.shortcut_mx.bases)
            assert side_joins[0][2:5] == list(dec.scratch.shortcut_mx.bases)
    else:
        assert shortcut_wide_calls[0]["mxfp8_out_2"] is None
        assert len(moe_calls) == 1
        assert moe_calls[0][1] is None

    # Passing an external DecoderScratch without shortcut_mx falls back cleanly to emit_mxfp8_2=False.
    if expect_fused and not stream_overlap:
        wide_inits.clear()
        moe_inits.clear()
        ext_scratch = DecoderScratch.allocate(
            tokens, cfg, "cpu", compute_logits=False, allocate_mxfp8=True, allocate_shortcut_mxfp8=False
        )
        PreparedMistral5Decoder(
            weights,
            pool,
            meta,
            mode="prefill",
            session=SimpleNamespace(native_dense_activations=False),
            workspace=ws.main,
            moe_workspace=ws.moe,
            scratch=ext_scratch,
            stream_overlap=False,
            compute_logits=False,
            activation_mode=activation_mode,
        )
        ext_wide = [entry for entry in wide_inits if entry["read2"]]
        assert len(ext_wide) == 1 and ext_wide[0]["emit_mxfp8_2"] is False
        assert len(moe_inits) == 1 and moe_inits[0]["shortcut_encoded"] is None


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)
@pytest.mark.parametrize("tokens", [29, 96, 128, 256])
def test_wide_residual_shortcut_mxfp8_moe_down_parity_and_poison_cuda(tokens: int) -> None:
    """Fused wide_residual emit_mxfp8_2 + prequantized moe_down matches separate BF16->MXFP8 under poisoned scale_mma."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.linear import QuantizedProjection
    from hyperflare_recipes.recipes.mistral5.weights import quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.mistral5.wide_residual import PreparedWideWriteDualRead

    device = torch.device("cuda", 0)
    dim, latent = 512, 256
    torch.manual_seed(202612)
    streams = torch.randn((tokens, 3, dim), dtype=torch.bfloat16, device=device) * 0.5
    r1 = torch.randn((3,), dtype=torch.float32, device=device)
    w1 = torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    r2 = torch.randn((3,), dtype=torch.float32, device=device)
    w2 = torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    down_bf16 = torch.randn((latent, dim), dtype=torch.bfloat16, device=device) * 0.04
    down_mx = quantize_bf16_linear_as_mxfp8(down_bf16, allocate=None, rows_per_chunk=256)

    out_1 = torch.empty((tokens, dim), dtype=torch.bfloat16, device=device)
    shortcut_in = torch.empty((tokens, dim), dtype=torch.bfloat16, device=device)
    shortcut_mx = allocate_mxfp8_activation(tokens, dim, device)
    y_ref = torch.empty((tokens, latent), dtype=torch.bfloat16, device=device)
    y_fused = torch.empty((tokens, latent), dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device)
    arena.reserve(16 << 20)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        wide_op = PreparedWideWriteDualRead(
            streams,
            r1,
            w1,
            store_normed_1=True,
            emit_mxfp8_1=False,
            read_logit_2=r2,
            norm_weight_2=w2,
            store_normed_2=True,
            emit_mxfp8_2=True,
        )
        proj_ref = QuantizedProjection(
            shortcut_in,
            down_mx,
            y_ref,
            session=session,
            name="test.down_ref",
            workspace=arena,
            activation_mode="quantized",
        )
        proj_fused = QuantizedProjection(
            shortcut_in,
            down_mx,
            y_fused,
            session=session,
            name="test.down_fused",
            workspace=arena,
            activation_mode="quantized",
            encoded=shortcut_mx.as_mxfp8_rows(),
        )
        session.freeze()
        arena.finalize()
        arena.freeze()

        shortcut_mx.values.view(torch.uint8).fill_(0xA5)
        shortcut_mx.scale_rows.fill_(0xFF)
        shortcut_mx.scale_mma.fill_(0xFF)

        wide_op(streams, out_1=out_1, out_2=shortcut_in, mxfp8_out_2=shortcut_mx)
        assert not (shortcut_mx.scale_mma == 0xFF).any()
        proj_ref(shortcut_in)
        proj_fused(shortcut_in, encoded_bases=shortcut_mx.bases, prequantized=True)
        assert torch.equal(y_fused, y_ref)
