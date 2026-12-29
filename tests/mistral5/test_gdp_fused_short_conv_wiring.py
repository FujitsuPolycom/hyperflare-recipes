# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for fused short_conv + gdp_prefill wiring in Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import FrozenMapping
from b12x.sequence import gdp_prefill as real_gdp_prefill

from hyperflare_recipes.fixtures.recurrent import BenchmarkStateArena, register_benchmark_state
from hyperflare_recipes.recipes.mistral5 import bootstrap as mistral5_bootstrap
from hyperflare_recipes.recipes.mistral5 import gdp as mistral5_gdp
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import DecoderScratch
from hyperflare_recipes.recipes.mistral5.gdp import (
    GDPMetadata,
    GDPRecords,
    GDPScratch,
    MixedGDPPacking,
    MixedGDPPartitions,
    MixedGDPScratch,
    PreparedGDP,
    _gdp_benchmark_call,
    gdp_prefill_supports_fused_short_conv,
)
from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.weights import GDPWeights

from .test_flash_variant import _flash_params_dict
from .test_gdp_benchmark_state import (
    _fake_prepared_candidate,
    _make_gdp_args,
    _make_recorded_session,
    _make_vmm_like_pool,
    _patch_cpu_session_backend,
    _tiny_mistral5_config,
)


class _CpuAsCudaTensor(torch.Tensor):
    """CPU tensor subclass reporting ``is_cuda=True`` for pure-CPU PreparedGDP contract tests."""

    @property
    def is_cuda(self) -> bool:
        return True


def _as_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_CpuAsCudaTensor)


def _tiny_gdp_weights(cfg: Mistral5Config) -> GDPWeights:
    gdp = cfg.gdp
    dim = cfg.dim
    heads = gdp.n_v_heads
    q_dim = heads * gdp.qk_head_dim
    k_dim = heads * gdp.num_householder * gdp.qk_head_dim
    v_dim = heads * gdp.num_householder * gdp.v_head_dim
    conv_dim = q_dim + k_dim + v_dim
    out_dim = heads * gdp.v_head_dim
    return GDPWeights(
        wqkv_gate=torch.zeros((conv_dim + out_dim, dim), dtype=torch.bfloat16),
        w_decay_beta=torch.zeros((heads * (1 + gdp.num_householder), dim), dtype=torch.bfloat16),
        wo=torch.zeros((dim, out_dim), dtype=torch.bfloat16),
        conv1d=torch.randn((conv_dim, gdp.conv_kernel_size), dtype=torch.bfloat16) * 0.1,
        A_log=torch.zeros((heads,), dtype=torch.float32),
        dt_bias=torch.zeros((heads,), dtype=torch.float32),
        o_norm=torch.ones((out_dim,), dtype=torch.float32),
        q_dim=q_dim,
        k_dim=k_dim,
        v_dim=v_dim,
        output_dim=out_dim,
        local_heads=heads,
    )


def _make_stub_session():
    finalizers: list = []

    class _StubSession:
        def declare(self, reqs, **_kw):
            for req in reqs:
                req.plan.requests.append(req)

        def register_finalizer(self, fn, **_kw):
            finalizers.append(fn)

        def finalize(self):
            for fn in finalizers:
                fn()

    return _StubSession()


def _install_gdp_stubs(monkeypatch: pytest.MonkeyPatch, *, fused: bool):
    """Install lightweight CPU stubs for external CUDA ops so PreparedGDP logic runs end-to-end."""
    log: dict[str, list] = {
        "short_conv_plans": [],
        "short_conv_runs": [],
        "short_conv_out_calls": [],
        "gdp_prefill_caps": [],
        "gdp_prefill_invocations": [],
        "gdp_prefill_binds": [],
        "gdp_prefill_runs": [],
        "gdp_prefill_out_calls": [],
        "gdp_prefill_fused_out_calls": [],
        "gdp_decode_runs": [],
    }

    class _StubProj:
        def __init__(self, src, weight, dst, **_kw):
            self.dst = dst
            self._functional = False

        def functional(self, **_kw):
            self._functional = True
            return self

        def __call__(self, source, **_kw):
            if self._functional:
                return torch.zeros((source.shape[0], self.dst.shape[1]), dtype=self.dst.dtype)
            return self.dst

    class _StubNorm:
        def __init__(self, recurrence, gate, weight, dst, live, **_kw):
            self.dst = dst
            self.encoded = False

        def functional(self, **_kw):
            return self

        def __call__(self, *args, **kwargs):
            if args:
                return torch.zeros_like(args[0])
            return self.dst

    def _make_plan(handle: int, kind: str):
        spec = ScratchBufferSpec(name=f"{kind}_scratch", shape=(64,), dtype=torch.uint8, device=torch.device("cpu"))
        plan = SimpleNamespace(
            handle=handle,
            requests=[],
            scratch_specs=lambda: (spec,),
            layout=SimpleNamespace(scratch_specs=lambda: (spec,)),
        )
        plan.request = lambda **kw: SimpleNamespace(plan=plan, **kw)
        return plan

    @dataclass(frozen=True, kw_only=True)
    class _StubShortConvCaps:
        device: torch.device | str
        mode: str
        channels: int
        kernel_size: int
        max_tokens: int
        max_seqs: int
        max_state_slots: int
        max_speculative_tokens: int = 0
        round_before_silu: bool = False

    def _sc_plan(caps, *, invocation=None):
        p = _make_plan(100 + len(log["short_conv_plans"]), "short_conv")
        log["short_conv_plans"].append((caps, invocation))
        return p

    def _sc_bind(plan, *, scratch, **kwargs):
        return SimpleNamespace(
            plan=plan,
            scratch=scratch,
            gathered_state=torch.zeros((16,), dtype=torch.uint8),
            request_ids=torch.zeros((4,), dtype=torch.int32),
            **kwargs,
        )

    stub_short_conv = SimpleNamespace(
        Caps=_StubShortConvCaps,
        invocation_from_tensors=lambda **kw: FrozenMapping({k: str(v.dtype) for k, v in kw.items() if isinstance(v, torch.Tensor)}),
        plan=_sc_plan,
        bind=_sc_bind,
        run=lambda binding: log["short_conv_runs"].append(binding),
    )

    @dataclass(frozen=True, kw_only=True)
    class _BasePrefillCaps:
        device: torch.device | str
        max_tokens: int
        max_seqs: int
        max_state_slots: int
        heads: int
        num_householder: int = 3
        key_head_dim: int = 128
        value_head_dim: int = 64
        qk_l2norm: bool = True
        fused_gate: bool = True
        checkpoint_export: bool = False
        null_state_index: int | None = None

    if fused:
        @dataclass(frozen=True, kw_only=True)
        class _StubPrefillCaps(_BasePrefillCaps):
            fuse_short_conv: bool = False
            conv_kernel_size: int = 4
            conv_round_before_silu: bool = False
    else:
        _StubPrefillCaps = _BasePrefillCaps

    def _pf_invocation(**kw):
        log["gdp_prefill_invocations"].append(dict(kw))
        return FrozenMapping({"fused": "conv_weight" in kw})

    def _pf_plan(caps, *, invocation=None):
        p = _make_plan(200 + len(log["gdp_prefill_caps"]), "gdp_prefill")
        log["gdp_prefill_caps"].append(caps)
        return p

    def _pf_bind(plan, *, scratch, **kw):
        bd = SimpleNamespace(plan=plan, scratch=scratch, **kw)
        log["gdp_prefill_binds"].append(bd)
        return bd

    stub_gdp_prefill_attrs = {
        "Caps": _StubPrefillCaps,
        "invocation_from_tensors": _pf_invocation,
        "plan": _pf_plan,
        "bind": _pf_bind,
        "run": lambda binding, **opts: log["gdp_prefill_runs"].append((binding, opts)),
    }
    if fused:
        stub_gdp_prefill_attrs["gdp_prefill_fused_conv_out"] = lambda *args: log["gdp_prefill_fused_out_calls"].append(args)
    stub_gdp_prefill = SimpleNamespace(**stub_gdp_prefill_attrs)

    @dataclass(frozen=True, kw_only=True)
    class _StubDecodeCaps:
        device: torch.device | str
        max_tokens: int
        max_seqs: int
        max_state_slots: int
        heads: int
        num_householder: int = 3
        key_head_dim: int = 128
        value_head_dim: int = 64
        max_width: int = 1
        qk_l2norm: bool = True
        fused_gate: bool = True
        null_state_index: int | None = None
        recover_speculative_state: bool = False

    stub_gdp_decode = SimpleNamespace(
        Caps=_StubDecodeCaps,
        invocation_from_tensors=lambda **kw: FrozenMapping({}),
        plan=lambda caps, *, invocation=None: _make_plan(300, "gdp_decode"),
        bind=lambda plan, *, scratch, **kw: SimpleNamespace(plan=plan, scratch=scratch, **kw),
        run=lambda binding, **opts: log["gdp_decode_runs"].append((binding, opts)),
    )

    monkeypatch.setattr(mistral5_gdp, "prepare_projection", lambda *a, **kw: _StubProj(*a, **kw))
    monkeypatch.setattr(mistral5_gdp, "UnquantizedProjection", _StubProj)
    monkeypatch.setattr(mistral5_gdp, "PreparedGatedRMSNorm", _StubNorm)
    monkeypatch.setattr(mistral5_gdp, "short_conv", stub_short_conv)
    monkeypatch.setattr(mistral5_gdp, "gdp_prefill", stub_gdp_prefill)
    monkeypatch.setattr(mistral5_gdp, "gdp_decode", stub_gdp_decode)
    monkeypatch.setattr(mistral5_gdp, "short_conv_out", lambda *args: log["short_conv_out_calls"].append(args))
    monkeypatch.setattr(mistral5_gdp, "gdp_prefill_out", lambda *args: log["gdp_prefill_out_calls"].append(args))
    monkeypatch.setattr(mistral5_gdp, "declare", lambda session, reqs: session.declare(reqs))
    monkeypatch.setattr(mistral5_gdp, "register_finalizer", lambda session, fn, **_kw: session.register_finalizer(fn))
    monkeypatch.setattr(
        mistral5_gdp,
        "prepare_sequence_binding",
        lambda plan, args, *, session, public_bind, set_binding, **_kw: session.register_finalizer(
            lambda: set_binding(public_bind(plan, scratch=torch.zeros((64,), dtype=torch.uint8), **args))
        ),
    )
    monkeypatch.setattr(
        mistral5_gdp,
        "prepare_triton",
        lambda *a, **kw: SimpleNamespace(compiled=SimpleNamespace()),
    )
    monkeypatch.setattr(mistral5_gdp, "launch_triton", lambda *a, **kw: None)
    monkeypatch.setattr(mistral5_gdp, "record_numeric_tensor", lambda _t: None)
    return log


def test_capability_detection_stock_vs_fused_and_kernel_size_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capability probe stays False on stock b12x, partial APIs, and non-4-tap configs."""
    cfg = _tiny_mistral5_config().gdp
    required_caps = {"fuse_short_conv", "conv_kernel_size", "conv_round_before_silu"}

    # Real stock flashinfer without fused short_conv returns False unless fused gdp_prefill is installed in the venv.
    stock_expected = callable(getattr(real_gdp_prefill, "gdp_prefill_fused_conv_out", None)) and (
        required_caps <= set(real_gdp_prefill.Caps.__dataclass_fields__)
    )
    assert gdp_prefill_supports_fused_short_conv(cfg) is stock_expected

    @dataclass(frozen=True, kw_only=True)
    class _CompleteFusedCaps:
        fuse_short_conv: bool = False
        conv_kernel_size: int = 4
        conv_round_before_silu: bool = False

    # Missing or non-callable gdp_prefill_fused_conv_out -> False even when Caps has all three fields.
    monkeypatch.setattr(mistral5_gdp, "gdp_prefill", SimpleNamespace(Caps=_CompleteFusedCaps))
    assert gdp_prefill_supports_fused_short_conv(cfg) is False
    monkeypatch.setattr(
        mistral5_gdp,
        "gdp_prefill",
        SimpleNamespace(Caps=_CompleteFusedCaps, gdp_prefill_fused_conv_out=None),
    )
    assert gdp_prefill_supports_fused_short_conv(cfg) is False

    # Missing any one of the three fused Caps kwargs -> False.
    @dataclass(frozen=True, kw_only=True)
    class _MissingKernelSizeCaps:
        fuse_short_conv: bool = False
        conv_round_before_silu: bool = False

    @dataclass(frozen=True, kw_only=True)
    class _MissingRoundCaps:
        fuse_short_conv: bool = False
        conv_kernel_size: int = 4

    @dataclass(frozen=True, kw_only=True)
    class _MissingFuseCaps:
        conv_kernel_size: int = 4
        conv_round_before_silu: bool = False

    for partial_caps in (_MissingKernelSizeCaps, _MissingRoundCaps, _MissingFuseCaps):
        monkeypatch.setattr(
            mistral5_gdp,
            "gdp_prefill",
            SimpleNamespace(Caps=partial_caps, gdp_prefill_fused_conv_out=lambda *a: None),
        )
        assert gdp_prefill_supports_fused_short_conv(cfg) is False

    # Non-dataclass Caps callable uses inspect.signature fallback and checks all three kwargs.
    def _non_dc_partial(*, fuse_short_conv: bool = False, conv_kernel_size: int = 4):
        return None

    def _non_dc_complete(
        *,
        fuse_short_conv: bool = False,
        conv_kernel_size: int = 4,
        conv_round_before_silu: bool = False,
    ):
        return None

    monkeypatch.setattr(
        mistral5_gdp,
        "gdp_prefill",
        SimpleNamespace(Caps=_non_dc_partial, gdp_prefill_fused_conv_out=lambda *a: None),
    )
    assert gdp_prefill_supports_fused_short_conv(cfg) is False
    monkeypatch.setattr(
        mistral5_gdp,
        "gdp_prefill",
        SimpleNamespace(Caps=_non_dc_complete, gdp_prefill_fused_conv_out=lambda *a: None),
    )
    assert gdp_prefill_supports_fused_short_conv(cfg) is True

    # Complete fused short_conv + gdp_prefill API -> True for conv_kernel_size=4, False for other tap counts.
    monkeypatch.setattr(
        mistral5_gdp,
        "gdp_prefill",
        SimpleNamespace(Caps=_CompleteFusedCaps, gdp_prefill_fused_conv_out=lambda *a: None),
    )
    assert gdp_prefill_supports_fused_short_conv(cfg) is True
    assert gdp_prefill_supports_fused_short_conv(replace(cfg, conv_kernel_size=3)) is False
    assert gdp_prefill_supports_fused_short_conv(replace(cfg, conv_kernel_size=5)) is False


def test_scratch_elision_omits_convolved_qkv_and_shrinks_decoder_overlay_slab_cpu() -> None:
    """Omitting convolved_qkv removes the buffer from GDPScratch and shrinks DecoderScratch.overlay_slab."""
    cfg = _tiny_mistral5_config()
    tokens = 64

    s_full = GDPScratch.allocate(tokens, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=True)
    s_fused = GDPScratch.allocate(tokens, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=False)
    assert s_full.convolved_qkv is not None
    assert s_fused.convolved_qkv is None
    assert s_fused.rows(16).convolved_qkv is None
    assert s_fused.projected_qkv.shape == (tokens, cfg.gdp.conv_dim)
    assert s_fused.projected_qkv.stride(0) == cfg.gdp.conv_dim + cfg.gdp.output_dim

    # DecoderScratch on meta device verifies exact overlay_slab reduction at NemoChonk Flash TP2 M=8192.
    flash_cfg = Mistral5Config.from_dict(_flash_params_dict())
    dec_unfused = DecoderScratch.allocate(
        8192,
        flash_cfg,
        "meta",
        world_size=2,
        compute_logits=False,
        allocate_w2_mx=True,
        allocate_intermediate=False,
        include_gdp_convolved_qkv=True,
        include_mxfp8_indexer_q=True,
        include_bf16_indexer_q=False,
    )
    dec_fused = DecoderScratch.allocate(
        8192,
        flash_cfg,
        "meta",
        world_size=2,
        compute_logits=False,
        allocate_w2_mx=True,
        allocate_intermediate=False,
        include_gdp_convolved_qkv=False,
        include_mxfp8_indexer_q=True,
        include_bf16_indexer_q=False,
    )
    assert dec_unfused.gdp.convolved_qkv is not None
    assert dec_fused.gdp.convolved_qkv is None
    assert dec_fused.rows(4096).gdp.convolved_qkv is None
    assert dec_unfused.overlay_slab is not None and dec_fused.overlay_slab is not None
    expected_conv_bytes = 8192 * (flash_cfg.gdp.conv_dim // 2) * 2
    assert expected_conv_bytes == 230_686_720
    assert dec_unfused.overlay_slab.nbytes == 711_458_816
    assert dec_fused.overlay_slab.nbytes == 489_029_632
    assert dec_unfused.overlay_slab.nbytes - dec_fused.overlay_slab.nbytes == 222_429_184
    assert dec_unfused.overlay_slab.nbytes / (1024**2) == pytest.approx(678.5, abs=0.1)
    assert dec_fused.overlay_slab.nbytes / (1024**2) == pytest.approx(466.4, abs=0.1)
    # _decoder_scratch_tensors tolerates convolved_qkv=None cleanly.
    assert mistral5_bootstrap._decoder_scratch_tensors(dec_fused) == []


def test_prepared_gdp_prefill_unfused_fallback_and_fail_closed_scratch_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On stock flashinfer without fused short_conv, prefill keeps separate short_conv and rejects None scratch."""
    log = _install_gdp_stubs(monkeypatch, fused=False)
    cfg = _tiny_mistral5_config()
    weights = _tiny_gdp_weights(cfg)
    pool = Mistral5StatePool.for_model(cfg, slots=4, pages=2, device="cpu", speculative_tokens=3)
    meta = GDPMetadata.allocate(2, "cpu")
    source = _as_cuda(torch.zeros((16, cfg.dim), dtype=torch.bfloat16))
    session = _make_stub_session()

    # Missing convolved_qkv must fail closed on unfused prefill.
    scratch_none = GDPScratch.allocate(16, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=False)
    with pytest.raises(ValueError, match="convolved_qkv"):
        PreparedGDP(
            weights,
            cfg.gdp,
            source,
            scratch_none,
            pool.gdp(0),
            meta,
            mode="prefill",
            session=session,
            name="unfused.fail",
        )

    scratch = GDPScratch.allocate(16, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=True)
    op = PreparedGDP(
        weights,
        cfg.gdp,
        source,
        scratch,
        pool.gdp(0),
        meta,
        mode="prefill",
        session=session,
        name="unfused.prefill",
    )
    session.finalize()

    assert op._fuse_short_conv is False
    assert op.conv_plan is not None and op.conv_binding is not None
    assert len(log["short_conv_plans"]) == 1
    assert len(log["gdp_prefill_caps"]) == 1
    assert not hasattr(log["gdp_prefill_caps"][0], "fuse_short_conv")
    assert "conv_weight" not in log["gdp_prefill_invocations"][0]
    bd = log["gdp_prefill_binds"][0]
    assert scratch.convolved_qkv is not None
    assert bd.q.untyped_storage().data_ptr() == scratch.convolved_qkv.untyped_storage().data_ptr()

    op(source)
    assert len(log["short_conv_runs"]) == 1
    assert len(log["gdp_prefill_runs"]) == 1


@pytest.mark.parametrize("checkpoint_export", [False, True])
def test_prepared_gdp_prefill_fused_wiring_bound_and_functional_cpu(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_export: bool,
) -> None:
    """When fused short_conv + gdp_prefill API is present, prefill skips short_conv, omits convolved_qkv, and passes strided raw QKV."""
    log = _install_gdp_stubs(monkeypatch, fused=True)
    cfg = _tiny_mistral5_config()
    weights = _tiny_gdp_weights(cfg)
    pool = Mistral5StatePool.for_model(cfg, slots=4, pages=2, device="cpu", speculative_tokens=3)
    state = pool.gdp(0)
    meta = GDPMetadata.allocate(2, "cpu", checkpoint_export=checkpoint_export)
    source = _as_cuda(torch.zeros((16, cfg.dim), dtype=torch.bfloat16))
    scratch = GDPScratch.allocate(16, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=False)
    assert scratch.convolved_qkv is None

    session = _make_stub_session()
    op = PreparedGDP(
        weights,
        cfg.gdp,
        source,
        scratch,
        state,
        meta,
        mode="prefill",
        session=session,
        name="fused.prefill",
        checkpoint_export=checkpoint_export,
    )
    session.finalize()

    assert op._fuse_short_conv is True
    assert op.conv_plan is None and op.conv_binding is None
    assert len(log["short_conv_plans"]) == 0
    assert len(log["gdp_prefill_caps"]) == 1
    caps = log["gdp_prefill_caps"][0]
    assert caps.fuse_short_conv is True
    assert caps.conv_kernel_size == 4
    assert caps.conv_round_before_silu is False
    assert caps.null_state_index == 0
    assert caps.checkpoint_export is checkpoint_export

    bd = log["gdp_prefill_binds"][0]
    expected_outer_stride = cfg.gdp.conv_dim + cfg.gdp.output_dim
    # Zero-copy strided views directly over projected_qkv_gate (no extra copy).
    assert bd.q.untyped_storage().data_ptr() == scratch.projected_qkv_gate.untyped_storage().data_ptr()
    assert bd.k.untyped_storage().data_ptr() == scratch.projected_qkv_gate.untyped_storage().data_ptr()
    assert bd.v.untyped_storage().data_ptr() == scratch.projected_qkv_gate.untyped_storage().data_ptr()
    assert bd.q.stride(0) == expected_outer_stride
    assert bd.k.stride(0) == expected_outer_stride
    assert bd.v.stride(0) == expected_outer_stride
    assert bd.conv_weight is weights.conv1d
    assert bd.conv_state is state.conv_state
    assert bd.conv_state_indices is meta.state_slot_ids
    assert bd.conv_state_is_fresh is meta.state_is_fresh
    if checkpoint_export:
        assert bd.checkpoint_state_indices is meta.checkpoint_state_indices
        assert bd.checkpoint_offsets is meta.checkpoint_offsets

    # Bound execution (both __call__ and direct run_local used by dual-microbatch prefill)
    # skips short_conv.run and runs fused gdp_prefill.run directly.
    op(source)
    assert len(log["short_conv_runs"]) == 0
    assert len(log["gdp_prefill_runs"]) == 1
    assert log["gdp_prefill_runs"][0][0] is bd

    local_out = op.run_local(source)
    assert local_out is scratch.output
    assert len(log["short_conv_runs"]) == 0
    assert len(log["gdp_prefill_runs"]) == 2
    assert log["gdp_prefill_runs"][1][0] is bd

    # Functional execution skips short_conv_out and invokes gdp_prefill_fused_conv_out with exact 28-arg contract.
    func_session = _make_stub_session()
    op_func = PreparedGDP(
        weights,
        cfg.gdp,
        source,
        scratch,
        state,
        meta,
        mode="prefill",
        session=func_session,
        name="fused.prefill.func",
        checkpoint_export=checkpoint_export,
    )
    op_func.functional(session=func_session)
    func_session.finalize()
    op_func(source)

    assert len(log["short_conv_out_calls"]) == 0
    assert len(log["gdp_prefill_out_calls"]) == 0
    assert len(log["gdp_prefill_fused_out_calls"]) == 1
    fused_args = log["gdp_prefill_fused_out_calls"][0]
    assert len(fused_args) == 28
    assert fused_args[17] is weights.conv1d
    assert fused_args[18] is None
    assert fused_args[19] is state.conv_state
    assert fused_args[20] is meta.state_slot_ids
    assert fused_args[21] is meta.state_is_fresh
    assert fused_args[22] == op_func.recurrent_plan.handle


@pytest.mark.parametrize("decode_mode", ["decode", "verify"])
def test_prepared_gdp_mixed_and_decode_verify_wiring_cpu(
    monkeypatch: pytest.MonkeyPatch,
    decode_mode: str,
) -> None:
    """Mixed prompt lane fuses short_conv without convolved_qkv; decode/verify lanes stay unfused."""
    log = _install_gdp_stubs(monkeypatch, fused=True)
    cfg = _tiny_mistral5_config()
    weights = _tiny_gdp_weights(cfg)
    pool = Mistral5StatePool.for_model(cfg, slots=6, pages=2, device="cpu", speculative_tokens=3)
    state = pool.gdp(0)

    # 1. Mixed mode: prompt partition fuses short_conv with convolved_qkv=None; decode partition keeps short_conv.
    prompt_tokens, decode_tokens = 12, 4
    total_tokens = prompt_tokens + decode_tokens
    source = _as_cuda(torch.zeros((total_tokens, cfg.dim), dtype=torch.bfloat16))
    scratch = GDPScratch.allocate(total_tokens, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=False)
    meta = GDPMetadata.allocate(4, "cpu")
    p_meta = GDPMetadata.allocate(1, "cpu")
    d_meta = GDPMetadata.allocate(2, "cpu")
    m_scratch = MixedGDPScratch.allocate(prompt_tokens, decode_tokens, cfg.gdp, "cpu")
    packing = MixedGDPPacking.allocate(prompt_tokens, decode_tokens, total_tokens, "cpu")
    max_width = 2 if decode_mode == "verify" else 1
    records = (
        GDPRecords.allocate(2, cfg.gdp.n_v_heads, max_width, "cpu", num_householder=cfg.gdp.num_householder)
        if decode_mode == "verify"
        else None
    )
    parts = MixedGDPPartitions(
        prompt_metadata=p_meta,
        decode_metadata=d_meta,
        decode_mode=decode_mode,
        scratch=m_scratch,
        packing=packing,
    )
    session = _make_stub_session()
    op_mix = PreparedGDP(
        weights,
        cfg.gdp,
        source,
        scratch,
        state,
        meta,
        mode="mixed",
        session=session,
        name=f"fused.mixed.{decode_mode}",
        max_width=max_width,
        records=records,
        mixed_partitions=parts,
    )
    session.finalize()

    assert op_mix._fuse_short_conv is True
    assert op_mix.prompt_conv_plan is None and op_mix.prompt_conv_binding is None
    assert op_mix.decode_conv_binding is not None
    assert len(log["short_conv_plans"]) == 1
    assert log["short_conv_plans"][0][0].mode == "decode"
    assert log["gdp_prefill_caps"][0].fuse_short_conv is True
    p_bd = log["gdp_prefill_binds"][0]
    assert p_bd.q.untyped_storage().data_ptr() == m_scratch.prompt_qkv.untyped_storage().data_ptr()
    assert p_bd.conv_weight is weights.conv1d
    assert p_bd.conv_state is state.conv_state
    assert p_bd.conv_state_indices is p_meta.state_slot_ids
    assert p_bd.conv_state_is_fresh is p_meta.state_is_fresh

    op_mix(source)
    assert len(log["gdp_prefill_runs"]) == 1
    assert len(log["short_conv_runs"]) == 1
    assert log["short_conv_runs"][0] is op_mix.decode_conv_binding
    assert len(log["gdp_decode_runs"]) == 1

    # 2. Standalone decode/verify never fuses short_conv and still requires convolved_qkv.
    dec_source = _as_cuda(torch.zeros((decode_tokens, cfg.dim), dtype=torch.bfloat16))
    dec_scratch_none = GDPScratch.allocate(decode_tokens, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=False)
    with pytest.raises(ValueError, match="convolved_qkv"):
        PreparedGDP(
            weights,
            cfg.gdp,
            dec_source,
            dec_scratch_none,
            state,
            d_meta,
            mode=decode_mode,
            session=_make_stub_session(),
            name=f"standalone.{decode_mode}.fail",
            max_width=max_width,
            records=records,
        )
    dec_scratch = GDPScratch.allocate(decode_tokens, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=True)
    dec_session = _make_stub_session()
    op_dec = PreparedGDP(
        weights,
        cfg.gdp,
        dec_source,
        dec_scratch,
        state,
        d_meta,
        mode=decode_mode,
        session=dec_session,
        name=f"standalone.{decode_mode}",
        max_width=max_width,
        records=records,
    )
    dec_session.finalize()
    assert op_dec._fuse_short_conv is False
    assert op_dec.conv_binding is not None


def test_prepared_gdp_mixed_unfused_fallback_and_fail_closed_scratch_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unfused mode='mixed' rejects convolved_qkv=None and runs prompt short_conv when provided."""
    log = _install_gdp_stubs(monkeypatch, fused=False)
    cfg = _tiny_mistral5_config()
    weights = _tiny_gdp_weights(cfg)
    pool = Mistral5StatePool.for_model(cfg, slots=6, pages=2, device="cpu", speculative_tokens=3)
    state = pool.gdp(0)

    prompt_tokens, decode_tokens = 12, 4
    total_tokens = prompt_tokens + decode_tokens
    source = _as_cuda(torch.zeros((total_tokens, cfg.dim), dtype=torch.bfloat16))
    meta = GDPMetadata.allocate(4, "cpu")
    p_meta = GDPMetadata.allocate(1, "cpu")
    d_meta = GDPMetadata.allocate(2, "cpu")
    m_scratch = MixedGDPScratch.allocate(prompt_tokens, decode_tokens, cfg.gdp, "cpu")
    packing = MixedGDPPacking.allocate(prompt_tokens, decode_tokens, total_tokens, "cpu")
    parts = MixedGDPPartitions(
        prompt_metadata=p_meta,
        decode_metadata=d_meta,
        decode_mode="decode",
        scratch=m_scratch,
        packing=packing,
    )

    scratch_none = GDPScratch.allocate(total_tokens, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=False)
    with pytest.raises(ValueError, match="convolved_qkv"):
        PreparedGDP(
            weights,
            cfg.gdp,
            source,
            scratch_none,
            state,
            meta,
            mode="mixed",
            session=_make_stub_session(),
            name="unfused.mixed.fail",
            mixed_partitions=parts,
        )

    scratch = GDPScratch.allocate(total_tokens, cfg.dim, cfg.gdp, "cpu", include_convolved_qkv=True)
    session = _make_stub_session()
    op_mix = PreparedGDP(
        weights,
        cfg.gdp,
        source,
        scratch,
        state,
        meta,
        mode="mixed",
        session=session,
        name="unfused.mixed",
        mixed_partitions=parts,
    )
    session.finalize()

    assert op_mix._fuse_short_conv is False
    assert op_mix.prompt_conv_plan is not None and op_mix.prompt_conv_binding is not None
    assert op_mix.decode_conv_binding is not None
    assert [caps.mode for caps, _ in log["short_conv_plans"]] == ["prefill", "decode"]
    assert not hasattr(log["gdp_prefill_caps"][0], "fuse_short_conv")
    assert scratch.convolved_qkv is not None
    p_bd = log["gdp_prefill_binds"][0]
    assert p_bd.q.untyped_storage().data_ptr() == scratch.convolved_qkv.untyped_storage().data_ptr()

    op_mix(source)
    assert log["short_conv_runs"] == [op_mix.prompt_conv_binding, op_mix.decode_conv_binding]
    assert len(log["gdp_prefill_runs"]) == 1
    assert len(log["gdp_decode_runs"]) == 1


def test_gdp_benchmark_call_borrows_disjoint_conv_state_and_preserves_unbacked_rows_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fused prefill autotuning populates conv_* operands, borrows disjoint pool offsets, and never touches unbacked rows."""
    _patch_cpu_session_backend(monkeypatch)
    cfg = _tiny_mistral5_config()
    backed_slots, reserved_slots = 6, 20
    pool = _make_vmm_like_pool(cfg, backed_slots=backed_slots, reserved_slots=reserved_slots)
    pool.reserved_backing.fill_(0x5A)
    gdp_state = pool.gdp(0)

    seq_cap, tokens = 2, 32
    args = _make_gdp_args(gdp_state.recurrent_state, mode="prefill", tokens=tokens, seq_cap=seq_cap)
    args["conv_weight"] = torch.randn((cfg.gdp.conv_dim, cfg.gdp.conv_kernel_size), dtype=torch.bfloat16)
    args["conv_state"] = gdp_state.conv_state
    args["conv_state_indices"] = torch.full((seq_cap,), -1, dtype=torch.int64)
    args["conv_state_is_fresh"] = torch.zeros((seq_cap,), dtype=torch.bool)

    session = _make_recorded_session(checkpoint="fused-conv-bench")
    register_benchmark_state(
        session,
        pool.reserved_backing,
        storage=pool.reserved_backing,
        restore=pool.clear_for_preparation,
    )
    session._tune_status = "tuning"
    try:
        call = _gdp_benchmark_call(
            _fake_prepared_candidate(128),
            args=args,
            session=session,
            name="fused.block0",
            mode="prefill",
            max_width=1,
            workspace=None,
            run_options={"scale": 128**-0.5},
        )
        bench_args, arena, _, binding = call.owners
        assert isinstance(arena, BenchmarkStateArena)
        assert arena.allocated_nbytes == 0
        bench_rec = bench_args["recurrent_state"]
        bench_conv = bench_args["conv_state"]
        assert bench_conv.untyped_storage().data_ptr() == pool.reserved_backing.untyped_storage().data_ptr()
        assert bench_conv.shape == gdp_state.conv_state.shape
        assert bench_conv.stride() == gdp_state.conv_state.stride()
        # Intra-row byte intervals of bench_rec[s] and bench_conv[s] must be strictly disjoint.
        rec_row_bytes = int(bench_rec[0].numel()) * bench_rec.element_size()
        conv_off_bytes = bench_conv.storage_offset() * bench_conv.element_size()
        conv_row_bytes = int(bench_conv[0].numel()) * bench_conv.element_size()
        assert conv_off_bytes >= rec_row_bytes
        assert conv_off_bytes % 256 == 0
        assert conv_off_bytes + conv_row_bytes <= pool.layout.row_bytes
        assert bench_args["conv_weight"] is args["conv_weight"]
        assert bench_args["conv_state_indices"].tolist() == [1, 2]
        assert bench_args["conv_state_is_fresh"].tolist() == [False, False]
        assert binding.conv_state is bench_conv

        live_slots = seq_cap + 1
        bench_rec[:live_slots].fill_(float("nan"))
        bench_conv[:live_slots].fill_(float("nan"))
        call.reset()
        assert not bench_rec[:live_slots].count_nonzero()
        assert not bench_conv[:live_slots].count_nonzero()
        # Unbacked tail rows must remain completely untouched.
        assert torch.all(pool.reserved_backing[live_slots:] == 0x5A)
        assert torch.all(pool.reserved_backing[backed_slots:] == 0x5A)
    finally:
        session.close()

    # Contiguous standalone recurrent_state (slot_row_bytes == rec_row_bytes) allocates a separate bench conv_state.
    contig_rec = torch.zeros((4, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, cfg.gdp.qk_head_dim), dtype=torch.float32)
    contig_conv = torch.full((4, cfg.gdp.conv_dim, 6), 3.0, dtype=torch.bfloat16)
    c_args = _make_gdp_args(contig_rec, mode="prefill", tokens=16, seq_cap=1)
    c_args["conv_weight"] = args["conv_weight"]
    c_args["conv_state"] = contig_conv
    c_args["conv_state_indices"] = torch.full((1,), -1, dtype=torch.int64)
    c_args["conv_state_is_fresh"] = torch.zeros((1,), dtype=torch.bool)
    c_call = _gdp_benchmark_call(
        _fake_prepared_candidate(128),
        args=c_args,
        session=SimpleNamespace(),
        name="fused.contig",
        mode="prefill",
        max_width=1,
        workspace=None,
        run_options={},
    )
    c_bench_args = c_call.owners[0]
    assert c_bench_args["conv_state"].data_ptr() != contig_conv.data_ptr()
    assert c_bench_args["conv_state"].data_ptr() != c_bench_args["recurrent_state"].data_ptr()
    c_call.reset()
    assert torch.all(contig_conv == 3.0)

    # Padded conv_state.stride(1) that fits within the borrowed pool row reuses the arena with exact strides;
    # oversized stride(1) or non-unit stride(2) falls back to a private allocation without aliasing the pool.
    rec_row_bytes = int(gdp_state.recurrent_state[0].numel()) * gdp_state.recurrent_state.element_size()
    conv_off = ((rec_row_bytes + 255) // 256) * 256
    elem_bytes = gdp_state.conv_state.element_size()
    slot_row_elems = pool.layout.row_bytes // elem_bytes
    conv_dim, conv_width = int(gdp_state.conv_state.shape[1]), int(gdp_state.conv_state.shape[2])

    padded_fit_stride1 = conv_width + 2
    padded_fit_bytes = ((conv_dim - 1) * padded_fit_stride1 + conv_width) * elem_bytes
    assert conv_off + padded_fit_bytes <= pool.layout.row_bytes
    padded_fit_conv = pool.reserved_backing.view(gdp_state.conv_state.dtype).as_strided(
        (reserved_slots, conv_dim, conv_width),
        (slot_row_elems, padded_fit_stride1, 1),
        conv_off // elem_bytes,
    )
    oversized_stride1 = (pool.layout.row_bytes // elem_bytes) // max(conv_dim - 1, 1) + 2
    oversized_backing_elems = reserved_slots * slot_row_elems + (conv_dim - 1) * oversized_stride1 + conv_width
    oversized_conv = torch.zeros((oversized_backing_elems,), dtype=gdp_state.conv_state.dtype).as_strided(
        (reserved_slots, conv_dim, conv_width),
        (slot_row_elems, oversized_stride1, 1),
    )
    transposed_conv = torch.zeros((reserved_slots, slot_row_elems), dtype=gdp_state.conv_state.dtype).as_strided(
        (reserved_slots, conv_dim, conv_width),
        (slot_row_elems, 1, conv_dim),
    )

    stride_session = _make_recorded_session(checkpoint="fused-conv-stride-checks")
    register_benchmark_state(
        stride_session,
        pool.reserved_backing,
        storage=pool.reserved_backing,
        restore=pool.clear_for_preparation,
    )
    stride_session._tune_status = "tuning"
    try:
        fit_args = dict(args, conv_state=padded_fit_conv)
        fit_call = _gdp_benchmark_call(
            _fake_prepared_candidate(128),
            args=fit_args,
            session=stride_session,
            name="fused.padded_fit",
            mode="prefill",
            max_width=1,
            workspace=None,
            run_options={},
        )
        fit_conv = fit_call.owners[0]["conv_state"]
        assert fit_conv.untyped_storage().data_ptr() == pool.reserved_backing.untyped_storage().data_ptr()
        assert fit_conv.stride() == (slot_row_elems, padded_fit_stride1, 1)

        for label, bad_conv in (("oversized_stride1", oversized_conv), ("non_unit_stride2", transposed_conv)):
            bad_args = dict(args, conv_state=bad_conv)
            bad_call = _gdp_benchmark_call(
                _fake_prepared_candidate(128),
                args=bad_args,
                session=stride_session,
                name=f"fused.{label}",
                mode="prefill",
                max_width=1,
                workspace=None,
                run_options={},
            )
            fallback_conv = bad_call.owners[0]["conv_state"]
            assert fallback_conv.untyped_storage().data_ptr() != pool.reserved_backing.untyped_storage().data_ptr()
            assert fallback_conv.shape == bad_conv.shape
            assert fallback_conv.is_contiguous()
    finally:
        stride_session.close()


def test_decoder_scratch_split_two_halves_propagates_omitted_convolved_qkv_cpu() -> None:
    """split_two_halves fits inside the reduced overlay_slab when include_gdp_convolved_qkv=False."""
    cfg = _tiny_mistral5_config()
    tokens = 512
    scratch = DecoderScratch.allocate(
        tokens,
        cfg,
        "cpu",
        world_size=2,
        compute_logits=False,
        include_gdp_convolved_qkv=False,
        include_mxfp8_gdp_gated=False,
        include_bf16_gdp_gated=True,
    )
    assert scratch.gdp.convolved_qkv is None
    assert scratch.overlay_slab is not None

    halves = scratch.split_two_halves(
        cfg,
        world_size=2,
        include_gdp_convolved_qkv=False,
        include_mxfp8_gdp_gated=False,
        include_bf16_gdp_gated=True,
        allocate_w2_mx=False,
        allocate_intermediate=True,
    )
    assert halves is not None, "split_two_halves must fit inside overlay_slab when convolved_qkv is omitted"
    s0, s1 = halves
    assert s0.gdp.convolved_qkv is None
    assert s1.gdp.convolved_qkv is None
    assert s0.overlay_slab is not None and s1.overlay_slab is not None
    assert s0.overlay_slab.untyped_storage().data_ptr() == scratch.overlay_slab.untyped_storage().data_ptr()
    assert s1.overlay_slab.untyped_storage().data_ptr() == scratch.overlay_slab.untyped_storage().data_ptr()
    assert s0.overlay_slab.data_ptr() != s1.overlay_slab.data_ptr()
