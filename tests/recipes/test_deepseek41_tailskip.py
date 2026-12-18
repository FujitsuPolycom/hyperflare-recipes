# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for DeepSeek-V4.1 B=1-scoped TailSkip."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import make_dataclass, replace
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
import triton
import triton.language as tl

from hyperflare_recipes.components.causal_prefix import (
    PreparedCausalPrefixAllocation,
    _validate_conf_frame_out,
    _validate_frame_tensor,
)
from hyperflare_recipes.components.expert_placement import ExpertPlacement
from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
from hyperflare_recipes.recipes.deepseek41 import bootstrap as bs
from hyperflare_recipes.recipes.deepseek41 import recipe as recipe_mod
from hyperflare_recipes.recipes.deepseek41 import staged as staged_mod
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _calibrate_tailskip_cutoff,
    _forward_namespace_exclude,
    derive_tailskip_cutoff,
)
from hyperflare_recipes.recipes.deepseek41.recipe import (
    RECIPE,
    DeepSeek41Parameters,
    _has_proposal_confidence_economic_cut_support,
)
from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config
from hyperflare_recipes.recipes.deepseek41.staged import (
    StagedPackedSpeculativeForward,
    _ALL_NS_EXCLUDE,
    _PackedProposalStage,
    _PackedTargetStemStage,
    _stage_namespace_exclude,
    wrap_staged_forward,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
from tests.recipes.test_deepseek41_staged import (
    _FakePackedProposalSource,
    _FakePackedRound,
    _FakePackedTarget,
    _make_fake_spec_owner,
)

_CUDA_TESTS_ENABLED = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
_REQUIRES_CUDA = pytest.mark.skipif(
    not (_CUDA_TESTS_ENABLED and torch.cuda.is_available()),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)


def _dspark_spec() -> SpeculationParameters:
    assert RECIPE.parameters.speculation is not None
    return RECIPE.parameters.speculation


def _cal(fwds, cfg, **kw):
    defaults = dict(
        blocks=4,
        device=torch.device("cpu"),
        pool=None,
        session=None,
        collective=None,
        coordinator=None,
        core_storage=None,
    )
    defaults.update(kw)
    return _calibrate_tailskip_cutoff(fwds, config=cfg, **defaults)


class _NoopPool:
    def clear_for_preparation(self):
        pass


class _RecordingAllocator:
    def __init__(self):
        self.min_survival_cutoff: float | None = None
        self.calls: list[tuple[tuple, dict]] = []

    def configure_tailskip(self, cutoff):
        self.min_survival_cutoff = None if cutoff is None else float(cutoff)

    def __call__(self, confidence, slots, submitted, source_valid, prefix_limits, output_lengths, **kwargs):
        self.calls.append(((confidence, slots, submitted, source_valid, prefix_limits, output_lengths), kwargs))
        if self.min_survival_cutoff is not None:
            cfo = kwargs["conf_frame_out"]
            frame = int(kwargs["frame"][0].item())
            cfo[frame, : confidence.shape[0], 1:] = -1.0
            output_lengths.fill_(2)
        return torch.ones((confidence.shape[0],), dtype=torch.bool, device=confidence.device)


class _CallableFakePackedTarget(_FakePackedTarget):
    def __call__(self, proposal):
        return SimpleNamespace(admitted=proposal.active)


def _make_fake_round(
    owner,
    batch: int,
    packed_tokens: int,
    *,
    with_broadcast: bool = False,
    enable_tailskip: bool = False,
):
    rnd = _FakePackedRound(
        _FakePackedProposalSource(owner, batch=batch, width=6),
        _CallableFakePackedTarget(owner, batch=batch, width=6, packed_tokens=packed_tokens),
    )
    rnd.allocator = _RecordingAllocator()
    if enable_tailskip:
        rnd.allocator.configure_tailskip(0.15)
    if with_broadcast:
        rnd.broadcast = lambda tensors: None
    return rnd


def _make_stem_inputs(batch: int, depth: int, *, device=None):
    return (
        torch.arange(batch, dtype=torch.int64, device=device),
        torch.ones((batch,), dtype=torch.bool, device=device),
        torch.ones((batch,), dtype=torch.bool, device=device),
        torch.full((batch,), 4, dtype=torch.int64, device=device),
        torch.ones((batch,), dtype=torch.bool, device=device),
        torch.arange(batch * (depth + 1), dtype=torch.int64, device=device).view(batch, depth + 1),
    )


def _assert_alloc_call(alloc, rnd, owner, batch: int, enable_ts: bool):
    assert len(alloc.calls) == 1
    _, kw = alloc.calls[0]
    if enable_ts:
        assert kw["conf_frame_out"] is rnd.confidence_output
        assert kw["frame"] is owner.frame
        assert torch.all(rnd.confidence_output[1, :batch, 1:] == -1.0)
        assert torch.allclose(rnd.confidence_output[0], torch.full_like(rnd.confidence_output[0], 0.77))
    else:
        assert kw == {}
        assert not (rnd.confidence_output == -1.0).any()


def _assert_cuda_dispatch_result(
    rnd,
    owner,
    *,
    batch: int,
    depth: int,
    cap: int,
    enable_ts: bool,
    admitted=None,
    agree_scale: float = 2.0,
    meta_lengths=None,
):
    device = rnd.confidence_output.device
    if enable_ts:
        assert agree_scale in (2.0, 1.0)
        accepted = agree_scale == 2.0
        exp_len, exp_tail = (2, -1.0) if accepted else (0, 0.0)
        if admitted is not None:
            assert admitted.tolist() == [accepted]
        assert owner.inputs.query_lengths[0].item() == exp_len
        if meta_lengths is not None:
            assert meta_lengths[0].item() == exp_len
        assert abs(rnd.confidence_output[1, 0, 0].item() - 0.40) < 1e-6
        assert all(x == exp_tail for x in rnd.confidence_output[1, 0, 1:].tolist())
        if not accepted:
            assert not (rnd.confidence_output == -1.0).any()
        assert torch.allclose(rnd.confidence_output[0], torch.full((cap, depth), 0.77, device=device))
    else:
        if admitted is not None:
            assert admitted.tolist() == [True] * batch
        assert owner.inputs.query_lengths[:batch].tolist() == [depth + 1] * batch
        assert not (rnd.confidence_output == -1.0).any()


@triton.jit
def _length_scaled_work_kernel(LengthsPtr, OutPtr, SCALE_ITERS: tl.constexpr):
    n_tok = tl.load(LengthsPtr)
    acc = tl.full((1,), 1.0, tl.float32)
    total = n_tok * SCALE_ITERS
    for _ in range(total):
        acc = acc * 1.000001 + 0.000001
    tl.store(OutPtr + tl.arange(0, 1), acc)


def test_derive_tailskip_cutoff_thresholds_nonfinite_and_steps():
    for bad in (
        (0.0, 10.0, 6),
        (10.0, 0.0, 6),
        (-1.0, 10.0, 6),
        (10.0, -1.0, 6),
        (float("nan"), 10.0, 6),
        (10.0, float("nan"), 6),
        (float("inf"), 10.0, 6),
        (11.0, float("inf"), 6),
        (float("inf"), float("inf"), 6),
        (float("-inf"), 10.0, 6),
        (10.0, float("-inf"), 6),
        (26.62, 42.43, 0),
        (26.62, 42.43, -2),
        (26.62, 42.43, True),
    ):
        assert derive_tailskip_cutoff(bad[0], bad[1], steps=bad[2]) is None

    assert derive_tailskip_cutoff(8.0, 8.4, steps=6) is None
    assert derive_tailskip_cutoff(10.0, 11.49, steps=6) is None

    # Independent threshold checks: slope >= 1.15, delta_t >= 0.40, delta_t / t_typ >= 0.025.
    assert derive_tailskip_cutoff(10.0, 11.4, steps=1) is None
    assert derive_tailskip_cutoff(10.0, 11.5, steps=1) == 0.22
    assert derive_tailskip_cutoff(7.8, 10.14, steps=6) is None
    assert derive_tailskip_cutoff(8.0, 10.4, steps=6) == 0.087
    assert derive_tailskip_cutoff(20.0, 25.0, steps=10) is None
    assert derive_tailskip_cutoff(20.0, 26.0, steps=10) == 0.08

    assert derive_tailskip_cutoff(26.62, 42.43, steps=6) == 0.1526
    assert derive_tailskip_cutoff(20.0, 24.5, steps=6) == 0.08
    assert derive_tailskip_cutoff(10.0, 30.0, steps=6) == 0.22
    assert derive_tailskip_cutoff(20.0, 30.0, steps=4) == 0.2


def test_deepseek41_tailskip_cli_usage_errors_manifest_scope_and_capability_guard(monkeypatch):
    parser = argparse.ArgumentParser()
    defaults = RECIPE.parameters
    ctx = ParameterContext(defaults=defaults)
    defaults.add_arguments(parser, ctx)
    assert not hasattr(defaults, "tailskip_min_l")

    # Supported Ignition build permits valid --tailskip modes (including implicit on -> 0.15 and cutoff == 1.0).
    monkeypatch.setattr(recipe_mod, "_has_proposal_confidence_economic_cut_support", lambda: True)
    for argv, exp_mode, exp_cutoff in (
        (["--tailskip", "on", "--tailskip-min-survival", "0.15"], "on", 0.15),
        (["--tailskip", "on"], "on", None),
        (["--tailskip", "on", "--tailskip-min-survival", "1.0"], "on", 1.0),
        (["--tailskip", "auto"], "auto", None),
    ):
        parsed = defaults.resolve(parser.parse_args(argv), None, "deepseek41", ctx)
        parsed.validate(ctx)
        assert parsed.tailskip == exp_mode
        assert parsed.tailskip_min_survival == exp_cutoff

    parsed_auto = defaults.resolve(parser.parse_args(["--tailskip", "auto"]), None, "deepseek41", ctx)
    parsed_off = defaults.resolve(parser.parse_args(["--tailskip", "off"]), None, "deepseek41", ctx)
    parsed_on_exp = defaults.resolve(
        parser.parse_args(["--tailskip", "on", "--tailskip-min-survival", "0.20"]), None, "deepseek41", ctx
    )

    # manifest_parameters must emit both fields under ParameterScope.DEPLOYMENT (never COMBINE) for flare combine compatibility.
    def _non_deployment(p):
        return [(k, sc, v) for k, sc, v in p.manifest_parameters(ctx) if sc != ParameterScope.DEPLOYMENT]

    for p, expected_items in (
        (parsed_off, [("tailskip", ParameterScope.DEPLOYMENT, "off")]),
        (parsed_auto, [("tailskip", ParameterScope.DEPLOYMENT, "auto")]),
        (
            parsed_on_exp,
            [
                ("tailskip", ParameterScope.DEPLOYMENT, "on"),
                ("tailskip_min_survival", ParameterScope.DEPLOYMENT, 0.20),
            ],
        ),
    ):
        entries = p.manifest_parameters(ctx)
        for item in expected_items:
            assert item in entries
        assert not any(
            k in ("tailskip", "tailskip_min_survival") and sc == ParameterScope.COMBINE for k, sc, _ in entries
        )
    assert _non_deployment(parsed_off) == _non_deployment(parsed_auto) == _non_deployment(parsed_on_exp)

    assert not any("tailskip" in part for part in parsed_off.status_parts(ctx))
    assert "tailskip (auto)" in parsed_auto.status_parts(ctx)
    assert "tailskip (on)" in parsed_on_exp.status_parts(ctx)

    # CLI conflicts and strict (0, 1] bounds raise UsageError in validate(), never ValueError in resolve().
    for argv, pattern in (
        (["--tailskip", "auto", "--tailskip-min-survival", "0.15"], "--tailskip on"),
        (["--tailskip", "off", "--tailskip-min-survival", "0.15"], "--tailskip on"),
        (["--tailskip", "on", "--tailskip-min-survival", "0.0"], r"\(0, 1\]"),
        (["--tailskip", "on", "--mtp-draft-tokens", "0"], "positive learned draft depth"),
        (["--tailskip", "auto", "--mtp-draft-tokens", "0"], "positive learned draft depth"),
    ):
        resolved = defaults.resolve(parser.parse_args(argv), None, "deepseek41", ctx)
        with pytest.raises(UsageError, match=pattern):
            resolved.validate(ctx)

    # Reject bool, out-of-range, and non-finite cutoffs via validate() with one accurate (0, 1] UsageError.
    for bad_val in (True, False, 0.0, -0.1, 1.1, float("nan"), float("inf"), float("-inf")):
        p = DeepSeek41Parameters(speculation=_dspark_spec(), tailskip="on", tailskip_min_survival=bad_val)
        with pytest.raises(UsageError, match=r"\(0, 1\]"):
            p.validate(ctx)

    # Reject explicit TP1 SM103 with UsageError, while single-GPU SM103 auto-selection probes
    # (world_size > 1, replicated GPU) and --tailskip off must NOT raise UsageError.
    sm103_gpu = planning.Gpu(0, "GB300", "GPU-sm103", 256 << 30, 250 << 30, (10, 3))
    sm103_tp1_ctx = ParameterContext(defaults=defaults, world_size=1, gpus=(sm103_gpu,))
    with pytest.raises(UsageError, match="SM103.*--tailskip"):
        parsed_auto.validate(sm103_tp1_ctx)
    parsed_off.validate(sm103_tp1_ctx)

    sm103_probe_ctx = ParameterContext(defaults=defaults, world_size=4, gpus=(sm103_gpu,) * 4)
    assert parsed_auto._is_single_gpu_probe(sm103_probe_ctx.gpus) is True
    parsed_auto.validate(sm103_probe_ctx)

    # Fail closed when installed Ignition lacks the -1.0 economic-cut sentinel constant; --tailskip off still passes.
    monkeypatch.setattr(recipe_mod, "_has_proposal_confidence_economic_cut_support", lambda: False)
    parsed_off.validate(ctx)
    with pytest.raises(UsageError, match="-1.0 proposal_confidence"):
        parsed_auto.validate(ctx)
    with pytest.raises(ValueError, match="-1.0 proposal_confidence"):
        PreparationConfig(parameters=parsed_auto, devices=(0, 1, 2, 3))


def test_recipe_import_and_cli_validation_import_hygiene():
    script = """
import argparse, sys
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext

parser = argparse.ArgumentParser()
ctx = ParameterContext(defaults=RECIPE.parameters)
RECIPE.parameters.add_arguments(parser, ctx)
parsed_off = RECIPE.parameters.resolve(parser.parse_args(["--tailskip", "off"]), None, "deepseek41", ctx)
parsed_off.validate(ctx)
for mod in ("torch", "triton", "b12x"):
    assert mod not in sys.modules, f"unexpected {mod} import on --tailskip off"

for argv in (["--tailskip", "auto"], ["--tailskip", "on"]):
    parsed = RECIPE.parameters.resolve(parser.parse_args(argv), None, "deepseek41", ctx)
    try:
        parsed.validate(ctx)
    except UsageError:
        pass
for mod in ("triton", "b12x"):
    assert mod not in sys.modules, f"unexpected {mod} import on --tailskip auto/on"
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True)


def test_preparation_config_programmatic_tailskip_validation(monkeypatch):
    monkeypatch.setattr(recipe_mod, "_has_proposal_confidence_economic_cut_support", lambda: True)
    spec = _dspark_spec()
    default_params = DeepSeek41Parameters()
    assert default_params.tailskip == "off"
    assert default_params.tailskip_min_survival is None

    cfg = PreparationConfig(parameters=DeepSeek41Parameters(speculation=spec, tailskip="auto"), devices=(0, 1, 2, 3))
    assert cfg.tailskip == "auto"
    assert cfg.tailskip_min_survival is None

    cfg_one = PreparationConfig(
        parameters=DeepSeek41Parameters(speculation=spec, tailskip="on", tailskip_min_survival=1.0),
        devices=(0, 1, 2, 3),
    )
    assert cfg_one.tailskip_min_survival == 1.0

    no_draft = SpeculationParameters(draft_tokens=0)
    for bad_kwargs in (
        {"speculation": spec, "tailskip": "invalid"},
        {"speculation": spec, "tailskip": "off", "tailskip_min_survival": 0.15},
        {"speculation": spec, "tailskip": "auto", "tailskip_min_survival": 0.15},
        {"speculation": spec, "tailskip": "on", "tailskip_min_survival": 0.0},
        {"speculation": spec, "tailskip": "on", "tailskip_min_survival": 1.1},
        {"speculation": spec, "tailskip": "on", "tailskip_min_survival": True},
        {"speculation": spec, "tailskip": "on", "tailskip_min_survival": float("nan")},
        {"speculation": spec, "tailskip": "on", "tailskip_min_survival": float("inf")},
        {"tailskip": "on", "speculation": None},
        {"tailskip": "auto", "speculation": None},
        {"tailskip": "on", "speculation": no_draft},
        {"tailskip": "auto", "speculation": no_draft},
    ):
        with pytest.raises(ValueError):
            PreparationConfig(parameters=DeepSeek41Parameters(**bad_kwargs), devices=(0, 1, 2, 3))

    with pytest.raises(ValueError, match="SM103.*--tailskip"):
        PreparationConfig(
            parameters=DeepSeek41Parameters(
                speculation=spec,
                tailskip="auto",
                expert_scale_compression=replace(default_params.expert_scale_compression, encoding=None),
            ),
            devices=(0,),
            kernel_cache="/tmp/sm103_cache",
            sm103=SM103Config(placements=(("layers.0.ffn", ExpertPlacement(2, (1,), (0,))),)),
        )


def test_ignition_sentinel_capability_check_detects_missing_and_present(monkeypatch):
    import ignition.preparation.execution as ignition_exec

    monkeypatch.setattr(ignition_exec, "PROPOSAL_CONFIDENCE_ECONOMIC_CUT_SENTINEL", -1.0, raising=False)
    assert _has_proposal_confidence_economic_cut_support() is True
    monkeypatch.delattr(ignition_exec, "PROPOSAL_CONFIDENCE_ECONOMIC_CUT_SENTINEL", raising=False)
    assert _has_proposal_confidence_economic_cut_support() is False


def test_staged_wrapper_b1_only_scoping_namespace_exclusion_and_stage_keys(monkeypatch):
    from b12x.preparation import FrozenMapping

    monkeypatch.setattr(recipe_mod, "_has_proposal_confidence_economic_cut_support", lambda: True)
    spec = _dspark_spec()
    owner = _make_fake_spec_owner(max_batch=8, hidden=64)
    packed_b1 = _make_fake_round(owner, batch=1, packed_tokens=8)
    packed_b2 = _make_fake_round(owner, batch=2, packed_tokens=16)

    pol = DeepSeek41TP3Policy.resolve(world_size=4)
    wrapped_b1 = wrap_staged_forward(packed_b1, kind="speculative", name="spec_b1_p8", policy=pol)
    wrapped_b2 = wrap_staged_forward(packed_b2, kind="speculative", name="spec_b2_p16", policy=pol)
    assert isinstance(wrapped_b1, StagedPackedSpeculativeForward)

    # bootstrap.py add() namespace exclusion helper: B=1 packed speculative keeps "tailskip"; B>=2 and non-packed exclude it.
    assert _forward_namespace_exclude(packed_b1, "speculative") == ()
    assert _forward_namespace_exclude(wrapped_b1, "speculative") == ()
    assert _forward_namespace_exclude(packed_b2, "speculative") == ("tailskip",)
    assert _forward_namespace_exclude(wrapped_b2, "speculative") == ("tailskip",)
    assert _forward_namespace_exclude(SimpleNamespace(decoder=SimpleNamespace(layers=())), "decode") == ("tailskip",)

    # Explicit ON without --tailskip-min-survival defaults to 0.15, unwraps & deduplicates, and configures B=1 ONLY.
    logs: list[str] = []
    cfg_on_default = PreparationConfig(
        parameters=DeepSeek41Parameters(speculation=spec, tailskip="on"), devices=(0, 1, 2, 3)
    )
    cutoff = _cal({"b1": wrapped_b1, "b2": wrapped_b2, "dup": packed_b1}, cfg_on_default, progress=logs.append)
    assert cutoff == 0.15
    assert packed_b1.allocator.min_survival_cutoff == 0.15
    assert packed_b2.allocator.min_survival_cutoff is None
    assert any("B=1 only" in msg and "0.1500" in msg for msg in logs)

    # Explicit ON with --tailskip-min-survival 0.20 and a live session.forward_namespace updates B=1 and namespace only.
    sess_explicit = SimpleNamespace(forward_namespace=FrozenMapping({"base": 1}))
    cfg_on_explicit = PreparationConfig(
        parameters=DeepSeek41Parameters(speculation=spec, tailskip="on", tailskip_min_survival=0.20),
        devices=(0, 1, 2, 3),
    )
    cutoff_exp = _cal({"b1": wrapped_b1, "b2": wrapped_b2}, cfg_on_explicit, session=sess_explicit)
    assert cutoff_exp == 0.20
    assert packed_b1.allocator.min_survival_cutoff == 0.20
    assert packed_b2.allocator.min_survival_cutoff is None
    assert sess_explicit.forward_namespace.to_dict() == {"base": 1, "tailskip": 0.20}

    # All stages (including _PackedProposalStage and _PackedTargetStemStage) exclude "tailskip"; stem key embeds cutoff for B=1.
    assert "tailskip" in _ALL_NS_EXCLUDE
    assert "tailskip" in _stage_namespace_exclude((), base_exclude=())
    stages_b1 = wrapped_b1._build_stages()
    stages_b2 = wrapped_b2._build_stages()
    assert any(isinstance(s.forward, _PackedProposalStage) for s in stages_b1)
    assert all("tailskip" in s.namespace_exclude for s in stages_b1)
    assert all("tailskip" in s.namespace_exclude for s in stages_b2)
    stem_b1_on = next(s for s in stages_b1 if isinstance(s.forward, _PackedTargetStemStage))

    packed_b1.allocator.configure_tailskip(None)
    stem_b1_off = next(s for s in wrapped_b1._build_stages() if isinstance(s.forward, _PackedTargetStemStage))
    assert stem_b1_on.key != stem_b1_off.key

    # Auto mode with only B>=2 rounds or B=1 capacity == TAILSKIP_MIN_L (2) skips calibration and logs AUTO-OFF.
    packed_b1_cap2 = _make_fake_round(owner, batch=1, packed_tokens=2)
    cfg_auto = PreparationConfig(
        parameters=DeepSeek41Parameters(speculation=spec, tailskip="auto"), devices=(0, 1, 2, 3)
    )
    for label, fwds in (("b2", {"b2": wrapped_b2}), ("b1_cap2", {"b1_cap2": packed_b1_cap2})):
        skip_logs: list[str] = []
        assert _cal(fwds, cfg_auto, progress=skip_logs.append) is None
        assert any("no B=1 packed candidate" in msg and "AUTO-OFF" in msg for msg in skip_logs), label
    assert packed_b2.allocator.min_survival_cutoff is None
    assert packed_b1_cap2.allocator.min_survival_cutoff is None

    with pytest.raises(ValueError, match="no B=1 prepared packed speculative rounds"):
        _cal({"b2": wrapped_b2}, cfg_on_default)
    with pytest.raises(ValueError, match="no prepared packed speculative rounds"):
        _cal({}, cfg_on_default)


def test_packed_target_stem_and_packed_round_call_sites_forward_tailskip_on_b1_only():
    def _make_owner_round(batch: int, *, with_broadcast: bool = False, enable_tailskip: bool = False):
        owner = _make_fake_spec_owner(max_batch=8, hidden=64)
        owner.frame = torch.tensor([1], dtype=torch.int32)
        rnd = _make_fake_round(
            owner, batch=batch, packed_tokens=8 * batch, with_broadcast=with_broadcast, enable_tailskip=enable_tailskip
        )
        rnd.confidence_output.fill_(0.77)
        return rnd, owner, rnd.allocator

    # 1. _PackedTargetStemStage.__call__ directly for B=1 (TailSkip ON) vs B=2 (TailSkip OFF).
    for batch, enable_ts in ((1, True), (2, False)):
        rnd, owner, alloc = _make_owner_round(batch, enable_tailskip=enable_ts)
        pol = DeepSeek41TP3Policy.resolve(world_size=4)
        wrapped = wrap_staged_forward(rnd, kind="speculative", name=f"spec_b{batch}", policy=pol)
        stem = next(s.forward for s in wrapped._build_stages() if isinstance(s.forward, _PackedTargetStemStage))
        slots, submitted, sv, before, active, candidates = _make_stem_inputs(batch, 5)
        conf = torch.full((batch, 5), 0.9, dtype=torch.float32)
        rnd.confidence_output[1, :batch].copy_(conf)
        stem(slots, submitted, conf, sv, before, active, candidates)
        _assert_alloc_call(alloc, rnd, owner, batch, enable_ts)

    # 2. PreparedPackedSpeculativeRound.__call__ non-broadcast and broadcast branches for B=1 vs B=2.
    for with_broadcast in (False, True):
        for batch, enable_ts in ((1, True), (2, False)):
            rnd, owner, alloc = _make_owner_round(batch, with_broadcast=with_broadcast, enable_tailskip=enable_ts)
            rnd()
            _assert_alloc_call(alloc, rnd, owner, batch, enable_ts)


def test_calibrate_auto_selection_broadcast_warmup_wait_decoder_kwargs_and_collective(monkeypatch):
    from b12x.preparation import FrozenMapping
    import torch.distributed as dist

    monkeypatch.setattr(recipe_mod, "_has_proposal_confidence_economic_cut_support", lambda: True)
    spec = _dspark_spec()
    cfg = PreparationConfig(parameters=DeepSeek41Parameters(speculation=spec, tailskip="auto"), devices=(0, 1, 2, 3))

    def _run_case(
        *,
        floor_ms: float,
        full_ms: float,
        rank: int,
        ranks: tuple[int, ...],
        capacities: tuple[int, ...],
        broadcast_cutoff: float | None = None,
        accepts_draft_ctx: bool = False,
        accepts_draft_surv: bool = False,
        has_steering: bool = False,
        with_collective: bool = False,
    ):
        owner = _make_fake_spec_owner(max_batch=8, hidden=64)
        fwds = {}
        rounds = []
        for idx, p_cap in enumerate(capacities):
            r = _make_fake_round(owner, batch=1, packed_tokens=p_cap)
            fwds[f"b1_p{p_cap}_{idx}"] = r
            rounds.append(r)
        b2 = _make_fake_round(owner, batch=2, packed_tokens=16)
        fwds["b2_p16"] = b2

        state = {
            "cur_len": None,
            "warmup_wait_active": [],
            "trial_pool_used": False,
            "broadcast_src": None,
            "barriers": [],
            "dec_kwargs": [],
            "meta_steering": [],
            "steering_scales": [],
            "collective_capture_streams": [],
        }

        def _meta_set(starts, l_buf, *a, steering_scales=None, **k):
            state["cur_len"] = int(l_buf[0].item())
            state["steering_scales"].append(steering_scales)

        def _fake_alloc(*a, steering=False, **k):
            state["meta_steering"].append(steering)
            return SimpleNamespace(set=_meta_set)

        class _FakeEvent:
            def __init__(self, enable_timing=True):
                self._len = None

            def record(self, stream=None):
                self._len = state["cur_len"]

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return floor_ms if self._len == 2 else full_ms

        def _trial_graph_pool():
            state["trial_pool_used"] = True
            return SimpleNamespace(id=(9, 1))

        fake_storage = SimpleNamespace(
            warmup_pool=lambda: None,
            transient=lambda: nullcontext(),
            trial_graph_pool=_trial_graph_pool,
        )
        sess = SimpleNamespace(forward_namespace=FrozenMapping({"base": 1}), capture=lambda: nullcontext())

        def _barrier(tag, group_ranks):
            assert group_ranks == ranks
            state["barriers"].append(tag)

        fake_coord = SimpleNamespace(ranks=ranks, group="fake_group", barrier=_barrier)

        def _coll_capture(*, stream):
            state["collective_capture_streams"].append(stream)
            return nullcontext()

        fake_coll = SimpleNamespace(capture=_coll_capture) if with_collective else None
        in_warmup = [False]

        @contextmanager
        def _fake_warmup_wait(coll, coord):
            in_warmup[0] = True
            try:
                yield
            finally:
                in_warmup[0] = False

        class _SpyDecoder:
            def __init__(self):
                self.accepts_draft_ctx = accepts_draft_ctx
                self.accepts_draft_surv = accepts_draft_surv

            def __call__(self, meta, **kw):
                state["warmup_wait_active"].append(in_warmup[0])
                state["dec_kwargs"].append(kw)

        for r in rounds:
            r.target.decoder = _SpyDecoder()

        monkeypatch.setattr(bs, "warmup_wait", _fake_warmup_wait)
        monkeypatch.setattr(bs.Metadata, "allocate", staticmethod(_fake_alloc))
        monkeypatch.setattr(
            "ignition.preparation.capture._warmup_stream", lambda dev: SimpleNamespace(synchronize=lambda: None)
        )
        monkeypatch.setattr("ignition.preparation.capture._seed_warmup_workspaces", lambda *a, **k: None)
        monkeypatch.setattr("ignition.preparation.capture._seed_auxiliary_workspaces", lambda *a, **k: None)
        monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(reset=lambda: None, replay=lambda: None))
        monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
        monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
        monkeypatch.setattr(torch.cuda, "graph", lambda g, **k: nullcontext())
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda: rank)

        def _fake_bcast(obj_list, src=0, group=None):
            state["broadcast_src"] = src
            assert group == "fake_group"
            if rank != src:
                assert obj_list[0] is None, "non-root rank must pass None into broadcast_object_list"
                obj_list[0] = broadcast_cutoff

        monkeypatch.setattr(dist, "broadcast_object_list", _fake_bcast)
        logs: list[str] = []
        cutoff = _cal(
            fwds,
            cfg,
            pool=_NoopPool(),
            session=sess,
            collective=fake_coll,
            coordinator=fake_coord,
            core_storage=fake_storage,
            has_steering=has_steering,
            progress=logs.append,
        )
        return cutoff, rounds, b2, state, logs, sess

    # AUTO-ON on non-zero root rank (ranks=(4,5,6,7)), preferring P=8 over P=16, with draft_ctx/draft_surv/steering/collective.
    cutoff, rounds, b2, state, logs, sess = _run_case(
        floor_ms=26.62,
        full_ms=42.43,
        rank=4,
        ranks=(4, 5, 6, 7),
        capacities=(4, 8, 16),
        accepts_draft_ctx=True,
        accepts_draft_surv=True,
        has_steering=True,
        with_collective=True,
    )
    assert cutoff == 0.1526
    assert sess.forward_namespace.to_dict() == {"base": 1, "tailskip": 0.1526}
    assert state["broadcast_src"] == 4
    assert state["trial_pool_used"] is True
    assert state["warmup_wait_active"] == [True, False]
    assert state["meta_steering"] == [True]
    assert all(s is not None and s.shape == (1,) and s.dtype == torch.float32 for s in state["steering_scales"])
    assert len(state["collective_capture_streams"]) == 1
    assert len(state["dec_kwargs"]) == 2
    for kw in state["dec_kwargs"]:
        assert kw["draft_ctx"].shape == (8, 5120) and kw["draft_ctx"].dtype == torch.bfloat16
        assert kw["draft_surv"].shape == (8,) and kw["draft_surv"].dtype == torch.float32
        assert torch.all(kw["draft_surv"] == 1.0)
    assert all(r.allocator.min_survival_cutoff == 0.1526 for r in rounds)
    assert b2.allocator.min_survival_cutoff is None
    assert any("P=8" in msg and "AUTO-ON (B=1 only)" in msg for msg in logs)

    # Non-root rank has flat-slope local timings (8.0, 8.4 -> local None) but adopts root's distinct broadcast cutoff (0.19).
    cutoff_r5, rounds_r5, b2_r5, state_r5, logs_r5, sess_r5 = _run_case(
        floor_ms=8.0, full_ms=8.4, rank=5, ranks=(4, 5, 6, 7), capacities=(4, 12), broadcast_cutoff=0.19
    )
    assert cutoff_r5 == 0.19
    assert sess_r5.forward_namespace.to_dict() == {"base": 1, "tailskip": 0.19}
    assert state_r5["broadcast_src"] == 4
    assert all(r.allocator.min_survival_cutoff == 0.19 for r in rounds_r5)
    assert b2_r5.allocator.min_survival_cutoff is None
    assert logs_r5 == []

    # Flat-slope hardware -> AUTO-OFF, all rounds stay on stock allocator and namespace stays unchanged.
    cutoff_flat, rounds_flat, b2_flat, _, logs_flat, sess_flat = _run_case(
        floor_ms=8.0, full_ms=8.4, rank=4, ranks=(4, 5), capacities=(8,)
    )
    assert cutoff_flat is None
    assert sess_flat.forward_namespace.to_dict() == {"base": 1}
    assert all(r.allocator.min_survival_cutoff is None for r in rounds_flat)
    assert b2_flat.allocator.min_survival_cutoff is None
    assert any("AUTO-OFF" in msg for msg in logs_flat)


def test_calibration_restores_and_rereleases_unbacked_dynamic_regions(monkeypatch):
    monkeypatch.setattr(recipe_mod, "_has_proposal_confidence_economic_cut_support", lambda: True)
    events: list[str] = []

    class _FakeRegion:
        def __init__(self):
            self.nbytes = 0
            self.mappings = []

        def grow(self, nbytes):
            events.append(f"restore:{nbytes}")
            self.nbytes = nbytes
            self.mappings.append((0x1000, nbytes))

    region = _FakeRegion()
    unbacked_dynamic = [(region, 4096)]

    def _fake_release(core_storage, unbacked):
        del core_storage
        events.append("release")
        unbacked.append((region, 4096))
        region.nbytes = 0
        region.mappings.clear()

    class _FakePool:
        def clear_for_preparation(self):
            assert region.nbytes == 4096, "pool.clear_for_preparation called while dynamic region unmapped"
            events.append("clear")

    owner = _make_fake_spec_owner(max_batch=4, hidden=64)
    packed = _make_fake_round(owner, batch=1, packed_tokens=8)

    monkeypatch.setattr(bs, "_release_dynamic_regions", _fake_release)
    monkeypatch.setattr("ignition.preparation.capture._warmup_stream", lambda dev: None)
    monkeypatch.setattr("ignition.preparation.capture._seed_warmup_workspaces", lambda *a, **k: None)
    monkeypatch.setattr("ignition.preparation.capture._seed_auxiliary_workspaces", lambda *a, **k: None)

    def _boom_mempool():
        events.append("calibrate_start")
        raise RuntimeError("injected calibration failure")

    monkeypatch.setattr(torch.cuda, "MemPool", _boom_mempool)

    cfg = PreparationConfig(
        parameters=DeepSeek41Parameters(speculation=_dspark_spec(), tailskip="auto"),
        devices=(0, 1, 2),
    )
    with pytest.raises(RuntimeError, match="injected calibration failure"):
        _cal({"packed": packed}, cfg, pool=_FakePool(), unbacked_dynamic=unbacked_dynamic)
    assert events == ["restore:4096", "clear", "calibrate_start", "clear", "release"]
    assert len(unbacked_dynamic) == 1 and region.nbytes == 0


def test_conf_frame_out_frame_and_configure_tailskip_validation():
    dev = torch.device("cpu")
    _validate_conf_frame_out(torch.zeros((2, 4, 7), dtype=torch.float32), device=dev, batch=2, depth=7)
    _validate_frame_tensor(torch.tensor([0], dtype=torch.int32), device=dev)
    _validate_frame_tensor(torch.tensor([1], dtype=torch.int64), device=dev)

    for bad_cfo in (
        None,
        torch.zeros((2, 1, 1), dtype=torch.float32),
        torch.zeros((2, 1, 7), dtype=torch.float32),
        torch.zeros((1, 4, 7), dtype=torch.float32),
        torch.zeros((3, 4, 7), dtype=torch.float32),
        torch.zeros((2, 4, 7), dtype=torch.float16),
        torch.zeros((2, 7, 4), dtype=torch.float32).transpose(1, 2),
    ):
        with pytest.raises(ValueError, match="conf_frame_out"):
            _validate_conf_frame_out(bad_cfo, device=dev, batch=2, depth=7)

    for bad_frame in (
        None,
        torch.tensor(0, dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0.0], dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="frame"):
            _validate_frame_tensor(bad_frame, device=dev)

    with FakeTensorMode():
        alloc = PreparedCausalPrefixAllocation(
            torch.empty((1, 7), dtype=torch.float32, device="cuda"),
            torch.empty(1, dtype=torch.int64, device="cuda"),
            torch.empty(1, dtype=torch.bool, device="cuda"),
            torch.empty(1, dtype=torch.bool, device="cuda"),
            torch.empty(1, dtype=torch.int32, device="cuda"),
            torch.empty(1, dtype=torch.int32, device="cuda"),
            torch.empty(1, dtype=torch.bool, device="cuda"),
            token_capacity=8,
            request_capacity=4,
        )
        for bad_cutoff in (True, False, 0.0, -0.1, 1.1, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="min_survival_cutoff"):
                alloc.configure_tailskip(bad_cutoff)
        alloc.configure_tailskip(0.15)
        assert alloc.min_survival_cutoff == 0.15
        alloc.configure_tailskip(1.0)
        assert alloc.min_survival_cutoff == 1.0
        alloc.configure_tailskip(None)
        assert alloc.min_survival_cutoff is None


def test_allocate_and_clear_tailskip_triton_interpreter_bounds():
    script = """
import torch
from hyperflare_recipes.components.causal_prefix import _allocate_tailskip, _clear_rejected_tailskip_sentinels

# B=3, BLOCK=4: row 0 pruned, row 1 natural 0.0, row 2 submitted=False, lane 3 padding (inside=False).
conf = torch.tensor(
    [
        [0.80, 0.80, 0.80, 0.10, 0.90, 0.90, 0.90],
        [0.00, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
        [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
    ],
    dtype=torch.float32,
)
slots = torch.tensor([0, 1, 2], dtype=torch.int64)
sub = torch.tensor([True, True, False], dtype=torch.bool)
sv = torch.tensor([True, True, True], dtype=torch.bool)
lim = torch.tensor([8, 2, 8], dtype=torch.int32)
out = torch.zeros((3,), dtype=torch.int32)
val = torch.zeros((3,), dtype=torch.bool)
fr1 = torch.tensor([1], dtype=torch.int32)

def _run(c, l, cfo_buf, fr):
    _allocate_tailskip[(1,)](
        c, slots, sub, sv, l, out, val, cfo_buf, fr,
        c.stride(0), c.stride(1), 3, 7, 4, 4, 4,
        MIN_SURVIVAL_CUTOFF=0.15, CONF_CAP=4, CONF_OUT_D=7,
    )

cfo = torch.full((2, 4, 7), 0.77, dtype=torch.float32)
cfo[1, :3].copy_(conf)
_run(conf, lim, cfo, fr1)
assert val.tolist() == [True, True, False], val.tolist()
assert out.tolist() == [3, 1, 0], out.tolist()
assert all(abs(cfo[1, 0, i].item() - 0.80) < 1e-6 for i in range(3)), cfo[1, 0].tolist()
assert all(cfo[1, 0, i].item() == -1.0 for i in range(3, 7)), cfo[1, 0].tolist()
assert cfo[1, 1, 0].item() == 0.0, cfo[1, 1].tolist()
assert all(abs(cfo[1, 1, i].item() - 0.95) < 1e-6 for i in range(1, 7)), cfo[1, 1].tolist()
assert torch.allclose(cfo[1, 2], conf[2])
assert torch.equal(cfo[1, 3], torch.full((7,), 0.77, dtype=torch.float32))
assert torch.equal(cfo[0], torch.full((4, 7), 0.77, dtype=torch.float32))

# _clear_rejected_tailskip_sentinels under TRITON_INTERPRET=1: B=3 (BLOCK=4) selective clear + padding lane & OOB frames.
cfo_clr = cfo.clone()
cfo_clr[1, 1, 6] = -1.0
cfo_clr[1, 2, 5] = -1.0
cfo_clr[1, 3].fill_(-1.0)
admitted = torch.tensor([False, True, False], dtype=torch.bool)
for bad_f in (-1, 2, 99):
    snap = cfo_clr.clone()
    _clear_rejected_tailskip_sentinels[(1,)](
        snap, torch.tensor([bad_f], dtype=torch.int32), admitted,
        B=3, D=7, BLOCK=4, CONF_CAP=4, CONF_OUT_D=7,
    )
    assert torch.equal(snap, cfo_clr)

_clear_rejected_tailskip_sentinels[(1,)](
    cfo_clr, fr1, admitted,
    B=3, D=7, BLOCK=4, CONF_CAP=4, CONF_OUT_D=7,
)
assert all(abs(cfo_clr[1, 0, i].item() - 0.80) < 1e-6 for i in range(3))
assert all(cfo_clr[1, 0, i].item() == 0.0 for i in range(3, 7))
assert cfo_clr[1, 1, 0].item() == 0.0 and cfo_clr[1, 1, 6].item() == -1.0
assert abs(cfo_clr[1, 2, 0].item() - 0.10) < 1e-6 and cfo_clr[1, 2, 5].item() == 0.0
assert torch.equal(cfo_clr[1, 3], torch.full((7,), -1.0, dtype=torch.float32))
assert torch.equal(cfo_clr[0], cfo[0])

# Invalid cohorts (good=False): limit==0 and NaN confidence leave conf_frame_out unchanged.
for bad_conf, bad_lim in (
    (conf, torch.tensor([0, 2, 8], dtype=torch.int32)),
    (torch.where(torch.arange(7)[None, :] == 1, float("nan"), conf), lim),
):
    cfo_bad = torch.full((2, 4, 7), 0.66, dtype=torch.float32)
    _run(bad_conf, bad_lim, cfo_bad, fr1)
    assert val.tolist() == [False, False, False] and out.tolist() == [0, 0, 0]
    assert torch.equal(cfo_bad, torch.full((2, 4, 7), 0.66, dtype=torch.float32))

# Out-of-bounds device frame indices leave conf_frame_out unchanged.
for bad_f in (-1, 2, 99):
    cfo_guard = torch.full((2, 4, 7), 0.55, dtype=torch.float32)
    _run(conf, lim, cfo_guard, torch.tensor([bad_f], dtype=torch.int32))
    assert torch.equal(cfo_guard, torch.full((2, 4, 7), 0.55, dtype=torch.float32))
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    subprocess.run([sys.executable, "-B", "-c", script], check=True, env=env)


_CudaProposal = make_dataclass("_CudaProposal", ("active", "candidates", "before", "confidence"), frozen=True)


def _make_cuda_packed_round(
    batch: int,
    *,
    device: torch.device,
    depth: int = 5,
    cap: int = 4,
    world: int = 1,
    enable_ts: bool = False,
    fuse_prologue: bool = False,
    agree_scale: float | None = None,
):
    conf_in = torch.tensor([[0.40, 0.30, 0.90, 0.90, 0.90]] * batch, dtype=torch.float32, device=device)
    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(cap, dtype=torch.int32, device=device),
            row_generations=torch.ones(cap, dtype=torch.int64, device=device),
            query_lengths=torch.full((cap,), depth + 1, dtype=torch.int32, device=device),
            request_state_rows=torch.arange(cap, dtype=torch.int64, device=device).unsqueeze(1),
            page_tables=torch.zeros((cap, 4), dtype=torch.int32, device=device),
            live_rows=torch.tensor([batch], dtype=torch.int32, device=device),
            steering_scales=None,
        ),
        requests=SimpleNamespace(
            capacity=cap,
            generation=torch.ones(cap, dtype=torch.int64, device=device),
            status=torch.ones(cap, dtype=torch.int32, device=device),
        ),
        pool=SimpleNamespace(backing=torch.empty(0, device=device)),
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=world),
            draft=SimpleNamespace(confidence_head=None),
        ),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
        session=None,
        frame=torch.tensor([1], dtype=torch.int32, device=device),
    )
    prop = _CudaProposal(
        active=torch.ones((batch,), dtype=torch.bool, device=device),
        candidates=torch.zeros((batch, depth + 1), dtype=torch.int64, device=device),
        before=torch.zeros((batch,), dtype=torch.int64, device=device),
        confidence=conf_in,
    )
    source = SimpleNamespace(
        batch=batch,
        width=depth + 1,
        owner=owner,
        active=torch.ones((batch,), dtype=torch.bool, device=device),
        rows=torch.arange(batch, device=device),
        distribution_confidence=True,
        probability_shape=(batch, depth),
        propose=lambda **_kw: prop,
        commit_draft_rng=lambda **_kw: None,
    )
    admitted_out = torch.zeros((batch,), dtype=torch.bool, device=device)

    def _verify(admitted, *, probabilities, proposal, **_kw):
        admitted_out.copy_(admitted)
        return proposal

    target = SimpleNamespace(
        batch=batch,
        width=depth + 1,
        owner=owner,
        target_token_capacity=8 * batch,
        supports_early_engram_publish=False,
        fuse_decode_prologue=False,
        decoder=SimpleNamespace(),
        verify=_verify,
    )
    prefix_limits = torch.full((cap,), depth + 1, dtype=torch.int32, device=device)
    confidence_output = torch.full((2, cap, depth), 0.77, dtype=torch.float32, device=device)
    rnd = PreparedPackedSpeculativeRound(
        source,
        target,
        prefix_limits,
        confidence_output,
        name=f"cuda_round_b{batch}",
        fuse_decode_prologue=fuse_prologue,
        early_engram_publish=False,
    )
    if enable_ts:
        rnd.allocator.configure_tailskip(0.15)
    if agree_scale is not None:
        rnd.validation_shape = (2, cap)
        rnd.validation = lambda buf, _scale=agree_scale: buf * _scale
    return rnd, owner, conf_in, admitted_out


@_REQUIRES_CUDA
@torch.no_grad()
def test_live_core_storage_tailskip_calibration_auto_off_and_auto_on_cuda():
    from ignition.preparation.capture import _has_live_captured_workspaces
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    storage = CoreStorage(rank=0, device=0)
    try:
        session = RecordedPreparationSession(
            device=device, checkpoint="test", workload_schema="test", numerical_policy="test"
        )
        session._tune_status = "ready"
        session._state = "READY"

        w = torch.randn((512, 512), dtype=torch.bfloat16, device=device)
        x = torch.randn((8, 512), dtype=torch.bfloat16, device=device)
        out = torch.empty((8, 512), dtype=torch.bfloat16, device=device)
        spin_out = torch.empty((1,), dtype=torch.float32, device=device)

        class _FlatVerifyDecoder:
            accepts_draft_ctx = False
            accepts_draft_surv = False

            def __call__(self, cal_meta, **kw):
                out.copy_(torch.matmul(x, w))
                return out

        class _SlopeVerifyDecoder:
            accepts_draft_ctx = False
            accepts_draft_surv = False

            def __call__(self, cal_meta, **kw):
                # Scale GPU compute linearly with cal_meta.lengths[0] inside the captured graph (~1 ms/tok).
                _length_scaled_work_kernel[(1,)](cal_meta.lengths, spin_out, SCALE_ITERS=1_200_000)
                return spin_out

        class _Round(PreparedPackedSpeculativeRound):
            def __init__(self, batch: int, cap: int, decoder):
                self.target = SimpleNamespace(batch=batch, target_token_capacity=cap, decoder=decoder)
                self.allocator = _RecordingAllocator()

        cfg = SimpleNamespace(tailskip="auto", tailskip_min_survival=None)

        # 1. Flat-slope decoder -> AUTO-OFF across both skip_aux settings, zero pinned transient allocations.
        b1_flat = _Round(1, 8, _FlatVerifyDecoder())
        b2_flat = _Round(2, 16, _FlatVerifyDecoder())
        for skip_aux in (False, True):
            session.set_skip_arena_aux_cublas_seed(skip_aux)
            cutoff_off = _cal(
                {"b1": b1_flat, "b2": b2_flat},
                cfg,
                blocks=2,
                device=device,
                pool=_NoopPool(),
                session=session,
                core_storage=storage,
            )
            assert cutoff_off is None
            assert b1_flat.allocator.min_survival_cutoff is None
            assert b2_flat.allocator.min_survival_cutoff is None
            assert "tailskip" not in session.forward_namespace.to_dict()
            assert storage._warmup_pool is not None
            assert storage._warmup_pool.id in storage._preparation_pools
            assert len(storage._trial_graph_pools) >= 1
            assert _has_live_captured_workspaces(device, storage.graph_pool, warmup_storage=storage) is False

        # 2. Length-sensitive decoder -> AUTO-ON updates B=1 allocator and session.forward_namespace only.
        b1_slope = _Round(1, 8, _SlopeVerifyDecoder())
        b2_slope = _Round(2, 16, _SlopeVerifyDecoder())
        logs: list[str] = []
        cutoff_on = _cal(
            {"b1": b1_slope, "b2": b2_slope},
            cfg,
            blocks=2,
            device=device,
            pool=_NoopPool(),
            session=session,
            core_storage=storage,
            progress=logs.append,
        )
        assert cutoff_on is not None and 0.08 <= cutoff_on <= 0.22
        assert b1_slope.allocator.min_survival_cutoff == cutoff_on
        assert b2_slope.allocator.min_survival_cutoff is None
        assert session.forward_namespace.to_dict()["tailskip"] == cutoff_on
        assert any("AUTO-ON (B=1 only)" in msg for msg in logs)
        assert _has_live_captured_workspaces(device, storage.graph_pool, warmup_storage=storage) is False
    finally:
        storage.close()


@_REQUIRES_CUDA
@torch.no_grad()
def test_cuda_real_allocator_all_dispatch_paths_and_validation_rejection(monkeypatch):
    from hyperflare_recipes.components.packed_speculation import packed_broadcast_layout

    device = torch.device("cuda:0")
    depth, cap = 5, 4

    # 1. Fused-gather CUDA path (validation=None): B=1 (ON) vs B=2 (OFF) across fuse_decode_prologue=False/True.
    for fuse_prologue in (False, True):
        for batch, enable_ts in ((1, True), (2, False)):
            rnd, owner, _, _ = _make_cuda_packed_round(
                batch, device=device, depth=depth, cap=cap, enable_ts=enable_ts, fuse_prologue=fuse_prologue
            )
            offsets, size = packed_broadcast_layout(
                (((batch, depth), torch.float32), ((batch,), torch.int64), ((batch,), torch.int32),
                 ((batch,), torch.bool), ((batch,), torch.bool))
            )
            row_bytes = ((size + 15) // 16) * 16
            cols = row_bytes // 2
            rnd.fused_gather = True
            rnd.send_shape = (1, row_bytes)
            rnd.slot_offset, rnd.pl_offset, rnd.sv_offset, rnd.sub_offset = offsets[1], offsets[2], offsets[3], offsets[4]
            rnd.row_bytes = row_bytes
            rnd.gather = lambda x_bf16, _cols=cols: x_bf16.reshape(1, _cols)

            rnd()
            _assert_cuda_dispatch_result(rnd, owner, batch=batch, depth=depth, cap=cap, enable_ts=enable_ts)

    # 2 & 3. Non-broadcast and broadcast CUDA paths with active self.validation:
    # verify both accepted B=1 pruning / B=2 stock AND cross-rank rejection clearing -1.0 sentinels to 0.0.
    for with_broadcast in (False, True):
        for fuse_prologue in (False, True):
            for batch, enable_ts, agree_scale in ((1, True, 2.0), (1, True, 1.0), (2, False, 2.0)):
                rnd, owner, _, admitted_out = _make_cuda_packed_round(
                    batch, device=device, depth=depth, cap=cap, world=2,
                    enable_ts=enable_ts, fuse_prologue=fuse_prologue, agree_scale=agree_scale,
                )
                if with_broadcast:
                    rnd.broadcast = lambda tensors: None
                rnd()
                _assert_cuda_dispatch_result(
                    rnd, owner, batch=batch, depth=depth, cap=cap, enable_ts=enable_ts,
                    admitted=admitted_out, agree_scale=agree_scale,
                )

    # 4. _PackedTargetStemStage.__call__ on CUDA with real PreparedCausalPrefixAllocation and active p.validation.
    meta_lengths_box = {}

    def _spy_prologue(decoder, metadata, **_kw):
        if "buf" in meta_lengths_box:
            meta_lengths_box["buf"].copy_(metadata.lengths)
        else:
            meta_lengths_box["last"] = metadata.lengths.clone()
        return (metadata, None, None, None, None, None, (), (), (), (), (), {}, {})

    monkeypatch.setattr(staged_mod, "_run_decoder_prologue_and_l0", _spy_prologue)
    monkeypatch.setattr(staged_mod, "_pack_metadata", lambda meta, layout: ())
    monkeypatch.setattr(staged_mod, "_pack_geometry", lambda idx, im, layout: ())

    def _make_stem(rnd):
        return _PackedTargetStemStage(
            rnd,
            prop_layout=SimpleNamespace(has_rotary_offsets=False),
            carry_layout=None,
            meta_layout=None,
            geom_layout=None,
            l0_out_mode="single",
            s1_prod_to_cons={},
            proj_prod_to_cons={},
            consumer_engram={},
            verify_r2_comp_layers=(),
            has_selection=False,
            has_candidates=False,
            candidate_width=depth + 1,
            has_aux=False,
        )

    for fuse_prologue in (False, True):
        for batch, enable_ts, agree_scale in ((1, True, 2.0), (1, True, 1.0), (2, False, 2.0)):
            rnd, owner, conf_in, _ = _make_cuda_packed_round(
                batch, device=device, depth=depth, cap=cap, world=2,
                enable_ts=enable_ts, fuse_prologue=fuse_prologue, agree_scale=agree_scale,
            )
            rnd.confidence_output[1, :batch].copy_(conf_in)
            stem = _make_stem(rnd)
            slots, submitted, sv, before, active, candidates = _make_stem_inputs(batch, depth, device=device)
            admitted_out = stem(slots, submitted, conf_in, sv, before, active, candidates)[0]
            _assert_cuda_dispatch_result(
                rnd, owner, batch=batch, depth=depth, cap=cap, enable_ts=enable_ts,
                admitted=admitted_out, agree_scale=agree_scale, meta_lengths=meta_lengths_box["last"],
            )

    def _assert_graph_zero_alloc_replay(capture_fn, reset_fn, check_fn, *, repeats=2):
        capture_fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            capture_fn()
        try:
            for _ in range(repeats):
                reset_fn()
                torch.cuda.synchronize()
                before_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before_alloc
                check_fn()
        finally:
            graph.reset()

    # 5. Real CUDA-graph capture & zero-allocation replay of TailSkip-enabled dispatch and _PackedTargetStemStage
    # (both accepted B=1 pruning and cross-rank rejection clearing -1.0 -> 0.0).
    for agree_scale in (2.0, 1.0):
        rnd_g, owner_g, _, adm_g = _make_cuda_packed_round(
            1, device=device, depth=depth, cap=cap, world=2, enable_ts=True, fuse_prologue=True, agree_scale=agree_scale
        )
        _assert_graph_zero_alloc_replay(
            rnd_g,
            lambda: (rnd_g.confidence_output.fill_(0.77), owner_g.inputs.query_lengths.fill_(-1), adm_g.zero_()),
            lambda: _assert_cuda_dispatch_result(
                rnd_g, owner_g, batch=1, depth=depth, cap=cap, enable_ts=True, admitted=adm_g, agree_scale=agree_scale
            ),
        )

        rnd_s, owner_s, conf_s, _ = _make_cuda_packed_round(
            1, device=device, depth=depth, cap=cap, world=2, enable_ts=True, fuse_prologue=True, agree_scale=agree_scale
        )
        stem_s = _make_stem(rnd_s)
        slots, submitted, sv, before, active, candidates = _make_stem_inputs(1, depth, device=device)
        meta_lengths_box["buf"] = torch.zeros((1,), dtype=torch.int32, device=device)
        stem_adm_buf = torch.zeros((1,), dtype=torch.bool, device=device)
        rnd_s.confidence_output[1, :1].copy_(conf_s)
        _assert_graph_zero_alloc_replay(
            lambda: stem_adm_buf.copy_(stem_s(slots, submitted, conf_s, sv, before, active, candidates)[0]),
            lambda: (
                rnd_s.confidence_output.fill_(0.77), rnd_s.confidence_output[1, :1].copy_(conf_s),
                owner_s.inputs.query_lengths.fill_(-1), meta_lengths_box["buf"].fill_(-1), stem_adm_buf.zero_(),
            ),
            lambda: _assert_cuda_dispatch_result(
                rnd_s, owner_s, batch=1, depth=depth, cap=cap, enable_ts=True,
                admitted=stem_adm_buf, agree_scale=agree_scale, meta_lengths=meta_lengths_box["buf"],
            ),
        )
        meta_lengths_box.pop("buf", None)


@_REQUIRES_CUDA
@torch.no_grad()
def test_cuda_capture_forwards_materialize_wiring_with_tailskip_b1_and_stock_b2(tmp_path):
    from ignition.preparation import capture as capture_mod
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    depth, cap = 5, 4
    rnd_b1, owner_b1, _, adm_b1 = _make_cuda_packed_round(1, device=device, depth=depth, cap=cap, enable_ts=False)
    rnd_b2, owner_b2, _, adm_b2 = _make_cuda_packed_round(2, device=device, depth=depth, cap=cap, enable_ts=False)

    # Wire real _forward_namespace_exclude onto both rounds just like bootstrap.py prepare_rank().
    for rnd in (rnd_b1, rnd_b2):
        exclude = _forward_namespace_exclude(rnd, "speculative")
        if exclude:
            rnd.compilation_namespace_exclude = exclude
    assert getattr(rnd_b1, "compilation_namespace_exclude", ()) == ()
    assert rnd_b2.compilation_namespace_exclude == ("tailskip",)

    cfg = SimpleNamespace(tailskip="on", tailskip_min_survival=0.15)
    materialized: list[bool] = []

    def _materialize():
        materialized.append(True)
        for rnd, owner in ((rnd_b1, owner_b1), (rnd_b2, owner_b2)):
            rnd.confidence_output.fill_(0.77)
            owner.inputs.query_lengths.fill_(depth + 1)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test",
        workload_schema="test",
        numerical_policy="test",
        forward_namespace={"cute_megakernel": True},
        compile_workers=1,
    ) as session:
        session._tune_status = "ready"
        session._state = "READY"
        stock_ns = session.forward_namespace.to_dict()

        # Invoke _calibrate_tailskip_cutoff against the LIVE session before capture.
        cutoff = _cal({"spec_b1": rnd_b1, "spec_b2": rnd_b2}, cfg, device=device, session=session)
        assert cutoff == 0.15
        assert rnd_b1.allocator.min_survival_cutoff == 0.15
        assert rnd_b2.allocator.min_survival_cutoff is None
        assert session.forward_namespace.to_dict() == {**stock_ns, "tailskip": 0.15}

        # Exercise real ForwardCache namespace & compilation_namespace_exclude separation (capture.py:1091-1094).
        cache_off = ForwardCache(namespace=stock_ns, device=device, root=tmp_path)
        cache_on = ForwardCache(namespace=session.forward_namespace.to_dict(), device=device, root=tmp_path)
        assert cache_on.root != cache_off.root
        assert cache_on._root_for(getattr(rnd_b1, "compilation_namespace_exclude", ())) == cache_on.root
        assert cache_on._root_for(getattr(rnd_b2, "compilation_namespace_exclude", ())) == cache_off.root
        assert cache_on._catalog_roots({"spec_b1": rnd_b1, "spec_b2": rnd_b2}) == tuple(
            sorted({cache_on.root, cache_off.root})
        )

        stream = torch.cuda.Stream(device=device)
        sigs = {
            "spec_b1": GraphSignature(
                "speculative", 1, depth + 1, ("speculative_prefix_limits", "live_rows"),
                speculation_enabled=True, packed_token_capacity=depth + 1, draft_tokens=depth, confidence_width=depth,
            ),
            "spec_b2": GraphSignature(
                "speculative", 2, depth + 1, ("speculative_prefix_limits", "live_rows"),
                speculation_enabled=True, packed_token_capacity=2 * (depth + 1), draft_tokens=depth, confidence_width=depth,
            ),
        }
        graphs, _ = capture_forwards(
            {"spec_b1": rnd_b1, "spec_b2": rnd_b2},
            sigs,
            session=session,
            device=device,
            stream=stream,
            pool=torch.cuda.graph_pool_handle(),
            compile_decoder=False,
            materialize=_materialize,
        )
        assert materialized == [True]
        try:
            for _ in range(2):
                _materialize()
                adm_b1.zero_()
                adm_b2.zero_()
                torch.cuda.synchronize()
                before_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
                graphs["spec_b1"].replay()
                graphs["spec_b2"].replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before_alloc
                _assert_cuda_dispatch_result(rnd_b1, owner_b1, batch=1, depth=depth, cap=cap, enable_ts=True, admitted=adm_b1)
                _assert_cuda_dispatch_result(rnd_b2, owner_b2, batch=2, depth=depth, cap=cap, enable_ts=False, admitted=adm_b2)
        finally:
            reset_fn = getattr(capture_mod, "reset_captured_graphs", None)
            if reset_fn is not None:
                reset_fn(graphs.values())
            else:
                for g in graphs.values():
                    g.reset()
