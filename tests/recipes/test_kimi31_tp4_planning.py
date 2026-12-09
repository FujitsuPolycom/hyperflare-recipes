# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Kimi K3.1 Pro homogeneous TP4/DCP4 RankCosts, planning, and preparation."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from ignition import planning, registry
from ignition.cli import parse_args
from ignition.cli import preparation as cli_preparation
from ignition.cli.config import Configuration
from ignition.errors import CapacityError, UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.recipes.kimi31.dflash_config import DFlash2Config
from hyperflare_recipes.recipes.kimi3.pool import continuation_layout, page_bytes
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE as KIMI31_RECIPE

from .test_kimi_exl3_integration import _write_exl3_dir

_MXFP4 = KIMI31_RECIPE.checkpoints[0]
_EXL3_2BIT = replace(
    _MXFP4,
    alias="kimi-k3.1-pro-exl3",
    stored_bytes=700 << 30,
    device_bytes=710 << 30,
    scale_compressed_device_bytes={},
)


def _gpus(count: int, *, vram_gib: int = 96, capability: tuple[int, int] = (12, 0)) -> tuple[planning.Gpu, ...]:
    name = "NVIDIA B300" if capability == (10, 3) else "NVIDIA RTX PRO 6000 Blackwell"
    return tuple(
        planning.Gpu(i, name, f"GPU-{i:04d}", vram_gib << 30, vram_gib << 30, capability)
        for i in range(count)
    )


def _plan(checkpoint, gpus, *, selected=None, parameters=None):
    return planning.plan(
        KIMI31_RECIPE, checkpoint, gpus, selected=selected, parameters=parameters, reserve_bytes=0
    )


def _kimi31_model_config(*, draft=None):
    return SimpleNamespace(
        layers=("kda",) * 69 + ("dsa",) * 24,
        text={"linear_attn_config": {"num_heads": 96}},
        dsa=SimpleNamespace(head_dim=128),
        hidden=7168,
        draft=draft,
    )


@pytest.mark.parametrize(
    ("costs", "draft", "speculative_tokens", "expected_row_bytes", "expected_page_bytes"),
    [
        (KIMI31_RECIPE.plain_ranks[4], None, 0, 114_532_608, 2_174_976),
        (KIMI31_RECIPE.ranks[4], SimpleNamespace(layers=5, window=None), 7, 124_172_544, 2_912_256),
        (
            KIMI31_RECIPE.speculative_methods["dspark"].ranks[4],
            SimpleNamespace(layers=5, kv_heads=16, head_dim=64, window=2048),
            7,
            133_921_024,
            2_174_976,
        ),
        (
            KIMI31_RECIPE.speculative_methods["dflash2"].ranks[4],
            DFlash2Config(raw={"num_hidden_layers": 5, "sliding_window": 1024}),
            7,
            126_384_384,
            2_174_976,
        ),
    ],
    ids=["plain", "default-dspark", "window-dspark", "dflash2"],
)
def test_kimi31_tp4_rank_costs_match_continuation_layout(
    costs, draft, speculative_tokens: int, expected_row_bytes: int, expected_page_bytes: int
) -> None:
    cfg = _kimi31_model_config(draft=draft)
    assert continuation_layout(cfg, 4, speculative_tokens=speculative_tokens).row_bytes == costs.state_row_bytes == expected_row_bytes
    assert page_bytes(cfg) == costs.page_bytes == expected_page_bytes
    assert costs.page_tokens == 512
    assert costs.graph_bytes == 3 << 29


@pytest.mark.parametrize(
    ("spec", "expected_page_bytes"),
    [
        (None, 2_174_976),
        (KIMI31_RECIPE.speculation, 2_912_256),
        (replace(KIMI31_RECIPE.speculation, method="dspark"), 2_174_976),
        (replace(KIMI31_RECIPE.speculation, method="dflash2"), 2_174_976),
    ],
    ids=["plain", "default-dspark", "window-dspark", "dflash2"],
)
def test_kimi31_real_planning_across_tp4_tp8_and_tp16(spec, expected_page_bytes: int) -> None:
    params = replace(KIMI31_RECIPE.parameters, max_concurrency=4, speculation=spec)

    p4 = _plan(_EXL3_2BIT, _gpus(4, vram_gib=256), parameters=params)
    assert p4.world_size == 4
    assert p4.page_tokens == 512
    assert p4.page_bytes // p4.pages == expected_page_bytes
    assert p4.to_dict()["context_parallel_size"] == 4

    # Explicit 4-GPU selection on an 8-GPU host plans TP4 when the checkpoint fits.
    p4_explicit = _plan(_EXL3_2BIT, _gpus(8, vram_gib=256), selected=(0, 1, 2, 3), parameters=params)
    assert p4_explicit.world_size == 4 and p4_explicit.page_tokens == 512

    # Automatic planning on an 8-GPU host stays at TP8 (never downgrades to TP4).
    p8_exl3 = _plan(_EXL3_2BIT, _gpus(8, vram_gib=256), parameters=params)
    assert p8_exl3.world_size == 8 and p8_exl3.page_tokens == 1024

    p8 = _plan(_MXFP4, _gpus(8, vram_gib=256), parameters=params)
    assert p8.world_size == 8 and p8.page_tokens == 1024

    p16 = _plan(_MXFP4, _gpus(16, vram_gib=128), parameters=params)
    assert p16.world_size == 16 and p16.page_tokens == 2048


def test_kimi31_tp4_offload_planning_and_non_regression_on_8_gpus() -> None:
    offload_params = replace(
        KIMI31_RECIPE.parameters,
        max_concurrency=4,
        speculation=None,
        tiered_moe_offload=replace(KIMI31_RECIPE.parameters.tiered_moe_offload, enabled=True),
    )

    p4 = _plan(_MXFP4, _gpus(4, vram_gib=96), parameters=offload_params)
    assert p4.world_size == 4
    assert p4.page_tokens == 512
    assert p4.to_dict()["context_parallel_size"] == 4

    # Automatic planning on an 8-GPU host must stay TP8 so unified offload export and bench do not split ranks.
    p8 = _plan(_MXFP4, _gpus(8, vram_gib=96), parameters=offload_params)
    assert p8.world_size == 8 and p8.page_tokens == 1024

    with pytest.raises(UsageError, match="--enable-offload cannot accompany --row-shard-prefill"):
        _plan(_MXFP4, _gpus(4, vram_gib=96), parameters=replace(offload_params, row_shard_prefill=True))


def test_kimi31_tp4_capacity_boundary_and_row_shard_rejections(tmp_path) -> None:
    base_params = replace(KIMI31_RECIPE.parameters, max_concurrency=4, speculation=None)
    sm103_4 = _gpus(4, vram_gib=288, capability=(10, 3))

    # A checkpoint in (1,024 GiB, 1,152 GiB] fits 4x288 GiB SM103 without an artificial 1 TiB cap.
    sm103_ckpt = replace(_EXL3_2BIT, device_bytes=1_100 << 30, stored_bytes=1_100 << 30)
    assert _plan(sm103_ckpt, sm103_4, parameters=base_params).world_size == 4

    # One byte above total 4-GPU VRAM (with zero draft bytes so adjusted weights exceed 4x288 GiB) drops TP4.
    over_cap = replace(_EXL3_2BIT, device_bytes=4 * (288 << 30) + 1, stored_bytes=4 * (288 << 30) + 1, draft_bytes=0)
    with pytest.raises(CapacityError, match="needs 8 or 16 "):
        _plan(over_cap, sm103_4, parameters=base_params)

    # An EXL3 checkpoint whose raw device_bytes exceeds 4-GPU VRAM still plans TP4 once --no-mtp and
    # --online-mxfp8 bring parameter-adjusted weights within 4-GPU VRAM.
    near_cap_dir = tmp_path / "kimi31-exl3-near-cap"
    _write_exl3_dir(near_cap_dir, weight_file_bytes=4 * (256 << 30) - (5 << 30))
    near_cap = registry.resolve(str(near_cap_dir), recipes=(KIMI31_RECIPE,)).checkpoint
    gpus_4x256 = _gpus(4, vram_gib=256)
    assert near_cap.device_bytes > sum(gpu.total_bytes for gpu in gpus_4x256)
    with pytest.raises(CapacityError, match="needs 8 or 16 "):
        _plan(near_cap, gpus_4x256, parameters=replace(KIMI31_RECIPE.parameters, max_concurrency=4))
    reduced_params = replace(
        KIMI31_RECIPE.parameters,
        max_concurrency=4,
        speculation=None,
        online_mxfp8=replace(KIMI31_RECIPE.parameters.online_mxfp8, enabled=True),
    )
    assert _plan(near_cap, gpus_4x256, parameters=reduced_params).world_size == 4

    # Stock 1.5 TB MXFP4 without offload rejects TP4 on 4x96 GiB and explicit 4-GPU selection on 8x96 GiB.
    with pytest.raises(CapacityError, match="needs 8 or 16 "):
        _plan(_MXFP4, _gpus(4, vram_gib=96), parameters=base_params)
    with pytest.raises(CapacityError, match="needs 8 or 16 GPUs"):
        _plan(_MXFP4, _gpus(8, vram_gib=96), selected=(0, 1, 2, 3), parameters=base_params)

    # --row-shard-prefill remains TP16-only (rejected on both SM103 and SM120 at TP4).
    rs_params = replace(base_params, row_shard_prefill=True)
    with pytest.raises(CapacityError, match="needs 16 "):
        _plan(sm103_ckpt, sm103_4, parameters=rs_params)
    with pytest.raises(CapacityError, match="needs 16 "):
        _plan(_EXL3_2BIT, gpus_4x256, parameters=rs_params)
    with pytest.raises(UsageError, match="not supported at TP4"):
        rs_params.validate(ParameterContext(recipe=KIMI31_RECIPE, checkpoint=sm103_ckpt, gpus=sm103_4, world_size=4))


def test_kimi31_cli_exl3_replacement_resolves_to_tp4_plan(tmp_path) -> None:
    ckpt_dir = tmp_path / "kimi31-exl3"
    _write_exl3_dir(ckpt_dir, weight_file_bytes=710 << 30)

    args = parse_args(["export", str(ckpt_dir), "--max-concurrency", "4", "--no-mtp"], recipes=(KIMI31_RECIPE,))
    resolved = registry.resolve(args.model, recipes=(KIMI31_RECIPE,))
    params = cli_preparation.resolve_parameters(resolved, args)
    plan = _plan(resolved.checkpoint, _gpus(4, vram_gib=256), parameters=params)
    assert plan.world_size == 4
    assert plan.page_tokens == 512
    assert plan.to_dict()["context_parallel_size"] == 4
    assert _plan(resolved.checkpoint, _gpus(8, vram_gib=256), parameters=params).world_size == 8

    # Explicit --gpus 0-3 on an 8x256 GiB host resolves to TP4 via CLI parse_args + derive.
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    explicit_args = parse_args(
        ["export", str(ckpt_dir), "--gpus", "0-3", "--max-concurrency", "4", "--no-mtp"],
        recipes=(KIMI31_RECIPE,),
    )
    explicit_params = cli_preparation.resolve_parameters(resolved, explicit_args, configuration)
    explicit_plan = cli_preparation.derive(
        configuration,
        resolved,
        cli_preparation.Host(_gpus(8, vram_gib=256), None),
        gpus=explicit_args.gpus,
        parameters=explicit_params,
    )
    assert explicit_plan.world_size == 4
    assert explicit_plan.page_tokens == 512


def test_kimi31_prepare_constructs_valid_tp4_preparation_config(monkeypatch, tmp_path) -> None:
    params = replace(KIMI31_RECIPE.parameters, max_concurrency=4, speculation=None)
    plan = _plan(_EXL3_2BIT, _gpus(4, vram_gib=256), parameters=params)

    monkeypatch.setattr(
        "ignition.preparation.rank_group.prepare_group",
        lambda snapshot, config, prepare, **kwargs: config,
    )
    config = KIMI31_RECIPE.prepare(
        str(tmp_path), plan, compile_forwards=False, kernel_cache=tmp_path, progress=None
    )
    assert config.devices == (0, 1, 2, 3)
    assert config.context_parallel_size == 4
    assert config.row_shard_prefill is False
