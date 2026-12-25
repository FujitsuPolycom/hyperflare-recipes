# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, native contract, and CUDA graph tests for DeepSeek V4.1 vision offload."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import deepseek_vision
from hyperflare_recipes.components.deepseek_vision import (
    ALIGNER_WEIGHTS,
    BLOCK_WEIGHTS,
    OffloadVisionInputs,
    PrefillVisionInputs,
    PreparedVisionPublish,
    RESIDENT_WEIGHTS,
    VISION_BLOCKS,
    VisionInputs,
    VisionState,
)
from hyperflare_recipes.components.expert_placement import ExpertPlacement
from hyperflare_recipes.components.paged_batch import BatchInputs
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import contract as ds41_contract
from hyperflare_recipes.recipes.deepseek41 import weights as ds41_weights
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _declaration_scratch_pools,
)
from hyperflare_recipes.recipes.deepseek41.config import (
    QUALIFIED_ENCODER_SCHEDULE,
    TEXT_GEOMETRY,
)
from hyperflare_recipes.recipes.deepseek41.contract import PATCH_CAPACITIES
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config
from hyperflare_recipes.recipes.deepseek41.tp3_policy import VISION_TOWER_BYTES
from ignition.components.completion import VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, VisionParameters
from ignition.preparation.checkpoint import (
    IndexedCheckpoint,
    ShardMetadata,
    TensorMetadata,
)
from ignition.preparation.compilation import compile_forward
from ignition.preparation.execution import GraphSignature

_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
_COMPLETION_EPOCH_FIELD = 0
_COMPLETION_SEQUENCE_FIELD = 1
_COMPLETION_STATUS_FIELD = 5
_COMPLETION_ERROR_FIELD = 6


def _minimal_ds41_config_json() -> dict:
    return {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "image_token_id": 129264,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE},
        "vision_config": {
            "num_hidden_layers": 32,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "intermediate_size": 2816,
            "patch_size": 14,
            "rope_theta": 10000,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936,
            "max_wh_ratio": None,
        },
    }


def _all_ds41_vision_encoder_keys() -> list[str]:
    keys = list(RESIDENT_WEIGHTS)
    for block in range(VISION_BLOCKS):
        for suffix in BLOCK_WEIGHTS:
            keys.append(f"vision.blocks.{block}.{suffix}")
    keys.extend(ALIGNER_WEIGHTS)
    return keys


def _synthetic_manifest(tmp_path: Path) -> IndexedCheckpoint:
    (tmp_path / "config.json").write_text(json.dumps(_minimal_ds41_config_json()))
    tensor_names = [
        *_all_ds41_vision_encoder_keys(),
        "image_start",
        "image_newline",
        "image_end",
        "layers.0.ffn.gate.bias_vl",
        "layers.0.ffn.gate.bias",
        "embed.weight",
        "norm.weight",
        "head.weight",
    ]
    tensors = {
        name: TensorMetadata(
            name=name,
            shard="model.safetensors",
            offset=0,
            nbytes=8,
            shape=(4,),
            dtype="BF16",
        )
        for name in tensor_names
    }
    shard = ShardMetadata(
        path="model.safetensors",
        file_size=16,
        header_size=8,
        header_sha256="0" * 64,
        tensor_count=len(tensor_names),
    )
    return IndexedCheckpoint(tmp_path, MappingProxyType(tensors), (shard,))


@dataclass(frozen=True)
class _OffloadVisionParameters(VisionParameters):
    offload_encoder: bool = False


def _vision_with_offload(
    base: VisionParameters, *, offload_encoder: bool, language_model_only: bool = False
):
    if "offload_encoder" in base.__dataclass_fields__:
        return replace(
            base,
            offload_encoder=offload_encoder,
            language_model_only=language_model_only,
        )
    return _OffloadVisionParameters(
        image_concurrency=base.image_concurrency,
        language_model_only=language_model_only,
        separable_encoder=base.separable_encoder,
        offload_encoder=offload_encoder,
    )


def _gpu(index: int = 0, capability: tuple[int, int] = (12, 1), total_gib: int = 128):
    total = total_gib << 30
    return SimpleNamespace(
        index=index,
        name="GB10" if capability == (12, 1) else "GPU",
        capability=capability,
        total_bytes=total,
        free_bytes=total,
        integrated=(capability == (12, 1)),
        host=None,
    )


def test_offload_vision_inputs_shapes_dtypes_persistence_and_host_allocator(
    monkeypatch,
):
    calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    orig_pzeros = deepseek_vision.persistent_zeros

    def _track_pzeros(shape, dtype, device):
        assert isinstance(shape, tuple)
        calls.append((shape, dtype))
        return orig_pzeros(shape, dtype, device)

    monkeypatch.setattr(deepseek_vision, "persistent_zeros", _track_pzeros)

    max_patches = max(PATCH_CAPACITIES)
    offload = OffloadVisionInputs.allocate(
        "cpu", max_features=max_patches // 9, hidden=5120
    )
    resident = VisionInputs.allocate("cpu", patches=max_patches)

    assert set(offload.buffers()) == {
        "vision_feature_values",
        "vision_num_features",
        "vision_slot",
        "vision_generation",
        "vision_feature_offset",
    }
    assert offload.vision_feature_values.shape == (1024, 5120)
    assert offload.vision_feature_values.dtype == torch.bfloat16
    assert offload.vision_feature_values.nbytes == 10 * (1 << 20)
    assert (
        offload.vision_num_features.shape == (1,)
        and offload.vision_num_features.dtype == torch.int32
    )
    assert (
        offload.vision_slot.shape == (1,) and offload.vision_slot.dtype == torch.int32
    )
    assert int(offload.vision_slot.item()) == -1
    assert (
        offload.vision_generation.shape == (1,)
        and offload.vision_generation.dtype == torch.int64
    )
    assert (
        offload.vision_feature_offset.shape == (1,)
        and offload.vision_feature_offset.dtype == torch.int32
    )

    offload_bytes = sum(t.nbytes for t in offload.buffers().values())
    resident_bytes = sum(t.nbytes for t in resident.buffers().values())
    assert offload_bytes == 10_485_780
    assert resident_bytes == 21_860_384
    assert resident_bytes - offload_bytes == 11_374_604
    assert ((1024, 5120), torch.bfloat16) in calls

    # Host-allocator path parks vision_feature_values in mapped host memory (20 B device scalars).
    host_allocations: list[tuple[str, tuple[int, ...], torch.dtype]] = []

    def _host_allocator(name, shape, dtype):
        host_allocations.append((name, shape, dtype))
        buf = torch.full(shape, 7.0, dtype=dtype)
        return SimpleNamespace(device_view=buf, host_view=buf)

    hosted = OffloadVisionInputs.allocate(
        "cpu",
        max_features=max_patches // 9,
        hidden=5120,
        host_allocator=_host_allocator,
    )
    assert host_allocations == [("vision_feature_values", (1024, 5120), torch.bfloat16)]
    assert torch.count_nonzero(hosted.vision_feature_values) == 0
    device_scalar_bytes = sum(
        t.nbytes
        for name, t in hosted.buffers().items()
        if name != "vision_feature_values"
    )
    assert device_scalar_bytes == 20

    with pytest.raises(ValueError, match="positive integers"):
        OffloadVisionInputs.allocate("cpu", max_features=0, hidden=5120)
    with pytest.raises(ValueError, match="positive integers"):
        OffloadVisionInputs.allocate("cpu", max_features=64, hidden=0)


def test_weight_loader_offload_vision_skips_263_encoder_tensors_and_keeps_sentinels_and_bias_vl(
    tmp_path,
):
    encoder_keys = set(_all_ds41_vision_encoder_keys())
    assert len(encoder_keys) == 263

    manifest = _synthetic_manifest(tmp_path)
    shard = TensorParallelShard(0, 1)

    loader_offload = ds41_weights.DeepSeekWeightLoader(
        manifest,
        torch.device("cpu"),
        shard=shard,
        offload_vision=True,
        trellismx_source=None,
    )
    selected_offload = loader_offload._selected_names()
    assert selected_offload.isdisjoint(encoder_keys)
    assert {
        "image_start",
        "image_newline",
        "image_end",
        "layers.0.ffn.gate.bias_vl",
    } <= selected_offload

    loader_default = ds41_weights.DeepSeekWeightLoader(
        manifest, torch.device("cpu"), shard=shard, trellismx_source=None
    )
    selected_default = loader_default._selected_names()
    assert encoder_keys <= selected_default
    assert {
        "image_start",
        "image_newline",
        "image_end",
        "layers.0.ffn.gate.bias_vl",
    } <= selected_default
    assert selected_default - selected_offload == encoder_keys


def test_model_weights_load_offload_vision_bypasses_host_vision_parking(
    tmp_path, monkeypatch
):
    manifest = _synthetic_manifest(tmp_path)
    encoder_keys = set(_all_ds41_vision_encoder_keys())
    loaded_names: list[str] = []
    parked_names: list[str] = []
    seen_offload_flags: list[bool] = []

    class _FakeLoader:
        def __init__(self, manifest, device, *, offload_vision=False, **kwargs):
            seen_offload_flags.append(bool(offload_vision))
            # Expose every manifest tensor unfiltered so ModelWeights.load's own
            # park_vision and vision_prefixes logic is exercised directly.
            self._sources = manifest.tensors

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensors(self, names):
            return tuple(self.load_tensor(name) for name in names)

        def load_tensor(self, name, *, temporary=False, **kwargs):
            loaded_names.append(name)
            return torch.zeros((4,), dtype=torch.bfloat16)

        def load_padded_tensor(self, name, **kwargs):
            loaded_names.append(name)
            return torch.zeros((4, 4), dtype=torch.bfloat16)

        def load_layer(self, index):
            return SimpleNamespace(layer=index)

    def _host_allocator(name, shape, dtype):
        parked_names.append(name)
        buf = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(device_view=buf, host_view=buf)

    monkeypatch.setattr(ds41_weights, "DeepSeekWeightLoader", _FakeLoader)
    monkeypatch.setattr(ds41_weights, "allocated_tensor_bytes", lambda _dev: 0)
    monkeypatch.setattr(
        ds41_weights, "annotate_deepseek41_weights", lambda *a, **kw: None
    )

    policy = SimpleNamespace(
        memory=SimpleNamespace(
            embed_host=False,
            vision_host=True,
            markov_embed_host=False,
            zero_rep_attention=False,
        )
    )

    # offload_vision=True bypasses host parking and loads only the three image_* sentinels.
    loaded_offload = ds41_weights.ModelWeights.load(
        manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        policy=policy,
        host_allocator=_host_allocator,
        offload_vision=True,
    )
    assert seen_offload_flags[-1] is True
    assert loaded_offload.vision is not None
    assert set(loaded_offload.vision) == {"image_start", "image_newline", "image_end"}
    assert parked_names == []
    assert not any(name.startswith(("vision.", "aligner.")) for name in loaded_names)

    # Control arm: offload_vision=False with vision_host=True parks all 263 encoder tensors
    # while keeping image_* sentinels resident.
    loaded_names.clear()
    parked_names.clear()
    loaded_resident = ds41_weights.ModelWeights.load(
        manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        policy=policy,
        host_allocator=_host_allocator,
        offload_vision=False,
    )
    assert seen_offload_flags[-1] is False
    assert loaded_resident.vision is not None
    assert set(parked_names) == encoder_keys
    assert set(loaded_resident.vision) == encoder_keys | {
        "image_start",
        "image_newline",
        "image_end",
    }


def test_prepared_vision_publish_cpu_bounds_finiteness_and_error_codes(monkeypatch):
    assert PreparedVisionPublish.compilation_namespace_exclude == (
        "tiered_moe_offload",
        "tiered_moe_weights",
    )

    published: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class _CapturePublish:
        def __init__(self, state, inputs, completion, frame, sequence):
            pass

        def __call__(self, output, num_features, errors):
            published.append((output, num_features.clone(), errors.clone()))

    monkeypatch.setattr(deepseek_vision, "PreparedFeaturePublication", _CapturePublish)

    inputs = OffloadVisionInputs.allocate("cpu", max_features=16, hidden=8)
    requests = SimpleNamespace(
        capacity=2,
        generation=torch.tensor([7, 9], dtype=torch.int64),
        status=torch.tensor([1, 0], dtype=torch.int32),
    )
    prefill = PrefillVisionInputs.allocate(8, "cpu")
    batch = SimpleNamespace(
        token_ids=torch.zeros(8, dtype=torch.int32),
        row_slot_ids=torch.zeros(1, dtype=torch.int32),
        row_generations=torch.zeros(1, dtype=torch.int64),
    )
    weights = {
        name: torch.zeros((8,), dtype=torch.bfloat16)
        for name in ("image_start", "image_newline", "image_end")
    }
    state = VisionState(
        weights,
        batch,
        prefill,
        requests,
        features=32,
        token_base=129280,
        sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
        feature_type=1,
        image_slots=2,
    )

    bad_inputs = OffloadVisionInputs.allocate("cpu", max_features=16, hidden=4)
    with pytest.raises(ValueError, match="vision_feature_values must be 2D"):
        PreparedVisionPublish(bad_inputs, state, None, None, None)

    pub = PreparedVisionPublish(inputs, state, None, None, None)

    def _reset_valid():
        inputs.vision_feature_values.fill_(1.0)
        inputs.vision_feature_values[6:].fill_(float("nan"))
        inputs.vision_num_features.fill_(6)
        inputs.vision_slot.fill_(0)
        inputs.vision_generation.fill_(7)
        inputs.vision_feature_offset.fill_(0)
        state.feature_slot.fill_(1)
        state.generation.zero_()
        state.count.zero_()

    # Valid publication ignores NaNs in inactive tail rows (>= num_features).
    _reset_valid()
    pub()
    _, count, err = published[-1]
    assert (
        count.dtype == torch.int32 and int(count.item()) == 6 and int(err.item()) == 0
    )

    # Non-finite live feature (NaN, +inf, -inf) triggers bit 64 and zeros count.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        _reset_valid()
        inputs.vision_feature_values[5, 3] = bad_val
        pub()
        _, count, err = published[-1]
        assert int(count.item()) == 0 and int(err.item()) == 64

    # Contiguous second-image append succeeds when generation and count match offset.
    _reset_valid()
    state.generation[0] = 7
    state.count[0] = 6
    inputs.vision_feature_offset.fill_(6)
    pub()
    _, count, err = published[-1]
    assert int(count.item()) == 6 and int(err.item()) == 0

    # Invalid bounds, int32 overflow, stale generation, inactive slot, and gap offset
    # report strictly error bit 1 (no spurious bit 64 from NaN tail rows).
    cases = [
        lambda: inputs.vision_num_features.fill_(0),
        lambda: inputs.vision_num_features.fill_(-1),
        lambda: inputs.vision_num_features.fill_(17),
        lambda: inputs.vision_feature_offset.fill_(-1),
        lambda: inputs.vision_feature_offset.fill_(27),
        lambda: inputs.vision_feature_offset.fill_(2**31 - 1),
        lambda: inputs.vision_feature_offset.fill_(4),
        lambda: inputs.vision_slot.fill_(-1),
        lambda: inputs.vision_slot.fill_(2),
        lambda: inputs.vision_slot.fill_(1),
        lambda: inputs.vision_generation.fill_(6),
        lambda: state.feature_slot.fill_(-1),
        lambda: state.feature_slot.fill_(2),
    ]
    for mutate in cases:
        _reset_valid()
        mutate()
        pub()
        _, count, err = published[-1]
        assert int(count.item()) == 0 and int(err.item()) == 1


def test_recipe_parameters_config_guardrails_accounting_manifest_and_contract():
    assert RECIPE.parameters.vision is not None
    # Default separable_encoder stays False so default DeepSeek-V4.1 cores preserve combine compatibility.
    assert RECIPE.parameters.vision.separable_encoder is False
    assert PreparationConfig().offload_vision is False

    offload_params = replace(
        RECIPE.parameters,
        vision=_vision_with_offload(RECIPE.parameters.vision, offload_encoder=True),
    )
    cfg = PreparationConfig(parameters=offload_params)
    assert cfg.offload_vision is True and cfg.image_concurrency == 4

    both_params = replace(
        RECIPE.parameters,
        vision=_vision_with_offload(
            RECIPE.parameters.vision, offload_encoder=True, language_model_only=True
        ),
    )
    with pytest.raises(ValueError, match="cannot both be enabled"):
        PreparationConfig(parameters=both_params)

    base_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=RECIPE.parameters,
        gpus=(_gpu(0), _gpu(1), _gpu(2)),
        world_size=3,
    )
    with pytest.raises(UsageError, match="no separable vision encoder"):
        both_params.validate(replace(base_ctx, root=both_params))

    both_separable = replace(
        RECIPE.parameters,
        vision=_OffloadVisionParameters(
            image_concurrency=RECIPE.parameters.vision.image_concurrency,
            language_model_only=True,
            separable_encoder=True,
            offload_encoder=True,
        ),
    )
    with pytest.raises(UsageError, match="cannot both be enabled"):
        both_separable.validate(replace(base_ctx, root=both_separable))

    # SM103 reference path rejects --offload-vision cleanly.
    sm103_gpu = _gpu(0, capability=(10, 3), total_gib=192)
    ctx_sm103 = replace(base_ctx, root=offload_params, gpus=(sm103_gpu,), world_size=1)
    with pytest.raises(UsageError, match="SM103.*--offload-vision"):
        offload_params.validate(ctx_sm103)
    sm103_cfg = SM103Config(
        placements=(("layers.0.ffn", ExpertPlacement(384, (), tuple(range(384)))),)
    )
    with pytest.raises(ValueError, match="SM103.*--offload-vision"):
        PreparationConfig(
            parameters=replace(
                offload_params,
                expert_scale_compression=replace(
                    offload_params.expert_scale_compression, encoding=None
                ),
            ),
            devices=(0,),
            kernel_cache=Path("/tmp/cache"),
            sm103=sm103_cfg,
        )

    # Weight accounting: resident SM121 TP3 deducts VISION_TOWER_BYTES once.
    offload_ctx = replace(base_ctx, root=offload_params)
    base_bytes = RECIPE.parameters.adjust_weights_bytes(100 << 30, base_ctx)
    offload_bytes = offload_params.adjust_weights_bytes(100 << 30, offload_ctx)
    assert base_bytes - offload_bytes == VISION_TOWER_BYTES

    # Policy with vision_host=True (TrellisMX TP2): VISION_TOWER_BYTES is not double-subtracted.
    tmx_ckpt = SimpleNamespace(
        **{
            name: getattr(RECIPE.checkpoints[0], name)
            for name in RECIPE.checkpoints[0].__dataclass_fields__
        },
        trellismx_sidecar_bytes=120 << 30,
    )
    tmx_base_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=tmx_ckpt,
        root=RECIPE.parameters,
        gpus=(_gpu(0, (12, 0), 96), _gpu(1, (12, 0), 96)),
        world_size=2,
    )
    tmx_offload_ctx = replace(tmx_base_ctx, root=offload_params)
    assert RECIPE.parameters.resolve_policy(tmx_base_ctx).memory.vision_host is True
    assert offload_params.adjust_weights_bytes(
        100 << 30, tmx_offload_ctx
    ) == RECIPE.parameters.adjust_weights_bytes(100 << 30, tmx_base_ctx)

    # Shared-extents / tiered-MoE offload path deducts VISION_TOWER_BYTES once.
    shared_extents_base = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    shared_extents_offload = replace(
        shared_extents_base,
        vision=_vision_with_offload(RECIPE.parameters.vision, offload_encoder=True),
    )
    se_ctx_base = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=shared_extents_base,
        gpus=tuple(_gpu(i, (12, 0), 96) for i in range(4)),
        world_size=4,
    )
    se_ctx_offload = replace(se_ctx_base, root=shared_extents_offload)
    assert (
        shared_extents_base.adjust_weights_bytes(100 << 30, se_ctx_base)
        - shared_extents_offload.adjust_weights_bytes(100 << 30, se_ctx_offload)
        == VISION_TOWER_BYTES
    )

    # EXL3 estimate forwards include_vision=not vision_omitted.
    exl3_calls: list[bool] = []

    class _FakeExl3Estimate:
        def rank_weights_bytes(self, world_size, *, include_vision, **kwargs):
            exl3_calls.append(include_vision)
            return (40 << 30) + (VISION_TOWER_BYTES if include_vision else 0)

    exl3_ckpt = SimpleNamespace(
        **{
            name: getattr(RECIPE.checkpoints[0], name)
            for name in RECIPE.checkpoints[0].__dataclass_fields__
        },
        exl3_codebook="4bpw",
        exl3_estimate=_FakeExl3Estimate(),
    )
    exl3_ctx = replace(base_ctx, checkpoint=exl3_ckpt)
    exl3_res = RECIPE.parameters.adjust_weights_bytes(100 << 30, exl3_ctx)
    exl3_off = offload_params.adjust_weights_bytes(
        100 << 30, replace(exl3_ctx, root=offload_params)
    )
    assert exl3_calls == [True, False]
    assert exl3_res - exl3_off == VISION_TOWER_BYTES

    # manifest_parameters() emits TARGET_WEIGHT vision_encoder_omitted and updates
    # effective vision_host in target_weight_layout_fingerprint when offload_encoder=True.
    base_manifest = dict(
        (key, (scope, value))
        for key, scope, value in RECIPE.parameters.manifest_parameters(tmx_base_ctx)
    )
    offload_manifest = dict(
        (key, (scope, value))
        for key, scope, value in offload_params.manifest_parameters(tmx_offload_ctx)
    )
    assert "deepseek41.vision_encoder_omitted" not in base_manifest
    assert offload_manifest["deepseek41.vision_encoder_omitted"] == (
        ParameterScope.TARGET_WEIGHT,
        True,
    )
    assert (
        base_manifest["deepseek41.target_weight_layout_fingerprint"][1]
        != offload_manifest["deepseek41.target_weight_layout_fingerprint"][1]
    )

    # Deferred declaration scratch pool allocates a vision scratch pool only when vision=True.
    allocated_pools: list[object] = []

    class _FakeStorage:
        def scratch_pool(self):
            token = object()
            allocated_pools.append(token)
            return token

    no_offload = SimpleNamespace(uses_shared_extents=False)
    dec_pools_off, vis_pool_off = _declaration_scratch_pools(
        _FakeStorage(),
        world_size=3,
        total_memory=96 << 30,
        spans_hosts=False,
        offload_params=no_offload,
        is_exl3=False,
        tmx_source=None,
        vision=False,
    )
    assert len(dec_pools_off) == 2 and vis_pool_off is None

    dec_pools_on, vis_pool_on = _declaration_scratch_pools(
        _FakeStorage(),
        world_size=3,
        total_memory=96 << 30,
        spans_hosts=False,
        offload_params=no_offload,
        is_exl3=False,
        tmx_source=None,
        vision=True,
    )
    assert len(dec_pools_on) == 2 and vis_pool_on is not None

    # Contract preserves default PATCH_CAPACITIES for probe signatures and accepts explicit (9216,).
    state_pool = torch.zeros((2, 64), dtype=torch.uint8)
    buffers = {
        "state_pool": state_pool,
        "page_tables": torch.zeros((2, 2), dtype=torch.int32),
        "request_pending_token": torch.zeros((2,), dtype=torch.int64),
    }
    pool = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(
            row_bytes=64,
            regions=(),
            region=lambda _name: SimpleNamespace(offset=0, nbytes=8),
        ),
    )
    probe_sigs = {
        "vision-probe": GraphSignature("vision", 1, 1, ("vision_pixel_values",))
    }
    probe_contract = ds41_contract.prepare(
        probe_sigs, buffers, pool, image_slots=4, page_tokens=128, draft_lag=None
    )
    assert tuple(probe_contract["vision"]["patch_capacities"]) == PATCH_CAPACITIES

    offload_sigs = {
        "vision9216": GraphSignature(
            "vision",
            1,
            9216,
            (
                "vision_feature_values",
                "vision_num_features",
                "vision_slot",
                "vision_generation",
                "vision_feature_offset",
                "vision_feature_slot",
            ),
        )
    }
    offload_contract = ds41_contract.prepare(
        offload_sigs,
        buffers,
        pool,
        image_slots=4,
        page_tokens=128,
        draft_lag=None,
        patch_capacities=(max(PATCH_CAPACITIES),),
    )
    assert tuple(offload_contract["vision"]["patch_capacities"]) == (9216,)
    assert offload_contract["vision"]["feature_slots"] == 4


def test_native_contract_validation_accepts_single_capacity_offload_vision():
    import flare_heliopause

    validate = getattr(flare_heliopause, "validate_prepared_contract", None)
    if validate is None:
        pytest.skip("requires flare_heliopause built with the qualification feature")

    from tests.preparation.test_native_recipe_contract import _recipe_metadata

    config, contract, manifest = _recipe_metadata(
        "deepseek41",
        prepare_kwargs={"patch_capacities": (max(PATCH_CAPACITIES),)},
    )
    assert contract["vision"]["patch_capacities"] == [9216]
    vision_graphs = [g for g in manifest["graphs"] if g["kind"] == "vision"]
    assert len(vision_graphs) == 1 and vision_graphs[0]["token_capacity"] == 9216
    validate(manifest, json.dumps(contract))

    # Also validate a manifest whose vision graph binds OffloadVisionInputs buffers.
    offload_inputs = OffloadVisionInputs.allocate(
        "cpu", max_features=max(PATCH_CAPACITIES) // 9, hidden=5120
    )
    offload_fields = (*offload_inputs.buffers(), "vision_feature_slot")
    from ignition.components.completion import CompletionOutputs
    from ignition.components.sampling import AdmissionBuffers
    from ignition.components.state import StateLayout, StateStorage
    from ignition.components.state_transfer import StateCommands
    from ignition.preparation.execution import PreparedExecution

    capacity = config.max_active
    batch_inputs = BatchInputs.allocate(
        config.prefill_chunk_size, config.context // 128, "cpu", capacity=capacity
    )
    admission = AdmissionBuffers.allocate("cpu", vocab_size=129280, capacity=capacity)
    commands = StateCommands.allocate("cpu", capacity=capacity)
    layout = StateLayout.from_specs([("consumed_tokens", (1,), torch.int64)])
    storage = StateStorage.allocate(layout, capacity * 8 + 1, "cpu")
    pool = SimpleNamespace(
        layout=layout,
        pages={},
        backing=storage.backing,
        config=SimpleNamespace(text={"compress_ratios": []}),
    )
    buffers = dict(
        batch_inputs.buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        **commands.buffers(),
        **offload_inputs.buffers(),
        **PrefillVisionInputs.allocate(config.prefill_chunk_size, "cpu").buffers(),
        **CompletionOutputs.allocate(
            (2, capacity, 16 + config.completion_token_capacity), device="cpu"
        ).buffers(),
        state_pool=storage.backing,
        memory_capacity=storage.memory_capacity,
        request_pending_token=torch.zeros(capacity, dtype=torch.int64),
        sampling_grammar_mask=torch.zeros(
            (capacity, (129280 + 31) // 32), dtype=torch.int32
        ),
        frame_index=torch.zeros(1, dtype=torch.int32),
        submission_sequence=torch.zeros(1, dtype=torch.int64),
        draft_page_tables=torch.zeros_like(batch_inputs.page_tables),
    )
    row_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    forward_fields = (*batch_inputs.buffers(), "sampling_grammar_mask")
    signatures = {
        "init1": GraphSignature(
            "init",
            1,
            1,
            (
                "request_state_rows",
                *admission.__dataclass_fields__,
                "page_tables",
                *commands.buffers(),
            ),
        ),
        "restore1": GraphSignature(
            "restore",
            1,
            1,
            (
                "request_state_rows",
                *admission.__dataclass_fields__,
                "page_tables",
                *commands.buffers(),
            ),
        ),
        "snapshot1": GraphSignature(
            "snapshot", 1, 1, (*row_fields, "page_tables", *commands.buffers())
        ),
        "resume1": GraphSignature(
            "resume", 1, 1, (*row_fields, "sampling_grammar_mask")
        ),
        "prefill64": GraphSignature(
            "prefill",
            1,
            64,
            (*forward_fields, "vision_token_indices", "vision_feature_slot"),
        ),
        "decode1": GraphSignature("decode", 1, 1, forward_fields),
        "vision9216": GraphSignature("vision", 1, 9216, offload_fields),
    }
    offload_contract = ds41_contract.prepare(
        signatures,
        buffers,
        pool,
        image_slots=4,
        page_tokens=128,
        draft_lag=None,
        patch_capacities=(9216,),
    )
    bundle = PreparedExecution(
        buffers=buffers,
        signatures=signatures,
        graphs=dict.fromkeys(signatures),
        max_active=capacity,
        device=0,
        estimated_durations_ns=dict.fromkeys(signatures, 1),
    )
    bundle._validate_resources = lambda: (
        1,
        list(range(1, len(signatures) + 1)),
        [(tensor.data_ptr(), tensor.nbytes) for tensor in buffers.values()],
    )
    offload_manifest = PreparedExecution.manifest(bundle, all_variants=False)
    validate(offload_manifest, json.dumps(offload_contract))


def _build_cuda_publish_harness(device: torch.device, *, compiled: bool = False):
    from tests.components.completion_support import completion_outputs

    hidden = 5120
    max_features = max(PATCH_CAPACITIES) // 9
    assert max_features == 1024
    inputs = OffloadVisionInputs.allocate(
        device, max_features=max_features, hidden=hidden
    )
    requests = DeviceRequestState.allocate(device, vocab_size=129280, capacity=4)
    batch = BatchInputs.allocate(256, 8, device, capacity=4)
    prefill = PrefillVisionInputs.allocate(256, device)
    sentinels = {
        "image_start": torch.full((hidden,), 11.0, dtype=torch.bfloat16, device=device),
        "image_newline": torch.full(
            (hidden,), 13.0, dtype=torch.bfloat16, device=device
        ),
        "image_end": torch.full((hidden,), 17.0, dtype=torch.bfloat16, device=device),
    }
    state = VisionState(
        sentinels,
        batch,
        prefill,
        requests,
        features=4096,
        token_base=129280,
        sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
        feature_type=1,
        image_slots=2,
    )
    records = torch.zeros(
        (2, 4, VECTOR_TOKENS_FIELD + 1), dtype=torch.int64, device=device
    )
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    op = PreparedVisionPublish(
        inputs, state, completion_outputs(records), frame, sequence
    )

    req_slot, feature_slot, gen = 2, 1, 7
    requests.generation[req_slot] = gen
    requests.status[req_slot] = 1
    inputs.vision_slot.fill_(req_slot)
    inputs.vision_generation.fill_(gen)
    inputs.vision_feature_offset.fill_(0)
    inputs.vision_num_features.fill_(64)
    state.feature_slot.fill_(feature_slot)
    inputs.vision_feature_values.zero_()

    runner = compile_forward(op) if compiled else op
    runner()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner()
    torch.cuda.synchronize(device)

    def publish(values: torch.Tensor, offset: int, seq: int) -> None:
        inputs.vision_feature_values.fill_(float("nan"))
        inputs.vision_feature_values[: values.shape[0]].copy_(values)
        inputs.vision_num_features.fill_(values.shape[0])
        inputs.vision_feature_offset.fill_(offset)
        sequence.fill_(seq)
        graph.replay()
        torch.cuda.synchronize(device)

    return SimpleNamespace(
        inputs=inputs,
        requests=requests,
        batch=batch,
        state=state,
        sentinels=sentinels,
        records=records,
        frame=frame,
        sequence=sequence,
        op=op,
        runner=runner,
        graph=graph,
        publish=publish,
        req_slot=req_slot,
        feature_slot=feature_slot,
        other_slot=0,
        gen=gen,
    )


@pytest.mark.skipif(
    not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 on a CUDA GPU"
)
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_prepared_vision_publish_cuda_graph_capture_replay_and_inject(compiled):
    device = torch.device("cuda", torch.cuda.current_device())
    h = _build_cuda_publish_harness(device, compiled=compiled)

    seq = 10
    for count in (64, 256, 943, 1024):
        seq += 1
        h.state.arena.fill_(float("nan"))
        h.state.generation.zero_()
        h.state.count.zero_()
        expected = torch.randn((count, 5120), dtype=torch.bfloat16, device=device)
        h.publish(expected, 0, seq)

        assert torch.equal(h.state.arena[h.feature_slot, :count], expected)
        assert torch.isnan(h.state.arena[h.feature_slot, count:]).all()
        assert torch.isnan(h.state.arena[h.other_slot]).all()
        assert int(h.state.generation[h.req_slot]) == h.gen
        assert int(h.state.count[h.req_slot]) == count
        assert int(h.records[0, h.req_slot, _COMPLETION_EPOCH_FIELD]) == h.gen
        assert int(h.records[0, h.req_slot, _COMPLETION_SEQUENCE_FIELD]) == seq
        assert int(h.records[0, h.req_slot, _COMPLETION_STATUS_FIELD]) == 1
        assert int(h.records[0, h.req_slot, _COMPLETION_ERROR_FIELD]) == 0

        # Verify VisionState.inject() scatters published features and sentinels bit-exact.
        sample_tokens = torch.tensor(
            [42, 129280, 129281, 129282, 129281, 129283, 99],
            dtype=torch.int32,
            device=device,
        )
        h.state.prefill.vision_token_indices[: sample_tokens.numel()].copy_(
            torch.tensor(
                [-1, -1, 0, -1, count - 1, -1, -1], dtype=torch.int32, device=device
            )
        )
        embedding = torch.full(
            (sample_tokens.numel(), 5120), -3.5, dtype=torch.bfloat16, device=device
        )
        h.state.inject(SimpleNamespace(token_ids=sample_tokens), embedding)
        torch.cuda.synchronize(device)

        assert torch.equal(
            embedding[0], torch.full((5120,), -3.5, dtype=torch.bfloat16, device=device)
        )
        assert torch.equal(embedding[1], h.sentinels["image_start"])
        assert torch.equal(embedding[2], expected[0])
        assert torch.equal(embedding[3], h.sentinels["image_newline"])
        assert torch.equal(embedding[4], expected[count - 1])
        assert torch.equal(embedding[5], h.sentinels["image_end"])
        assert torch.equal(
            embedding[6], torch.full((5120,), -3.5, dtype=torch.bfloat16, device=device)
        )

    # Multi-image sequential append into the same slot using the same captured graph.
    h.state.arena.fill_(float("nan"))
    h.state.generation.zero_()
    h.state.count.zero_()
    img1 = torch.randn((64, 5120), dtype=torch.bfloat16, device=device)
    img2 = torch.randn((256, 5120), dtype=torch.bfloat16, device=device)
    h.publish(img1, 0, seq + 1)
    h.publish(img2, 64, seq + 2)

    assert int(h.state.count[h.req_slot]) == 320
    assert torch.equal(h.state.arena[h.feature_slot, :64], img1)
    assert torch.equal(h.state.arena[h.feature_slot, 64:320], img2)
    assert torch.isnan(h.state.arena[h.feature_slot, 320:]).all()
    assert torch.isnan(h.state.arena[h.other_slot]).all()
    h.graph.reset()


@pytest.mark.skipif(
    not _RUN_CUDA, reason="requires FLARE_RUN_CUDA_TESTS=1 on a CUDA GPU"
)
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_prepared_vision_publish_cuda_graph_rejects_invalid_inputs_without_corruption(
    compiled,
):
    device = torch.device("cuda", torch.cuda.current_device())
    h = _build_cuda_publish_harness(device, compiled=compiled)

    # Seed valid state in slot 1 (64 features) and NaN poison in slot 0 and tail.
    h.state.arena.fill_(float("nan"))
    h.state.generation.zero_()
    h.state.count.zero_()
    baseline = torch.randn((64, 5120), dtype=torch.bfloat16, device=device)
    h.publish(baseline, 0, 100)
    arena_snapshot = h.state.arena.clone()

    def _reset_request():
        h.requests.status.zero_()
        h.requests.error_code.zero_()
        h.requests.status[h.req_slot] = 1
        h.requests.generation[1] = h.gen
        h.inputs.vision_slot.fill_(h.req_slot)
        h.inputs.vision_generation.fill_(h.gen)
        h.inputs.vision_num_features.fill_(64)
        h.inputs.vision_feature_offset.fill_(64)
        h.state.feature_slot.fill_(h.feature_slot)
        # Keep NaN in inactive tail rows to prove invalid-bounds calls do not spuriously set bit 64.
        h.inputs.vision_feature_values.fill_(float("nan"))
        h.inputs.vision_feature_values[:64].fill_(2.0)

    # (label, mutate, expected_record_slot, expected_code, expects_request_error)
    invalid_cases = [
        (
            "zero_features",
            lambda: h.inputs.vision_num_features.fill_(0),
            h.req_slot,
            129,
            True,
        ),
        (
            "over_capacity",
            lambda: h.inputs.vision_num_features.fill_(1025),
            h.req_slot,
            129,
            True,
        ),
        (
            "negative_offset",
            lambda: h.inputs.vision_feature_offset.fill_(-1),
            h.req_slot,
            129,
            True,
        ),
        (
            "offset_overflow",
            lambda: h.inputs.vision_feature_offset.fill_(2**31 - 1),
            h.req_slot,
            129,
            True,
        ),
        (
            "gap_offset",
            lambda: h.inputs.vision_feature_offset.fill_(65),
            h.req_slot,
            129,
            True,
        ),
        (
            "negative_feature_slot",
            lambda: h.state.feature_slot.fill_(-1),
            h.req_slot,
            129,
            True,
        ),
        (
            "oob_feature_slot",
            lambda: h.state.feature_slot.fill_(2),
            h.req_slot,
            129,
            True,
        ),
        (
            "stale_generation",
            lambda: h.inputs.vision_generation.fill_(h.gen - 1),
            h.req_slot,
            129,
            False,
        ),
        (
            "negative_vision_slot",
            lambda: h.inputs.vision_slot.fill_(-1),
            None,
            0,
            False,
        ),
        ("oob_vision_slot", lambda: h.inputs.vision_slot.fill_(4), None, 0, False),
        ("inactive_vision_slot", lambda: h.inputs.vision_slot.fill_(1), 1, 129, False),
        (
            "nan_live",
            lambda: h.inputs.vision_feature_values[10, 100].fill_(float("nan")),
            h.req_slot,
            192,
            True,
        ),
        (
            "pos_inf_live",
            lambda: h.inputs.vision_feature_values[10, 100].fill_(float("inf")),
            h.req_slot,
            192,
            True,
        ),
        (
            "neg_inf_live",
            lambda: h.inputs.vision_feature_values[10, 100].fill_(float("-inf")),
            h.req_slot,
            192,
            True,
        ),
    ]
    for idx, (label, mutate, record_slot, expected_code, expects_req_err) in enumerate(
        invalid_cases, start=101
    ):
        _reset_request()
        mutate()
        h.sequence.fill_(idx)
        h.graph.replay()
        torch.cuda.synchronize(device)

        torch.testing.assert_close(
            h.state.arena, arena_snapshot, equal_nan=True, rtol=0, atol=0
        )
        assert int(h.state.generation[h.req_slot]) == h.gen, label
        assert int(h.state.count[h.req_slot]) == 64, label
        if record_slot is not None:
            assert int(h.records[0, record_slot, _COMPLETION_STATUS_FIELD]) == 3, label
            assert (
                int(h.records[0, record_slot, _COMPLETION_ERROR_FIELD]) == expected_code
            ), label
        if expects_req_err:
            assert int(h.requests.status[h.req_slot]) == 3, label
            assert int(h.requests.error_code[h.req_slot]) == expected_code, label
        else:
            # Stale generation, out-of-range slot, or inactive slot must leave active request untouched.
            assert int(h.requests.status[h.req_slot]) == 1, label
            assert int(h.requests.error_code[h.req_slot]) == 0, label
            assert int(h.requests.status[1]) == 0, label
            assert int(h.requests.error_code[1]) == 0, label

    h.graph.reset()
