# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for architecture-agnostic Gemma 4 ``--offload-ple`` (``Gemma4PLETable``)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from google.protobuf import json_format
import pytest
import torch
from safetensors.torch import save_file

from ignition import planning
from ignition.cli import main as cli_main, parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.parameters import ParameterContext, UsageError
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.components.paged_batch import BatchInputs
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.gemma4 import bootstrap
from hyperflare_recipes.recipes.gemma4.config import ModelConfig
from hyperflare_recipes.recipes.gemma4.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.gemma4.ple import Gemma4PLETable, decode_staged_ple
from hyperflare_recipes.recipes.gemma4.pool import ContinuationPool
from hyperflare_recipes.recipes.gemma4.recipe import (
    Gemma4Checkpoint,
    Gemma4Parameters,
    RECIPE,
    inspect_replacement,
)
from hyperflare_recipes.recipes.gemma4.weights import PLEWeights

from tests.recipes.test_gemma4 import _e2b_raw, _e4b_raw, _gemma4_12b_raw


class _CpuMailbox:
    """Minimal CPU stand-in for mapped-host mailbox buffers during GPU-less unit tests."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype):
        self.host_view = torch.full(shape, 7, dtype=dtype, device="cpu")
        self.device_view = self.host_view
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _CpuTimings:
    def __init__(self, frame: torch.Tensor):
        self.frame = frame
        self.timestamps = torch.zeros((2, 3), dtype=torch.int64, device=frame.device)

    def buffers(self) -> dict[str, torch.Tensor]:
        return {"readiness_timestamps": self.timestamps}


class _CpuReadyEvent:
    def __init__(self, handle: int = 123456):
        self.cuda_event = handle


def _tiny_ple_config_raw(
    *,
    vocab: int = 32,
    ple_vocab: int = 32,
    num_layers: int = 4,
    ple_dim: int = 16,
    pad_token_id: int = 0,
    quantization_config: dict | None = None,
) -> dict:
    raw = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": False,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": vocab,
            "pad_token_id": pad_token_id,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": None,
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
            "hidden_size_per_layer_input": ple_dim,
            "vocab_size_per_layer_input": ple_vocab,
            "enable_moe_block": False,
            "sliding_window": 128,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": ["sliding_attention"] * (num_layers - 1) + ["full_attention"],
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
            },
        },
    }
    if quantization_config is not None:
        raw["quantization_config"] = quantization_config
    return raw


def _read_source_rows(source, row_bytes: int, row_ids: list[int]) -> torch.Tensor:
    out = torch.empty((len(row_ids), row_bytes), dtype=torch.uint8)
    with open(source.path, "rb") as f:
        for i, row_id in enumerate(row_ids):
            f.seek(source.offset + row_id * row_bytes)
            chunk = f.read(row_bytes)
            assert len(chunk) == row_bytes
            out[i] = torch.frombuffer(bytearray(chunk), dtype=torch.uint8)
    return out


def _assert_engram_proto_roundtrip(meta: dict, *, expected_encoding: int) -> None:
    """Verify export_metadata() parses cleanly into runtime_core_pb2.Engram after span flattening."""
    wire_dict = json.loads(json.dumps(meta))
    for table in wire_dict["tables"]:
        total_nbytes = sum(span["nbytes"] for span in table["weights"])
        table["weights"] = {"offset": 0, "nbytes": total_nbytes}
    msg = json_format.ParseDict(wire_dict, p.Engram(), ignore_unknown_fields=False)
    assert len(msg.tables) == 1
    assert msg.tables[0].encoding == expected_encoding
    assert msg.tables[0].hash.method == p.EngramHash.IDENTITY
    assert msg.compressed_vocabulary == msg.tables[0].rows
    assert not msg.tables[0].scale_buffer
    assert not msg.tables[0].HasField("scales")


def _allocate_cpu_table(
    snapshot: Path,
    *,
    max_tokens: int = 16,
    materialize_source: bool = True,
    temp_dir: Path | None = None,
    chunk_rows: int = 2048,
) -> tuple[Gemma4PLETable, ModelConfig, _CpuMailbox]:
    manifest = inspect_indexed_checkpoint(snapshot)
    config = ModelConfig.load(snapshot)
    frame = torch.zeros(1, dtype=torch.int32)
    sequence = torch.zeros(1, dtype=torch.int64)
    created: list[_CpuMailbox] = []

    def host_allocator(name: str, shape: tuple[int, ...], dtype: torch.dtype):
        assert name == "ple_requests"
        box = _CpuMailbox(shape, dtype)
        created.append(box)
        return box

    table = Gemma4PLETable.allocate(
        manifest,
        config,
        max_tokens,
        torch.device("cpu"),
        frame=frame,
        sequence=sequence,
        host_allocator=host_allocator,
        timings=_CpuTimings(frame),
        ready_event=_CpuReadyEvent(987654),
        materialize_source=materialize_source,
        temp_dir=temp_dir,
        chunk_rows=chunk_rows,
    )
    assert len(created) == 1
    return table, config, created[0]


def test_offload_ple_cli_parameters_and_planning(monkeypatch, tmp_path, capsys):
    default_cfg = bootstrap.PreparationConfig()
    assert default_cfg.offload_ple is False
    assert RECIPE.parameters.offload_ple is False

    all_recipes = recipes()
    model_e2b = resolve("gemma-4-e2b")
    model_e4b = resolve("gemma-4-e4b")
    model_e4b_fp4 = resolve("gemma-4-e4b-nvfp4")

    for alias, model in (
        ("gemma-4-e2b", model_e2b),
        ("gemma-4-e4b", model_e4b),
        ("gemma-4-e4b-nvfp4", model_e4b_fp4),
    ):
        args_default = parse_args(["export", alias], recipes=all_recipes)
        params_default = resolve_parameters(model, args_default)
        assert isinstance(params_default, Gemma4Parameters)
        assert params_default.offload_ple is False

        args_ple = parse_args(["export", alias, "--offload-ple"], recipes=all_recipes)
        params_ple = resolve_parameters(model, args_ple)
        assert isinstance(params_ple, Gemma4Parameters)
        assert params_ple.offload_ple is True

        with pytest.raises(SystemExit) as exc:
            cli_main(["export", alias, "--help"], recipes=all_recipes)
        assert exc.value.code == 0
        assert "--offload-ple" in capsys.readouterr().out

    gpu = planning.Gpu(0, "Test 32G GPU", "GPU-0", 32 << 30, 31 << 30, (12, 0))

    def fit(m, params, gpus=(gpu,)):
        return planning.fit(m.recipe, m.checkpoint, gpus, parameters=params, reserve_bytes=0)

    e2b_expected_ple = 262_144 * 35 * 256 * 2
    e4b_expected_ple = 262_144 * 42 * 256 * 2

    for model, expected_ple in (
        (model_e2b, e2b_expected_ple),
        (model_e4b, e4b_expected_ple),
        (model_e4b_fp4, e4b_expected_ple),
    ):
        plan_def = fit(model, model.recipe.parameters)
        plan_ple = fit(model, replace(model.recipe.parameters, offload_ple=True))
        assert plan_def.weights_bytes - plan_ple.weights_bytes == expected_ple
        assert plan_ple.pages > plan_def.pages

        # TP2 divides device_bytes across 2 ranks; offloading subtracts half per rank without underflow.
        plan_tp2_def = fit(model, model.recipe.parameters, gpus=(gpu, gpu))
        plan_tp2_ple = fit(model, replace(model.recipe.parameters, offload_ple=True), gpus=(gpu, gpu))
        assert plan_tp2_def.weights_bytes - plan_tp2_ple.weights_bytes == expected_ple // 2
        assert plan_tp2_ple.weights_bytes > 0

    # VRAM-tight GPU where E2B fits only with --offload-ple surfaces --offload-ple as capacity relief.
    c1_def = replace(model_e2b.recipe.parameters, max_concurrency=1, speculation=None, language_model_only=True)
    c1_ple = replace(c1_def, offload_ple=True)
    plan_c1_def = fit(model_e2b, c1_def)
    plan_c1_ple = fit(model_e2b, c1_ple)
    tight_free = (
        plan_c1_ple.fixed_bytes
        + plan_c1_ple.minimum_pages * plan_c1_ple.costs.page_bytes
        + plan_c1_ple.headroom_bytes
        + (64 << 20)
    )
    assert tight_free < (
        plan_c1_def.fixed_bytes
        + plan_c1_def.minimum_pages * plan_c1_def.costs.page_bytes
        + plan_c1_def.headroom_bytes
    )
    tight_gpu = planning.Gpu(0, "Tight GPU", "GPU-0", tight_free, tight_free, (12, 0))
    with pytest.raises(planning.CapacityError) as exc_info:
        planning.plan(
            model_e2b.recipe,
            model_e2b.checkpoint,
            (tight_gpu,),
            selected=(0,),
            parameters=c1_def,
            reserve_bytes=0,
        )
    assert "--offload-ple" in str(exc_info.value)

    # Non-PLE checkpoints omit offload_ple from manifest_parameters and reject programmatic use.
    ple_params = replace(model_e2b.recipe.parameters, offload_ple=True)
    for non_ple_alias in (
        "gemma-4-12b",
        "gemma-4-12b-nvfp4",
        "gemma-4-26b-a4b",
        "gemma-4-26b-a4b-nvfp4",
        "gemma-4-31b",
        "gemma-4-31b-nvfp4",
    ):
        m = resolve(non_ple_alias)
        default_ctx = ParameterContext(recipe=m.recipe, checkpoint=m.checkpoint, root=m.recipe.parameters)
        names = {entry[0] for entry in m.recipe.parameters.manifest_parameters(default_ctx)}
        assert "offload_ple" not in names
        ctx = ParameterContext(recipe=m.recipe, checkpoint=m.checkpoint, root=ple_params)
        with pytest.raises(UsageError, match="no per-layer token embeddings"):
            ple_params.validate(ctx)

    # inspect_replacement derives ple_weight_bytes cleanly from config.json and stays torch-free.
    unreg_e4b = tmp_path / "unreg_e4b"
    unreg_e4b.mkdir()
    (unreg_e4b / "config.json").write_text(json.dumps(_e4b_raw()), encoding="utf-8")
    inspected_e4b = inspect_replacement(unreg_e4b, model_e2b.checkpoint)
    assert isinstance(inspected_e4b, Gemma4Checkpoint)
    assert inspected_e4b.ple_weight_bytes == e4b_expected_ple

    unreg_12b = tmp_path / "unreg_12b"
    unreg_12b.mkdir()
    (unreg_12b / "config.json").write_text(json.dumps(_gemma4_12b_raw()), encoding="utf-8")
    inspected_12b = inspect_replacement(unreg_12b, model_e2b.checkpoint)
    assert isinstance(inspected_12b, Gemma4Checkpoint)
    assert inspected_12b.ple_weight_bytes == 0

    torch_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from hyperflare_recipes.recipes.gemma4.recipe import RECIPE, inspect_replacement; "
                f"r = inspect_replacement(Path({str(unreg_e4b)!r}), RECIPE.checkpoints[0]); "
                f"assert r.ple_weight_bytes == {e4b_expected_ple}; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert torch_check.returncode == 0, torch_check.stderr

    # Verify prepare_rank forwards offload_ple to ModelWeights.load and rejects non-PLE models.
    class _StopAfterLoad(RuntimeError):
        pass

    seen_flags: list[bool] = []

    def fake_load(*_a, offload_ple=False, **_kw):
        seen_flags.append(offload_ple)
        raise _StopAfterLoad()

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda _p: SimpleNamespace(shards=(), shard_paths=()))
    monkeypatch.setattr(bootstrap.ModelWeights, "load", staticmethod(fake_load))

    for flag in (False, True):
        cfg = bootstrap.PreparationConfig(
            parameters=replace(model_e2b.recipe.parameters, offload_ple=flag, speculation=None),
            devices=(0,),
        )
        with pytest.raises(_StopAfterLoad):
            bootstrap.prepare_rank(tmp_path, cfg, rank=0, group=None)
        assert seen_flags[-1] is flag

    # If ModelWeights.load returns ple=None while offload_ple=True, prepare_rank fails closed.
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        staticmethod(lambda *_a, **_kw: SimpleNamespace(ple=None)),
    )
    cfg_ple = bootstrap.PreparationConfig(
        parameters=replace(model_e2b.recipe.parameters, offload_ple=True, speculation=None),
        devices=(0,),
    )
    with pytest.raises(ValueError, match="--offload-ple requires a Gemma 4 checkpoint with per-layer token embeddings"):
        bootstrap.prepare_rank(tmp_path, cfg_ple, rank=0, group=None)


def test_ple_table_bf16_checkpoint_zero_copy_and_parity(tmp_path):
    rows, num_layers, ple_dim = 32, 4, 16
    total_ple = num_layers * ple_dim
    torch.manual_seed(11)
    weight = torch.randn((rows, total_ple), dtype=torch.bfloat16)

    (tmp_path / "config.json").write_text(
        json.dumps(_tiny_ple_config_raw(vocab=rows, ple_vocab=rows, num_layers=num_layers, ple_dim=ple_dim)),
        encoding="utf-8",
    )
    save_file({"model.language_model.embed_tokens_per_layer.weight": weight}, str(tmp_path / "model.safetensors"))

    table, _cfg, mailbox = _allocate_cpu_table(tmp_path, max_tokens=12)
    try:
        assert table.encoding == "BF16"
        assert table.global_scale == 0.0
        assert table.scale_multiplier == 1.0
        assert table.rows == rows
        assert table.embedding_width == total_ple
        assert table.row_bytes == total_ple * 2
        assert table.offloaded_bytes == rows * total_ple * 2
        assert table.mapped_host_bytes == (12 + 1) * 8
        assert table._temp_path is None
        assert table.source is not None
        assert table.source.path == tmp_path / "model.safetensors"
        assert table.source.nbytes == rows * total_ple * 2

        buffers = table.buffers()
        assert buffers["ple_weights"].shape == (12, total_ple * 2)
        assert buffers["ple_weights"].dtype == torch.uint8
        assert buffers["ple_hashes"].shape == (12, 1)
        assert buffers["ple_hashes"].dtype == torch.int64
        assert bool((buffers["ple_hashes"] == -1).all())
        assert buffers["ple_requests"].shape == (13,)
        assert buffers["ple_requests"].dtype == torch.int64
        assert bool((buffers["ple_requests"] == 0).all())
        assert buffers["readiness_timestamps"].shape == (2, 3)
        assert table.events() == {"ple_ready": 987654}
        assert len(table.zero_ranges()) == 2

        meta = table.export_metadata()
        assert meta["pad_token_id"] == 0
        assert meta["compressed_vocabulary"] == rows
        assert "token_map" not in meta
        assert len(meta["tables"]) == 1
        t0 = meta["tables"][0]
        assert t0["layer"] == 0
        assert t0["rows"] == rows
        assert t0["embedding_width"] == total_ple
        assert t0["scale_block"] == 0
        assert t0["encoding"] == "BF16"
        assert t0["global_scale"] == 0.0
        assert t0["weight_buffer"] == "ple_weights"
        assert t0["scale_buffer"] == ""
        assert "scales" not in t0
        assert t0["hash_buffer"] == "ple_hashes"
        assert t0["ready_event"] == "ple_ready"
        assert t0["request_buffer"] == "ple_requests"
        assert t0["hash"] == {"method": "IDENTITY", "orders": [], "multipliers": [], "primes": [], "offsets": []}
        assert t0["weights"] == [
            {"path": str(table.source.path), "offset": table.source.offset, "nbytes": rows * total_ple * 2}
        ]
        _assert_engram_proto_roundtrip(meta, expected_encoding=p.EngramTable.BF16)

        catalog = table.resident_catalog()
        assert catalog["vocabulary"] == rows
        assert len(catalog["tables"]) == 1
        c0 = catalog["tables"][0]
        assert c0["heads"] == 1
        assert c0["scales"] is None
        assert len(c0["planes"]) == 1
        assert c0["planes"][0]["row_bytes"] == total_ple * 2

        token_ids = [0, 5, 19, 31]
        staged = _read_source_rows(table.source, table.row_bytes, token_ids)
        decoded = decode_staged_ple(staged, encoding=table.encoding, embedding_width=table.embedding_width)
        expected = weight[token_ids]
        assert torch.equal(decoded, expected)
        assert float((decoded.float() - expected.float()).abs().max().item()) == 0.0
    finally:
        table.close()
    assert mailbox.closed is True


def test_ple_table_fp8_e4m3_global_checkpoint_and_parity(tmp_path):
    rows, num_layers, ple_dim = 24, 4, 16
    total_ple = num_layers * ple_dim
    torch.manual_seed(23)
    fp8_weight = (torch.randn((rows, total_ple)) * 2.0).to(torch.float8_e4m3fn)
    scale_val = 0.125

    (tmp_path / "config.json").write_text(
        json.dumps(_tiny_ple_config_raw(vocab=rows, ple_vocab=rows, num_layers=num_layers, ple_dim=ple_dim, pad_token_id=3)),
        encoding="utf-8",
    )
    save_file(
        {
            "model.language_model.embed_tokens_per_layer.weight": fp8_weight,
            "model.language_model.embed_tokens_per_layer.weight_scale": torch.tensor(scale_val, dtype=torch.float32),
        },
        str(tmp_path / "model.safetensors"),
    )

    table, _cfg, mailbox = _allocate_cpu_table(tmp_path, max_tokens=8)
    try:
        assert table.encoding == "FP8_E4M3_GLOBAL"
        assert table.global_scale == pytest.approx(scale_val)
        assert table.scale_multiplier == pytest.approx(scale_val)
        assert table.pad_token_id == 3
        assert table.row_bytes == total_ple
        assert table.offloaded_bytes == rows * total_ple
        assert table._temp_path is None

        meta = table.export_metadata()
        assert meta["pad_token_id"] == 3
        assert meta["compressed_vocabulary"] == rows
        t0 = meta["tables"][0]
        assert t0["encoding"] == "FP8_E4M3_GLOBAL"
        assert t0["scale_block"] == 0
        assert t0["scale_buffer"] == ""
        assert "scales" not in t0
        assert t0["global_scale"] == pytest.approx(scale_val)
        assert t0["hash"]["method"] == "IDENTITY"
        _assert_engram_proto_roundtrip(meta, expected_encoding=p.EngramTable.FP8_E4M3_GLOBAL)

        token_ids = [1, 7, 23]
        staged = _read_source_rows(table.source, table.row_bytes, token_ids)
        decoded = decode_staged_ple(
            staged,
            encoding=table.encoding,
            embedding_width=table.embedding_width,
            scale_multiplier=table.scale_multiplier,
        )
        expected = fp8_weight[token_ids].to(torch.bfloat16) * torch.tensor(scale_val, dtype=torch.bfloat16)
        assert torch.equal(decoded, expected)
        assert float((decoded.float() - expected.float()).abs().max().item()) == 0.0

        # Also verify unscaled staging + fused decoder scale matches (ple_dim ** 0.5) * global_scale.
        unscaled = decode_staged_ple(
            staged,
            encoding=table.encoding,
            embedding_width=table.embedding_width,
            apply_scale=False,
        )
        fused_scale = torch.tensor((ple_dim**0.5) * table.scale_multiplier, dtype=torch.bfloat16)
        assert torch.equal(unscaled * fused_scale, fp8_weight[token_ids].to(torch.bfloat16) * fused_scale)
    finally:
        table.close()
    assert mailbox.closed is True

    # Invalid FP8 global scales must fail closed.
    for bad_scale in (0.0, -0.5, float("nan"), float("inf")):
        bad_dir = tmp_path / f"bad_{str(bad_scale).replace('-', 'neg')}"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text(
            json.dumps(_tiny_ple_config_raw(vocab=rows, ple_vocab=rows, num_layers=num_layers, ple_dim=ple_dim)),
            encoding="utf-8",
        )
        save_file(
            {
                "model.language_model.embed_tokens_per_layer.weight": fp8_weight,
                "model.language_model.embed_tokens_per_layer.weight_scale": torch.tensor(bad_scale, dtype=torch.float32),
            },
            str(bad_dir / "model.safetensors"),
        )
        with pytest.raises(ValueError, match="finite positive global_scale"):
            _allocate_cpu_table(bad_dir, max_tokens=4)


@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("split_shards", [False, True])
def test_ple_table_int8_pack_channel_streaming_parity_and_cleanup(tmp_path, scale_dtype, split_shards):
    rows, num_layers, ple_dim = 37, 4, 16
    total_ple = num_layers * ple_dim
    torch.manual_seed(41)
    raw_u8 = torch.randint(0, 256, (rows, total_ple), dtype=torch.uint8)
    raw_packed = raw_u8.contiguous().view(torch.int32)
    raw_scale = (torch.rand((rows, 1), dtype=torch.float32) * 0.25 + 0.01).to(scale_dtype)

    quant_cfg = {
        "quant_method": "compressed-tensors",
        "ignore": [],
        "config_groups": {
            "ple_group": {
                "format": "pack-quantized",
                "targets": ["model.language_model.embed_tokens_per_layer"],
                "weights": {"type": "int", "num_bits": 8, "strategy": "channel", "symmetric": False},
            }
        },
    }
    ckpt = tmp_path / f"ckpt_{scale_dtype}_{split_shards}"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            _tiny_ple_config_raw(
                vocab=rows,
                ple_vocab=rows,
                num_layers=num_layers,
                ple_dim=ple_dim,
                quantization_config=quant_cfg,
            )
        ),
        encoding="utf-8",
    )
    packed_key = "model.language_model.embed_tokens_per_layer.weight_packed"
    scale_key = "model.language_model.embed_tokens_per_layer.weight_scale"
    if split_shards:
        save_file({packed_key: raw_packed}, str(ckpt / "shard-00001-of-00002.safetensors"))
        save_file({scale_key: raw_scale}, str(ckpt / "shard-00002-of-00002.safetensors"))
        index = {
            "metadata": {},
            "weight_map": {
                packed_key: "shard-00001-of-00002.safetensors",
                scale_key: "shard-00002-of-00002.safetensors",
            },
        }
        (ckpt / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    else:
        save_file({packed_key: raw_packed, scale_key: raw_scale}, str(ckpt / "model.safetensors"))

    # Exact reference matching Gemma4WeightLoader.load_ple() INT8_PACK_CHANNEL arithmetic.
    expected_full = torch.empty((rows, total_ple), dtype=torch.bfloat16)
    expected_full.copy_(raw_packed.view(torch.uint8))
    expected_full.sub_(128.0).mul_(raw_scale.to(torch.bfloat16))

    # Exercise bounded multi-chunk streaming with a non-dividing chunk size (37 rows / 7 per chunk).
    table1, _cfg, box1 = _allocate_cpu_table(ckpt, max_tokens=10, temp_dir=tmp_path, chunk_rows=7)
    table2, _cfg2, box2 = _allocate_cpu_table(ckpt, max_tokens=10, temp_dir=tmp_path, chunk_rows=7)
    temp1 = table1._temp_path
    temp2 = table2._temp_path
    assert temp1 is not None and temp2 is not None and temp1 != temp2
    assert temp1.is_file() and temp2.is_file()

    try:
        assert table1.encoding == "BF16"
        assert table1.global_scale == 0.0
        assert table1.scale_multiplier == 1.0
        assert table1.offloaded_bytes == rows * total_ple * 2
        assert table1.source is not None and table1.source.path == temp1
        assert table1.source.offset == 0
        assert table1.source.nbytes == rows * total_ple * 2

        meta = table1.export_metadata()
        t0 = meta["tables"][0]
        assert t0["encoding"] == "BF16"
        assert t0["scale_block"] == 0
        assert t0["scale_buffer"] == ""
        assert t0["global_scale"] == 0.0
        assert t0["hash"]["method"] == "IDENTITY"
        _assert_engram_proto_roundtrip(meta, expected_encoding=p.EngramTable.BF16)

        all_ids = list(range(rows))
        staged = _read_source_rows(table1.source, table1.row_bytes, all_ids)
        decoded = decode_staged_ple(staged, encoding=table1.encoding, embedding_width=table1.embedding_width)
        assert torch.equal(decoded, expected_full)
        assert float((decoded.float() - expected_full.float()).abs().max().item()) == 0.0
    finally:
        table1.close()

    # Closing table1 must unlink temp1 cleanly (including on Windows) without touching table2's temp2.
    assert box1.closed is True
    assert not temp1.exists()
    assert temp2.is_file()
    table1.close()  # Idempotent second close

    table2.close()
    assert box2.closed is True
    assert not temp2.exists()

    # Non-zero TP export ranks pass materialize_source=False: zero temp files created, offloaded_bytes intact.
    before_bins = set(tmp_path.glob("gemma4-ple-bf16-*.bin"))
    rank1_table, _cfg3, box3 = _allocate_cpu_table(ckpt, max_tokens=10, materialize_source=False, temp_dir=tmp_path)
    try:
        assert rank1_table.source is None
        assert rank1_table._temp_path is None
        assert rank1_table.offloaded_bytes == rows * total_ple * 2
        assert set(tmp_path.glob("gemma4-ple-bf16-*.bin")) == before_bins
        with pytest.raises(RuntimeError, match="not materialized"):
            rank1_table.export_metadata()
        with pytest.raises(RuntimeError, match="not materialized"):
            rank1_table.resident_catalog()
    finally:
        rank1_table.close()
    assert box3.closed is True


def test_ple_contract_embedding_tables_and_weights_dataclass():
    # PLEWeights allows embedding=None when offloaded while preserving projection and norm.
    proj = torch.zeros((64, 32), dtype=torch.bfloat16)
    norm = torch.ones((16,), dtype=torch.bfloat16)
    ple = PLEWeights(embedding=None, projection=proj, norm=norm)
    assert ple.embedding is None
    assert ple.projection is proj
    assert ple.norm is norm

    # Contract preparation attaches embedding_tables=(0,) only to token-consuming graphs.
    config = ModelConfig.from_dict(_e2b_raw())
    pool = ContinuationPool.for_model(config, 4, 4, "cpu")
    inputs = BatchInputs.allocate(128, 8, "cpu", capacity=2)
    buffers = dict(
        inputs.buffers(),
        state_pool=pool.backing,
        request_pending_token=torch.zeros(2, dtype=torch.int64),
        page_tables=inputs.page_tables,
    )
    signatures = {
        "prefill128": GraphSignature("prefill", 1, 128, ()),
        "terminal_prefill128": GraphSignature("terminal_prefill", 1, 128, ()),
        "decode2": GraphSignature("decode", 2, 1, ()),
        "speculative2x4": GraphSignature("speculative", 2, 4, (), speculation_enabled=True),
        "resume2": GraphSignature("resume", 2, 1, ()),
        "init2": GraphSignature("init", 2, 1, ()),
        "restore2": GraphSignature("restore", 2, 1, ()),
        "snapshot2": GraphSignature("snapshot", 2, 1, ()),
    }

    contract_off = prepare_contract(signatures, buffers, pool, vocabulary=config.vocabulary, mtp=True)
    for graph in contract_off["graphs"]:
        assert graph["embedding_tables"] == []

    contract_on = prepare_contract(
        signatures,
        buffers,
        pool,
        vocabulary=config.vocabulary,
        mtp=True,
        embedding_tables=(0,),
    )
    by_name = {g["graph"]: g["embedding_tables"] for g in contract_on["graphs"]}
    assert by_name["prefill128"] == [0]
    assert by_name["terminal_prefill128"] == [0]
    assert by_name["decode2"] == [0]
    assert by_name["speculative2x4"] == [0]
    assert by_name["resume2"] == []
    assert by_name["init2"] == []
    assert by_name["restore2"] == []
    assert by_name["snapshot2"] == []


def test_decoder_offloaded_ple_masks_inactive_and_audio_rows_and_overlaps_projection():
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder

    hidden_dim = 4
    ple_dim = 2
    events: list[str] = []
    published: list[torch.Tensor] = []

    class _RecorderReader:
        def publish(self, ple_ids: torch.Tensor) -> None:
            events.append("publish")
            published.append(ple_ids.clone())

        def wait_and_read(self, source: torch.Tensor) -> torch.Tensor:
            events.append("wait_and_read")
            assert source.shape == (6, 1, ple_dim)
            out = torch.zeros((6, ple_dim), dtype=torch.bfloat16)
            out[0] = torch.tensor([2.0, 4.0], dtype=torch.bfloat16)
            out[1] = torch.tensor([6.0, 8.0], dtype=torch.bfloat16)
            out[2] = torch.tensor([10.0, 12.0], dtype=torch.bfloat16)
            return out

    captured_ple_layers: list[torch.Tensor] = []

    class _CaptureLayer:
        is_sliding = True

        def __call__(self, hidden, cos, sin, ple_layer, **_kw):
            captured_ple_layers.append(ple_layer.clone())
            return hidden

    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.mode = "prefill"
    decoder.audio_state = None
    decoder.config = SimpleNamespace(
        text={"pad_token_id": 5},
        ple_vocabulary=100,
        num_layers=1,
        ple_dim=ple_dim,
    )
    decoder.sliding_inv_freq = decoder.full_inv_freq = torch.ones(1)
    decoder.embedding = lambda *, token_ids, num_rows: torch.ones((token_ids.numel(), hidden_dim), dtype=torch.bfloat16)
    decoder.embed_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_embedding = None
    decoder.ple_reader = _RecorderReader()
    decoder.ple_pad_token_id = 5

    def _proj(hidden):
        events.append("ple_model_proj")
        return torch.zeros((hidden.shape[0], ple_dim), dtype=torch.bfloat16)

    decoder.ple_model_proj = _proj
    decoder.ple_embed_scale = torch.tensor(0.5, dtype=torch.bfloat16)
    decoder.ple_input_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_combine_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.weights = SimpleNamespace(
        norm=torch.ones(hidden_dim, dtype=torch.bfloat16),
        ple=SimpleNamespace(norm=torch.ones(ple_dim, dtype=torch.bfloat16)),
    )
    decoder.layers = [_CaptureLayer()]
    decoder.eps = 1e-6
    decoder.softcap = None
    decoder.scoring = None
    decoder.sample = True
    decoder.head = lambda source: source.clone()

    # Token 0 valid (17), token 1 out-of-range (250 >= ple_vocabulary=100 -> pad=5),
    # token 2 valid (42), rows 3..5 inactive padding (-> -1).
    token_ids = torch.tensor([[17, 250, 42]], dtype=torch.int64)
    m = Metadata.pack(
        torch.tensor([0]),
        torch.tensor([3], dtype=torch.int32),
        torch.tensor([0]),
        torch.zeros((1, 1), dtype=torch.int32),
        token_ids,
        torch.tensor([1], dtype=torch.int32),
        token_capacity=6,
        sample_count=1,
    )
    decoder(m)

    # publish must precede ple_model_proj so host transfer overlaps GPU projection before wait_and_read.
    assert events == ["publish", "ple_model_proj", "wait_and_read"]
    assert len(published) == 1
    assert published[0].dtype == torch.int64
    assert published[0].tolist() == [17, 5, 42, -1, -1, -1]
    assert len(captured_ple_layers) == 1
    expected_row0 = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    assert torch.equal(captured_ple_layers[0][0], expected_row0)
