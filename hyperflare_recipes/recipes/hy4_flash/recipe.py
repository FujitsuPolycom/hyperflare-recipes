# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4-flash recipe declaration, serving range, and TP=1 Blackwell memory costs."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
)

# 12 sparse indexed layers x (256 * 656 B GLM_NSA latent + 64 * 132 B C4 index) per 256-token page.
_PAGE_BYTES = 12 * (256 * 656 + 64 * 132)  # 2,116,608 B (2.02 MiB)
# Continuation row bytes (aligned via pool.continuation_layout): 30 SWA-512 BF16 rings
# (30 * 512 * 576 * 2 B = 17,694,720 B) + 12 sparse partial pages (2,116,608 B) +
# C4 pending keys/positions + last_hidden/consumed/rotary_offset/engram_history; DFly2
# adds [5, 2048] int32 logical target indices (40,960 B).
_PLAIN_STATE_ROW_BYTES = 19_830_528
_DFLY_STATE_ROW_BYTES = 19_871_488
# Captured CUDA graph pool, SigLIP2 vision weights (~933 MiB), and 16,384 x 3,072 BF16 feature slot.
_GRAPH_BYTES = 3 << 30
_VISION_BYTES = 933 << 20
_VISION_SLOT_BYTES = 16384 * 3072 * 2
# BF16 embed_tokens table: 120,832 x 3,072 x 2 B = 742,391,808 B (~708 MiB).
_EMBED_BYTES = 120832 * 3072 * 2


def _bf12_lm_head_weight_savings(rows: int = 120832, hidden_size: int = 3072) -> int:
    """Estimated resident VRAM saved by packing BF16 lm_head into bit-exact BF12 + CSR."""
    bf16_bytes = rows * hidden_size * 2
    bf12_bytes = (rows * hidden_size * 3) // 2 + (rows + 1) * 4 + (2 << 20)
    return max(0, bf16_bytes - bf12_bytes)


def _mxfp8_swa_kv_b_weight_savings(layers: int = 30, rows: int = 64 * (192 + 256), cols: int = 512) -> int:
    """Estimated resident VRAM saved by packing 30 SWA kv_b projections into MXFP8 (with row + MMA scales)."""
    bf16_bytes = rows * cols * 2
    mxfp8_bytes = rows * cols + 2 * (rows * (cols // 32))
    return max(0, layers * (bf16_bytes - mxfp8_bytes))


def _mxfp8_linear_savings(bf16_bytes: int) -> int:
    """Resident VRAM saved by converting BF16 linear weights (2 B/elem) to MXFP8 (1 + 1/32 B/elem)."""
    if bf16_bytes <= 0:
        return 0
    return (bf16_bytes * 31) // 64


def _bf12_linear_savings(bf16_bytes: int) -> int:
    """Resident VRAM saved by packing BF16 linear weights into bit-exact BF12 + CSR (~24% reduction)."""
    if bf16_bytes <= 0:
        return 0
    return (bf16_bytes * 24) // 100


@dataclass(frozen=True)
class Hy4FlashCheckpoint(Checkpoint):
    """Hy4-flash checkpoint metadata tracking GPU dense BF16 bytes separately from host Engram tables."""

    bf16_target_dense_bytes: int = 0
    bf16_draft_dense_bytes: int = 0


def _bytes_per_element(algo: str | None) -> float:
    if algo == "NVFP4" or algo == "W4A16_NVFP4":
        return 0.5 + 1.0 / 16.0
    if algo == "MXFP8":
        return 1.0 + 1.0 / 32.0
    if algo == "MXFP4":
        return 0.5 + 1.0 / 32.0
    if algo in ("FP8", "FP8_PB_WO"):
        return 1.0
    return 2.0


def _estimate_checkpoint_gpu_bytes(raw: dict) -> tuple[int, int, int, int, int]:
    """Compute GPU weight footprint directly from Hy4-flash config and quantization metadata.

    Returns ``(device_bytes, csf_device_bytes, draft_bytes, bf16_target_dense_bytes, bf16_draft_dense_bytes)``.
    Host-backed Engram embedding tables are excluded because they never reside on the GPU.
    """
    from .config import (
        HC_MULT,
        HIDDEN_SIZE,
        KV_LORA_RANK,
        Q_LORA_RANK,
        QK_NOPE_HEAD_DIM,
        QK_ROPE_HEAD_DIM,
        SPARSE_HEADS,
        SWA_HEADS,
        V_HEAD_DIM,
        VOCABULARY,
        resolve_hy4_quantization,
    )

    quant_map = resolve_hy4_quantization(raw) or {}
    text = raw.get("text_config", raw)
    num_layers = int(text.get("num_hidden_layers", 42))
    layer_types = text.get("layer_types") or ()
    mlp_types = text.get("mlp_layer_types")
    engram_layers = {int(x) - 1 for x in (text.get("engram_layer_ids") or ())}
    n_experts = int(text.get("n_routed_experts", 512))
    lat_dim = int(text.get("routed_expert_hidden_size", 1536))
    moe_inter = int(text.get("moe_intermediate_size", 1536))
    dense_inter = int(text.get("intermediate_size", 13824))

    def _algo(prefix: str) -> str | None:
        entry = quant_map.get(prefix)
        return entry.get("quant_algo") if isinstance(entry, dict) else None

    target_bytes = 0.0
    bf16_target_dense = 0
    routed_nvfp4_layers = 0

    # Embeddings, lm_head, and small scalar/norm/router/indexer/HC weights (~0.27 GB).
    target_bytes += VOCABULARY * HIDDEN_SIZE * _bytes_per_element(_algo("model.embed_tokens"))
    target_bytes += VOCABULARY * HIDDEN_SIZE * _bytes_per_element(_algo("lm_head"))
    target_bytes += 270_000_000

    for i in range(num_layers):
        p = f"model.layers.{i}"
        is_idx = i < len(layer_types) and layer_types[i] in ("indexed_attention", "deepseek_sparse_attention")
        heads = SPARSE_HEADS if is_idx else SWA_HEADS
        q_dim = heads * (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
        v_dim = heads * V_HEAD_DIM
        kv_b_rows = heads * (QK_NOPE_HEAD_DIM + V_HEAD_DIM)

        # kv_b_proj is governed by --swa-kv-quantization rather than --online-mxfp8.
        target_bytes += kv_b_rows * KV_LORA_RANK * _bytes_per_element(_algo(f"{p}.self_attn.kv_b_proj"))

        opt_linears = [
            (f"{p}.self_attn.q_a_proj", Q_LORA_RANK, HIDDEN_SIZE),
            (f"{p}.self_attn.kv_a_proj_with_mqa", KV_LORA_RANK + QK_ROPE_HEAD_DIM, HIDDEN_SIZE),
            (f"{p}.self_attn.q_b_proj", q_dim, Q_LORA_RANK),
            (f"{p}.self_attn.linear_gate", v_dim, HIDDEN_SIZE),
            (f"{p}.self_attn.o_proj", HIDDEN_SIZE, v_dim),
        ]
        is_sparse_mlp = (i > 0) if mlp_types is None else (i < len(mlp_types) and mlp_types[i] == "sparse")
        if not is_sparse_mlp:
            opt_linears.extend(
                [
                    (f"{p}.mlp.gate_proj", dense_inter, HIDDEN_SIZE),
                    (f"{p}.mlp.up_proj", dense_inter, HIDDEN_SIZE),
                    (f"{p}.mlp.down_proj", HIDDEN_SIZE, dense_inter),
                ]
            )
        else:
            opt_linears.extend(
                [
                    (f"{p}.mlp.routed_expert_down_proj", lat_dim, HIDDEN_SIZE),
                    (f"{p}.mlp.routed_expert_up_proj", HIDDEN_SIZE, lat_dim),
                    (f"{p}.mlp.shared_experts.gate_proj", moe_inter, HIDDEN_SIZE),
                    (f"{p}.mlp.shared_experts.up_proj", moe_inter, HIDDEN_SIZE),
                    (f"{p}.mlp.shared_experts.down_proj", HIDDEN_SIZE, moe_inter),
                ]
            )
            exp_algo = _algo(f"{p}.mlp.experts.up_proj")
            target_bytes += 3 * n_experts * moe_inter * lat_dim * _bytes_per_element(exp_algo)
            if exp_algo in ("NVFP4", "W4A16_NVFP4"):
                routed_nvfp4_layers += 1

        if i in engram_layers:
            for hc in range(HC_MULT):
                opt_linears.append((f"{p}.engram_layer.key_projs.{hc}", HIDDEN_SIZE, 1536))
            opt_linears.append((f"{p}.engram_layer.value_proj", HIDDEN_SIZE, 1536))

        for name, rows, cols in opt_linears:
            algo = _algo(name)
            elems = rows * cols
            target_bytes += elems * _bytes_per_element(algo)
            if algo is None:
                bf16_target_dense += elems * 2

    # Draft DFly2 / DFly2.1 GPU weights.
    draft_bytes_f = 0.0
    bf16_draft_dense = 0
    dfly_layers = raw.get("dfly_num_hidden_layers")
    if isinstance(dfly_layers, int) and dfly_layers > 0:
        dfly_inter = int(raw.get("dfly_intermediate_size") or 9216)
        q_dim = SPARSE_HEADS * (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
        v_dim = SPARSE_HEADS * V_HEAD_DIM
        kv_b_rows = SPARSE_HEADS * (QK_NOPE_HEAD_DIM + V_HEAD_DIM)
        draft_opt: list[tuple[str, int, int]] = [
            ("model.dfly_layers.mtp_fusion.eh_proj", HIDDEN_SIZE, 2 * HIDDEN_SIZE),
        ]
        for i in range(dfly_layers):
            dp = f"model.dfly_layers.{i}"
            draft_bytes_f += kv_b_rows * KV_LORA_RANK * _bytes_per_element(_algo(f"{dp}.self_attn.kv_b_proj"))
            draft_opt.extend(
                [
                    (f"{dp}.self_attn.q_a_proj", Q_LORA_RANK, HIDDEN_SIZE),
                    (f"{dp}.self_attn.kv_a_proj_with_mqa", KV_LORA_RANK + QK_ROPE_HEAD_DIM, HIDDEN_SIZE),
                    (f"{dp}.self_attn.q_b_proj", q_dim, Q_LORA_RANK),
                    (f"{dp}.self_attn.linear_gate", v_dim, HIDDEN_SIZE),
                    (f"{dp}.self_attn.o_proj", HIDDEN_SIZE, v_dim),
                    (f"{dp}.mlp.gate_proj", dfly_inter, HIDDEN_SIZE),
                    (f"{dp}.mlp.up_proj", dfly_inter, HIDDEN_SIZE),
                    (f"{dp}.mlp.down_proj", HIDDEN_SIZE, dfly_inter),
                ]
            )
        if raw.get("dfly_enable_logit_correction", False):
            lc_inter = int(raw.get("dfly_logit_correction_intermediate_size") or HIDDEN_SIZE)
            lc_rank = int(raw.get("dfly_logit_correction_rank") or 128)
            draft_opt.extend(
                [
                    ("model.dfly_layers.logit_correction.gate_proj", lc_inter, 2 * HIDDEN_SIZE),
                    ("model.dfly_layers.logit_correction.up_proj", lc_inter, 2 * HIDDEN_SIZE),
                    ("model.dfly_layers.logit_correction.down_proj", lc_rank, lc_inter),
                    ("model.dfly_layers.logit_correction.out_proj", VOCABULARY, lc_rank),
                ]
            )
        elif raw.get("dfly_enable_hidden_correction", True):
            hc_inter = int(raw.get("dfly_hidden_correction_intermediate_size") or HIDDEN_SIZE)
            draft_opt.extend(
                [
                    ("model.dfly_layers.hidden_correction.gate_proj", hc_inter, 2 * HIDDEN_SIZE),
                    ("model.dfly_layers.hidden_correction.up_proj", hc_inter, 2 * HIDDEN_SIZE),
                    ("model.dfly_layers.hidden_correction.down_proj", HIDDEN_SIZE, hc_inter),
                ]
            )
        for name, rows, cols in draft_opt:
            algo = _algo(name)
            elems = rows * cols
            draft_bytes_f += elems * _bytes_per_element(algo)
            if algo is None:
                bf16_draft_dense += elems * 2

    # Vision weights are accounted separately via RankCosts.vision_bytes when vision is enabled.
    device_bytes = int(round(target_bytes + draft_bytes_f))
    csf_savings = int(round(5_340_000_000 * (routed_nvfp4_layers / 41.0))) if routed_nvfp4_layers else 0
    csf_device_bytes = max(0, device_bytes - csf_savings)
    draft_bytes = int(round(draft_bytes_f)) if draft_bytes_f > 0 else 0
    return device_bytes, csf_device_bytes, draft_bytes, bf16_target_dense, bf16_draft_dense


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Derive accurate GPU weight placement for custom Hy4-flash checkpoints without scaling by Engram size."""
    config_path = Path(metadata) / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if raw.get("model_type") != "hy_v4_flash":
        return None
    device_bytes, csf_device_bytes, draft_bytes, bf16_target_dense, bf16_draft_dense = (
        _estimate_checkpoint_gpu_bytes(raw)
    )
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=draft_bytes,
        scale_compressed_device_bytes={"csf": csf_device_bytes} if csf_device_bytes < device_bytes else {},
    )
    return Hy4FlashCheckpoint(
        **base_fields,
        bf16_target_dense_bytes=bf16_target_dense,
        bf16_draft_dense_bytes=bf16_draft_dense,
    )


@dataclass(frozen=True)
class SwaKvQuantizationParameters(ParameterGroup):
    """Optional online MXFP8 quantization for sliding-window kv_b projections."""

    default_group: ClassVar[str | None] = "advanced options"

    swa_kv_quantization: str | None = param(
        None,
        flag="--swa-kv-quantization",
        choices=("mxfp8",),
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help="quantize the 30 BF16 sliding-window kv_b projections to MXFP8 on SM120/SM121;"
        " saves ~413 MiB of resident VRAM and accelerates unabsorbed SWA prefill with W8A8",
        status_label=lambda v: f"swa kv_b {v}" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.swa_kv_quantization == "mxfp8":
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--swa-kv-quantization mxfp8 requires SM120 or SM121 GPUs")


@dataclass(frozen=True)
class ExpertPrefillParameters(ParameterGroup):
    """Calibrated NVFP4 activation term count for SM120/SM121 routed-expert prefill."""

    default_group: ClassVar[str | None] = "advanced options"

    expert_prefill_terms: int = param(
        2,
        flag="--expert-prefill-terms",
        value_type=int,
        choices=(1, 2),
        scope=ParameterScope.DEPLOYMENT,
        default_label="2",
        help="NVFP4 activation planes for routed LatentMoE prefill on SM120/SM121 (decode stays W4A16):"
        " 2 = two-term value+residual (near-lossless), 1 = single-term NVFP4 (fastest prefill)",
        status_label=lambda v: f"moe prefill a4x{v}" if v in (1, 2) else None,
    )


@dataclass(frozen=True)
class LMHeadQuantizationParameters(ParameterGroup):
    """Optional bit-exact BF12 + CSR or MXFP8 packing for Hy4-flash vocabulary projection."""

    default_group: ClassVar[str | None] = "advanced options"

    lm_head_quantization: str | None = param(
        None,
        flag="--lm-head-quantization",
        choices=("bf12", "mxfp8"),
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help="pack lm_head into bit-exact BF12 + CSR or MXFP8 storage on SM120/SM121;"
        " saves ~183 MiB (bf12) or ~358 MiB (mxfp8) and accelerates decode/verify vocabulary projection",
        status_label=lambda v: f"lm_head {v}" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.lm_head_quantization in ("bf12", "mxfp8"):
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError(f"--lm-head-quantization {self.lm_head_quantization} requires SM120 or SM121 GPUs")
            root = context.root
            online = None if root is None else getattr(root, "online_mxfp8", None)
            if (
                self.lm_head_quantization == "bf12"
                and online is not None
                and online.enabled
                and online.effective_scope in ("all", "draft-head")
            ):
                raise UsageError(
                    "--lm-head-quantization bf12 cannot be combined with --online-mxfp8-scope "
                    f"{online.effective_scope!r}; use --online-mxfp8-scope target-dense/draft or omit --online-mxfp8"
                )


@dataclass(frozen=True)
class EngramQuantizationParameters(ParameterGroup):
    """Optional online quantization format when preparing checkpoints with BF16 Engram tables."""

    default_group: ClassVar[str | None] = "advanced options"

    engram_quantization: str | None = param(
        None,
        flag="--engram-quantization",
        choices=("nvfp4", "fp8"),
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision (nvfp4 for BF16 tables)",
        help="target encoding when stream-quantizing BF16 host Engram tables during preparation"
        " ('nvfp4' = 33.2 GiB NVFP4_E4M3_GLOBAL, 'fp8' = 61.1 GiB FP8_E4M3_E8M0);"
        " pre-quantized checkpoints preserve checkpoint precision",
        status_label=lambda v: f"engram {v}" if v else None,
    )


@dataclass(frozen=True)
class Hy4FlashParameters(RecipeParameters):
    """Preparation parameters for Hy4-flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(encoding="csf")
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        enabled=False,
        default_scope="target-dense",
        supported_scopes=("all", "target-dense", "draft", "draft-head"),
        inherit_dflash2_draft_body=False,
    )
    lm_head_quantization: LMHeadQuantizationParameters = LMHeadQuantizationParameters()
    swa_kv_quantization: SwaKvQuantizationParameters = SwaKvQuantizationParameters()
    engram_quantization: EngramQuantizationParameters = EngramQuantizationParameters()
    expert_prefill: ExpertPrefillParameters = ExpertPrefillParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("bf12", "mxfp8", "nvfp4"),
        draft_body_methods=("dfly2",),
        default_method="dfly2",
    )
    host_embedding: bool = param(
        False,
        flag="--host-embedding",
        group="capacity and compression",
        scope=ParameterScope.DEPLOYMENT,
        manifest_key="host_embedding",
        dict_key="host_embedding",
        default_label="device",
        help="place BF16 embed_tokens in device-visible mapped host memory to save ~708 MiB of resident VRAM",
        status_label=lambda v: "host embedding" if v else None,
    )
    minimal_tp2: bool = param(
        False,
        flag="--minimal-tp2",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        manifest_key="minimal_tp2",
        dict_key="minimal_tp2",
        default_label="full TP2 sharding",
        help="at TP=2, shard only routed experts and lm_head (replicated attention/shared MLP, 41 latent AllReduces)"
        " instead of Full-TP2 (sharded attention, Layer-0 MLP, and algebraic 84-AR MoE+shared fusion)",
        status_label=lambda v: "minimal TP2" if v else None,
    )
    shard_draft: bool = param(
        False,
        flag="--shard-draft",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        manifest_key="shard_draft",
        dict_key="shard_draft",
        default_label="replicated draft body",
        help="at TP=2, shard DFly2.1 5-layer attention/MLP and lc_out_proj across both ranks",
        status_label=lambda v: "sharded draft" if v else None,
    )
    shard_engram: bool = param(
        False,
        flag="--shard-engram",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        manifest_key="shard_engram",
        dict_key="shard_engram",
        default_label="replicated Engram",
        help="at TP=2, shard 16 Engram heads (8 heads/rank, 16.6 GiB/Spark) and column-shard kv_proj",
        status_label=lambda v: "sharded engram (8h/rank)" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        body_q = self.draft_quantization.draft_body_quantization
        if body_q in ("bf12", "nvfp4"):
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError(f"--draft-body-quantization {body_q} requires SM120 or SM121 GPUs")
            if body_q == "bf12" and self.online_mxfp8.enabled and self.online_mxfp8.effective_scope != "target-dense":
                raise UsageError(
                    "--draft-body-quantization bf12 cannot be combined with --online-mxfp8-scope "
                    f"{self.online_mxfp8.effective_scope!r} (use --online-mxfp8-scope target-dense or omit --online-mxfp8)"
                )
        if context.world_size is not None and context.world_size < 2:
            if self.minimal_tp2:
                raise UsageError("--minimal-tp2 requires TP=2")
            if self.shard_draft:
                raise UsageError("--shard-draft requires TP=2")
            if self.shard_engram:
                raise UsageError("--shard-engram requires TP=2")
        if self.shard_draft and self.speculation is None:
            raise UsageError("--shard-draft requires enabled DFly2 speculation")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        ckpt = context.checkpoint
        bf16_target = int(getattr(ckpt, "bf16_target_dense_bytes", 0) or 0)
        bf16_draft = int(getattr(ckpt, "bf16_draft_dense_bytes", 0) or 0)
        if self.online_mxfp8.enabled:
            scope = self.online_mxfp8.effective_scope
            if scope in ("all", "target-dense"):
                weights_bytes -= _mxfp8_linear_savings(bf16_target)
            if scope in ("all", "draft", "draft-head") and self.speculation is not None:
                weights_bytes -= _mxfp8_linear_savings(bf16_draft)
            if scope in ("all", "draft-head"):
                weights_bytes -= _mxfp8_linear_savings(120832 * 3072 * 2)
        body_q = self.draft_quantization.draft_body_quantization
        if body_q == "mxfp8" and self.speculation is not None and not (
            self.online_mxfp8.enabled and self.online_mxfp8.effective_scope in ("all", "draft", "draft-head")
        ):
            weights_bytes -= _mxfp8_linear_savings(bf16_draft)
        elif body_q == "bf12" and self.speculation is not None:
            weights_bytes -= _bf12_linear_savings(bf16_draft)
        elif body_q == "nvfp4" and self.speculation is not None:
            weights_bytes -= (bf16_draft * 23) // 32
        if self.lm_head_quantization.lm_head_quantization == "bf12":
            weights_bytes -= _bf12_lm_head_weight_savings()
        elif self.lm_head_quantization.lm_head_quantization == "mxfp8" and not (
            self.online_mxfp8.enabled and self.online_mxfp8.effective_scope in ("all", "draft-head")
        ):
            weights_bytes -= _mxfp8_linear_savings(120832 * 3072 * 2)
        if self.swa_kv_quantization.swa_kv_quantization == "mxfp8":
            weights_bytes -= _mxfp8_swa_kv_b_weight_savings()
        if self.host_embedding:
            weights_bytes -= _EMBED_BYTES
        return max(0, weights_bytes)

    def capacity_relief_options(self, attempt, context: ParameterContext) -> list[str]:
        options = super().capacity_relief_options(attempt, context)
        if not self.host_embedding and attempt(replace(self, host_embedding=True)) is not None:
            options.append("--host-embedding")
        return options


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare the Hy4-flash TP=1 or TP=2 graph catalog on single-host GPUs or multi-host Sparks."""
    from .bootstrap import PreparationConfig, chat_template_asset, prepare_rank

    if plan.world_size not in (1, 2):
        raise ValueError("Hy4-flash recipe supports TP=1 or TP=2")

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
    )
    config = replace(config, chat_template=chat_template_asset(Path(snapshot).resolve()))
    if plan.world_size > 1:
        from ignition.preparation.rank_group import prepare_group

        return prepare_group(
            snapshot,
            config,
            prepare_rank,
            progress=progress,
            core_storage=core_storage,
            ranks=ranks,
            checkpoint=plan.checkpoint,
        )
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="hy4_flash",
    served_model_name="Hy4-Flash",
    prepare=prepare,
    usage=usage,
    # Sampling defaults from Tencent Hy4-flash model card quickstart
    # (https://huggingface.co/tencent/Hy4-flash#quickstart: temperature=0.9, top_p=1.0).
    sampling_defaults=SamplingDefaults(temperature=0.9, top_p=1.0, top_k=-1),
    checkpoints=(
        Hy4FlashCheckpoint(
            alias="hy4-flash-nvfp4",
            repository="timbuksu/Hy4-flash-NVFP4-FLARE-src",
            revision="f3c5387d03d13b54d5eb1aa9efc09af0da60b0d5",
            architecture="HYV4FlashForConditionalGeneration",
            stored_bytes=131_277_825_766,
            # compact-1m checkpoint holds 89.07 GiB GPU weights before CSF and 33.19 GiB host NVFP4 Engram tables;
            # 84.1 GiB loaded weights measured under CSF + --online-mxfp8-scope draft-head.
            # Exact per-mode SM120 peak measurement is tracked in docs/TODO.txt.
            device_bytes=95_640_000_000,
            draft_bytes=1_950_000_000,
            scale_compressed_device_bytes={"csf": 90_300_000_000},
            bf16_target_dense_bytes=1_790_640_128,
            bf16_draft_dense_bytes=1_650_000_000,
        ),
    ),
    inspect_replacement=_inspect_replacement,
    context=1048576,
    page_tokens=256,
    parameters=Hy4FlashParameters(
        max_concurrency=8,
        max_concurrency_limit=32,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=48),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    ranks=MappingProxyType(
        {
            1: RankCosts(
                _DFLY_STATE_ROW_BYTES,
                _PAGE_BYTES,
                _GRAPH_BYTES,
                vision_bytes=_VISION_BYTES,
                vision_slot_bytes=_VISION_SLOT_BYTES,
            ),
            # TP=2 shards routed experts, lm_head, and (under Full-TP2) attention/shared/dense MLP;
            # MLA latent KV cache and continuation state remain replicated per rank.
            2: RankCosts(
                _DFLY_STATE_ROW_BYTES,
                _PAGE_BYTES,
                _GRAPH_BYTES,
                vision_bytes=_VISION_BYTES,
                vision_slot_bytes=_VISION_SLOT_BYTES,
            ),
        }
    ),
    plain_ranks=MappingProxyType(
        {
            1: RankCosts(
                _PLAIN_STATE_ROW_BYTES,
                _PAGE_BYTES,
                _GRAPH_BYTES,
                vision_bytes=_VISION_BYTES,
                vision_slot_bytes=_VISION_SLOT_BYTES,
            ),
            2: RankCosts(
                _PLAIN_STATE_ROW_BYTES,
                _PAGE_BYTES,
                _GRAPH_BYTES,
                vision_bytes=_VISION_BYTES,
                vision_slot_bytes=_VISION_SLOT_BYTES,
            ),
        }
    ),
)
