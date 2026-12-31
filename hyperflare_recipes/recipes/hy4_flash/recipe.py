# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4-flash recipe declaration, serving range, and TP=1 Blackwell memory costs."""

from __future__ import annotations

from dataclasses import dataclass, replace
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
    """Optional bit-exact BF12 + CSR packing for Hy4-flash vocabulary projection."""

    default_group: ClassVar[str | None] = "advanced options"

    lm_head_quantization: str | None = param(
        None,
        flag="--lm-head-quantization",
        choices=("bf12",),
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help="losslessly pack lm_head into bit-exact BF12 + CSR storage on SM120/SM121;"
        " saves ~183 MiB and accelerates decode and speculative vocabulary projection",
        status_label=lambda v: f"lm_head {v}" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.lm_head_quantization == "bf12":
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--lm-head-quantization bf12 requires SM120 or SM121 GPUs")
            root = context.root
            online = None if root is None else getattr(root, "online_mxfp8", None)
            if online is not None and online.enabled and online.effective_scope in ("all", "draft-head"):
                raise UsageError(
                    "--lm-head-quantization bf12 cannot be combined with --online-mxfp8-scope "
                    f"{online.effective_scope!r}; use --online-mxfp8-scope draft or omit --online-mxfp8"
                )


@dataclass(frozen=True)
class Hy4FlashParameters(RecipeParameters):
    """Preparation parameters for Hy4-flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(encoding="csf")
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        enabled=False,
        default_scope="draft-head",
        supported_scopes=("all", "draft", "draft-head"),
        inherit_dflash2_draft_body=False,
    )
    lm_head_quantization: LMHeadQuantizationParameters = LMHeadQuantizationParameters()
    swa_kv_quantization: SwaKvQuantizationParameters = SwaKvQuantizationParameters()
    expert_prefill: ExpertPrefillParameters = ExpertPrefillParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("bf12", "mxfp8"),
        draft_body_methods=("dfly2",),
        default_method="dfly2",
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        body_q = self.draft_quantization.draft_body_quantization
        if body_q == "bf12":
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--draft-body-quantization bf12 requires SM120 or SM121 GPUs")
            if self.online_mxfp8.enabled:
                raise UsageError(
                    "--draft-body-quantization bf12 cannot be combined with --online-mxfp8 "
                    "(which quantizes draft dense projections to MXFP8)"
                )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.lm_head_quantization.lm_head_quantization == "bf12":
            weights_bytes -= _bf12_lm_head_weight_savings()
        if self.swa_kv_quantization.swa_kv_quantization == "mxfp8":
            weights_bytes -= _mxfp8_swa_kv_b_weight_savings()
        return weights_bytes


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
    """Prepare the Hy4-flash TP=1 graph catalog on local GPU 0."""
    from .bootstrap import PreparationConfig, chat_template_asset, prepare_rank

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Hy4-flash recipe requires TP=1 on a single host")

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=(0,),
        minimum_pages=plan.minimum_pages,
    )
    config = replace(config, chat_template=chat_template_asset(Path(snapshot).resolve()))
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
        Checkpoint(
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
        ),
    ),
    context=1048576,
    page_tokens=256,
    parameters=Hy4FlashParameters(
        max_concurrency=8,
        max_concurrency_limit=16,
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
        }
    ),
)
