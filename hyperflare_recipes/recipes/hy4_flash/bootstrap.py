# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare Hy4-flash text, Engram, DFly2, and SigLIP2 vision graphs on a single Blackwell GPU."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import torch

from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.grammar_delivery import (
    attach_recipe_grammar_delivery,
    grammar_delivery_enabled,
)
from hyperflare_recipes.components.image_specs import HY4_FLASH_IMAGE_SPEC
from hyperflare_recipes.components.paged_batch import Metadata, RotaryBatchInputs, prepare_batch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from hyperflare_recipes.components.speculation import SpeculativeRngState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs
from ignition.preparation.bootstrap import BasePreparationConfig, validate_host_topology
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import annotated_template_asset, prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import ENGRAM_HEADS, HIDDEN_SIZE, ModelConfig, SPARSE_HEADS, SWA_HEADS, VOCABULARY
from .contract import FEATURES, PATCH_CAPACITIES, prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .dfly import PreparedDFlySpeculativeRound
from .engram import Tables, resolve_engram_table_sources
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from .recipe import Hy4FlashParameters, RECIPE
from .vision import PreparedVision, VisionInputs, VisionScratch
from .vision_state import PreparedVisionGeneration, VisionState
from .weights import ModelWeights

ASSETS = Path(__file__).with_name("assets")
_COMPILED_KINDS = ("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision")


_DEFAULT_REASONING_EFFORT_BLOCK = (
    "{%- if not reasoning_effort is defined %}\n"
    "    {%- set reasoning_effort = 'high' %}\n"
)
_ENABLE_THINKING_REASONING_EFFORT_BLOCK = (
    "{%- if not reasoning_effort is defined %}\n"
    "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
    "        {%- set reasoning_effort = 'no_think' %}\n"
    "    {%- else %}\n"
    "        {%- set reasoning_effort = 'high' %}\n"
    "    {%- endif %}\n"
)


def patch_chat_template_enable_thinking(text: str) -> str:
    """Honor Flare's ``enable_thinking=false`` signal (from ``reasoning_effort='none'`` and disabled thinking)."""
    if text.count(_DEFAULT_REASONING_EFFORT_BLOCK) != 1:
        raise ValueError("Hy4-flash chat template must contain one default reasoning_effort block")
    return text.replace(_DEFAULT_REASONING_EFFORT_BLOCK, _ENABLE_THINKING_REASONING_EFFORT_BLOCK, 1)


def chat_template_asset(snapshot: Path) -> dict:
    """Annotate the bundled Hy4-flash chat template with message-boundary marks and enable_thinking=false handling."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    annotated = annotated_template_asset(source, ASSETS / "chat_template.patch.json")
    patched = patch_chat_template_enable_thinking(annotated["text"])
    return {
        "text": patched,
        "sha256": hashlib.sha256(patched.encode("utf-8")).hexdigest(),
    }


class _NoOpDraftContext:
    """Satisfies PreparedGeneration's required context_factory when weights.draft is present.

    PreparedGeneration (hyperflare_recipes/components/paged_generation.py) requires a
    context_factory whenever sampling with weights.draft is enabled; Hy4-flash saves
    DFly2 target logical indices directly inside PreparedDecoder rather than through a
    separate draft-context object.
    """

    def __init__(self, *args, **kwargs):
        pass

    def functional(self):
        return self

    def __call__(self, *args, **kwargs):
        return None


def _collect_disposable_storage(
    *,
    arena_tensor,
    scale_scratch,
    engram_buffers,
    vision_arena,
    forwards: dict,
) -> list:
    """Collect post-capture disposable buffers that export may zero-fill."""
    disposable: list = [
        buf for buf in (arena_tensor, scale_scratch, engram_buffers, vision_arena) if buf is not None
    ]
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if isinstance(forward, PreparedGeneration):
            disposable.append(forward.completion.scratch_tensors)
    return disposable


def _default_parameters() -> Hy4FlashParameters:
    return RECIPE.parameters


def hy4_adaptive_speculative_widths(draft_tokens: int) -> tuple[int, ...]:
    """GB10-Pareto verification width ladder covering chat (W=3..4) and coding (W=6..8).

    For ``draft_tokens == 7`` (DFly2.1), emits ``(1, 2, 3, 4, 5, 6, 8)`` so diverse chat hits
    the W=3..4 Pareto peak without odd-width padding while high-acceptance coding expands to W=6..8.
    """
    if type(draft_tokens) is not int or draft_tokens < 0:
        raise ValueError("draft tokens must be a non-negative integer")
    if draft_tokens == 0:
        return (1,)
    max_width = draft_tokens + 1
    widths = {1, max_width}
    for w in (2, 3, 4, 5, 6, 8):
        if w < max_width:
            widths.add(w)
    return tuple(sorted(widths))


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Hy4FlashParameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    context: int = 1048576
    minimum_pages: int = 8
    kv_pages: int | None = None
    chat_template: dict | None = None

    @property
    def dfly(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_widths(self) -> tuple[int, ...]:
        if self.parameters.speculation is None:
            return (1,)
        spec = self.parameters.speculation
        if spec.fixed_width is not None:
            return super().speculative_widths
        return hy4_adaptive_speculative_widths(spec.draft_tokens)

    @property
    def minimal_tp2(self) -> bool:
        return self.parameters.minimal_tp2

    @property
    def shard_draft(self) -> bool:
        return self.parameters.shard_draft

    @property
    def shard_engram(self) -> bool:
        return self.parameters.shard_engram

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def online_mxfp8_scope(self) -> str:
        return self.parameters.online_mxfp8.effective_scope

    @property
    def lm_head_quantization(self) -> str | None:
        return self.parameters.lm_head_quantization.lm_head_quantization

    @property
    def swa_kv_quantization(self) -> str | None:
        return self.parameters.swa_kv_quantization.swa_kv_quantization

    @property
    def engram_quantization(self) -> str | None:
        return self.parameters.engram_quantization.engram_quantization

    @property
    def expert_prefill_terms(self) -> int:
        return self.parameters.expert_prefill.expert_prefill_terms

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_body_quantization

    @property
    def host_embedding(self) -> bool:
        return self.parameters.host_embedding

    def __post_init__(self):
        if not isinstance(self.parameters, Hy4FlashParameters):
            raise TypeError("Hy4-flash PreparationConfig requires Hy4FlashParameters")
        if self.mtp_only and (
            not self.dfly
            or max(self.speculative_widths, default=1) <= 1
            or self.speculative_fixed_width == 1
        ):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.lm_head_quantization not in (None, "bf12", "mxfp8"):
            raise ValueError("Hy4-flash lm_head quantization must be omitted, 'bf12', or 'mxfp8'")
        if self.swa_kv_quantization not in (None, "mxfp8"):
            raise ValueError("Hy4-flash SWA kv_b quantization must be omitted or 'mxfp8'")
        if self.engram_quantization not in (None, "nvfp4", "fp8"):
            raise ValueError("Hy4-flash Engram quantization must be omitted, 'nvfp4', or 'fp8'")
        if self.expert_prefill_terms not in (1, 2):
            raise ValueError("Hy4-flash expert prefill terms must be 1 or 2")
        if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError("Hy4-flash draft head quantization must be omitted, 'nvfp4', or 'mxfp8'")
        if self.draft_body_quantization not in (None, "bf12", "mxfp8", "nvfp4"):
            raise ValueError("Hy4-flash draft body quantization must be omitted, 'bf12', 'mxfp8', or 'nvfp4'")
        if self.draft_head_quantization is not None and (
            not self.dfly or max(self.speculative_widths, default=1) <= 1
        ):
            raise ValueError("--draft-head-quantization requires enabled learned speculation with positive draft depth")
        if self.draft_body_quantization is not None and (
            not self.dfly or max(self.speculative_widths, default=1) <= 1
        ):
            raise ValueError("--draft-body-quantization requires enabled learned speculation with positive draft depth")
        if self.online_mxfp8_scope not in ("all", "target-dense", "draft", "draft-head"):
            raise ValueError("Hy4-flash online MXFP8 scope must be 'all', 'target-dense', 'draft', or 'draft-head'")
        if self.parameters.online_mxfp8.scope not in (None, "all", "target-dense", "draft", "draft-head"):
            raise ValueError("Hy4-flash online MXFP8 scope must be 'all', 'target-dense', 'draft', or 'draft-head'")
        if self.parameters.online_mxfp8.scope not in (None, "all") and not self.online_mxfp8:
            raise ValueError("--online-mxfp8-scope requires --online-mxfp8")
        if self.lm_head_quantization == "bf12" and self.online_mxfp8 and self.online_mxfp8_scope in ("all", "draft-head"):
            raise ValueError("--lm-head-quantization bf12 conflicts with --online-mxfp8-scope " + self.online_mxfp8_scope)
        if self.draft_body_quantization == "bf12" and self.online_mxfp8 and self.online_mxfp8_scope != "target-dense":
            raise ValueError("--draft-body-quantization bf12 conflicts with --online-mxfp8")
        if len(self.devices) not in (1, 2) or any(type(d) is not int or d < 0 for d in self.devices):
            raise ValueError("Hy4-flash preparation requires one or two CUDA devices (TP=1 or TP=2)")
        if self.hosts is None:
            if len(set(self.devices)) != len(self.devices):
                raise ValueError("Single-host Hy4-flash TP=2 requires two distinct CUDA devices")
        else:
            if len(self.hosts) != len(self.devices):
                raise ValueError("Hy4-flash multi-host hosts tuple must match the number of devices")
            validate_host_topology(self.roce_ring, self.roce_chain, self.hosts)
        if len(self.devices) < 2 and (self.minimal_tp2 or self.shard_draft or self.shard_engram):
            raise ValueError("--minimal-tp2, --shard-draft, and --shard-engram require TP=2")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("Hy4-flash expert scale compression must be None or 'csf'")
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError(f"Hy4-flash context must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS},1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Hy4-flash prefill chunk size must be 64-aligned in [64,context]")
        request_capacity(self.max_active)
        if self.speculative_widths and max(self.speculative_widths) > 8:
            raise ValueError("Hy4-flash DFly2 supports at most seven draft tokens")
        self.speculative_shapes
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed speculative width must belong to the prepared widths")
        if self.minimum_pages <= 0 or self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("page and snapshot budgets must be positive and headroom nonnegative")
        if self.kv_pages is not None and (type(self.kv_pages) is not int or self.kv_pages < self.minimum_pages):
            raise ValueError("kv_pages must cover the minimum page capacity")

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        return (
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if self.dfly
            else ()
        )

    @property
    def decode_tokens(self) -> int:
        return max(self.request_capacity, max((b * w for b, w in self.speculative_shapes), default=0))

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w in self.speculative_shapes), default=1) if self.dfly else 1


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int = 0,
    group=None,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Load, tune, and capture Hy4-flash text, DFly2, and vision graphs on one GPU."""
    world_size = len(config.devices)
    if not 0 <= rank < world_size:
        raise ValueError(f"Hy4-flash rank {rank} is outside the configured {world_size} devices")
    if (world_size > 1) != (group is not None):
        raise ValueError("Hy4-flash tensor parallel preparation requires an established control group")
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, world_size)
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        metadata_path = manifest.metadata_path
        model_config = ModelConfig.load(metadata_path, manifest=manifest)
        template = config.chat_template or chat_template_asset(metadata_path)
        frontend = prepare_frontend(
            metadata_path,
            eos_token_ids=model_config.text["eos_token_id"],
            image_spec=None if config.language_model_only else HY4_FLASH_IMAGE_SPEC,
            preprocessor=metadata_path / "processor_config.json",
        )

    # Resolve (and stream-quantize, if BF16) host Engram tables before loading GPU weights so
    # unified-memory GPUs (such as 128 GiB GB10) retain full free RAM during table streaming.
    token_map_info = Tables.load_token_map(manifest, model_config)
    preloaded_engram = None
    try:
        with phase(progress, "Prepare Engram tables") as stage:
            preloaded_engram = resolve_engram_table_sources(
                manifest,
                model_config,
                compressed_vocab=token_map_info[2],
                seed=int(model_config.text["engram_seed"]),
                device=device,
                engram_quantization=config.engram_quantization,
                staging_dir=config.kernel_cache,
                stage=stage,
            )
            engram_gib = sum(src.nbytes for pair in preloaded_engram[1].values() for src in pair) / (1 << 30)
            enc_label = "/".join(sorted({spec.encoding for spec in preloaded_engram[0]}))
            stage.update(f"{engram_gib:.2f} GiB across {len(preloaded_engram[0])} {enc_label} tables")
        release_unused()
        torch.cuda.empty_cache()
        with transient_storage_context(core_storage):
            weights = ModelWeights.load(
                manifest,
                device,
                shard=shard,
                group=group,
                progress=progress,
                dfly=config.dfly,
                vision=not config.language_model_only,
                expert_scale_compression=config.expert_scale_compression,
                lm_head_quantization=config.lm_head_quantization,
                swa_kv_quantization=config.swa_kv_quantization,
                expert_prefill_terms=config.expert_prefill_terms,
                draft_head_quantization=config.draft_head_quantization,
                draft_body_quantization=config.draft_body_quantization,
                online_mxfp8=config.online_mxfp8,
                online_mxfp8_scope=config.online_mxfp8_scope,
                host_embedding=config.host_embedding,
                host_allocator=core_storage.host_allocate if core_storage is not None else None,
                minimal_tp2=config.minimal_tp2,
                shard_draft=config.shard_draft,
                shard_engram=config.shard_engram,
            )
            from ignition.preparation.host_memory import release_page_cache

            release_page_cache(manifest.shard_paths)
            release_unused()
            torch.cuda.empty_cache()

        if (
            config.dfly
            and weights.config.draft is not None
            and weights.config.draft.logit_correction_num_slots is not None
            and max(config.speculative_widths, default=1) - 1 > weights.config.draft.logit_correction_num_slots
        ):
            raise ValueError(
                f"Prepared draft depth ({max(config.speculative_widths) - 1}) exceeds checkpoint "
                f"dfly_logit_correction_num_slots ({weights.config.draft.logit_correction_num_slots})"
            )

        if progress is not None:
            progress(f"Resident model tensors: {weights.allocated_bytes / (1 << 30):.3f} GiB")

        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        max_tokens = max(config.prefill_chunk_size, config.decode_tokens)
        host_alloc = (
            core_storage.host_allocate
            if core_storage is not None
            else _pinned_host_allocator(device)
        )
        grammar_readiness = grammar_delivery_enabled(shard=shard)
        engram_head_range = (
            shard.partition(ENGRAM_HEADS, alignment=1)
            if (world_size > 1 and config.shard_engram)
            else (0, ENGRAM_HEADS)
        )
        tables = Tables.prepare(
            manifest,
            weights.config,
            tokens=max_tokens,
            device=device,
            sequence=sequence,
            frame=frame,
            host_allocator=host_alloc,
            progress=progress,
            extra_readiness_intervals=int(grammar_readiness),
            engram_quantization=config.engram_quantization,
            staging_dir=config.kernel_cache,
            preloaded_sources=preloaded_engram,
            token_map_info=token_map_info,
            head_range=engram_head_range,
            world_size=world_size,
        )
    except BaseException:
        if preloaded_engram is not None and preloaded_engram[2] is not None:
            preloaded_engram[2].close()
        raise
    coordinator = collective = vocabulary_runtime = draft_vocabulary_runtime = result_runtime = None
    if world_size > 1:
        from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
        from hyperflare_recipes.components.bf12_csr import is_bf12_csr_weight
        from hyperflare_recipes.components.collectives import (
            create_all_gather_runtime,
            create_all_reduce_runtime,
        )

        coordinator = CollectivePreparation(group)
        ipc = None if core_storage is None else core_storage.peer_storage
        uses_full_hidden_ar = (not config.minimal_tp2) or config.shard_draft or config.shard_engram
        reduce_hidden = (
            HIDDEN_SIZE
            if uses_full_hidden_ar
            else int(weights.config.text["routed_expert_hidden_size"])
        )
        fp32_logits = isinstance(weights.head, torch.Tensor) or is_bf12_csr_weight(weights.head)
        if coordinator.spans_hosts:
            # Multi-host Pure Mesh RoCE ABI 16: one unified transport per rank (no --roce-ring so
            # Grace FEAT_WFxT doorbell parking stays active on 2-Spark direct CX7 links).
            v_first, v_last = shard.padded_partition(VOCABULARY, alignment=64)
            local_vocab = v_last - v_first
            gather_bytes = max(config.decode_tokens * local_vocab * (4 if fp32_logits else 2), 1 << 20)
            collective = vocabulary_runtime = draft_vocabulary_runtime = result_runtime = create_roce_runtime(
                group,
                device,
                max_tokens=config.decode_tokens,
                pipe_tokens=max_tokens,
                hidden_size=reduce_hidden,
                gather_bytes=gather_bytes,
                ring=config.roce_ring,
                ring_open=config.roce_chain,
                core_storage=core_storage,
            )
        else:
            collective = create_all_reduce_runtime(
                group,
                device,
                max_tokens=max_tokens,
                hidden_size=reduce_hidden,
                ipc=ipc,
            )
            # FP32 logits travel as two BF16 lanes through the column gather.
            logits_columns = VOCABULARY * 2 if fp32_logits else VOCABULARY
            draft_logits_columns = VOCABULARY
            vocabulary_runtime = create_all_gather_runtime(
                group, device, max_rows=config.decode_tokens, columns=logits_columns, ipc=ipc
            )
            draft_vocabulary_runtime = (
                None
                if draft_logits_columns == logits_columns
                else create_all_gather_runtime(
                    group, device, max_rows=config.decode_tokens, columns=draft_logits_columns, ipc=ipc
                )
            )
    try:
        return _prepare_rank_after_tables(
            snapshot=snapshot,
            metadata_path=metadata_path,
            manifest=manifest,
            template=template,
            frontend=frontend,
            config=config,
            shard=shard,
            device=device,
            group=group,
            coordinator=coordinator,
            collective=collective,
            vocabulary_runtime=vocabulary_runtime,
            draft_vocabulary_runtime=draft_vocabulary_runtime,
            result_runtime=result_runtime,
            weights=weights,
            tables=tables,
            sequence=sequence,
            frame=frame,
            grammar_readiness=grammar_readiness,
            progress=progress,
            core_storage=core_storage,
        )
    except BaseException:
        tables.close()
        raise


def _prepare_rank_after_tables(
    *,
    snapshot: Path,
    metadata_path: Path,
    manifest,
    template: dict,
    frontend: dict,
    config: PreparationConfig,
    shard: TensorParallelShard,
    device: torch.device,
    group,
    coordinator,
    collective,
    vocabulary_runtime,
    draft_vocabulary_runtime,
    result_runtime,
    weights: ModelWeights,
    tables: Tables,
    sequence: torch.Tensor,
    frame: torch.Tensor,
    grammar_readiness: bool,
    progress,
    core_storage,
) -> PreparedModel:
    with phase(progress, "Allocate model state"):
        dfly_active = config.dfly and weights.draft is not None
        layout = continuation_layout(weights.config, dfly=dfly_active)
        snapshots = (
            1
            if core_storage is not None
            else max(1, layout.snapshot_capacity(config.snapshot_budget_bytes))
        )
        slots = config.request_capacity
        blocks = config.context // PAGE_TOKENS
        state_rows = snapshots + slots
        bytes_per_page = page_bytes(weights.config)
        prep_pages = (
            config.kv_pages
            if config.kv_pages is not None
            else (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        )
        total_memory = torch.cuda.mem_get_info(device)[1]
        if group is not None:
            from ignition.preparation.rank_group import minimum_across_ranks

            total_memory = minimum_across_ranks(total_memory, group)
        max_cache_pages = max(prep_pages, total_memory // bytes_per_page)
        pool = ContinuationPool.allocate(
            weights.config,
            state_rows + 1,
            prep_pages,
            device,
            storage=core_storage,
            maximum_pages=max_cache_pages,
            maximum_rows=max(state_rows + 1, total_memory // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
            dfly=dfly_active,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        inputs = RotaryBatchInputs.allocate(config.prefill_chunk_size, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )
        grammar_delivery = attach_recipe_grammar_delivery(
            requests,
            config,
            completion,
            timings=tables.timings if grammar_readiness else None,
            readiness_interval=len(tables.specs) if grammar_readiness else None,
            shard=shard,
        )
        from hyperflare_recipes.components.bf12_csr import is_bf12_csr_weight

        target_logits_dtype = (
            torch.float32
            if (isinstance(weights.head, torch.Tensor) or is_bf12_csr_weight(weights.head))
            else torch.bfloat16
        )
        identity_payload = {
            "config": json.loads((metadata_path / "config.json").read_text()),
            "headers": [s.header_sha256 for s in manifest.shards],
            "world_size": shard.world_size,
            "contract": "hy4_flash.graph-inputs.v1",
            "vision": weights.vision is not None,
            "draft_head_quantization": config.draft_head_quantization,
            "experts_a4_prefill": any(
                getattr(layer.mlp, "experts_a4_prefill", False) for layer in weights.layers
            ),
            "experts_a4_prefill_terms": config.expert_prefill_terms,
            "swa_unabsorbed_prefill": True,
        }
        if shard.world_size > 1:
            identity_payload["tp_mode"] = "minimal" if config.minimal_tp2 else "full"
            if config.shard_draft:
                identity_payload["shard_draft"] = True
            if config.shard_engram:
                identity_payload["shard_engram"] = True
        if config.lm_head_quantization is not None:
            identity_payload["lm_head_quantization"] = config.lm_head_quantization
        if config.swa_kv_quantization is not None:
            identity_payload["swa_kv_quantization"] = config.swa_kv_quantization
        if config.engram_quantization is not None or tables.staged_dir is not None:
            identity_payload["engram_encodings"] = [spec.encoding for spec in tables.specs]
        if config.draft_body_quantization is not None:
            identity_payload["draft_body_quantization"] = config.draft_body_quantization
        if config.host_embedding:
            identity_payload["host_embedding"] = True
        if config.online_mxfp8:
            identity_payload["online_mxfp8"] = True
            if config.online_mxfp8_scope != "all":
                identity_payload["online_mxfp8_scope"] = config.online_mxfp8_scope
            if config.online_mxfp8_scope in ("all", "draft-head"):
                identity_payload["target_head_quantization"] = "mxfp8"
        identity = hashlib.sha256(
            json.dumps(identity_payload, sort_keys=True).encode()
        ).hexdigest()

        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema=f"hy4-flash-tp{shard.world_size}-v1",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples: dict = {}

        full_tp2 = shard.world_size > 1 and not config.minimal_tp2
        local_sparse_heads = SPARSE_HEADS // shard.world_size if full_tp2 else SPARSE_HEADS
        local_swa_heads = SWA_HEADS // shard.world_size if full_tp2 else SWA_HEADS
        dense_inter = int(weights.config.text["intermediate_size"])
        moe_inter = int(weights.config.text["moe_intermediate_size"])
        local_dense_width = (
            shard.partition(dense_inter, alignment=32)[1] - shard.partition(dense_inter, alignment=32)[0]
            if full_tp2
            else dense_inter
        )
        local_shared_dim = (
            shard.partition(moe_inter, alignment=32)[1] - shard.partition(moe_inter, alignment=32)[0]
            if full_tp2
            else moe_inter
        )
        scratch_kwargs = {
            "shard": shard,
            "logits_dtype": target_logits_dtype,
            "sparse_heads": local_sparse_heads,
            "swa_heads": local_swa_heads,
            "dense_width": local_dense_width,
            "shared_dim": local_shared_dim,
            "engram_heads": tables.local_heads,
        }
        max_verify_w = max((w for _, w in config.speculative_shapes), default=1) if dfly_active else 1
        prefill_storage = Scratch.allocate(
            config.prefill_chunk_size,
            1,
            1,
            config.prefill_chunk_size,
            device,
            **scratch_kwargs,
        )
        decode_storage = Scratch.allocate(
            config.decode_tokens,
            slots,
            config.decode_tokens,
            max_verify_w,
            device,
            ring_layers=len(weights.config.swa_layers),
            **scratch_kwargs,
        )

        vision_state = vision_inputs = vision_prefill = vision_storage = feature_pool = None
        if weights.vision is not None:
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            image_newline = weights.vision["vit.perceive.image_newline"]
            if core_storage is not None:
                feature_pool = core_storage.scratch_pool()
                with feature_pool:
                    feature_arena = torch.zeros(
                        (config.image_concurrency, FEATURES, weights.embedding.shape[1]),
                        dtype=torch.bfloat16,
                        device=device,
                    )
            else:
                feature_arena = None
            vision_state = VisionState(
                image_newline,
                inputs,
                vision_prefill,
                requests,
                features=FEATURES,
                image_slots=config.image_concurrency,
                arena=feature_arena,
            )
            vision_storage = VisionScratch.allocate(max(PATCH_CAPACITIES), device)

        buffers = dict(
            inputs.buffers(),
            **tables.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        speculation = None
        if dfly_active:
            speculation = SimpleNamespace(
                weights=weights,
                tables=tables,
                pool=pool,
                requests=requests,
                inputs=inputs,
                scratch=decode_storage,
                decoder_factory=PreparedDecoder,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=arena,
                examples=examples,
                runtime=collective,
                vocabulary_runtime=vocabulary_runtime,
                draft_vocabulary_runtime=draft_vocabulary_runtime,
                result_runtime=result_runtime,
                coordinator=coordinator,
                shard_draft=config.shard_draft,
                page_tokens=PAGE_TOKENS,
                max_cache_pages=max_cache_pages,
                rng=SpeculativeRngState.allocate(device, capacity=slots),
                offset=torch.zeros(slots, dtype=torch.int64, device=device),
                generation=torch.zeros(slots, dtype=torch.int64, device=device),
            )

    scoring = PromptScoring.allocate(
        config,
        device,
        buffers,
        frame=frame,
        group=group,
        ipc=None if core_storage is None else core_storage.peer_storage,
        runtime=collective,
        coordinator=coordinator,
    )
    del manifest

    forwards, signatures, metadata_map = {}, {}, {}
    storage = decoder = batch = encoder = None
    modes = serving_modes(dfly_active, config.mtp_only)
    terminal_capacities = terminal_prefill_capacities(
        config.prefill_capacities,
        has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
    )
    graph_count = (
        len(modes)
        * (
            prefill_graph_count(config.prefill_capacities, scoring, terminal=terminal_capacities)
            + 4 * len(config.batch_capacities)
        )
        + (len(config.batch_capacities) if False in modes else 0)
        + (len(config.speculative_shapes) if dfly_active else 0)
        + (len(PATCH_CAPACITIES) if vision_state is not None else 0)
    )
    with phase(progress, "Construct graph catalog", total=graph_count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled)
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if dfly_active and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                config.prefill_capacities, () if enabled else config.batch_capacities, scoring
            ):
                for capacity in capacities:
                    rows = 1 if mode == "prefill" else capacity
                    max_q = capacity if mode == "prefill" else 1
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = metadata_map[name] = Metadata.allocate(capacity, rows, blocks, device, max_query_tokens=max_q)
                        storage = prefill_storage if mode == "prefill" else decode_storage
                        decoder = PreparedDecoder(
                            mode_weights,
                            tables,
                            storage.rows(capacity, rows, rows, max_q),
                            m,
                            pool,
                            mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            session=session,
                            name=name,
                            workspace=arena,
                            vision=vision_state,
                            max_cache_pages=max_cache_pages,
                            examples=examples,
                            sample=sample,
                            runtime=collective,
                            vocabulary_runtime=vocabulary_runtime,
                            coordinator=coordinator,
                        )
                        batch = prepare_batch(
                            inputs,
                            requests,
                            m,
                            mode=mode,
                            shard=shard,
                            pool=pool,
                            page_tokens=PAGE_TOKENS,
                            validate_prefill=vision_state.validate_prefill
                            if vision_state is not None and mode == "prefill"
                            else None,
                        )
                        forward = PreparedGeneration(
                            decoder,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=collective,
                            coordinator=coordinator,
                            session=session,
                            name=f"{name}.generation",
                            workspace=arena,
                            context_factory=_NoOpDraftContext if enabled else None,
                            sample=sample,
                        )
                        fields = forward_inputs
                        if mode == "prefill" and vision_state is not None:
                            fields = (*fields, "vision_token_indices", "vision_feature_slot")
                        if mode == "decode":
                            fields = tuple(f for f in fields if f not in ("token_ids", "prefill_positions", "query_lengths"))
                        add(name, forward, graph_kind, rows, max_q, fields, enabled=enabled)

        if speculation is not None:
            spec_inputs = tuple(f for f in forward_inputs if f not in ("token_ids", "prefill_positions"))
            for batch, width in sorted(config.speculative_shapes, key=lambda s: s[0] * s[1], reverse=True):
                name = f"speculative{batch}x{width}"
                operation = PreparedDFlySpeculativeRound(speculation, batch, width, name)
                operation.prepare()
                add(name, operation, "speculative", batch, width, spec_inputs, enabled=True)

        if vision_state is not None:
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                encoder = PreparedVision(
                    weights.vision,
                    vision_storage.rows(capacity),
                    vision_inputs,
                    config=weights.config,
                    session=session,
                    workspace=arena,
                    name=name,
                )
                forward = PreparedVisionGeneration(encoder, vision_state, vision_inputs, completion, frame, sequence)
                add(name, forward, "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if dfly_active and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                resume = PreparedResume(
                    mode_weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    logits_dtype=target_logits_dtype,
                    workspace=arena,
                )
                add(name, resume, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    operation = PreparedMaintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                        page_tokens=PAGE_TOKENS,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, operation, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

    metadata_map.clear()
    release_unused()
    torch.cuda.empty_cache()

    def materialize():
        if feature_pool is not None:
            feature_pool.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage):
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        if speculation is not None:
            speculation.scratch = None
            speculation.examples = None
        examples.clear()
        prefill_storage = decode_storage = vision_storage = storage = decoder = batch = encoder = None
        arena.release_preparation()
        release_unused()
        torch.cuda.empty_cache()

        from hyperflare_recipes.components.expert_overlap import (
            has_shared_expert_schedule_targets,
            tune_shared_expert_schedules,
        )
        from hyperflare_recipes.components.pdl_compile import pdl_compile_options

        if config.compile_decoder and has_shared_expert_schedule_targets(session):
            with phase(progress, "Tune shared-expert overlap"), transient_storage_context(core_storage):
                tuning["shared_expert_schedules"] = tune_shared_expert_schedules(
                    session, coordinator=coordinator, cache_root=config.kernel_cache,
                )
            torch.cuda.empty_cache()
        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
        release_unused()
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=collective,
            coordinator=coordinator,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize,
            warmup_storage=core_storage,
            compile_kinds=_COMPILED_KINDS,
            compile_options=pdl_compile_options(device),
        )
    except BaseException:
        if grammar_delivery is not None:
            grammar_delivery.close()
        raise
    finally:
        if feature_pool is not None:
            feature_pool.materialize()

    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()

    free, total = torch.cuda.mem_get_info(device)
    assets = {
        "tokenizer": {"path": str(metadata_path / "tokenizer.json")},
        "chat_template": template,
    }
    server_config = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": prep_pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": frontend,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            page_tokens=PAGE_TOKENS,
            draft_lag=0 if dfly_active else None,
            rows=1,
            embedding_tables=range(len(tables.sources)),
            image_slots=config.image_concurrency or 0,
        ),
    }
    if dfly_active:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_fixed_width=config.speculative_fixed_width,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
        )

    memory = {
        "rank": shard.rank,
        "world_size": shard.world_size,
        "device": config.devices[shard.rank],
        "weights_bytes": weights.allocated_bytes,
        "expert_scale_compression": config.expert_scale_compression,
        "mapped_host_bytes": weights.embedding.nbytes if weights.host_embedding else 0,
        "host_embedding": config.host_embedding,
        "offloaded_bytes": sum(
            tables._head_row_slice(spec)[1] * (spec.row_bytes + spec.scale_bytes)
            for spec in tables.specs
        ),
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "state_row_bytes": layout.row_bytes,
        "pages": prep_pages,
        "page_bytes": bytes_per_page,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": prep_pages * bytes_per_page,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning,
        "compiled_decoder": config.compile_decoder,
    }
    if scoring is not None:
        memory.update(scoring.memory_report())

    disposable = _collect_disposable_storage(
        arena_tensor=arena.tensor,
        scale_scratch=weights.scale_scratch,
        engram_buffers=tables.buffers(),
        vision_arena=None if vision_state is None else vision_state.arena,
        forwards=forwards,
    )

    close_seen: set[int] = set()
    close_resources_list = []
    for c in (
        scoring,
        grammar_delivery,
        tables,
        weights.host_embedding_owner if hasattr(weights.host_embedding_owner, "close") else None,
        vocabulary_runtime,
        draft_vocabulary_runtime,
        result_runtime,
        collective,
    ):
        if c is not None and id(c) not in close_seen:
            close_seen.add(id(c))
            close_resources_list.append(c)

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights, components=("embedding", "norm", "hc_head", "head", "draft", "vision")
        ),
        device=config.devices[shard.rank],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *storage_ranges(disposable),
            *completion.zero_ranges(),
        ),
        export_events=tables.events(),
        grammar_delivery=grammar_delivery,
        embedding_catalog=tables.resident_catalog(),
        core_data=tables if shard.rank == 0 else None,
        resources=(
            scoring,
            weights,
            tables,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            speculation,
            vision_state,
            vision_inputs,
            vision_prefill,
            feature_pool,
            collective,
            vocabulary_runtime,
            draft_vocabulary_runtime,
            result_runtime,
            coordinator,
        ),
        close_resources=tuple(close_resources_list),
    )


def _pinned_host_allocator(device: torch.device):
    """Fallback mapped-pinned host allocator for in-process preparation without core_storage."""

    def allocate(name: str, shape: tuple[int, ...], dtype: torch.dtype):
        del name
        host = torch.zeros(shape, dtype=dtype, pin_memory=True)
        return SimpleNamespace(host_view=host, device_view=host)

    return allocate
