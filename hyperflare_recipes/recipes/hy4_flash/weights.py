# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct checkpoint weight loading for ModelOpt MIXED_PRECISION and NVFP4 Hy4-flash checkpoints."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
import json
import math

import torch

from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head, nvfp4_draft_projection
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
    retained_storage_context,
    transient_storage_context,
)
from ignition.preparation.persistent import (
    active_core_storage,
    allocated_tensor_bytes,
    persistent_cat,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    ENGRAM_HEADS,
    HC_MULT,
    HIDDEN_SIZE,
    KV_LORA_RANK,
    ModelConfig,
    QK_NOPE_HEAD_DIM,
    SWA_HEADS,
    V_HEAD_DIM,
    VOCABULARY,
    resolve_hy4_quantization,
)


@weight_container(("router", "correction", "down_proj", "up_proj", "experts", "shared", "combine_norm"))
@dataclass(frozen=True)
class LatentMoEWeights:
    router: torch.Tensor
    correction: torch.Tensor
    down_proj: object
    up_proj: object
    experts: object
    shared: MLPWeights
    combine_norm: torch.Tensor
    experts_a4_prefill: bool = False
    experts_a4_prefill_terms: int | None = None


@weight_container(("mlp", "post_fc2_norm"))
@dataclass(frozen=True)
class DenseMLPWeights:
    mlp: MLPWeights
    post_fc2_norm: torch.Tensor


@weight_container(("attention", "indexer", "mlp", "residual", "engram"))
@dataclass(frozen=True)
class LayerWeights:
    attention: dict
    indexer: dict | None
    mlp: DenseMLPWeights | LatentMoEWeights
    residual: dict
    engram: dict | None


@weight_container(("attention", "mlp", "input_norm", "post_attn_norm"))
@dataclass(frozen=True)
class DFlyLayerWeights:
    attention: dict
    mlp: MLPWeights
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor


@weight_container((
    "layers", "final_norm", "mtp_enorm", "mtp_hnorm", "mtp_eh_proj", "mtp_gate",
    "mtp_gate1", "mtp_gate2",
    "hc_hidden_norm", "hc_embed_norm", "hc_gate_up", "hc_down",
    "lc_hidden_norm", "lc_embed_norm", "lc_gate_up", "lc_gate_up_hidden", "lc_gate_up_embed",
    "lc_down", "lc_out_proj", "lc_slot_scale",
    "confidence_weight", "confidence_bias", "draft_head",
))
@dataclass(frozen=True)
class DFlyWeights:
    layers: tuple[DFlyLayerWeights, ...]
    final_norm: torch.Tensor
    mtp_enorm: torch.Tensor
    mtp_hnorm: torch.Tensor
    mtp_eh_proj: object
    mtp_gate: torch.Tensor
    mtp_gate1: torch.Tensor | None = None
    mtp_gate2: torch.Tensor | None = None
    hc_hidden_norm: torch.Tensor | None = None
    hc_embed_norm: torch.Tensor | None = None
    hc_gate_up: object | None = None
    hc_down: object | None = None
    lc_hidden_norm: torch.Tensor | None = None
    lc_embed_norm: torch.Tensor | None = None
    lc_gate_up: object | None = None
    lc_gate_up_hidden: object | None = None
    lc_gate_up_embed: object | None = None
    lc_down: object | None = None
    lc_out_proj: object | None = None
    lc_slot_scale: torch.Tensor | None = None
    confidence_weight: torch.Tensor | None = None
    confidence_bias: torch.Tensor | None = None
    draft_head: object | None = None


def _park_embedding_on_host(
    tensor: torch.Tensor,
    device: torch.device,
    *,
    host_allocator=None,
) -> tuple[torch.Tensor, object]:
    """Copy a loaded BF16 embedding table into device-visible mapped host memory."""
    if host_allocator is not None:
        region = host_allocator("embed_tokens.weight", tuple(tensor.shape), tensor.dtype)
        region.device_view.copy_(tensor)
        return region.device_view, region
    from ignition.preparation.storage_views import MappedHostAllocation

    owner = MappedHostAllocation(tuple(tensor.shape), tensor.dtype, device)
    owner.device_view.copy_(tensor)
    return owner.device_view, owner


@weight_container(("embedding", "norm", "hc_head", "head", "layers", "draft", "vision"))
@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    hc_head: dict[str, torch.Tensor]
    head: object
    layers: tuple[LayerWeights, ...]
    draft: DFlyWeights | None
    vision: dict[str, torch.Tensor] | None
    allocated_bytes: int
    scale_scratch: tuple[torch.Tensor, ...] = ()
    host_embedding: bool = False
    host_embedding_owner: object | None = None

    def embedding_gather(self, *, rows: int, noise_token: int | None = None):
        """Return a ``HostRowGather`` for mapped host embeddings, or ``None`` when GPU-resident."""
        if not self.host_embedding:
            return None
        from hyperflare_recipes.components.host_embedding import HostRowGather

        return HostRowGather(self.embedding, rows=rows, noise_token=noise_token)

    @classmethod
    def load(
        cls,
        manifest,
        device: torch.device,
        *,
        shard,
        group=None,
        progress=None,
        dfly: bool = True,
        vision: bool = True,
        expert_scale_compression: str | None = "csf",
        lm_head_quantization: str | None = None,
        swa_kv_quantization: str | None = None,
        expert_prefill_terms: int | None = 2,
        draft_head_quantization: str | None = None,
        draft_body_quantization: str | None = None,
        online_mxfp8: bool = False,
        online_mxfp8_scope: str = "target-dense",
        host_embedding: bool = False,
        host_allocator=None,
        minimal_tp2: bool = False,
        shard_draft: bool = False,
        shard_engram: bool = False,
    ) -> ModelWeights:
        if lm_head_quantization not in (None, "bf12", "mxfp8"):
            raise ValueError("Hy4-flash lm_head quantization must be None, 'bf12', or 'mxfp8'")
        if swa_kv_quantization not in (None, "mxfp8"):
            raise ValueError("Hy4-flash SWA kv_b quantization must be None or 'mxfp8'")
        if expert_prefill_terms not in (None, 1, 2):
            raise ValueError("Hy4-flash expert prefill terms must be None, 1, or 2")
        if draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError("Hy4-flash draft head quantization must be None, 'nvfp4', or 'mxfp8'")
        if draft_body_quantization not in (None, "bf12", "mxfp8", "nvfp4"):
            raise ValueError("Hy4-flash draft body quantization must be None, 'bf12', 'mxfp8', or 'nvfp4'")
        if online_mxfp8_scope not in ("all", "target-dense", "draft", "draft-head"):
            raise ValueError(
                "Hy4-flash online MXFP8 scope must be 'all', 'target-dense', 'draft', or 'draft-head'"
            )
        if lm_head_quantization == "bf12" and online_mxfp8 and online_mxfp8_scope in ("all", "draft-head"):
            raise ValueError(
                "Hy4-flash lm_head_quantization='bf12' conflicts with online_mxfp8_scope="
                f"{online_mxfp8_scope!r}"
            )
        if draft_body_quantization == "bf12" and online_mxfp8 and online_mxfp8_scope != "target-dense":
            raise ValueError(
                "Hy4-flash draft_body_quantization='bf12' conflicts with online_mxfp8_scope="
                f"{online_mxfp8_scope!r}"
            )
        config = ModelConfig.load(manifest.metadata_path, manifest=manifest)
        if dfly:
            if config.draft is None or not any(k.startswith("model.dfly_layers.") for k in manifest.tensors):
                raise ValueError(
                    "DFly2 speculation was requested, but the checkpoint lacks dfly_num_hidden_layers "
                    "configuration or model.dfly_layers.* tensors"
                )
        if vision:
            if config.vision is None or not any(k.startswith("vit.") for k in manifest.tensors):
                raise ValueError(
                    "Vision preparation was requested, but the checkpoint lacks vision_config or vit.* tensors"
                )
        load_dfly = dfly
        load_vision = vision
        before = allocated_tensor_bytes(device)
        with Hy4WeightLoader(
            manifest,
            device,
            config=config,
            shard=shard,
            group=group,
            progress=progress,
            dfly=load_dfly,
            vision=load_vision,
            expert_scale_compression=expert_scale_compression,
            swa_kv_quantization=swa_kv_quantization,
            expert_prefill_terms=expert_prefill_terms,
            draft_body_quantization=draft_body_quantization,
            online_mxfp8=online_mxfp8,
            online_mxfp8_scope=online_mxfp8_scope,
            minimal_tp2=minimal_tp2,
            shard_draft=shard_draft,
            shard_engram=shard_engram,
        ) as loader:
            quantize_head_mxfp8 = (lm_head_quantization == "mxfp8") or (
                online_mxfp8 and online_mxfp8_scope in ("all", "draft-head")
            )
            quantize_head_bf12 = lm_head_quantization == "bf12"
            temp_head = quantize_head_mxfp8 or quantize_head_bf12
            host_embedding_owner = None
            if host_embedding:
                with transient_storage_context(active_core_storage()):
                    temp_embed = loader.load_tensor("model.embed_tokens.weight", temporary=True)
                    embedding, host_embedding_owner = _park_embedding_on_host(
                        temp_embed, device, host_allocator=host_allocator
                    )
                    del temp_embed
                torch.cuda.empty_cache()
                norm = loader.load_tensor("model.norm.weight")
            else:
                embedding, norm = loader.load_tensors(("model.embed_tokens.weight", "model.norm.weight"))
            head_bf16 = loader.load_padded_tensor(
                "lm_head.weight",
                rows=shard.padded_partition(VOCABULARY, alignment=64),
                temporary=temp_head,
            )
            hc_head = {
                "fn": loader.load_tensor("model.hc_head.hc_head_fn", dtype=torch.float32),
                "base": loader.load_tensor("model.hc_head.hc_head_base", dtype=torch.float32),
                "scale": loader.load_tensor("model.hc_head.hc_head_scale", dtype=torch.float32),
            }
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
            draft = loader.load_dfly() if load_dfly else None
            if quantize_head_bf12:
                from hyperflare_recipes.components.bf12_csr import pack_bf12_csr_head

                head: object = pack_bf12_csr_head(head_bf16, group=group, unify_exp_lut=True)
            elif quantize_head_mxfp8:
                head = mxfp8_draft_head(head_bf16)
            else:
                head = head_bf16
            if draft is not None and draft_head_quantization is not None:
                if quantize_head_mxfp8 and draft_head_quantization == "mxfp8":
                    draft_head = head
                else:
                    converters = {"nvfp4": nvfp4_draft_head, "mxfp8": mxfp8_draft_head}
                    draft_head = converters[draft_head_quantization](head_bf16)
                draft = replace(draft, draft_head=draft_head)
            if temp_head:
                del head_bf16
            vis = loader.load_vision() if load_vision else None
            scale_scratch = loader.scale_scratch
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            hc_head=hc_head,
            head=head,
            layers=layers,
            draft=draft,
            vision=vis,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            scale_scratch=scale_scratch,
            host_embedding=bool(host_embedding),
            host_embedding_owner=host_embedding_owner,
        )


class Hy4WeightLoader(DirectWeightLoader):
    """Stream ModelOpt MIXED_PRECISION and NVFP4 Hy4-flash weights directly into GPU memory."""

    def __init__(
        self,
        manifest,
        device: torch.device,
        *,
        config: ModelConfig,
        shard,
        group=None,
        progress=None,
        dfly: bool = True,
        vision: bool = True,
        expert_scale_compression: str | None = "csf",
        swa_kv_quantization: str | None = None,
        expert_prefill_terms: int | None = 2,
        draft_body_quantization: str | None = None,
        online_mxfp8: bool = False,
        online_mxfp8_scope: str = "target-dense",
        minimal_tp2: bool = False,
        shard_draft: bool = False,
        shard_engram: bool = False,
    ):
        if shard.world_size not in (1, 2):
            raise ValueError("Hy4-flash recipe supports TP=1 or TP=2")
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("Hy4-flash expert scale compression must be None or 'csf'")
        if swa_kv_quantization not in (None, "mxfp8"):
            raise ValueError("Hy4-flash SWA kv_b quantization must be None or 'mxfp8'")
        if expert_prefill_terms not in (None, 1, 2):
            raise ValueError("Hy4-flash expert prefill terms must be None, 1, or 2")
        if draft_body_quantization not in (None, "bf12", "mxfp8", "nvfp4"):
            raise ValueError("Hy4-flash draft body quantization must be None, 'bf12', 'mxfp8', or 'nvfp4'")
        if online_mxfp8_scope not in ("all", "target-dense", "draft", "draft-head"):
            raise ValueError(
                "Hy4-flash online MXFP8 scope must be 'all', 'target-dense', 'draft', or 'draft-head'"
            )
        self.config = config
        self.shard = shard
        self.group = group
        self.dfly = dfly
        self.vision = vision
        self.expert_scale_compression = expert_scale_compression
        self.swa_kv_quantization = swa_kv_quantization
        self.expert_prefill_terms = expert_prefill_terms
        self.draft_body_quantization = draft_body_quantization
        self.online_mxfp8 = bool(online_mxfp8)
        self.online_mxfp8_scope = online_mxfp8_scope
        self.minimal_tp2 = bool(minimal_tp2)
        self.full_tp2 = shard.world_size > 1 and not self.minimal_tp2
        self.shard_draft = bool(shard_draft) and shard.world_size > 1
        self.shard_engram = bool(shard_engram) and shard.world_size > 1
        self._expert_scale_scratch: tuple[torch.Tensor, torch.Tensor] | None = None
        self._non_plain_prefixes: frozenset[str] | None = None
        super().__init__(manifest, device, progress=progress)

    @cached_property
    def quantization(self):
        raw = json.loads((self.manifest.metadata_path / "config.json").read_text())
        return resolve_hy4_quantization(raw) or {}

    def __exit__(self, exc_type, exc, tb):
        self._non_plain_prefixes = None
        return super().__exit__(exc_type, exc, tb)

    def _non_plain_parent_prefixes(self) -> frozenset[str]:
        if self._non_plain_prefixes is None:
            allowed_suffixes = ("weight", "bias", "k_scale", "v_scale")
            parents: set[str] = set()
            for name in self._sources:
                dot = name.rfind(".")
                if dot > 0 and name[dot + 1 :] not in allowed_suffixes:
                    parents.add(name[:dot])
            self._non_plain_prefixes = frozenset(parents)
        return self._non_plain_prefixes

    def linear_format(self, prefix: str) -> str:
        if prefix in self.quantization:
            return super().linear_format(prefix)
        weight = self._sources[f"{prefix}.weight"]
        if (
            weight.dtype not in (torch.bfloat16, torch.float32)
            or weight.ndim != 2
            or prefix in self._non_plain_parent_prefixes()
        ):
            raise ValueError(f"{prefix}: missing quantized_layers declaration for non-plain weight storage")
        return str(weight.dtype).removeprefix("torch.")

    def _a4_prefill_enabled(self) -> bool:
        from hyperflare_recipes.components.sm103 import is_sm103

        return self.expert_prefill_terms in (1, 2) and not is_sm103(self.device)

    @property
    def _quantize_target_dense(self) -> bool:
        return self.online_mxfp8 and self.online_mxfp8_scope in ("all", "target-dense")

    @property
    def _quantize_dsa_o_proj(self) -> bool:
        # Pair 2 Exp 1 KL gate (0.0415 HOLD on chat): keep 12x DSA o_proj in exact BF16
        # under default --online-mxfp8 (scope='target-dense'); quantize only under explicit 'all'.
        return self.online_mxfp8 and self.online_mxfp8_scope == "all"

    @property
    def _quantize_draft_dense(self) -> bool:
        return (self.online_mxfp8 and self.online_mxfp8_scope != "target-dense") or (
            self.draft_body_quantization == "mxfp8"
        )

    @property
    def _pack_draft_bf12(self) -> bool:
        return self.draft_body_quantization == "bf12"

    @property
    def _quantize_draft_nvfp4(self) -> bool:
        return self.draft_body_quantization == "nvfp4"

    def _load_mxfp8_mixed_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        retain_scale_rows: bool = False,
        temporary: bool = False,
    ):
        """Pack BF16 (quantized online) and stored MXFP8 rows into one MXFP8 weight without requantizing stored MXFP8."""
        from b12x.gemm.blockscaled import MXFP8LinearWeight
        from b12x.gemm.blockscaled._linear import pack_mxfp8_scales_for_dense_gemm
        from b12x.quantization.mxfp8 import MXFP8Rows, quantize_mxfp8_rows_torch

        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        full_cols = int(self._sources[f"{prefixes[0]}.weight"].shape[1])
        c0, c1 = (0, full_cols) if column_range is None else column_range
        cols = c1 - c0
        if c0 % 32 or cols % 32:
            raise ValueError(f"MXFP8 column slice {(c0, c1)} must be 32-aligned")
        row_bounds = []
        for p, r in zip(prefixes, ranges, strict=True):
            n = int(self._sources[f"{p}.weight"].shape[0])
            r0, r1 = (0, n) if r is None else r
            row_bounds.append((r0, r1))
        total_rows = sum(r1 - r0 for r0, r1 in row_bounds)
        padded_cols = (cols + 127) // 128 * 128
        padded_scale_k = padded_cols // 32
        alloc_empty = torch.empty if temporary else persistent_empty
        alloc_zeros = torch.zeros if temporary else persistent_zeros
        values = (alloc_empty if cols == padded_cols else alloc_zeros)(
            (total_rows, padded_cols), dtype=torch.float8_e4m3fn, device=self.device
        )
        scales = torch.full((total_rows, padded_scale_k), 127, dtype=torch.uint8, device=self.device)
        offset = 0
        for p, (r0, r1) in zip(prefixes, row_bounds, strict=True):
            fmt = self.linear_format(p)
            src_w = self._sources[f"{p}.weight"]
            rows = r1 - r0
            if int(src_w.shape[1]) != full_cols:
                raise ValueError(f"{p}: packed MXFP8 projections must share input width")
            if fmt == "bfloat16":
                w_bf16 = self.load_linear(p, rows=(r0, r1), columns=(c0, c1), temporary=True)
                if not bool(torch.isfinite(w_bf16).all()):
                    raise ValueError(f"{p}: MXFP8 conversion requires finite BF16 weights")
                source = w_bf16 if cols == padded_cols else torch.nn.functional.pad(w_bf16, (0, padded_cols - cols))
                q = quantize_mxfp8_rows_torch(source, retain_scale_rows=True)
                values[offset : offset + rows].copy_(q.values)
                scales[offset : offset + rows].copy_(q.scale_rows.reshape(rows, padded_scale_k).view(torch.uint8))
                del w_bf16, source, q
            elif fmt == "mxfp8":
                src_s = self._sources[f"{p}.weight_scale"]
                if src_w.ndim != 2 or src_w.dtype != torch.float8_e4m3fn:
                    raise ValueError(f"{p}: MXFP8 weight must be a float8_e4m3fn matrix")
                if (
                    src_s.ndim != 2
                    or src_s.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                    or src_s.shape[0] < r1
                    or src_s.shape[1] < c1 // 32
                ):
                    raise ValueError(f"{p}: MXFP8 block scale geometry mismatch")
                self._copy(values[offset : offset + rows, :cols], src_w[r0:r1, c0:c1], numeric=False)
                self._copy(
                    scales[offset : offset + rows, : cols // 32],
                    src_s[r0:r1, c0 // 32 : c1 // 32].view(torch.uint8),
                    numeric=False,
                )
                self._session.flush()
            else:
                raise ValueError(f"{p}: unsupported format {fmt!r} in mixed MXFP8 group")
            offset += rows
        scale_mma = pack_mxfp8_scales_for_dense_gemm(
            scales.view(torch.float8_e8m0fnu),
            m=total_rows,
            k=padded_cols,
            num_groups=1,
            allocate=alloc_empty,
        )
        scale_rows = None
        if retain_scale_rows:
            scale_rows = (
                scales.view(torch.float8_e8m0fnu).contiguous()
                if temporary
                else persistent_copy(scales.view(torch.float8_e8m0fnu).contiguous())
            )
            if not temporary:
                record_numeric_tensor(scale_rows)
        del scales
        if not temporary:
            record_numeric_tensor(values)
            record_numeric_tensor(scale_mma)
        return MXFP8LinearWeight(
            weight=MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma),
            in_features=cols,
            padded_in_features=padded_cols,
            out_features=total_rows,
        )

    def _load_opt_mxfp8(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        allow: bool,
        bf12: bool = False,
        nvfp4: bool = False,
    ):
        fmt = self.linear_format(prefix)
        src = self._sources[f"{prefix}.weight"]
        r0, r1 = (0, int(src.shape[0])) if rows is None else rows
        c0, c1 = (0, int(src.shape[1])) if columns is None else columns
        n_rows, n_cols = r1 - r0, c1 - c0
        if nvfp4 and fmt in ("bfloat16", "mxfp8") and n_rows % 64 == 0 and n_cols % 128 == 0:
            if fmt == "bfloat16":
                weight = self.load_linear(prefix, rows=rows, columns=columns, temporary=True)
            else:
                weight = self._load_mxfp8_mixed_group(
                    (prefix,), row_ranges=(rows,), column_range=columns, retain_scale_rows=True, temporary=True
                )
            packed = nvfp4_draft_projection(weight)
            del weight
            return packed
        if fmt == "mxfp8":
            return self._load_mxfp8_mixed_group((prefix,), row_ranges=(rows,), column_range=columns)
        if bf12 and fmt == "bfloat16":
            if src.ndim == 2 and n_rows % 16 == 0 and n_cols % 128 == 0:
                from hyperflare_recipes.components.bf12_csr import pack_bf12_csr_head

                weight = self.load_linear(prefix, rows=rows, columns=columns, temporary=True)
                packed = pack_bf12_csr_head(weight, group=self.group, unify_exp_lut=True)
                del weight
                return packed
        if allow and fmt == "bfloat16":
            if src.ndim == 2 and n_cols % 32 == 0 and n_rows % 8 == 0:
                weight = self.load_linear(prefix, rows=rows, columns=columns, temporary=True)
                return quantize_bf16_linear_as_mxfp8(weight, retain_scale_rows=False)
        return self.load_linear(prefix, rows=rows, columns=columns)

    def _load_opt_mxfp8_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        allow: bool,
        bf12: bool = False,
        nvfp4: bool = False,
    ):
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        formats = tuple(self.linear_format(p) for p in prefixes)
        full_cols = int(self._sources[f"{prefixes[0]}.weight"].shape[1])
        c0, c1 = (0, full_cols) if column_range is None else column_range
        cols = c1 - c0
        rows = sum(
            (int(self._sources[f"{p}.weight"].shape[0]) if r is None else (r[1] - r[0]))
            for p, r in zip(prefixes, ranges, strict=True)
        )
        same_cols = all(int(self._sources[f"{p}.weight"].shape[1]) == full_cols for p in prefixes)
        if nvfp4 and same_cols and all(f in ("bfloat16", "mxfp8") for f in formats) and rows % 64 == 0 and cols % 128 == 0:
            if all(f == "bfloat16" for f in formats):
                weight = self.load_linear_group(prefixes, row_ranges=ranges, column_range=column_range, temporary=True)
            else:
                weight = self._load_mxfp8_mixed_group(
                    prefixes, row_ranges=ranges, column_range=column_range, retain_scale_rows=True, temporary=True
                )
            packed = nvfp4_draft_projection(weight)
            del weight
            return packed
        if all(f == "mxfp8" for f in formats):
            return self._load_mxfp8_mixed_group(prefixes, row_ranges=ranges, column_range=column_range)
        if bf12 and all(f == "bfloat16" for f in formats):
            if rows % 16 == 0 and cols % 128 == 0 and same_cols:
                from hyperflare_recipes.components.bf12_csr import pack_bf12_csr_head

                weight = self.load_linear_group(prefixes, row_ranges=ranges, column_range=column_range, temporary=True)
                packed = pack_bf12_csr_head(weight, group=self.group, unify_exp_lut=True)
                del weight
                return packed
        if allow and all(f in ("bfloat16", "mxfp8") for f in formats):
            if cols % 32 == 0 and rows % 8 == 0 and same_cols:
                if all(f == "bfloat16" for f in formats):
                    weight = self.load_linear_group(
                        prefixes, row_ranges=ranges, column_range=column_range, temporary=True
                    )
                    return quantize_bf16_linear_as_mxfp8(weight, retain_scale_rows=False)
                return self._load_mxfp8_mixed_group(prefixes, row_ranges=ranges, column_range=column_range)
        return self.load_linear_group(prefixes, row_ranges=ranges, column_range=column_range)

    def _selected_names(self) -> set[str]:
        selected = set()
        for name in self.manifest.tensors:
            # Engram embedding tables remain host/NVMe-backed and never load onto the GPU.
            if ".engram_layer.multi_head_embedding." in name or name.endswith(".engram_layer.lookup_table"):
                continue
            if name.startswith("model.dfly_layers.") and not self.dfly:
                continue
            if name.startswith("vit.") and not self.vision:
                continue
            selected.add(name)
        return selected

    @property
    def scale_scratch(self) -> tuple[torch.Tensor, ...]:
        return () if self._expert_scale_scratch is None else self._expert_scale_scratch

    def _scale_scratch(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.expert_scale_compression is None:
            return None
        if self._expert_scale_scratch is None:
            # Shared expansion buffers for serialized 512 x local x 1536 NVFP4 CSF layers,
            # routed into retained storage so strict CoreStorage.transient() never pins ephemeral pools.
            local = self._local_expert_intermediate()
            with retained_storage_context():
                self._expert_scale_scratch = (
                    torch.empty(
                        (512, (2 * local + 127) // 128 * 128, 1536 // 16),
                        dtype=torch.float8_e4m3fn,
                        device=self.device,
                    ),
                    torch.empty(
                        (512, 1536, (local // 16 + 3) // 4 * 4),
                        dtype=torch.float8_e4m3fn,
                        device=self.device,
                    ),
                )
        return self._expert_scale_scratch

    def _local_expert_intermediate(self) -> int:
        """Width of this rank's slice of the routed-expert intermediate dimension."""
        inter_dim = int(self.config.text["moe_intermediate_size"])
        if self.shard.world_size == 1:
            return inter_dim
        first, last = self.shard.partition(inter_dim, alignment=16)
        return last - first

    def _load_split_lc_gate_up(
        self, gate_prefix: str, up_prefix: str, *, allow: bool, bf12: bool = False, nvfp4: bool = False
    ):
        """Split DFly2.1 logit-correction gate/up weights into hidden and prev-embed halves.

        Splitting at ``HIDDEN_SIZE`` (an exact 32-element MXFP8 group boundary) lets DFly2.1
        compute the hidden contribution once for all draft steps before the sequential loop
        with zero weight duplication and identical MXFP8 group quantization.
        """
        if self.linear_format(gate_prefix) != "bfloat16" or self.linear_format(up_prefix) != "bfloat16":
            return None, None
        g_shape = tuple(int(v) for v in self._sources[f"{gate_prefix}.weight"].shape)
        u_shape = tuple(int(v) for v in self._sources[f"{up_prefix}.weight"].shape)
        if g_shape[1] != 2 * HIDDEN_SIZE or u_shape[1] != 2 * HIDDEN_SIZE:
            return None, None
        gate_w = self.load_linear(gate_prefix, temporary=True)
        up_w = self.load_linear(up_prefix, temporary=True)
        hidden_part = torch.cat((gate_w[:, :HIDDEN_SIZE], up_w[:, :HIDDEN_SIZE]), dim=0).contiguous()
        embed_part = torch.cat((gate_w[:, HIDDEN_SIZE:], up_w[:, HIDDEN_SIZE:]), dim=0).contiguous()
        del gate_w, up_w
        rows = hidden_part.shape[0]
        if nvfp4 and rows % 64 == 0 and HIDDEN_SIZE % 128 == 0:
            h_out = nvfp4_draft_projection(hidden_part)
            del hidden_part
            e_out = nvfp4_draft_projection(embed_part)
            del embed_part
            return h_out, e_out
        if bf12 and rows % 16 == 0 and HIDDEN_SIZE % 128 == 0:
            from hyperflare_recipes.components.bf12_csr import pack_bf12_csr_head

            h_out = pack_bf12_csr_head(hidden_part, group=self.group, unify_exp_lut=True)
            del hidden_part
            e_out = pack_bf12_csr_head(embed_part, group=self.group, unify_exp_lut=True)
            del embed_part
            return h_out, e_out
        if allow and rows % 8 == 0 and HIDDEN_SIZE % 32 == 0:
            h_out = quantize_bf16_linear_as_mxfp8(hidden_part, retain_scale_rows=False)
            del hidden_part
            e_out = quantize_bf16_linear_as_mxfp8(embed_part, retain_scale_rows=False)
            del embed_part
            return h_out, e_out
        h_out = persistent_copy(hidden_part)
        del hidden_part
        e_out = persistent_copy(embed_part)
        del embed_part
        return h_out, e_out

    def _same_linear_format(self, prefixes: Sequence[str]) -> bool:
        return len({self.linear_format(p) for p in prefixes}) == 1

    def _load_swa_kv_b(
        self,
        prefix: str,
        *,
        quantize_mxfp8: bool = False,
        head_range: tuple[int, int] | None = None,
    ):
        """Load SWA ``kv_b_proj`` in split ``[H_local*D_nope ; H_local*D_v, KV_LORA_RANK]`` row order.

        Splitting K-NoPE and V rows lets unabsorbed prefill run one GEMM with a zero-copy
        contiguous-head strided-row V view while decode/verify slice contiguous per-head K/V
        weights from the same resident tensor (BF16 or MXFP8 with retained row scales).
        """
        h0, h1 = (0, SWA_HEADS) if head_range is None else head_range
        local_heads = h1 - h0
        row_slice = None if head_range is None else (
            h0 * (QK_NOPE_HEAD_DIM + V_HEAD_DIM),
            h1 * (QK_NOPE_HEAD_DIM + V_HEAD_DIM),
        )
        fmt = self.linear_format(prefix)
        if fmt == "bfloat16":
            raw = self.load_linear(prefix, rows=row_slice, temporary=True)
            view = raw.view(local_heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
            split_tmp = torch.cat(
                (
                    view[:, :QK_NOPE_HEAD_DIM].reshape(local_heads * QK_NOPE_HEAD_DIM, KV_LORA_RANK),
                    view[:, QK_NOPE_HEAD_DIM:].reshape(local_heads * V_HEAD_DIM, KV_LORA_RANK),
                ),
                dim=0,
            ).contiguous()
            del raw
            if quantize_mxfp8:
                packed = quantize_bf16_linear_as_mxfp8(split_tmp, retain_scale_rows=True)
                del split_tmp
                return packed, True
            persisted = persistent_copy(split_tmp)
            del split_tmp
            return persisted, True
        return self.load_linear(prefix, rows=row_slice), False

    def _load_attention(
        self,
        prefix: str,
        *,
        fuse_gate: bool = False,
        indexer_prefix: str | None = None,
        allow_mxfp8: bool = False,
        allow_o_proj_mxfp8: bool | None = None,
        allow_bf12: bool = False,
        allow_nvfp4: bool = False,
        require_post_proj_norm: bool = True,
        split_swa_kv_b: bool = False,
        quantize_swa_kv_b_mxfp8: bool = False,
        shard_heads: bool = False,
    ) -> dict:
        sink_full = self.load_tensor(f"{prefix}.learnable_sink_param", temporary=True).float()
        total_heads = int(sink_full.shape[0])
        if shard_heads and self.shard.world_size > 1:
            head_range = self.shard.partition(total_heads, alignment=1)
            h0, h1 = head_range
            q_b_rows = (h0 * (QK_NOPE_HEAD_DIM + 64), h1 * (QK_NOPE_HEAD_DIM + 64))
            kv_b_rows = (h0 * (QK_NOPE_HEAD_DIM + V_HEAD_DIM), h1 * (QK_NOPE_HEAD_DIM + V_HEAD_DIM))
            gate_rows = (h0 * V_HEAD_DIM, h1 * V_HEAD_DIM)
            o_cols = gate_rows
            sink = persistent_copy(sink_full[h0:h1].contiguous())
        else:
            head_range = None
            q_b_rows = None
            kv_b_rows = None
            gate_rows = None
            o_cols = None
            sink = persistent_copy(sink_full)
        del sink_full

        group = [f"{prefix}.q_a_proj", f"{prefix}.kv_a_proj_with_mqa"]
        row_ranges: list[tuple[int, int] | None] = [None, None]
        fused_gate = False
        gate_prefix = f"{prefix}.linear_gate"
        if fuse_gate and (
            self._same_linear_format((*group, gate_prefix))
            or (
                (allow_mxfp8 or allow_nvfp4)
                and all(self.linear_format(p) in ("bfloat16", "mxfp8") for p in (*group, gate_prefix))
            )
        ):
            group.append(gate_prefix)
            row_ranges.append(gate_rows)
            fused_gate = True
        fused_indexer = False
        if indexer_prefix is not None and not allow_mxfp8 and not allow_nvfp4:
            idx_projs = (
                f"{indexer_prefix}.token_key_projection",
                f"{indexer_prefix}.head_weight_projection",
            )
            if self._same_linear_format((*group, *idx_projs)):
                group.extend(idx_projs)
                row_ranges.extend((None, None))
                fused_indexer = True
        post_proj_key = f"{prefix}.post_proj_norm.weight"
        post_proj_norm = (
            self.load_tensor(post_proj_key)
            if (require_post_proj_norm or post_proj_key in self._sources)
            else None
        )
        if split_swa_kv_b:
            kv_b, kv_b_split_layout = self._load_swa_kv_b(
                f"{prefix}.kv_b_proj",
                quantize_mxfp8=quantize_swa_kv_b_mxfp8,
                head_range=head_range,
            )
        else:
            kv_b, kv_b_split_layout = self.load_linear(f"{prefix}.kv_b_proj", rows=kv_b_rows), False
        return {
            "qkv_a": self._load_opt_mxfp8_group(
                tuple(group), row_ranges=tuple(row_ranges), allow=allow_mxfp8, bf12=allow_bf12, nvfp4=allow_nvfp4
            ),
            "q_b": self._load_opt_mxfp8(
                f"{prefix}.q_b_proj", rows=q_b_rows, allow=allow_mxfp8, bf12=allow_bf12, nvfp4=allow_nvfp4
            ),
            "kv_b": kv_b,
            "kv_b_split_layout": kv_b_split_layout,
            "gate": (
                None
                if fused_gate
                else self._load_opt_mxfp8(
                    f"{prefix}.linear_gate", rows=gate_rows, allow=allow_mxfp8, bf12=allow_bf12, nvfp4=allow_nvfp4
                )
            ),
            "fused_gate": fused_gate,
            "fused_indexer_projs": fused_indexer,
            "o_proj": self._load_opt_mxfp8(
                f"{prefix}.o_proj",
                columns=o_cols,
                allow=allow_mxfp8 if allow_o_proj_mxfp8 is None else allow_o_proj_mxfp8,
                bf12=allow_bf12,
                nvfp4=allow_nvfp4,
            ),
            "q_norm": self.load_tensor(f"{prefix}.q_a_layernorm.weight"),
            "kv_norm": self.load_tensor(f"{prefix}.kv_a_layernorm.weight"),
            "post_proj_norm": post_proj_norm,
            "sink": sink,
            "sharded_heads": bool(head_range is not None),
        }

    def _load_indexer(self, prefix: str, *, fused_inputs: bool = False) -> dict:
        kv_w = self.load_tensor(f"{prefix}.key_value_projection.weight", temporary=True).float()
        kg_w = self.load_tensor(f"{prefix}.key_gate_projection.weight", temporary=True).float()
        tk_prefix = f"{prefix}.token_key_projection"
        hw_prefix = f"{prefix}.head_weight_projection"
        pack_idx = not fused_inputs and self._same_linear_format((tk_prefix, hw_prefix))
        return {
            "query_projection": self.load_linear(f"{prefix}.query_projection"),
            "token_key_head_weight_proj": self.load_linear_group((tk_prefix, hw_prefix)) if pack_idx else None,
            "head_weight_projection": None if (fused_inputs or pack_idx) else self.load_linear(hw_prefix),
            "token_key_projection": None if (fused_inputs or pack_idx) else self.load_linear(tk_prefix),
            "token_key_norm": self.load_tensor(f"{prefix}.token_key_norm.weight"),
            "key_vg_projection": persistent_cat((kv_w, kg_w), dim=0),
            "intra_group_ape": persistent_copy(
                self.load_tensor(f"{prefix}.intra_group_ape", temporary=True).float()
            ),
            "key_norm": self.load_tensor(f"{prefix}.key_norm.weight"),
        }

    def _load_nvfp4_experts(self, prefix: str):
        c = self.config.text
        count = int(c["n_routed_experts"])
        lat_dim = int(c["routed_expert_hidden_size"])
        inter_dim = int(c["moe_intermediate_size"])
        limit = float(c["swiglu_limit"])
        projections = ("up_proj", "gate_proj", "down_proj")

        stacked = f"{prefix}.up_proj.weight" in self._sources
        per_expert = not stacked and f"{prefix}.0.up_proj.weight" in self._sources
        if not stacked and not per_expert:
            raise ValueError(
                f"{prefix}: expected stacked 3D NVFP4 tensors "
                f"({prefix}.{{gate,up,down}}_proj.{{weight,weight_scale,weight_scale_2,input_scale}}) "
                f"or per-expert 2D NVFP4 tensors ({prefix}.{{0..{count - 1}}}.{{gate,up,down}}_proj.*)"
            )

        vectors: dict[tuple[str, str], torch.Tensor] = {}
        if stacked:
            for proj in projections:
                for suffix in ("input_scale", "weight_scale_2"):
                    value = self._sources[f"{prefix}.{proj}.{suffix}"]
                    if (
                        value.dtype != torch.float32
                        or value.shape != (count,)
                        or not bool((torch.isfinite(value) & (value > 0)).all())
                    ):
                        raise ValueError(
                            f"{prefix}.{proj}.{suffix}: expected positive finite FP32 [{count}] scales"
                        )
                    vectors[proj, suffix] = value
        else:
            expert_prefixes = tuple(f"{prefix}.{i}" for i in range(count))
            for proj in projections:
                for suffix in ("input_scale", "weight_scale_2"):
                    vals: list[float] = []
                    for ep in expert_prefixes:
                        key = f"{ep}.{proj}.{suffix}"
                        if key not in self._sources:
                            raise ValueError(f"{key}: missing NVFP4 expert {suffix}")
                        src = self._sources[key]
                        if src.dtype != torch.float32 or src.numel() != 1:
                            raise ValueError(
                                f"{key}: expected FP32 scalar {suffix}, got {src.dtype} {tuple(src.shape)}"
                            )
                        val = float(src.item())
                        if not (math.isfinite(val) and val > 0.0):
                            raise ValueError(f"{key}: expected positive finite FP32 {suffix}, got {val!r}")
                        vals.append(val)
                    vectors[proj, suffix] = torch.tensor(vals, dtype=torch.float32)

        for suffix in ("input_scale", "weight_scale_2"):
            if not torch.equal(vectors["up_proj", suffix], vectors["gate_proj", suffix]):
                raise ValueError(f"{prefix}: gate_proj and up_proj {suffix} must match for fused NVFP4")

        scale_vectors = (
            vectors["up_proj", "weight_scale_2"],
            vectors["down_proj", "weight_scale_2"],
            vectors["up_proj", "input_scale"].reciprocal(),
            vectors["down_proj", "input_scale"].reciprocal(),
        )
        load_kwargs = {
            "hidden_size": lat_dim,
            "intermediate_size": inter_dim,
            "intermediate_range": (
                self.shard.partition(inter_dim, alignment=16) if self.shard.world_size > 1 else None
            ),
            "format": "nvfp4",
            "activation_mode": "a16",
            "a4_prefill": bool(self._a4_prefill_enabled()),
            "swiglu_limit": limit,
            "swiglu_clamp_after_silu": False,
            "scale_compression": self.expert_scale_compression,
            "scale_scratch": self._scale_scratch(),
            "scale_vectors": scale_vectors,
        }
        if not stacked:
            return self.load_fp4_experts(expert_prefixes, **load_kwargs)

        aliases = []
        expert_prefixes = tuple(f"{prefix}._e{i}" for i in range(count))
        try:
            for proj in projections:
                for suffix in ("weight", "weight_scale", "weight_scale_2"):
                    tensor = self._sources[f"{prefix}.{proj}.{suffix}"]
                    if tensor.shape[0] != count:
                        raise ValueError(f"{prefix}.{proj}.{suffix}: expected {count} experts")
                    for i, ep in enumerate(expert_prefixes):
                        alias = f"{ep}.{proj}.{suffix}"
                        self._sources[alias] = tensor[i]
                        aliases.append(alias)
            return self.load_fp4_experts(expert_prefixes, **load_kwargs)
        finally:
            for alias in aliases:
                del self._sources[alias]

    def load_layer(self, layer: int) -> LayerWeights:
        p = f"model.layers.{layer}"
        is_idx = self.config.is_indexed(layer)
        allow_dense = self._quantize_target_dense
        attention = self._load_attention(
            f"{p}.self_attn",
            fuse_gate=True,
            indexer_prefix=f"{p}.self_attn.compressed_indexer" if is_idx else None,
            allow_mxfp8=allow_dense,
            allow_o_proj_mxfp8=self._quantize_dsa_o_proj if is_idx else allow_dense,
            split_swa_kv_b=not is_idx,
            quantize_swa_kv_b_mxfp8=(not is_idx and self.swa_kv_quantization == "mxfp8"),
            shard_heads=self.full_tp2,
        )
        indexer = (
            self._load_indexer(
                f"{p}.self_attn.compressed_indexer",
                fused_inputs=attention["fused_indexer_projs"],
            )
            if is_idx
            else None
        )
        if not self.config.is_sparse_mlp(layer):
            dense_inter = int(self.config.text["intermediate_size"])
            dense_range = self.shard.partition(dense_inter, alignment=32) if self.full_tp2 else None
            mlp: DenseMLPWeights | LatentMoEWeights = DenseMLPWeights(
                mlp=MLPWeights(
                    self._load_opt_mxfp8_group(
                        (f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"),
                        row_ranges=(dense_range, dense_range),
                        allow=allow_dense,
                    ),
                    self._load_opt_mxfp8(f"{p}.mlp.down_proj", columns=dense_range, allow=allow_dense),
                ),
                post_fc2_norm=self.load_tensor(f"{p}.mlp.post_fc2_norm.weight"),
            )
        else:
            shared_inter = int(self.config.text["moe_intermediate_size"])
            shared_range = self.shard.partition(shared_inter, alignment=32) if self.full_tp2 else None
            mlp = LatentMoEWeights(
                router=self.load_tensor(f"{p}.mlp.gate.weight"),
                correction=persistent_copy(
                    self.load_tensor(f"{p}.mlp.gate.e_score_correction_bias", temporary=True).float()
                ),
                down_proj=self._load_opt_mxfp8(f"{p}.mlp.routed_expert_down_proj", allow=allow_dense),
                up_proj=self._load_opt_mxfp8(f"{p}.mlp.routed_expert_up_proj", allow=allow_dense),
                experts=self._load_nvfp4_experts(f"{p}.mlp.experts"),
                shared=MLPWeights(
                    self._load_opt_mxfp8_group(
                        (f"{p}.mlp.shared_experts.gate_proj", f"{p}.mlp.shared_experts.up_proj"),
                        row_ranges=(shared_range, shared_range),
                        allow=allow_dense,
                    ),
                    self._load_opt_mxfp8(
                        f"{p}.mlp.shared_experts.down_proj", columns=shared_range, allow=allow_dense
                    ),
                ),
                combine_norm=self.load_tensor(f"{p}.mlp.combine_output_norm.weight"),
                experts_a4_prefill=self._a4_prefill_enabled(),
                experts_a4_prefill_terms=self.expert_prefill_terms if self._a4_prefill_enabled() else None,
            )

        residual = {
            "attn_fn": self.load_tensor(f"{p}.hc_attn_layer.hc_pre.hc_fn", dtype=torch.float32),
            "attn_base": self.load_tensor(f"{p}.hc_attn_layer.hc_pre.hc_base", dtype=torch.float32),
            "attn_scale": self.load_tensor(f"{p}.hc_attn_layer.hc_pre.hc_scale", dtype=torch.float32),
            "mlp_fn": self.load_tensor(f"{p}.hc_mlp_layer.hc_pre.hc_fn", dtype=torch.float32),
            "mlp_base": self.load_tensor(f"{p}.hc_mlp_layer.hc_pre.hc_base", dtype=torch.float32),
            "mlp_scale": self.load_tensor(f"{p}.hc_mlp_layer.hc_pre.hc_scale", dtype=torch.float32),
            "input_norm": self.load_tensor(f"{p}.input_layernorm.weight"),
            "post_attn_norm": self.load_tensor(f"{p}.post_attention_layernorm.weight"),
        }

        engram = None
        if layer in self.config.engram_layers:
            ep = f"{p}.engram_layer"
            kv_prefixes = tuple(f"{ep}.key_projs.{hc}" for hc in range(HC_MULT)) + (f"{ep}.value_proj",)
            if self.shard_engram:
                h0, h1 = self.shard.partition(ENGRAM_HEADS, alignment=1)
                col_range = (h0 * 96, h1 * 96)
                keep_bias = self.shard.rank == 0
            else:
                h0, h1 = 0, ENGRAM_HEADS
                col_range = None
                keep_bias = True
            engram = {
                "unified_pre_gamma": self.load_tensor(f"{ep}.unified_pre_gamma"),
                "head_range": (h0, h1),
                "sharded": bool(self.shard_engram),
            }
            if self._same_linear_format(kv_prefixes) and self.linear_format(kv_prefixes[0]) != "block_fp8":
                biases = tuple(
                    self.load_tensor(f"{kp}.bias", temporary=True)
                    if keep_bias
                    else torch.zeros_like(self.load_tensor(f"{kp}.bias", temporary=True))
                    for kp in kv_prefixes
                )
                engram["kv_proj"] = self._load_opt_mxfp8_group(
                    kv_prefixes, column_range=col_range, allow=allow_dense
                )
                engram["kv_bias"] = persistent_cat(biases, dim=0)
            else:
                engram["value_proj"] = self._load_opt_mxfp8(
                    f"{ep}.value_proj", columns=col_range, allow=allow_dense
                )
                vb = self.load_tensor(f"{ep}.value_proj.bias", temporary=not keep_bias)
                engram["value_proj.bias"] = vb if keep_bias else persistent_copy(torch.zeros_like(vb))
                for hc in range(HC_MULT):
                    engram[f"key_projs.{hc}"] = self._load_opt_mxfp8(
                        f"{ep}.key_projs.{hc}", columns=col_range, allow=allow_dense
                    )
                    kb = self.load_tensor(f"{ep}.key_projs.{hc}.bias", temporary=not keep_bias)
                    engram[f"key_projs.{hc}.bias"] = kb if keep_bias else persistent_copy(torch.zeros_like(kb))
            for local_h, h in enumerate(range(h0, h1)):
                engram[f"lookup_per_head_norms.{local_h}"] = self.load_tensor(
                    f"{ep}.lookup_per_head_norms.{h}.weight"
                )
            for hc in range(HC_MULT):
                engram[f"norm_key.{hc}"] = self.load_tensor(f"{ep}.norm_key.{hc}.weight")
                engram[f"norm_query.{hc}"] = self.load_tensor(f"{ep}.norm_query.{hc}.weight")
                engram[f"unified_per_hc_scales.{hc}"] = self.load_tensor(f"{ep}.unified_per_hc_scales.{hc}")

        return LayerWeights(attention=attention, indexer=indexer, mlp=mlp, residual=residual, engram=engram)

    def load_dfly(self) -> DFlyWeights:
        draft_cfg = self.config.draft
        assert draft_cfg is not None
        dp = "model.dfly_layers"
        allow = self._quantize_draft_dense
        bf12 = self._pack_draft_bf12
        nvfp4 = self._quantize_draft_nvfp4
        dfly_mlp_range = (
            self.shard.partition(draft_cfg.intermediate_size, alignment=32) if self.shard_draft else None
        )
        layers = tuple(
            DFlyLayerWeights(
                attention=self._load_attention(
                    f"{dp}.{i}.self_attn",
                    fuse_gate=True,
                    allow_mxfp8=allow,
                    allow_bf12=bf12,
                    allow_nvfp4=nvfp4,
                    require_post_proj_norm=draft_cfg.attn_post_proj_norm,
                    shard_heads=self.shard_draft,
                ),
                mlp=MLPWeights(
                    self._load_opt_mxfp8_group(
                        (f"{dp}.{i}.mlp.gate_proj", f"{dp}.{i}.mlp.up_proj"),
                        row_ranges=(dfly_mlp_range, dfly_mlp_range),
                        allow=allow,
                        bf12=bf12,
                        nvfp4=nvfp4,
                    ),
                    self._load_opt_mxfp8(
                        f"{dp}.{i}.mlp.down_proj", columns=dfly_mlp_range, allow=allow, bf12=bf12, nvfp4=nvfp4
                    ),
                ),
                input_norm=self.load_tensor(f"{dp}.{i}.input_layernorm.weight"),
                post_attn_norm=self.load_tensor(f"{dp}.{i}.post_attention_layernorm.weight"),
            )
            for i in range(draft_cfg.layers)
        )
        mtp_gate1 = (
            self.load_tensor(f"{dp}.mtp_fusion.gate1")
            if draft_cfg.mtp_fusion == "fuse012"
            else None
        )
        mtp_gate2 = (
            self.load_tensor(f"{dp}.mtp_fusion.gate2")
            if draft_cfg.mtp_fusion == "fuse012"
            else None
        )
        hc_hidden_norm = hc_embed_norm = hc_gate_up = hc_down = None
        if draft_cfg.enable_hidden_correction:
            hc_hidden_norm = self.load_tensor(f"{dp}.hidden_correction.hidden_norm.weight")
            hc_embed_norm = self.load_tensor(f"{dp}.hidden_correction.embed_norm.weight")
            hc_gate_up = self._load_opt_mxfp8_group(
                (f"{dp}.hidden_correction.gate_proj", f"{dp}.hidden_correction.up_proj"),
                allow=allow,
                bf12=bf12,
                nvfp4=nvfp4,
            )
            hc_down = self._load_opt_mxfp8(
                f"{dp}.hidden_correction.down_proj", allow=allow, bf12=bf12, nvfp4=nvfp4
            )
        lc_hidden_norm = lc_embed_norm = lc_gate_up = lc_gate_up_hidden = lc_gate_up_embed = None
        lc_down = lc_out_proj = lc_slot_scale = None
        if draft_cfg.enable_logit_correction:
            lc_hidden_norm = self.load_tensor(f"{dp}.logit_correction.hidden_norm.weight")
            lc_embed_norm = self.load_tensor(f"{dp}.logit_correction.embed_norm.weight")
            lc_gate_up_hidden, lc_gate_up_embed = self._load_split_lc_gate_up(
                f"{dp}.logit_correction.gate_proj",
                f"{dp}.logit_correction.up_proj",
                allow=allow,
                bf12=bf12,
                nvfp4=nvfp4,
            )
            if lc_gate_up_hidden is None:
                lc_gate_up = self._load_opt_mxfp8_group(
                    (f"{dp}.logit_correction.gate_proj", f"{dp}.logit_correction.up_proj"),
                    allow=allow,
                    bf12=bf12,
                    nvfp4=nvfp4,
                )
            lc_down = self._load_opt_mxfp8(
                f"{dp}.logit_correction.down_proj", allow=allow, bf12=bf12, nvfp4=nvfp4
            )
            lc_out_rows = self.shard.padded_partition(VOCABULARY, alignment=64) if self.shard_draft else None
            lc_out_proj = self._load_opt_mxfp8(
                f"{dp}.logit_correction.out_proj", rows=lc_out_rows, allow=allow, bf12=bf12, nvfp4=nvfp4
            )
            slot_scale_key = f"{dp}.logit_correction.slot_scale"
            if slot_scale_key in self._sources:
                lc_slot_scale = self.load_tensor(slot_scale_key)
                if draft_cfg.logit_correction_num_slots is not None and lc_slot_scale.shape != (
                    draft_cfg.logit_correction_num_slots,
                ):
                    raise ValueError(
                        f"{slot_scale_key}: expected shape ({draft_cfg.logit_correction_num_slots},), "
                        f"got {tuple(lc_slot_scale.shape)}"
                    )
            elif draft_cfg.logit_correction_num_slots is not None:
                raise ValueError(
                    f"missing required DFly2.1 tensor {slot_scale_key!r} for "
                    f"dfly_logit_correction_num_slots={draft_cfg.logit_correction_num_slots}"
                )
        conf_w = (
            self.load_tensor(f"{dp}.confidence_head.proj.weight")
            if f"{dp}.confidence_head.proj.weight" in self._sources
            else None
        )
        conf_b = (
            self.load_tensor(f"{dp}.confidence_head.proj.bias")
            if f"{dp}.confidence_head.proj.bias" in self._sources
            else None
        )
        return DFlyWeights(
            layers=layers,
            final_norm=self.load_tensor(f"{dp}.final_norm.weight"),
            mtp_enorm=self.load_tensor(f"{dp}.mtp_fusion.enorm.weight"),
            mtp_hnorm=self.load_tensor(f"{dp}.mtp_fusion.hnorm.weight"),
            mtp_eh_proj=self._load_opt_mxfp8(
                f"{dp}.mtp_fusion.eh_proj", allow=allow, bf12=bf12, nvfp4=nvfp4
            ),
            mtp_gate=self.load_tensor(f"{dp}.mtp_fusion.gate"),
            mtp_gate1=mtp_gate1,
            mtp_gate2=mtp_gate2,
            hc_hidden_norm=hc_hidden_norm,
            hc_embed_norm=hc_embed_norm,
            hc_gate_up=hc_gate_up,
            hc_down=hc_down,
            lc_hidden_norm=lc_hidden_norm,
            lc_embed_norm=lc_embed_norm,
            lc_gate_up=lc_gate_up,
            lc_gate_up_hidden=lc_gate_up_hidden,
            lc_gate_up_embed=lc_gate_up_embed,
            lc_down=lc_down,
            lc_out_proj=lc_out_proj,
            lc_slot_scale=lc_slot_scale,
            confidence_weight=conf_w,
            confidence_bias=conf_b,
        )

    def load_vision(self) -> dict[str, object]:
        """Load and pack SigLIP2 + vit.perceive weights once so all vision graphs share them.

        SigLIP2 stays at its checkpoint precision regardless of ``online_mxfp8`` because deep
        SigLIP2 blocks produce ~1e3 activation outliers that degrade sharply under online MXFP8.
        """
        vcfg = self.config.vision
        assert vcfg is not None
        h = vcfg.hidden_size
        out_h = vcfg.out_hidden_size
        pixel_w = 3 * vcfg.patch_size * vcfg.patch_size
        packed: dict[str, object] = {
            "patch_w": self.load_tensor("vit.embeddings.patch_embedding.weight").reshape(h, pixel_w),
            "patch_b": self.load_tensor("vit.embeddings.patch_embedding.bias"),
            "pos_embed": persistent_copy(
                self.load_tensor("vit.embeddings.position_embedding.weight", temporary=True)[1:].contiguous()
            ),
            "before_rms": self.load_tensor("vit.perceive.norm.weight"),
            "conv0_w": self.load_tensor("vit.perceive.proj.0.weight").reshape(4 * h, 4 * h),
            "conv0_b": self.load_tensor("vit.perceive.proj.0.bias"),
            "conv2_w": self.load_tensor("vit.perceive.proj.2.weight").reshape(out_h, 4 * h),
            "conv2_b": self.load_tensor("vit.perceive.proj.2.bias"),
            "vit.perceive.image_newline": self.load_tensor("vit.perceive.image_newline"),
        }
        blocks = []
        for i in range(vcfg.num_hidden_layers):
            p = f"vit.layers.{i}"
            q_b, k_b, v_b = self.load_tensors(
                (f"{p}.self_attn.q_proj.bias", f"{p}.self_attn.k_proj.bias", f"{p}.self_attn.v_proj.bias"),
                temporary=True,
            )
            blocks.append(
                {
                    "ln1_w": self.load_tensor(f"{p}.input_layernorm.weight"),
                    "ln1_b": self.load_tensor(f"{p}.input_layernorm.bias"),
                    "qkv_w": self._load_opt_mxfp8_group(
                        (f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"),
                        allow=False,
                    ),
                    "qkv_b": persistent_cat((q_b, k_b, v_b), dim=0),
                    "o_w": self._load_opt_mxfp8(f"{p}.self_attn.o_proj", allow=False),
                    "o_b": self.load_tensor(f"{p}.self_attn.o_proj.bias"),
                    "ln2_w": self.load_tensor(f"{p}.post_attention_layernorm.weight"),
                    "ln2_b": self.load_tensor(f"{p}.post_attention_layernorm.bias"),
                    "fc1_w": self._load_opt_mxfp8(f"{p}.mlp.dense_h_to_4h", allow=False),
                    "fc1_b": self.load_tensor(f"{p}.mlp.dense_h_to_4h.bias"),
                    "fc2_w": self._load_opt_mxfp8(f"{p}.mlp.dense_4h_to_h", allow=False),
                    "fc2_b": self.load_tensor(f"{p}.mlp.dense_4h_to_h.bias"),
                }
            )
        packed["blocks"] = tuple(blocks)
        return packed
