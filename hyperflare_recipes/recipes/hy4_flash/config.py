# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validated Hy4-flash text, Engram, DFly2, and SigLIP2 vision configuration."""

from __future__ import annotations

import fnmatch
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ignition.preparation.quantization import linear_format, quantized_layers

VOCABULARY = 120832
HIDDEN_SIZE = 3072
HC_MULT = 4
Q_LORA_RANK = 1024
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 192
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 256
SPARSE_HEADS = 32
SWA_HEADS = 64
SWA_WINDOW = 512
INDEX_HEADS = 16
INDEX_HEAD_DIM = 128
INDEX_KPOOL = 4
INDEX_TOPK = 2048
GROUP_TOPK = INDEX_TOPK // INDEX_KPOOL
ENGRAM_HEADS = 16
ENGRAM_HEAD_DIM = 96
ENGRAM_WIDTH = ENGRAM_HEADS * ENGRAM_HEAD_DIM
ENGRAM_MAX_NGRAM = 3
ENGRAM_HEADS_PER_NGRAM = 8
IMAGE_START_TOKEN = 120118
IMAGE_END_TOKEN = 120119
IMAGE_TOKEN = 120120
IMAGE_NEWLINE_TOKEN = 120121
VIDEO_TOKEN = 120124


def dense_activation_mode(session) -> str:
    """Retain BF16 activations for dense MXFP8 projections unless quantized activations are requested."""
    return "quantized" if getattr(session, "native_dense_activations", False) else "a16"


# Minimum weight element count for MXFP8 W8A8 activation quantization on SM120/SM121.
# Large SWA/Sparse/Layer-0 projections (>= 14M weights) gain 1.5x-1.85x on SM120 FP8
# Tensor Cores during chunked prefill (M up to 4096) and unlock fused sigmoid-mul
# quantization, while smaller projections (shared MLP <= 9.4M, sparse q_b 8.4M) stay in
# BF16 activations (W8A16) to preserve exact prefill logits. During speculative
# verification, those same large projections (>= 14M weights) use auto mode so B=1/2
# (M <= 16) stay in exact W8A16 TC-GEMV while B=4/6/8 (M = 32..64) unlock W8A8 FP8
# Tensor Cores instead of hitting the W8A16 GEMV cliff.
_PREFILL_W8A8_MIN_WEIGHT_ELEMENTS = 14_000_000
_VERIFY_AUTO_W8A8_MIN_WEIGHT_ELEMENTS = 14_000_000


def prefill_dense_activation_mode(session, *, mode: str, weight) -> str:
    """Select W8A8 on large MXFP8 prefill projections (>= 14M) and auto on large verify shapes (>= 14M)."""
    if getattr(session, "native_dense_activations", False):
        return "quantized"
    if mode not in ("prefill", "verify") or isinstance(weight, type(None)):
        return "a16"
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    if not isinstance(weight, MXFP8LinearWeight):
        return "a16"
    elements = int(weight.in_features) * int(weight.out_features)
    if mode == "prefill" and elements >= _PREFILL_W8A8_MIN_WEIGHT_ELEMENTS:
        return "quantized"
    if mode == "verify" and elements >= _VERIFY_AUTO_W8A8_MIN_WEIGHT_ELEMENTS:
        return "auto"
    return "a16"


@dataclass(frozen=True)
class DFlyConfig:
    layers: int
    intermediate_size: int
    mask_token_id: int
    target_kv_layers: tuple[int, ...]
    target_index_layers: tuple[int, ...]
    target_index_topk: int
    heads: int = SPARSE_HEADS
    rms_norm_eps: float = 1e-5
    mtp_fusion: str = "slot0"
    enable_hidden_correction: bool = True
    hidden_correction_intermediate_size: int | None = HIDDEN_SIZE
    enable_logit_correction: bool = False
    logit_correction_rank: int | None = None
    logit_correction_intermediate_size: int | None = None
    logit_correction_num_slots: int | None = None
    sample_from_anchor: bool = False
    attn_post_proj_norm: bool = True
    block_size: int | None = None

    def query_width(self, verify_width: int) -> int:
        if verify_width < 2:
            raise ValueError(f"DFly verify_width must be >= 2, got {verify_width}")
        return verify_width - 1 if self.sample_from_anchor else verify_width

    @property
    def slot_offset(self) -> int:
        return 0 if self.sample_from_anchor else 1


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    patch_size: int
    max_image_size: int
    spatial_merge_size: int
    out_hidden_size: int
    layer_norm_eps: float
    rms_norm_eps: float




def _matches_ignore_pattern(name: str, pattern: str) -> bool:
    if pattern.startswith("re:"):
        return bool(re.search(pattern[3:], name))
    return fnmatch.fnmatchcase(name, pattern)


def _is_ignored(name: str, patterns: tuple[str, ...]) -> bool:
    if any(_matches_ignore_pattern(name, p) for p in patterns):
        return True
    if ".mlp.experts." in name:
        per_expert = name.replace(".mlp.experts.", ".mlp.experts.0.", 1)
        if any(_matches_ignore_pattern(per_expert, p) for p in patterns):
            return True
    return False


def _candidate_linear_names(raw: Mapping) -> tuple[str, ...]:
    """Return canonical Hy4-flash linear module prefixes (stacked names represent routed experts)."""
    text = raw.get("text_config", raw)
    num_layers = int(text.get("num_hidden_layers", 42))
    layer_types = text.get("layer_types") or ()
    mlp_types = text.get("mlp_layer_types")
    engram_layers = {int(x) - 1 for x in (text.get("engram_layer_ids") or ())}

    names: list[str] = ["lm_head"]
    for i in range(num_layers):
        p = f"model.layers.{i}"
        is_idx = (
            i < len(layer_types)
            and layer_types[i] in ("indexed_attention", "deepseek_sparse_attention")
        )
        for proj in ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "linear_gate", "o_proj"):
            names.append(f"{p}.self_attn.{proj}")
        if is_idx:
            for proj in (
                "query_projection",
                "token_key_projection",
                "head_weight_projection",
                "key_value_projection",
                "key_gate_projection",
            ):
                names.append(f"{p}.self_attn.compressed_indexer.{proj}")
        is_sparse_mlp = (i > 0) if mlp_types is None else (i < len(mlp_types) and mlp_types[i] == "sparse")
        if not is_sparse_mlp:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                names.append(f"{p}.mlp.{proj}")
        else:
            names.append(f"{p}.mlp.gate")
            names.append(f"{p}.mlp.routed_expert_down_proj")
            names.append(f"{p}.mlp.routed_expert_up_proj")
            for proj in ("gate_proj", "up_proj", "down_proj"):
                names.append(f"{p}.mlp.shared_experts.{proj}")
                names.append(f"{p}.mlp.experts.{proj}")
        if i in engram_layers:
            for hc in range(HC_MULT):
                names.append(f"{p}.engram_layer.key_projs.{hc}")
            names.append(f"{p}.engram_layer.value_proj")

    dfly_layers = raw.get("dfly_num_hidden_layers")
    if isinstance(dfly_layers, int) and dfly_layers > 0:
        for i in range(dfly_layers):
            dp = f"model.dfly_layers.{i}"
            for proj in ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "linear_gate", "o_proj"):
                names.append(f"{dp}.self_attn.{proj}")
            for proj in ("gate_proj", "up_proj", "down_proj"):
                names.append(f"{dp}.mlp.{proj}")
        names.append("model.dfly_layers.mtp_fusion.eh_proj")
        names.append("model.dfly_layers.confidence_head.proj")
        for corr in ("hidden_correction", "logit_correction"):
            for proj in ("gate_proj", "up_proj", "down_proj", "out_proj"):
                names.append(f"model.dfly_layers.{corr}.{proj}")

    vcfg = raw.get("vision_config")
    if isinstance(vcfg, Mapping):
        v_layers = int(vcfg.get("num_hidden_layers", 27))
        for i in range(v_layers):
            vp = f"vit.layers.{i}"
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                names.append(f"{vp}.self_attn.{proj}")
            for proj in ("dense_h_to_4h", "dense_4h_to_h"):
                names.append(f"{vp}.mlp.{proj}")
    return tuple(names)


def resolve_hy4_quantization(raw: Mapping) -> dict[str, dict] | None:
    """Resolve ModelOpt MIXED_PRECISION or standard ModelOpt NVFP4 (ignore-glob) metadata."""
    quant = raw.get("quantization_config")
    if quant is None:
        return None
    if not isinstance(quant, Mapping):
        raise ValueError(f"unsupported Hy4-flash quantization_config: {quant!r}")
    method = quant.get("quant_method")
    algo = quant.get("quant_algo")
    if method in ("modelopt", "modelopt_mixed") and algo == "MIXED_PRECISION":
        return dict(quantized_layers(raw))
    if method == "modelopt" and algo == "NVFP4":
        if quant.get("kv_cache_quant_algo") is not None or quant.get("kv_cache_scheme") is not None:
            raise ValueError("Hy4-flash NVFP4 requires unquantized KV cache")
        top_group = quant.get("group_size")
        if top_group is not None and top_group != 16:
            raise ValueError(f"Hy4-flash NVFP4 requires group_size=16, got {top_group!r}")
        groups = quant.get("config_groups")
        if groups is not None:
            group_0 = groups.get("group_0") if isinstance(groups, Mapping) else None
            weights = group_0.get("weights") if isinstance(group_0, Mapping) else None
            if (
                not isinstance(weights, Mapping)
                or weights.get("num_bits") != 4
                or weights.get("group_size") != 16
                or weights.get("type") not in (None, "float")
            ):
                raise ValueError("Hy4-flash NVFP4 config_groups.group_0 requires 4-bit float group_size=16 weights")
        elif top_group != 16:
            raise ValueError("Hy4-flash NVFP4 requires group_size=16")
        raw_ignore = quant.get("ignore") if "ignore" in quant else quant.get("exclude_modules", ())
        if raw_ignore is None:
            raw_ignore = ()
        if not isinstance(raw_ignore, (list, tuple)) or any(not isinstance(p, str) for p in raw_ignore):
            raise ValueError("Hy4-flash NVFP4 ignore/exclude_modules must be a list of glob strings")
        patterns = tuple(raw_ignore)
        entry = {"quant_algo": "NVFP4", "group_size": 16}
        return {
            name: entry
            for name in _candidate_linear_names(raw)
            if not _is_ignored(name, patterns)
        }
    raise ValueError(f"unsupported Hy4-flash quantization_config: {quant!r}")


@dataclass(frozen=True)
class ModelConfig:
    raw: dict
    text: dict
    sparse_layers: tuple[int, ...]
    swa_layers: tuple[int, ...]
    engram_layers: tuple[int, ...]  # 0-based layer indices: (1, 11, 21, 31)
    engram_head_vocab_sizes: dict[int, tuple[int, ...]]  # keyed by 0-based layer index
    rope_theta_indexed: float
    rope_theta_sliding: float
    mrope_section: tuple[int, int, int]
    quantized: dict[str, dict] | None
    draft: DFlyConfig | None
    vision: VisionConfig | None

    @property
    def layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    def is_indexed(self, layer: int) -> bool:
        return layer in self.sparse_layers

    def is_sparse_mlp(self, layer: int) -> bool:
        types = self.text.get("mlp_layer_types")
        return (layer > 0) if types is None else (types[layer] == "sparse")

    def linear_format(self, prefix: str) -> str:
        if self.quantized is None or prefix not in self.quantized:
            return "bfloat16"
        return linear_format(self.quantized, prefix)

    @classmethod
    def load(cls, metadata_path: Path, *, manifest=None) -> ModelConfig:
        raw = json.loads((Path(metadata_path) / "config.json").read_text())
        return cls.from_dict(raw, manifest=manifest)

    @classmethod
    def from_dict(cls, raw: dict, *, manifest=None) -> ModelConfig:
        if raw.get("model_type") != "hy_v4_flash":
            raise ValueError(f"expected model_type='hy_v4_flash', got {raw.get('model_type')!r}")
        text = raw.get("text_config", raw)

        expected_dims = (
            ("vocab_size", VOCABULARY),
            ("hidden_size", HIDDEN_SIZE),
            ("num_hidden_layers", 42),
            ("hc_mult", HC_MULT),
            ("q_lora_rank", Q_LORA_RANK),
            ("kv_lora_rank", KV_LORA_RANK),
            ("qk_nope_head_dim", QK_NOPE_HEAD_DIM),
            ("qk_rope_head_dim", QK_ROPE_HEAD_DIM),
            ("v_head_dim", V_HEAD_DIM),
            ("num_attention_heads", SPARSE_HEADS),
            ("n_routed_experts", 512),
            ("num_experts_per_tok", 16),
            ("routed_expert_hidden_size", 1536),
            ("moe_intermediate_size", 1536),
            ("intermediate_size", 13824),
        )
        for key, expected in expected_dims:
            if int(text.get(key, -1)) != expected:
                raise ValueError(f"Hy4-flash config {key}={text.get(key)!r} differs from {expected}")

        if int(text.get("swa_num_attention_heads", -1)) != SWA_HEADS:
            raise ValueError(f"Hy4-flash requires swa_num_attention_heads={SWA_HEADS}")
        if int(text.get("sliding_window", -1)) != SWA_WINDOW:
            raise ValueError(f"Hy4-flash requires sliding_window={SWA_WINDOW}")
        for required_key in (
            "rms_norm_eps",
            "hc_eps",
            "hc_magnitude",
            "routed_scaling_factor",
            "norm_topk_prob",
            "swiglu_limit",
            "eos_token_id",
            "engram_pad_id",
            "engram_seed",
        ):
            if required_key not in text:
                raise ValueError(f"Hy4-flash text_config is missing required key {required_key!r}")
        for pos_key in ("rms_norm_eps", "hc_eps", "hc_magnitude", "swiglu_limit"):
            val = float(text[pos_key])
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Hy4-flash text_config {pos_key} must be positive and finite, got {val!r}")
        if not math.isfinite(float(text["routed_scaling_factor"])):
            raise ValueError("Hy4-flash text_config routed_scaling_factor must be finite")

        layer_types = text.get("layer_types")
        if not isinstance(layer_types, list) or len(layer_types) != 42:
            raise ValueError("Hy4-flash text_config requires a 42-entry layer_types list")
        sparse_layers = tuple(
            i for i, t in enumerate(layer_types) if t in ("indexed_attention", "deepseek_sparse_attention")
        )
        swa_layers = tuple(i for i, t in enumerate(layer_types) if t == "sliding_attention")
        if len(sparse_layers) != 12 or len(swa_layers) != 30:
            raise ValueError(
                f"Hy4-flash requires 12 indexed_attention and 30 sliding_attention layers, "
                f"got {len(sparse_layers)} indexed and {len(swa_layers)} sliding"
            )

        engram_ids_1based = tuple(int(x) for x in (text.get("engram_layer_ids") or ()))
        engram_layers = tuple(x - 1 for x in engram_ids_1based)
        head_vocab_sizes: dict[int, tuple[int, ...]] = {}
        raw_hvs = text.get("engram_layer_head_vocab_sizes") or {}
        for lid_1 in engram_ids_1based:
            orders = raw_hvs.get(str(lid_1))
            if not isinstance(orders, list) or len(orders) != ENGRAM_MAX_NGRAM - 1:
                raise ValueError(f"invalid engram_layer_head_vocab_sizes for layer {lid_1}")
            flat_list: list[int] = []
            for order_index, order in enumerate(orders):
                if (
                    not isinstance(order, list)
                    or len(order) != ENGRAM_HEADS_PER_NGRAM
                    or any(type(p) is not int or p <= 0 for p in order)
                ):
                    raise ValueError(
                        f"Hy4-flash Engram layer {lid_1} order {order_index + 2} requires "
                        f"{ENGRAM_HEADS_PER_NGRAM} positive integer hash moduli"
                    )
                flat_list.extend(order)
            head_vocab_sizes[lid_1 - 1] = tuple(flat_list)

        rp = text.get("rope_parameters")
        if not isinstance(rp, dict):
            raise ValueError("Hy4-flash text_config requires rope_parameters")
        idx_rp = rp.get("indexed_attention") or rp.get("deepseek_sparse_attention")
        swa_rp = rp.get("sliding_attention")
        if not isinstance(idx_rp, dict) or not isinstance(swa_rp, dict):
            raise ValueError("Hy4-flash rope_parameters must declare indexed_attention and sliding_attention")
        if "rope_theta" not in idx_rp or "rope_theta" not in swa_rp or "mrope_section" not in idx_rp:
            raise ValueError("Hy4-flash rope_parameters must declare rope_theta and mrope_section")
        rope_theta_indexed = float(idx_rp["rope_theta"])
        rope_theta_sliding = float(swa_rp["rope_theta"])
        if not (math.isfinite(rope_theta_indexed) and rope_theta_indexed > 0.0) or not (
            math.isfinite(rope_theta_sliding) and rope_theta_sliding > 0.0
        ):
            raise ValueError("Hy4-flash rope_theta values must be positive and finite")
        half = QK_ROPE_HEAD_DIM // 2
        raw_mrope = idx_rp["mrope_section"]
        if not isinstance(raw_mrope, (list, tuple)) or len(raw_mrope) != 3 or any(
            type(v) is not int or v <= 0 for v in raw_mrope
        ):
            raise ValueError(f"invalid mrope_section {raw_mrope!r}")
        mrope = (raw_mrope[0], raw_mrope[1], raw_mrope[2])
        if sum(mrope) != half or mrope[1] * 3 > half + 1 or mrope[2] * 3 > half:
            raise ValueError(
                f"invalid mrope_section {mrope!r}: must sum to {half} and fit interleaved axis bounds"
            )

        quantized = resolve_hy4_quantization(raw)

        draft = None
        dfly_layers = raw.get("dfly_num_hidden_layers")
        if dfly_layers is not None:
            if type(dfly_layers) is not int or dfly_layers != 5:
                raise ValueError(f"Hy4-flash DFly2 requires dfly_num_hidden_layers == 5, got {dfly_layers!r}")
            if raw.get("dfly_attn_causal", True) is not True:
                raise ValueError("Hy4-flash DFly2 requires dfly_attn_causal == True")
            if bool(raw.get("dfly_enable_ihc", False)):
                raise ValueError("Hy4-flash DFly2 requires dfly_enable_ihc == False")
            if raw.get("dfly_mlp_type", "dense") != "dense":
                raise ValueError(f"Hy4-flash DFly2 requires dense FFN layers, got {raw.get('dfly_mlp_type')!r}")
            if bool(raw.get("dfly_has_own_lm_head", False)):
                raise ValueError("Hy4-flash DFly2 shares the target lm_head; dfly_has_own_lm_head=True is unsupported")
            kv_targets = tuple(int(x) for x in raw["dfly_target_kv_layers"])
            idx_targets = raw["dfly_target_index_layer"]
            idx_targets = (
                (int(idx_targets),) * dfly_layers
                if isinstance(idx_targets, int)
                else tuple(int(x) for x in idx_targets)
            )
            if len(kv_targets) != dfly_layers or len(idx_targets) != dfly_layers:
                raise ValueError("DFly2 target KV/index layer counts must match dfly_num_hidden_layers")
            if any(layer not in sparse_layers for layer in kv_targets) or any(
                layer not in sparse_layers for layer in idx_targets
            ):
                raise ValueError("DFly2 target KV and index layers must be sparse indexed layers")
            dfly_inter = int(raw.get("dfly_intermediate_size") or 9216)
            if manifest is not None and "model.dfly_layers.0.mlp.gate_proj.weight" in manifest.tensors:
                dfly_inter = int(manifest.tensors["model.dfly_layers.0.mlp.gate_proj.weight"].shape[0])
            if "dfly_mask_token_id" not in raw or "dfly_target_index_topk" not in raw:
                raise ValueError("DFly2 config requires dfly_mask_token_id and dfly_target_index_topk")
            dfly_topk = raw["dfly_target_index_topk"]
            if type(dfly_topk) is not int or dfly_topk != INDEX_TOPK:
                raise ValueError(
                    f"Hy4-flash DFly2 requires dfly_target_index_topk == {INDEX_TOPK}, got {dfly_topk!r}"
                )

            use_fuse012 = raw.get("dfly_use_mtp_fuse012")
            if use_fuse012 is not None and type(use_fuse012) is not bool:
                raise ValueError(f"dfly_use_mtp_fuse012 must be boolean, got {use_fuse012!r}")
            mtp_fusion = raw.get("dfly_mtp_fusion")
            if mtp_fusion is None:
                mtp_fusion = "fuse012" if use_fuse012 is True else "slot0"
            if mtp_fusion not in ("slot0", "fuse012"):
                raise ValueError(f"DFly2 dfly_mtp_fusion must be 'slot0' or 'fuse012', got {mtp_fusion!r}")

            enable_lc = raw.get("dfly_enable_logit_correction", False)
            if type(enable_lc) is not bool:
                raise ValueError(f"dfly_enable_logit_correction must be boolean, got {enable_lc!r}")
            enable_hc_raw = raw.get("dfly_enable_hidden_correction")
            if enable_hc_raw is not None and type(enable_hc_raw) is not bool:
                raise ValueError(f"dfly_enable_hidden_correction must be boolean, got {enable_hc_raw!r}")
            enable_hc = (not enable_lc) if enable_hc_raw is None else enable_hc_raw
            if enable_hc and enable_lc:
                raise ValueError("DFly2 cannot enable both hidden_correction and logit_correction")

            hc_inter: int | None = None
            if enable_hc:
                hc_inter = int(raw.get("dfly_hidden_correction_intermediate_size") or HIDDEN_SIZE)
                if manifest is not None and "model.dfly_layers.hidden_correction.gate_proj.weight" in manifest.tensors:
                    hc_inter = int(manifest.tensors["model.dfly_layers.hidden_correction.gate_proj.weight"].shape[0])
                if hc_inter < 1:
                    raise ValueError(f"DFly2 hidden_correction_intermediate_size must be positive, got {hc_inter!r}")

            lc_rank: int | None = None
            lc_inter: int | None = None
            lc_slots: int | None = None
            if enable_lc:
                raw_rank = raw.get("dfly_logit_correction_rank")
                if raw_rank is None and manifest is not None and "model.dfly_layers.logit_correction.down_proj.weight" in manifest.tensors:
                    raw_rank = int(manifest.tensors["model.dfly_layers.logit_correction.down_proj.weight"].shape[0])
                if type(raw_rank) is not int or raw_rank < 1:
                    raise ValueError(f"DFly2 dfly_logit_correction_rank must be positive int, got {raw_rank!r}")
                lc_rank = raw_rank
                raw_lc_inter = raw.get("dfly_logit_correction_intermediate_size")
                if raw_lc_inter is None:
                    raw_lc_inter = HIDDEN_SIZE
                if manifest is not None and "model.dfly_layers.logit_correction.gate_proj.weight" in manifest.tensors:
                    raw_lc_inter = int(manifest.tensors["model.dfly_layers.logit_correction.gate_proj.weight"].shape[0])
                if type(raw_lc_inter) is not int or raw_lc_inter < 1:
                    raise ValueError(
                        f"DFly2 dfly_logit_correction_intermediate_size must be positive int, got {raw_lc_inter!r}"
                    )
                lc_inter = raw_lc_inter
                raw_lc_slots = raw.get("dfly_logit_correction_num_slots")
                if raw_lc_slots is None and manifest is not None and "model.dfly_layers.logit_correction.slot_scale" in manifest.tensors:
                    raw_lc_slots = int(manifest.tensors["model.dfly_layers.logit_correction.slot_scale"].shape[0])
                if raw_lc_slots is not None:
                    if type(raw_lc_slots) is not int or raw_lc_slots < 1:
                        raise ValueError(
                            f"DFly2 dfly_logit_correction_num_slots must be positive int, got {raw_lc_slots!r}"
                        )
                    lc_slots = raw_lc_slots

            sample_from_anchor = raw.get("dfly_sample_from_anchor", False)
            if type(sample_from_anchor) is not bool:
                raise ValueError(f"dfly_sample_from_anchor must be boolean, got {sample_from_anchor!r}")
            attn_post_proj_norm = raw.get("dfly_attn_post_proj_norm", True)
            if attn_post_proj_norm is None:
                attn_post_proj_norm = True
            if type(attn_post_proj_norm) is not bool:
                raise ValueError(f"dfly_attn_post_proj_norm must be boolean, got {attn_post_proj_norm!r}")
            raw_dfly_eps = raw.get("dfly_rms_norm_eps", text["rms_norm_eps"])
            dfly_eps = float(raw_dfly_eps)
            if not math.isfinite(dfly_eps) or dfly_eps <= 0.0:
                raise ValueError(f"dfly_rms_norm_eps must be positive and finite, got {raw_dfly_eps!r}")
            raw_block_size = raw.get("dfly_block_size")
            if raw_block_size is not None and (type(raw_block_size) is not int or raw_block_size < 2):
                raise ValueError(f"dfly_block_size must be an integer >= 2, got {raw_block_size!r}")

            draft = DFlyConfig(
                layers=dfly_layers,
                intermediate_size=dfly_inter,
                mask_token_id=int(raw["dfly_mask_token_id"]),
                target_kv_layers=kv_targets,
                target_index_layers=idx_targets,
                target_index_topk=dfly_topk,
                rms_norm_eps=dfly_eps,
                mtp_fusion=mtp_fusion,
                enable_hidden_correction=enable_hc,
                hidden_correction_intermediate_size=hc_inter,
                enable_logit_correction=enable_lc,
                logit_correction_rank=lc_rank,
                logit_correction_intermediate_size=lc_inter,
                logit_correction_num_slots=lc_slots,
                sample_from_anchor=sample_from_anchor,
                attn_post_proj_norm=attn_post_proj_norm,
                block_size=raw_block_size,
            )

        vision = None
        vcfg = raw.get("vision_config")
        if isinstance(vcfg, dict):
            expected_vision = (
                ("hidden_size", 1152),
                ("intermediate_size", 4304),
                ("num_hidden_layers", 27),
                ("num_attention_heads", 16),
                ("patch_size", 16),
                ("max_image_size", 2048),
                ("spatial_merge_size", 2),
                ("out_hidden_size", HIDDEN_SIZE),
            )
            for key, expected in expected_vision:
                if int(vcfg.get(key, -1)) != expected:
                    raise ValueError(f"Hy4-flash vision_config {key}={vcfg.get(key)!r} differs from {expected}")
            if "rms_norm_eps" not in vcfg:
                raise ValueError("Hy4-flash vision_config requires rms_norm_eps")
            vision = VisionConfig(
                hidden_size=1152,
                intermediate_size=4304,
                num_hidden_layers=27,
                num_attention_heads=16,
                patch_size=16,
                max_image_size=2048,
                spatial_merge_size=2,
                out_hidden_size=HIDDEN_SIZE,
                layer_norm_eps=float(vcfg.get("layer_norm_eps", 1e-6)),
                rms_norm_eps=float(vcfg["rms_norm_eps"]),
            )

        return cls(
            raw=raw,
            text=text,
            sparse_layers=sparse_layers,
            swa_layers=swa_layers,
            engram_layers=engram_layers,
            engram_head_vocab_sizes=head_vocab_sizes,
            rope_theta_indexed=rope_theta_indexed,
            rope_theta_sliding=rope_theta_sliding,
            mrope_section=mrope,
            quantized=quantized,
            draft=draft,
            vision=vision,
        )
