"""CPU unit tests for Mistral 5 --dual-nvfp4-decode and MXFP8/NVFP4 --lm-head-quantization."""
from __future__ import annotations

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight
from ignition.parameters import VisionParameters

from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    PreparationConfig,
    _preparation_identities,
)
from hyperflare_recipes.recipes.mistral5.decoder import (
    DecoderScratch,
    _is_mxfp8_weight,
    decoder_gdp_gated_scratch_flags,
)
from hyperflare_recipes.recipes.mistral5.recipe import (
    LMHeadQuantizationParameters,
    Mistral5Parameters,
)


def test_lm_head_quantization_accepts_bf12_mxfp8_nvfp4() -> None:
    for fmt in (None, "bf12", "mxfp8", "nvfp4"):
        params = Mistral5Parameters(
            vision=VisionParameters(language_model_only=True),
            lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization=fmt)
        )
        cfg = PreparationConfig(parameters=params)
        assert cfg.lm_head_quantization == fmt

    with pytest.raises(ValueError, match="lm_head_quantization"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization="int4")
            )
        )


def test_dual_nvfp4_decode_default_and_identity_separation() -> None:
    base_cfg = PreparationConfig(parameters=Mistral5Parameters(vision=VisionParameters(language_model_only=True)))
    assert base_cfg.dual_nvfp4_decode is False

    dual_cfg = PreparationConfig(
        parameters=Mistral5Parameters(vision=VisionParameters(language_model_only=True), dual_nvfp4_decode=True)
    )
    assert dual_cfg.dual_nvfp4_decode is True

    mxfp8_cfg = PreparationConfig(
        parameters=Mistral5Parameters(
            vision=VisionParameters(language_model_only=True),
            dual_nvfp4_decode=True,
            lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization="mxfp8"),
        )
    )

    t0, ns0, i0 = _preparation_identities({"dim": 3072}, ["h0"], base_cfg, 2)
    t1, ns1, i1 = _preparation_identities({"dim": 3072}, ["h0"], dual_cfg, 2)
    t2, ns2, i2 = _preparation_identities({"dim": 3072}, ["h0"], mxfp8_cfg, 2)

    assert ns0 == {}
    assert ns1 == {"dual_nvfp4_decode": True, "dual_nvfp4_decode_all_dense": True}
    assert ns2 == {
        "dual_nvfp4_decode": True,
        "dual_nvfp4_decode_all_dense": True,
        "lm_head_quantization": "mxfp8",
    }
    assert len({t0, t1, t2}) == 3
    assert len({i0, i1, i2}) == 3


def test_dual_nvfp4_decode_rejects_native_dense_activations() -> None:
    from hyperflare_recipes.parameters import NativeDenseActivationsParameters

    with pytest.raises(ValueError, match="native-dense-activations"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                vision=VisionParameters(language_model_only=True),
                dual_nvfp4_decode=True,
                native_dense_activations=NativeDenseActivationsParameters(enabled=True),
            )
        )


def test_is_mxfp8_weight_rejects_non_mxfp8_objects() -> None:
    assert _is_mxfp8_weight(torch.zeros(4, 4)) is False
    assert _is_mxfp8_weight(object()) is False


def test_mixed_prefill_uses_mxfp8_gdp_scratch_for_cuda_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CUDA MXFP8 prefill decision comes from the GDP weight contract and row range."""
    from types import SimpleNamespace

    from tests.mistral5.test_bootstrap import _tiny_mistral5_config

    cfg = _tiny_mistral5_config()
    mx = MXFP8LinearWeight(
        weight=None,
        in_features=cfg.gdp.v_head_dim,
        padded_in_features=cfg.gdp.v_head_dim,
        out_features=cfg.dim,
    )
    weights = SimpleNamespace(
        blocks=(
            SimpleNamespace(spec=SimpleNamespace(is_gdp=True), mixer=SimpleNamespace(wo=mx)),
            SimpleNamespace(spec=SimpleNamespace(is_gdp=False), mixer=SimpleNamespace(wo=mx)),
        )
    )
    monkeypatch.setattr(sm103_projection, "is_sm103", lambda _device: False)

    assert decoder_gdp_gated_scratch_flags(
        weights, 64, 4096, activation_mode="auto", session=None, device="cuda"
    ) == (True, False)


def test_dual_nvfp4_decode_retains_bf16_gated_and_rounded_lm_head_scratch() -> None:
    """The decode scratch keeps BF16 GDP output and the rounded quantized-head workspace."""
    from tests.mistral5.test_bootstrap import _tiny_mistral5_config

    cfg = _tiny_mistral5_config()
    scratch = DecoderScratch.allocate(
        64,
        cfg,
        "meta",
        world_size=1,
        logit_rows=1,
        compute_logits=True,
        include_mxfp8_gdp_gated=False,
        include_bf16_gdp_gated=True,
        allocate_quantized_lm_head=True,
    )

    assert scratch.gdp.gated is not None
    assert scratch.gdp.gated_mx is None
    assert scratch.quantized_lm_head_rounded is not None
    assert scratch.quantized_lm_head_rounded.shape == (1, cfg.vocab_size)


@pytest.mark.parametrize(
    ("alias", "tp", "gdp", "expected"),
    [
        ("nemochonk-nano", 1, None, 693_633_376),
        ("nemochonk-nano", 2, "mxfp8", 905_970_272),
        ("nemochonk-nano", 4, "mxfp8", 460_063_328),
        ("nemochonk-flash", 4, "mxfp8", 1_054_310_720),
        ("nemochonk-flash", 8, "mxfp8", 0),
    ],
)
def test_dual_nvfp4_plans_only_local_converted_projections(alias, tp, gdp, expected):
    from dataclasses import replace
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.mistral5.recipe import GDPQuantizationParameters, RECIPE

    checkpoint = next(c for c in RECIPE.checkpoints if c.alias == alias)
    params = Mistral5Parameters(gdp_quantization=GDPQuantizationParameters(gdp_quantization=gdp))
    dual = replace(params, dual_nvfp4_decode=True)
    ctx = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, world_size=tp, root=params)
    base = params.adjust_weights_bytes(checkpoint.device_bytes, ctx)
    assert dual.adjust_weights_bytes(checkpoint.device_bytes, replace(ctx, root=dual)) - base == expected


def test_dual_nvfp4_flash_validation_accepts_dense_or_gdp_and_local_dir(tmp_path) -> None:
    import json
    from ignition.declaration import Checkpoint
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.mistral5.recipe import (
        DenseQuantizationParameters,
        GDPQuantizationParameters,
        RECIPE,
    )
    from tests.mistral5.test_flash_variant import _flash_params_dict

    flash = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")
    no_mx = Mistral5Parameters(dual_nvfp4_decode=True)
    with pytest.raises(UsageError, match="--dense-quantization mxfp8"):
        no_mx.validate(ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=2, root=no_mx))

    # Dense MXFP8 alone satisfies Flash --dual-nvfp4-decode, including at TP8 where GDP MXFP8 is unsupported.
    dense_only = Mistral5Parameters(
        dense_quantization=DenseQuantizationParameters(dense_quantization="mxfp8"),
        dual_nvfp4_decode=True,
    )
    dense_only.validate(ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=2, root=dense_only))
    dense_only.validate(ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=8, root=dense_only))

    # Local Flash checkpoint directory (custom name, small placeholder device_bytes) is still detected via params.json.
    local_dir = tmp_path / "custom-flash-dir"
    local_dir.mkdir()
    (local_dir / "params.json").write_text(json.dumps(_flash_params_dict()), encoding="utf-8")
    local_cp = Checkpoint(
        alias="custom-local",
        repository=str(local_dir),
        revision="local",
        architecture="Mistral5ForConditionalGeneration",
        stored_bytes=1,
        device_bytes=1,
    )
    with pytest.raises(UsageError, match="--dense-quantization mxfp8"):
        no_mx.validate(ParameterContext(recipe=RECIPE, checkpoint=local_cp, world_size=2, root=no_mx))
    dense_only.validate(ParameterContext(recipe=RECIPE, checkpoint=local_cp, world_size=2, root=dense_only))

    # GDP MXFP8 alone still satisfies Flash --dual-nvfp4-decode.
    gdp_only = Mistral5Parameters(
        gdp_quantization=GDPQuantizationParameters(gdp_quantization="mxfp8"),
        dual_nvfp4_decode=True,
    )
    gdp_only.validate(ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=2, root=gdp_only))


@pytest.mark.parametrize(
    ("tp", "include_mtp", "mtp_local_window", "expected_non_gdp_net", "expected_full_stack_net"),
    [
        (1, True, None, -2_416_082_160, -6_611_696_560),
        (2, True, None, -1_361_411_312, -3_459_218_352),
        (2, False, None, -1_215_429_904, -3_313_236_944),
        (2, True, 64, -1_353_121_012, -3_450_928_052),
        (4, True, None, -834_075_888, -1_882_979_248),
        (8, True, None, -570_408_176, -743_423_216),
    ],
)
def test_dual_nvfp4_flash_planner_accounting(
    tp: int,
    include_mtp: bool,
    mtp_local_window: int | None,
    expected_non_gdp_net: int,
    expected_full_stack_net: int,
) -> None:
    from ignition.parameters import ParameterContext, SpeculationParameters
    from hyperflare_recipes.recipes.mistral5.recipe import (
        DenseQuantizationParameters,
        GDPQuantizationParameters,
        LocalSparkParameters,
        RECIPE,
    )

    flash = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-flash")
    spec = SpeculationParameters(draft_tokens=3 if include_mtp else 0)
    localspark = LocalSparkParameters(mtp_local_window=mtp_local_window)

    base = Mistral5Parameters(speculation=spec, localspark=localspark)
    base_bytes = base.adjust_weights_bytes(
        flash.device_bytes, ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=tp, root=base)
    )

    non_gdp = Mistral5Parameters(
        speculation=spec,
        localspark=localspark,
        dense_quantization=DenseQuantizationParameters(dense_quantization="mxfp8"),
        dual_nvfp4_decode=True,
    )
    non_gdp_bytes = non_gdp.adjust_weights_bytes(
        flash.device_bytes, ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=tp, root=non_gdp)
    )
    assert non_gdp_bytes - base_bytes == expected_non_gdp_net

    full = Mistral5Parameters(
        speculation=spec,
        localspark=localspark,
        gdp_quantization=GDPQuantizationParameters(gdp_quantization="mxfp8"),
        dense_quantization=DenseQuantizationParameters(dense_quantization="mxfp8"),
        lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization="mxfp8"),
        dual_nvfp4_decode=True,
    )
    full_bytes = full.adjust_weights_bytes(
        flash.device_bytes, ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=tp, root=full)
    )
    assert full_bytes - base_bytes == expected_full_stack_net


def test_dual_nvfp4_nano_mtp_inplace_savings_and_dense_latent() -> None:
    from ignition.parameters import ParameterContext, SpeculationParameters
    from hyperflare_recipes.recipes.mistral5.recipe import DenseQuantizationParameters, RECIPE

    nano = next(c for c in RECIPE.checkpoints if c.alias == "nemochonk-nano")
    spec = SpeculationParameters(draft_tokens=3)

    base = Mistral5Parameters(speculation=spec)
    dual = Mistral5Parameters(speculation=spec, dual_nvfp4_decode=True)
    ctx_base = ParameterContext(recipe=RECIPE, checkpoint=nano, world_size=1, root=base)
    ctx_dual = ParameterContext(recipe=RECIPE, checkpoint=nano, world_size=1, root=dual)
    # In-place NVFP4 loading of decode-only MTP projections saves 1,081,320 B vs backbone-only 693,633,376 B.
    assert dual.adjust_weights_bytes(nano.device_bytes, ctx_dual) - base.adjust_weights_bytes(
        nano.device_bytes, ctx_base
    ) == 693_633_376 - 1_081_320

    # Adding --dense-quantization mxfp8 on Nano converts the 28+1 latent down/up pairs too.
    dense_base = Mistral5Parameters(
        speculation=spec,
        dense_quantization=DenseQuantizationParameters(dense_quantization="mxfp8"),
    )
    dense_dual = Mistral5Parameters(
        speculation=spec,
        dense_quantization=DenseQuantizationParameters(dense_quantization="mxfp8"),
        dual_nvfp4_decode=True,
    )
    ctx_db = ParameterContext(recipe=RECIPE, checkpoint=nano, world_size=1, root=dense_base)
    ctx_dd = ParameterContext(recipe=RECIPE, checkpoint=nano, world_size=1, root=dense_dual)
    delta_with_dense = dense_dual.adjust_weights_bytes(nano.device_bytes, ctx_dd) - dense_base.adjust_weights_bytes(
        nano.device_bytes, ctx_db
    )
    assert delta_with_dense > 693_633_376 - 1_081_320


@pytest.mark.parametrize("with_quantization", [False, True])
def test_loader_and_nvfp4_decode_weights_zero_dead_mtp_mxfp8_and_exact_manifest_cpu(
    with_quantization: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decode-only MTP matrices load directly as NVFP4 with zero dead MXFP8 storage and exact manifest views."""
    from dataclasses import dataclass
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views, weight_container
    from hyperflare_recipes.components import vocabulary as vocab_mod
    from hyperflare_recipes.recipes.mistral5 import weights as wmod
    from hyperflare_recipes.recipes.mistral5.bootstrap import _nvfp4_decode_weights
    from hyperflare_recipes.recipes.mistral5.weights import (
        GDPWeights,
        LatentMoEWeights,
        Mistral5Weights,
        SparseMQAWeights,
        UngatedMLPWeights,
    )
    from tests.mistral5.test_dense_quantization import _cpu_loader_for_config, _tiny_mistral5_config

    @weight_container(("values", "scale_mma"))
    @dataclass(frozen=True)
    class _FakeMXFP8Storage:
        values: torch.Tensor
        scale_mma: torch.Tensor
        recipe: str = "mxfp8"

    @weight_container(("values", "scale_mma", "global_scale"))
    @dataclass(frozen=True)
    class _FakeNVFP4Weight:
        values: torch.Tensor
        scale_mma: torch.Tensor
        global_scale: torch.Tensor
        out_features: int
        in_features: int
        recipe: str = "nvfp4"

    def _make_mxfp8(rows: int, cols: int) -> MXFP8LinearWeight:
        return MXFP8LinearWeight(
            weight=_FakeMXFP8Storage(
                values=torch.zeros((rows, cols), dtype=torch.uint8),
                scale_mma=torch.zeros((rows, cols // 32), dtype=torch.uint8),
            ),
            in_features=cols,
            padded_in_features=cols,
            out_features=rows,
        )

    def _make_nvfp4(weight, *, rows_per_chunk: int = 1024, **_kw) -> _FakeNVFP4Weight:
        assert rows_per_chunk == 1024
        if isinstance(weight, MXFP8LinearWeight):
            rows, cols = int(weight.out_features), int(weight.in_features)
        else:
            rows, cols = int(weight.shape[0]), int(weight.shape[1])
        return _FakeNVFP4Weight(
            values=torch.zeros((rows, cols // 2), dtype=torch.uint8),
            scale_mma=torch.zeros((rows, cols // 16), dtype=torch.uint8),
            global_scale=torch.ones((1,), dtype=torch.float32),
            out_features=rows,
            in_features=cols,
        )

    monkeypatch.setattr(
        wmod,
        "quantize_bf16_linear_as_mxfp8",
        lambda w, **_kw: _make_mxfp8(int(w.shape[0]), int(w.shape[1])),
    )
    monkeypatch.setattr(
        wmod,
        "quantize_bf16_with_qscale_to_mxfp8",
        lambda w, _s, **_kw: _make_mxfp8(int(w.shape[0]), int(w.shape[1])),
    )
    monkeypatch.setattr(vocab_mod, "nvfp4_draft_projection", _make_nvfp4)

    cfg = _tiny_mistral5_config(with_quantization=with_quantization)
    dense_mode = None if with_quantization else "mxfp8"
    loader = _cpu_loader_for_config(cfg, dense_quantization=dense_mode)
    loader.nvfp4_mtp_decode_only = True
    loader._nvfp4_decode_only_active = False

    embedding = loader.load_embeddings()
    readout, norm = loader.load_readout()
    lm_head = loader.load_lm_head()
    blocks = tuple(
        loader.load_block(
            spec.block_idx,
            prepare_b12x=False,
            gdp_quantization="mxfp8" if not with_quantization else None,
        )
        for spec in cfg.blocks
    )
    mtp = loader.load_mtp(0, prepare_b12x=False)
    base_weights = Mistral5Weights(
        config=cfg,
        shard=loader.shard,
        embedding=embedding,
        readout_logit=readout,
        norm=norm,
        lm_head=lm_head,
        blocks=blocks,
        mtp=mtp,
        allocated_bytes=0,
    )

    def _is_nvfp4(weight: object) -> bool:
        return (
            getattr(weight, "recipe", None) == "nvfp4"
            and hasattr(weight, "values")
            and hasattr(weight, "scale_mma")
            and hasattr(weight, "global_scale")
        )

    # Base weights.mtp keeps ONLY prefill-shared linear and qkv_proj in MXFP8;
    # all decode-only MTP projections are already NVFP4 (zero dead MXFP8 copies).
    assert isinstance(base_weights.mtp.linear, MXFP8LinearWeight)
    assert isinstance(base_weights.mtp.attention.qkv_proj, MXFP8LinearWeight)
    assert _is_nvfp4(base_weights.mtp.attention.wo)
    assert base_weights.mtp.attention.indexer is not None
    assert _is_nvfp4(base_weights.mtp.attention.indexer.wq_b)
    assert isinstance(base_weights.mtp.ffn, LatentMoEWeights)
    assert _is_nvfp4(base_weights.mtp.ffn.shared_experts.w1)
    assert _is_nvfp4(base_weights.mtp.ffn.shared_experts.w2)
    if with_quantization:
        # Nano default (dense_quantization=None) leaves latent projections BF16.
        assert isinstance(base_weights.mtp.ffn.routed_expert_down_proj, torch.Tensor)
        assert isinstance(base_weights.mtp.ffn.routed_expert_up_proj, torch.Tensor)
    else:
        assert _is_nvfp4(base_weights.mtp.ffn.routed_expert_down_proj)
        assert _is_nvfp4(base_weights.mtp.ffn.routed_expert_up_proj)
    # Router gate, DSA wk_weights_proj, and norms stay BF16.
    assert isinstance(base_weights.mtp.ffn.gate, torch.Tensor)
    assert isinstance(base_weights.mtp.attention.indexer.wk_weights_proj, torch.Tensor)

    decode_weights, decode_projections = _nvfp4_decode_weights(base_weights)
    assert decode_projections is not None
    assert decode_projections.mtp is not None
    assert decode_projections.mtp.linear is not None
    assert decode_projections.mtp.qkv_proj is not None
    assert decode_projections.mtp.wo is None
    assert decode_projections.mtp.wq_b is None
    assert decode_projections.mtp.routed_expert_down_proj is None
    assert decode_projections.mtp.routed_expert_up_proj is None
    assert decode_projections.mtp.w1 is None
    assert decode_projections.mtp.w2 is None

    # All converted backbone and MTP projections in decode_weights are NVFP4; gates/decay/wk stay BF16.
    for block in decode_weights.blocks:
        if isinstance(block.mixer, GDPWeights):
            if with_quantization:
                assert isinstance(block.mixer.wqkv_gate, torch.Tensor)
                assert isinstance(block.mixer.wo, torch.Tensor)
            else:
                assert _is_nvfp4(block.mixer.wqkv_gate)
                assert _is_nvfp4(block.mixer.wo)
            assert isinstance(block.mixer.w_decay_beta, torch.Tensor)
        elif isinstance(block.mixer, SparseMQAWeights):
            assert _is_nvfp4(block.mixer.qkv_proj)
            assert _is_nvfp4(block.mixer.wo)
            assert block.mixer.indexer is not None
            assert _is_nvfp4(block.mixer.indexer.wq_b)
            assert isinstance(block.mixer.indexer.wk_weights_proj, torch.Tensor)
        if isinstance(block.ffn, UngatedMLPWeights):
            assert _is_nvfp4(block.ffn.w1)
            assert _is_nvfp4(block.ffn.w2)
        elif isinstance(block.ffn, LatentMoEWeights):
            assert _is_nvfp4(block.ffn.shared_experts.w1)
            assert _is_nvfp4(block.ffn.shared_experts.w2)
            assert isinstance(block.ffn.gate, torch.Tensor)
            if with_quantization:
                assert isinstance(block.ffn.routed_expert_down_proj, torch.Tensor)
                assert isinstance(block.ffn.routed_expert_up_proj, torch.Tensor)
            else:
                assert _is_nvfp4(block.ffn.routed_expert_down_proj)
                assert _is_nvfp4(block.ffn.routed_expert_up_proj)

    assert decode_weights.mtp is not None
    assert _is_nvfp4(decode_weights.mtp.linear)
    assert _is_nvfp4(decode_weights.mtp.attention.qkv_proj)
    assert decode_weights.mtp.attention.wo is base_weights.mtp.attention.wo
    assert decode_weights.mtp.ffn.shared_experts.w1 is base_weights.mtp.ffn.shared_experts.w1

    # Export manifest declares every tensor once with zero duplicate data pointers and exact byte totals.
    declared = declare_weights(
        {"weights": base_weights, "decode": decode_projections},
        components={"weights.lm_head": "lm_head", "weights.mtp": "mtp", "decode.mtp": "mtp"},
        layers=("blocks",),
    )
    all_views = list(declared_views(declared))
    decode_views = [tensor for name, _, tensor, _, _ in all_views if name.startswith("decode.")]
    mtp_decode_entries = [(name, comp) for name, _, _, comp, _ in all_views if name.startswith("decode.mtp.")]
    assert decode_views
    assert len({t.data_ptr() for _, _, t, _, _ in all_views}) == len(all_views)
    assert sum(t.nbytes for t in decode_views) == decode_weights.allocated_bytes - base_weights.allocated_bytes
    assert mtp_decode_entries
    assert all(comp == "misc" for _, comp in mtp_decode_entries)
    mtp_decode_names = [name for name, _ in mtp_decode_entries]
    assert any(".linear." in name for name in mtp_decode_names)
    assert any(".qkv_proj." in name for name in mtp_decode_names)
    assert not any(".wo." in name or ".w1." in name or ".w2." in name for name in mtp_decode_names)


def test_prepared_mtp_binds_prefill_weights_separately_from_decode_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """PreparedMistral5MTP wires MXFP8 prefill_weights to prefill/absorb lanes and NVFP4 weights to decode lanes."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.mistral5 import mtp as mtp_mod
    from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights
    from tests.mistral5.test_dense_quantization import _tiny_mistral5_config

    cfg = _tiny_mistral5_config(with_quantization=False)
    captured: list[tuple[str, object]] = []

    class _FakeLane:
        def __init__(self, *, rows, weights, **kwargs):
            self.rows = rows
            captured.append(("lane", weights))

    class _FakeCacheWriteLane:
        def __init__(self, *, weights, **kwargs):
            captured.append(("cache_write", weights))

        def cache_write_buffers(self):
            return SimpleNamespace(rows=lambda _cap: None)

    monkeypatch.setattr(mtp_mod, "_MTPLane", _FakeLane)
    monkeypatch.setattr(mtp_mod, "_MTPCacheWriteLane", _FakeCacheWriteLane)
    monkeypatch.setattr(mtp_mod, "_ensure_clamped_relu2_experts", lambda experts, _cfg: experts)
    monkeypatch.setattr(mtp_mod.PreparedMistral5MTP, "_get_init_rollout_prog", lambda self, *_a, **_kw: None)
    monkeypatch.setattr(mtp_mod.PreparedMistral5MTP, "_get_advance_rollout_prog", lambda self, *_a, **_kw: None)

    def _stub_mtp_weights() -> SimpleNamespace:
        return SimpleNamespace(
            attention=SimpleNamespace(indexer=object()),
            ffn=LatentMoEWeights(
                shortcut_read_logit=None,
                shortcut_norm=None,
                gate=torch.empty(1),
                router_biases=torch.empty(1),
                routed_expert_down_proj=torch.empty(1),
                routed_expert_norm=torch.empty(1),
                routed_expert_up_proj=torch.empty(1),
                experts=object(),
                shared_experts=object(),
            ),
            global_kv_tap=None,
        )

    decode_mtp = _stub_mtp_weights()
    prefill_mtp = _stub_mtp_weights()
    pool = SimpleNamespace(pages=8, device=torch.device("cpu"))
    head = torch.empty((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16)
    emb = torch.empty((cfg.vocab_size, cfg.dim), dtype=torch.bfloat16)

    mtp_mod.PreparedMistral5MTP(
        cfg,
        decode_mtp,
        emb,
        head,
        pool,
        max_batch_size=2,
        max_prefill_tokens=16,
        decode_batch_capacities=(1, 2),
        absorb_capacities=(4,),
        prefill_cache_only=True,
        prefill_weights=prefill_mtp,
    )

    # First two lanes are decode (2, 1) -> decode_mtp; cache_write prefill + absorb(4) -> prefill_mtp.
    assert [kind for kind, _ in captured] == ["lane", "lane", "cache_write", "cache_write"]
    assert captured[0][1] is decode_mtp
    assert captured[1][1] is decode_mtp
    assert captured[2][1] is prefill_mtp
    assert captured[3][1] is prefill_mtp
