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
    assert ns1 == {"dual_nvfp4_decode": True}
    assert ns2 == {"dual_nvfp4_decode": True, "lm_head_quantization": "mxfp8"}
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
        ("nemochonk-flash", 8, "mxfp8", 527_155_520),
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
