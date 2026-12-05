# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU parameter, manifest, sibling-recipe, and broadcast-layout checks for Qwen3.8 DFlash2 survival truncation."""

from __future__ import annotations

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterScope,
    SpeculationParameters,
)
from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, Qwen38Parameters


def test_qwen38_draft_min_survival_parameter_validation_and_manifest():
    ctx = ParameterContext(gpus=(), world_size=1)
    dflash = SpeculationParameters(
        draft_tokens=7, max_draft_tokens=7, token_capacity=32, method="dflash2", supported_methods=("mtp", "dflash2"),
    )
    mtp = SpeculationParameters(
        draft_tokens=5, max_draft_tokens=7, token_capacity=32, method="mtp", supported_methods=("mtp", "dflash2"),
    )

    p0 = Qwen38Parameters(speculation=dflash, mixed_prefill=MixedPrefillParameters(enabled=False), draft_min_survival=0.0)
    p0.validate(ctx)
    assert all(k != "speculation.draft_min_survival" for k, _, _ in p0.manifest_parameters(ctx))
    assert p0.to_dict(ctx)["speculation"]["draft_min_survival"] == 0.0

    p1 = Qwen38Parameters(speculation=dflash, mixed_prefill=MixedPrefillParameters(enabled=False), draft_min_survival=0.10)
    p1.validate(ctx)
    entries = {k: (scope, val) for k, scope, val in p1.manifest_parameters(ctx)}
    assert entries["speculation.draft_min_survival"] == (ParameterScope.COMBINE, 0.10)
    assert p1.to_dict(ctx)["speculation"]["draft_min_survival"] == 0.10

    # Reject non-DFlash2 speculation and disabled speculation.
    with pytest.raises(UsageError, match="--speculative-method dflash2"):
        Qwen38Parameters(speculation=mtp, draft_min_survival=0.10).validate(ctx)
    with pytest.raises(UsageError, match="--speculative-method dflash2"):
        Qwen38Parameters(speculation=None, draft_min_survival=0.10).validate(ctx)

    # Sibling Qwen4-35B-A3B (MTP-only) stays no-op at 0.0 and rejects positive thresholds.
    qwen4_ctx = ParameterContext(gpus=(), world_size=1, recipe=QWEN4_35B_RECIPE)
    qwen4_default = QWEN4_35B_RECIPE.parameters
    qwen4_default.validate(qwen4_ctx)
    assert all(k != "speculation.draft_min_survival" for k, _, _ in qwen4_default.manifest_parameters(qwen4_ctx))
    with pytest.raises(UsageError, match="--speculative-method dflash2"):
        Qwen38Parameters(speculation=qwen4_default.speculation, draft_min_survival=0.10).validate(qwen4_ctx)

    # Reject out-of-range, non-finite, and boolean values.
    for bad in (-0.01, 1.01, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="draft_min_survival"):
            Qwen38Parameters(speculation=dflash, draft_min_survival=bad)


def test_draft_block_broadcast_layout_toggles_confidence_payload():
    base = PreparedDraftBlockBroadcast.broadcast_layout(4, 7, has_confidence=False)
    assert "confidence" not in base
    with_conf = PreparedDraftBlockBroadcast.broadcast_layout(4, 7, has_confidence=True)
    assert with_conf["confidence"] == ((7, 4), torch.float32)
