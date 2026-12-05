# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact scalar cases for budget, total ordering, and invalid cohorts."""

import random

import pytest

from tests.components.causal_prefix_oracle import allocate


def test_zero_confidence_spends_budget_and_physical_slots_break_ties():
    assert allocate([[0.] * 3] * 2, [9, 2], [True] * 2, [True] * 2, [4] * 2, 5, 10)[0] == [2, 3]
    assert allocate([[-0.], [0.]], [0, 1], [True] * 2, [True] * 2, [2] * 2, 3, 2)[0] == [1, 2]


def test_pending_only_limits_and_unused_budget():
    assert allocate([[1.] * 3] * 2, [0, 1], [True] * 2, [True] * 2, [1, 2], 8, 2)[0] == [1, 2]
    assert allocate([[float("nan")]], [-1], [False], [False], [-99], 0, 1) == ([0], [False])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), -0.01, 1.01])
def test_invalid_confidence_beyond_admitted_cap_fails_whole_cohort(bad):
    assert allocate([[1., bad], [1., 1.]], [0, 1], [True] * 2, [True] * 2, [1, 3], 5, 2) == ([0, 0], [False, False])


@pytest.mark.parametrize("slots,valid,limits,budget", [([0, 0], [True, True], [2, 2], 4),
    ([0, 2], [True, True], [2, 2], 4), ([0, 1], [True, False], [2, 2], 4),
    ([0, 1], [True, True], [0, 2], 4), ([0, 1], [True, True], [2, 3], 4),
    ([0, 1], [True, True], [2, 2], 1)])
def test_invalid_identity_bounds_or_pending_budget_fails(slots, valid, limits, budget):
    assert allocate([[1.], [1.]], slots, [True] * 2, valid, limits, budget, 2) == ([0, 0], [False, False])


def test_slot_permutation_preserves_allocation_and_capacity():
    rng = random.Random(197)
    for _ in range(200):
        batch, depth = 8, 7
        confidence = [[rng.choice([0., -0., 1., .5, rng.random()]) for _ in range(depth)] for _ in range(batch)]
        slots = rng.sample(range(64), batch)
        submitted = [rng.choice([False, True]) for _ in range(batch)]
        limits = [rng.randint(1, depth + 1) for _ in range(batch)]
        budget = rng.randint(sum(submitted), batch * (depth + 1))
        lengths, valid = allocate(confidence, slots, submitted, [True] * batch, limits, budget, 64)
        permutation = rng.sample(range(batch), batch)
        moved = allocate([confidence[i] for i in permutation], [slots[i] for i in permutation],
                         [submitted[i] for i in permutation], [True] * batch,
                         [limits[i] for i in permutation], budget, 64)
        assert moved == ([lengths[i] for i in permutation], [valid[i] for i in permutation])
        assert sum(lengths) == min(budget, sum(limits[i] for i in range(batch) if submitted[i]))


def test_physical_budget_can_exceed_shallow_proposal_capacity():
    assert allocate([[1.]] * 32, list(range(32)), [True] * 32, [True] * 32,
                    [2] * 32, 128, 32) == ([2] * 32, [True] * 32)


def test_constructor_cuda_depth_bounds_accept_fake_cuda():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation

    def build(device, depth):
        confidence = torch.empty((2, depth), dtype=torch.float32, device=device)
        return PreparedCausalPrefixAllocation(confidence,
            torch.empty(2, dtype=torch.int64, device=device),
            torch.empty(2, dtype=torch.bool, device=device),
            torch.empty(2, dtype=torch.bool, device=device),
            torch.empty(2, dtype=torch.int32, device=device),
            torch.empty(2, dtype=torch.int32, device=device),
            torch.empty(2, dtype=torch.bool, device=device), token_capacity=16, request_capacity=2)

    with pytest.raises(ValueError, match="CUDA"):
        build("cpu", 1)
    with FakeTensorMode():
        build("cuda", 1)
        build("cuda", 32)
        for depth in (0, (1 << 31) - 1):
            with pytest.raises(ValueError, match="depth"):
                build("cuda", depth)


@pytest.mark.parametrize("min_survival", [0.0, 0.05, 0.15, 0.35, 0.99, 1.0])
def test_min_survival_thresholds_preserve_pending_floor_and_monotonicity(min_survival):
    confidence = [[0.9, 0.5, 0.4, 0.3], [0.2, 0.2, 0.2, 0.2], [0.0, 0.0, 0.0, 0.0]]
    lengths, valid = allocate(confidence, [0, 1, 2], [True, True, True], [True, True, True],
                              [5, 5, 5], 15, 4, min_survival=min_survival)
    assert valid == [True, True, True]
    assert all(1 <= length <= 5 for length in lengths)
    expected = {0.0: [5, 5, 5], 0.05: [5, 2, 1], 0.15: [4, 2, 1], 0.35: [3, 1, 1], 0.99: [1, 1, 1], 1.0: [1, 1, 1]}
    assert lengths == expected[min_survival]


def test_min_survival_zero_preserves_signed_zero_order_and_positive_prunes_both():
    import math
    from hyperflare_recipes.components.causal_prefix import _min_survival_bits

    assert allocate([[-0.0], [0.0]], [0, 1], [True, True], [True, True], [2, 2], 3, 2, min_survival=0.0) == ([1, 2], [True, True])
    assert allocate([[-0.0], [0.0]], [0, 1], [True, True], [True, True], [2, 2], 3, 2, min_survival=1e-300) == ([1, 1], [True, True])
    tiny = math.ldexp(1.0, -1074)
    assert _min_survival_bits(tiny) == 1
    assert allocate([[0.0], [1.0]], [0, 1], [True, True], [True, True], [2, 2], 4, 2, min_survival=tiny) == ([1, 2], [True, True])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), -0.01, 1.01, True, False, "0.1"])
def test_min_survival_invalid_values_rejected(bad):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation, _min_survival_bits

    with pytest.raises(ValueError, match="min_survival"):
        _min_survival_bits(bad)
    with FakeTensorMode():
        confidence = torch.empty((2, 3), dtype=torch.float32, device="cuda")
        with pytest.raises(ValueError, match="min_survival"):
            PreparedCausalPrefixAllocation(
                confidence,
                torch.empty(2, dtype=torch.int64, device="cuda"),
                torch.empty(2, dtype=torch.bool, device="cuda"),
                torch.empty(2, dtype=torch.bool, device="cuda"),
                torch.empty(2, dtype=torch.int32, device="cuda"),
                torch.empty(2, dtype=torch.int32, device="cuda"),
                torch.empty(2, dtype=torch.bool, device="cuda"),
                token_capacity=8,
                request_capacity=2,
                min_survival=bad,
            )


def test_deepseek41_draft_min_survival_parameter_validation_and_manifest():
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    ctx = ParameterContext()
    base = DeepSeek41Parameters(speculation=SpeculationParameters(draft_tokens=7))
    base.validate(ctx)
    assert base.draft_min_survival == 0.0
    assert all(k != "speculation.draft_min_survival" for k, _, _ in base.manifest_parameters(ctx))
    assert base.to_dict(ctx)["speculation"]["draft_min_survival"] == 0.0

    tuned = DeepSeek41Parameters(speculation=SpeculationParameters(draft_tokens=7), draft_min_survival=0.10)
    tuned.validate(ctx)
    entries = {k: (scope, val) for k, scope, val in tuned.manifest_parameters(ctx)}
    assert entries["speculation.draft_min_survival"] == (ParameterScope.COMBINE, 0.10)
    assert tuned.to_dict(ctx)["speculation"]["draft_min_survival"] == 0.10

    no_spec = DeepSeek41Parameters(speculation=None, draft_min_survival=0.10)
    with pytest.raises(UsageError, match="--draft-min-survival"):
        no_spec.validate(ctx)

    for bad in (float("nan"), float("inf"), -0.1, 1.1, True):
        with pytest.raises(ValueError, match="draft_min_survival"):
            DeepSeek41Parameters(speculation=SpeculationParameters(draft_tokens=7), draft_min_survival=bad)
