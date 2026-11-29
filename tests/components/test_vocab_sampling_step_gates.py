# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess
import sys

import torch


def test_proposal_gates_and_verification_reads_on_cpu():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_proposal_gates():
    from hyperflare_recipes.components.vocabulary_sampling import _prepare_proposal_step_gates

    limits = torch.tensor([1, 5, 3, 0], dtype=torch.int32)
    valid = torch.ones((4, 7), dtype=torch.bool)
    tokens = torch.full((4, 7), 9, dtype=torch.int64)
    confidence = torch.ones((4, 7))
    gates = torch.full((7, 4), -1, dtype=torch.int32)
    _prepare_proposal_step_gates[(1,)](
        limits, valid, tokens, confidence, gates,
        None, None, None, None, None,
        BATCH=4, WIDTH=7, ACTIVE_STEPS=7, BATCH_PAD=4, STEP_PAD=8, HAS_CONFIDENCE=True,
    )
    expected = torch.arange(7)[None, :] < torch.tensor([0, 4, 2, 0])[:, None]
    assert gates[:, 0].tolist() == [1, 1, 1, 1, 0, 0, 0]
    assert (gates[:, 1:] == -1).all()
    assert torch.equal(valid, expected)
    assert torch.equal(tokens, 9 * expected)
    assert torch.equal(confidence, expected.float())

    # Liveness enforcement: non-running, stale generation, duplicate slots, and row >= live_rows
    # are masked to zero limits even if nonzero limits remain in Limits.
    limits_live = torch.tensor([3, 8, 8, 8, 8, 8, 0, 0], dtype=torch.int32)
    slots = torch.tensor([0, 1, 2, 3, 3, 4, 5, 6], dtype=torch.int32)
    generations = torch.tensor([7, 7, 99, 7, 7, 7, 7, 7], dtype=torch.int64)
    live_rows = torch.tensor([5], dtype=torch.int32)
    generation = torch.full((8,), 7, dtype=torch.int64)
    status = torch.tensor([1, 0, 1, 1, 1, 1, 1, 1], dtype=torch.int32)
    valid8 = torch.ones((8, 7), dtype=torch.bool)
    tokens8 = torch.full((8, 7), 5, dtype=torch.int64)
    conf8 = torch.ones((8, 7))
    gates8 = torch.full((7, 4), -1, dtype=torch.int32)
    _prepare_proposal_step_gates[(1,)](
        limits_live, valid8, tokens8, conf8, gates8,
        slots, generations, live_rows, generation, status,
        BATCH=8, WIDTH=7, ACTIVE_STEPS=7, BATCH_PAD=8, STEP_PAD=8,
        CAPACITY=8, RUNNING=1, HAS_CONFIDENCE=True, HAS_LIVENESS=True,
    )
    # Only row 0 is live (limit=3 -> 2 drafts); rows 1 (status=0), 2 (gen mismatch),
    # 3&4 (duplicate slot 3), and 5..7 (row >= live_rows) must all be forced to 0 drafts.
    expected8 = torch.arange(7)[None, :] < torch.tensor([2, 0, 0, 0, 0, 0, 0, 0])[:, None]
    assert gates8[:, 0].tolist() == [1, 1, 0, 0, 0, 0, 0]
    assert torch.equal(valid8, expected8)
    assert torch.equal(tokens8, 5 * expected8)
    assert torch.equal(conf8, expected8.float())

    # BATCH=1 edge case with all-inactive limit=0 and HAS_LIVENESS=True.
    v1 = torch.ones((1, 7), dtype=torch.bool)
    t1 = torch.full((1, 7), 4, dtype=torch.int64)
    g1 = torch.full((7, 4), -1, dtype=torch.int32)
    _prepare_proposal_step_gates[(1,)](
        torch.tensor([0], dtype=torch.int32), v1, t1, None, g1,
        torch.tensor([0], dtype=torch.int32), torch.tensor([7], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32), generation, status,
        BATCH=1, WIDTH=7, ACTIVE_STEPS=7, BATCH_PAD=1, STEP_PAD=8,
        CAPACITY=8, RUNNING=1, HAS_CONFIDENCE=False, HAS_LIVENESS=True,
    )
    assert g1[:, 0].tolist() == [0] * 7
    assert not v1.any()
    assert (t1 == 0).all()


    # Truncated ACTIVE_STEPS < WIDTH clamps drafts to ACTIVE_STEPS and clears unexecuted tail slots.
    v_trunc = torch.ones((4, 7), dtype=torch.bool)
    t_trunc = torch.full((4, 7), 9, dtype=torch.int64)
    c_trunc = torch.ones((4, 7))
    g_trunc = torch.full((7, 4), -1, dtype=torch.int32)
    _prepare_proposal_step_gates[(1,)](
        torch.tensor([8, 3, 1, 0], dtype=torch.int32), v_trunc, t_trunc, c_trunc, g_trunc,
        None, None, None, None, None,
        BATCH=4, WIDTH=7, ACTIVE_STEPS=4, BATCH_PAD=4, STEP_PAD=8, HAS_CONFIDENCE=True,
    )
    expected_trunc = torch.arange(7)[None, :] < torch.tensor([4, 2, 0, 0])[:, None]
    assert g_trunc[:4, 0].tolist() == [1, 1, 1, 1]
    assert (g_trunc[4:, 0] == -1).all()
    assert torch.equal(v_trunc, expected_trunc)
    assert torch.equal(t_trunc, 9 * expected_trunc)
    assert torch.equal(c_trunc, expected_trunc.float())


def _check_verification_masks_skipped_proposals():
    from hyperflare_recipes.components.vocabulary_sampling import _distribution_masses, _selected_records

    target = torch.full((2, 4, 4), 0.25)
    draft = torch.full((2, 3, 4), torch.nan)
    draft[0, 0].fill_(0.25)
    draft_tokens = torch.zeros((2, 3), dtype=torch.int64)
    draft_masses = draft.sum(dim=-1, keepdim=True)
    target_masses = target.sum(dim=-1, keepdim=True)
    limits = torch.tensor([2, 1], dtype=torch.int32)
    records = torch.empty((2, 16))
    partials = torch.empty((2, 4, 3))
    _distribution_masses[(1, 8)](
        target, draft, partials, limits, LOCAL=4, WIDTH=4, BLOCKS=1, BLOCK=4, HAS_LIMITS=True,
    )
    for precomputed in (True, False):
        _selected_records[(2,)](
            torch.zeros(1, dtype=torch.int32), target, draft, draft_tokens,
            partials, target_masses, draft_masses, records, limits, None, None,
            LOCAL=4, WIDTH=4, BLOCKS=1, PAD=1, WORDS=16, PRECOMPUTED_MASSES=precomputed, HAS_LIMITS=True,
        )
        torch.testing.assert_close(records[:, 4:8], torch.tensor([[0.25, 0., 0., 0.], [0., 0., 0., 0.]]))
        torch.testing.assert_close(records[:, 8:12], torch.tensor([[1., 1., 0., 0.], [1., 0., 0., 0.]]))
        torch.testing.assert_close(records[:, 12:16], torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 0.]]))


if __name__ == "__main__":
    _check_proposal_gates()
    _check_verification_masks_skipped_proposals()
