# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA verification for temperature-invariant non-peeking draft confidence and GDN tail safety."""

from __future__ import annotations

import math
import os

import pytest
import torch

from ignition.components.sampling import DeviceRequestState as RequestState, RUNNING
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit
from hyperflare_recipes.components.recurrent import DeltaMetadata

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@torch.no_grad()
def test_draft_sampling_confidence_non_peeking_temp_invariant_and_overflow_safe():
    device = torch.device("cuda", 0)
    batch, vocab, support = 2, 1024, 16
    req = RequestState.allocate(device, vocab_size=vocab, capacity=4)
    req.status[:batch] = RUNNING
    req.generation[:batch] = 1
    req.top_k[:batch] = 16
    req.parameters[:batch, 1] = 0.95  # top_p
    req.parameters[:batch, 2] = 0.0   # min_p
    req.parameters[:batch, 3] = 1.0   # repetition
    req.parameters[:batch, 4] = 0.0   # presence
    req.parameters[:batch, 5] = 0.0   # frequency

    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    gens = torch.tensor([1, 1], dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    cand_prefix = torch.zeros((batch, 4), dtype=torch.int64, device=device)
    logits_dummy = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
    shortlist_ids = torch.arange(support, dtype=torch.int64, device=device).unsqueeze(0).expand(batch, support).contiguous()

    # Row 0: peaked logits; Row 1: flat / uncertain logits.
    raw_scores = torch.tensor([
        [8.0, 2.0, 1.0, 0.5, 0.1, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0, -4.5, -5.0],
        [1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.4],
    ], dtype=torch.float32, device=device)

    ref_confs = []
    for r in range(batch):
        p = torch.softmax(raw_scores[r].double(), dim=0)
        ent = -(p * torch.log(p)).sum().item()
        ref_confs.append(math.exp(-ent))

    def make_sampler(*, with_conf: bool):
        seed = torch.tensor([111, 222], dtype=torch.int64, device=device)
        off = torch.tensor([0, 0], dtype=torch.int64, device=device)
        samp = torch.zeros(batch, dtype=torch.int64, device=device)
        dist = PreparedDraftDistribution(
            logits_dummy.clone(), req, slots, gens, live, cand_prefix,
            prefix_offset=0, seed=seed, offset=off, sampled=samp,
        )
        dist.bind_shortlist_scores(raw_scores.clone(), shortlist_ids.clone())
        if with_conf:
            dist.bind_confidence(torch.zeros(batch, dtype=torch.float32, device=device))
        dist.prepare()
        dist.functional()
        return dist

    s_base = make_sampler(with_conf=False)
    s_conf = make_sampler(with_conf=True)

    # Missing confidence buffer when WRITE_CONFIDENCE=True must fail loudly.
    scr_missing = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in s_conf.layout.items()}
    with pytest.raises(ValueError, match="confidence"):
        s_conf.run(
            scr_missing, shortlist_scores=raw_scores, shortlist_ids=shortlist_ids,
            candidates=cand_prefix, seed=torch.tensor([42, 99], dtype=torch.int64, device=device),
            offset=torch.tensor([4, 8], dtype=torch.int64, device=device),
            sampled=torch.zeros(batch, dtype=torch.int64, device=device),
        )

    for temp in (0.0, 0.01, 0.7, 1.0, 1.5):
        req.parameters[:batch, 0] = temp
        seed = torch.tensor([42, 99], dtype=torch.int64, device=device)
        off = torch.tensor([4, 8], dtype=torch.int64, device=device)
        samp_b = torch.zeros(batch, dtype=torch.int64, device=device)
        samp_c = torch.zeros(batch, dtype=torch.int64, device=device)
        conf_out = torch.zeros(batch, dtype=torch.float32, device=device)

        scr_b = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in s_base.layout.items()}
        scr_c = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in s_conf.layout.items()}
        pb = s_base.run(
            scr_b, shortlist_scores=raw_scores, shortlist_ids=shortlist_ids,
            candidates=cand_prefix, seed=seed, offset=off, sampled=samp_b,
        )
        pc = s_conf.run(
            scr_c, shortlist_scores=raw_scores, shortlist_ids=shortlist_ids,
            candidates=cand_prefix, seed=seed, offset=off, sampled=samp_c, confidence=conf_out,
        )
        torch.cuda.synchronize()

        # Bitwise parity of proposal sampling outputs with WRITE_CONFIDENCE disabled vs enabled.
        assert torch.equal(samp_b, samp_c), f"Sampled mismatch at T={temp}"
        assert torch.equal(pb, pc), f"Probabilities mismatch at T={temp}"
        assert torch.equal(scr_b["valid"], scr_c["valid"]), f"Valid mismatch at T={temp}"

        # Temperature-invariant exp(-H(raw_q)) accuracy across both model-card [0.7, 1.0] and [0.0, 1.5].
        for r in range(batch):
            err = abs(conf_out[r].item() - ref_confs[r])
            assert err < 2e-5, f"T={temp} row={r}: conf={conf_out[r].item():.6f} vs ref={ref_confs[r]:.6f}"

        # Non-peeking invariance: changing Philox seed/offset leaves confidence bitwise identical.
        conf_seed2 = torch.zeros(batch, dtype=torch.float32, device=device)
        samp_c2 = torch.zeros(batch, dtype=torch.int64, device=device)
        scr_c2 = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in s_conf.layout.items()}
        s_conf.run(
            scr_c2, shortlist_scores=raw_scores, shortlist_ids=shortlist_ids,
            candidates=cand_prefix, seed=seed + 777777, offset=off + 123,
            sampled=samp_c2, confidence=conf_seed2,
        )
        torch.cuda.synchronize()
        assert torch.equal(conf_out, conf_seed2), f"Confidence depended on RNG draw at T={temp}"

    # Invalid / NaN row must output finite 0.0 confidence rather than NaN.
    bad_scores = raw_scores.clone()
    bad_scores[1, 0] = float("nan")
    req.parameters[:batch, 0] = 1.0
    conf_bad = torch.full((batch,), -1.0, dtype=torch.float32, device=device)
    scr_bad = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in s_conf.layout.items()}
    s_conf.run(
        scr_bad, shortlist_scores=bad_scores, shortlist_ids=shortlist_ids,
        candidates=cand_prefix, seed=torch.tensor([1, 2], dtype=torch.int64, device=device),
        offset=torch.tensor([0, 0], dtype=torch.int64, device=device),
        sampled=torch.zeros(batch, dtype=torch.int64, device=device), confidence=conf_bad,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(conf_bad).all()
    assert conf_bad[1].item() == 0.0


@torch.no_grad()
def test_gdn_recovery_commit_truncated_counts_ignore_poisoned_tail():
    device = torch.device("cuda", 0)
    rows, key_heads, val_heads, width = 2, 16, 48, 8
    slots_cap = 4
    backing = torch.zeros((slots_cap, val_heads, 128, 128), dtype=torch.float32, device=device)
    init_state = torch.randn((slots_cap, val_heads, 128, 128), dtype=torch.float32, device=device) * 0.05
    init_state[0].zero_()
    backing.copy_(init_state)

    records = GDNLayerRecords.allocate((0,), rows, device, key_heads=key_heads, value_heads=val_heads, width=width)
    records.delta.normal_(0, 0.01)
    records.keys.normal_(0, 0.01)
    records.decay.fill_(0.95)
    # Poison tail positions >= truncated counts ([3, 1]).
    records.delta[0, 0, :, 3:, :] = float("nan")
    records.delta[0, 1, :, 1:, :] = float("nan")

    meta = DeltaMetadata.allocate(rows, device, verification_columns=width)
    meta.state_indices[0, 0] = 1
    meta.state_indices[1, 0] = 2
    meta.num_seqs.fill_(2)
    counts = torch.tensor([3, 1], dtype=torch.int32, device=device)

    commit = PreparedGDNCommit(backing, {0: backing}, records, meta, counts, key_heads=key_heads, value_heads=val_heads)
    commit.functional(session=None, dynamic_metadata=True)
    commit(counts, records=records, metadata=meta)
    torch.cuda.synchronize()

    assert torch.isfinite(backing[1]).all()
    assert torch.isfinite(backing[2]).all()
    assert torch.equal(backing[3], init_state[3])
    assert torch.equal(backing[0], init_state[0])
