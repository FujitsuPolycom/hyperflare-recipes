# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for DeepSeek V4.1 draft-time advisory Engram prefetch and packed-speculation wiring."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from b12x.sequence import engram as b12x_engram

from hyperflare_recipes.components.dspark import SpeculativePreparation
from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import engram as ds_engram
from ignition.components import engram as core_engram
from ignition.components.engram import EngramInputs, PreparedEngramRequests
from ignition.preparation.runtime_core import FileSource


def _make_tables(tmp_path, *, layers=(1, 14), world=4, rank=0, tokens=128, with_prefetch=True):
    geometry = b12x_engram.build_geometry(layer_ids=layers, base_table_size=101, compressed_vocab_size=32)
    staged_heads = 24 // world if world > 1 else 24
    ts = torch.zeros((2, 3 * len(layers)), dtype=torch.int64)
    timings = SimpleNamespace(
        timestamps=ts,
        frame=torch.zeros((1,), dtype=torch.int32),
        buffers=lambda: {"readiness_timestamps": ts},
    )
    sources, inputs, mailboxes, prefetch_mailboxes, row_mapping = {}, {}, {}, {}, {}
    for idx, layer in enumerate(layers):
        rows = geometry.num_embeddings[idx]
        partition = EmbeddingHeadPartition.for_rank(geometry.offsets[idx], rows, rank, world)
        w_file = tmp_path / f"w{layer}.bin"
        s_file = tmp_path / f"s{layer}.bin"
        w_file.write_bytes(bytes(rows * 256))
        s_file.write_bytes(bytes(rows * 8))
        sources[layer] = (
            FileSource(w_file, 0, rows * 256),
            FileSource(s_file, 0, rows * 8),
        )
        inputs[layer] = EngramInputs(
            weights=torch.zeros((tokens * staged_heads, 256), dtype=torch.uint8),
            scales=torch.zeros((tokens * staged_heads, 8), dtype=torch.uint8),
            hashes=torch.full((tokens, staged_heads), -1, dtype=torch.int64),
            ready=SimpleNamespace(cuda_event=777 + idx),
            timings=timings,
            interval=idx,
        )
        req_mb = torch.zeros((tokens * staged_heads + 1,), dtype=torch.int64)
        mailboxes[layer] = SimpleNamespace(host_view=req_mb, device_view=req_mb)
        if with_prefetch:
            pf_mb = torch.zeros((tokens * staged_heads + 2,), dtype=torch.int64)
            prefetch_mailboxes[layer] = SimpleNamespace(host_view=pf_mb, device_view=pf_mb)
        row_mapping[layer] = torch.tensor(partition.row_mapping, dtype=torch.int64)
    columns = torch.tensor(
        [head * 256 + col for head in range(rank, 24, world) for col in range(256)],
        dtype=torch.int64,
    )
    return ds_engram.Tables(
        geometry,
        tuple(range(32)),
        sources,
        inputs,
        mailboxes,
        torch.tensor([17], dtype=torch.int64),
        TensorParallelShard(rank, world),
        row_mapping,
        columns,
        prefetch_mailboxes=prefetch_mailboxes,
        share_token_map=True,
    )


def _fake_pool(history_rows: torch.Tensor):
    return SimpleNamespace(region=lambda name: history_rows if name == "engram_history" else None)


def test_tables_buffers_and_export_metadata_expose_prefetch_mailboxes(tmp_path):
    tables = _make_tables(tmp_path, layers=(1, 14), world=4, rank=0, tokens=64, with_prefetch=True)
    bufs = tables.buffers()
    assert "engram_1_prefetch" in bufs
    assert "engram_14_prefetch" in bufs
    assert bufs["engram_1_prefetch"].shape == (64 * 6 + 2,)
    assert bufs["engram_1_prefetch"].dtype == torch.int64

    meta = tables.export_metadata()
    by_layer = {t["layer"]: t for t in meta["tables"]}
    assert by_layer[1]["prefetch_buffer"] == "engram_1_prefetch"
    assert by_layer[14]["prefetch_buffer"] == "engram_14_prefetch"


def test_draft_prefetch_gracefully_disables_without_ignition_support_or_tables(monkeypatch, tmp_path):
    tables = _make_tables(tmp_path, layers=(1, 14), world=4, rank=0, tokens=64, with_prefetch=True)
    pool = _fake_pool(torch.zeros((8, 3), dtype=torch.int64))

    monkeypatch.setattr(ds_engram, "_supports_draft_prefetch", lambda: False)
    assert tables.prepare_draft_prefetch(4, 5, pool, session=None, name="round") is None

    # Sibling models (e.g. qwen38 / deepseek4 without Tables.prepare_draft_prefetch) cleanly get None.
    spec_none = object.__new__(SpeculativePreparation)
    spec_none.tables = None
    spec_none.pool = pool
    spec_none.session = None
    assert spec_none.prepare_draft_prefetch(4, 5, name="sibling") is None

    spec_tables = object.__new__(SpeculativePreparation)
    spec_tables.tables = tables
    spec_tables.pool = pool
    spec_tables.session = None
    assert spec_tables.prepare_draft_prefetch(4, 5, name="ds41_old_ign") is None


def test_prepared_draft_table_prefetch_invariants_layers_and_masking(monkeypatch, tmp_path):
    tables = _make_tables(tmp_path, layers=(1, 14), world=4, rank=0, tokens=32, with_prefetch=True)
    history_region = torch.tensor(
        [
            [5, 6, 7],
            [8, 9, 10],
            [11, 12, 13],
            [14, 15, 16],
        ],
        dtype=torch.int64,
    )
    pool = _fake_pool(history_region)
    published_calls: list[dict] = []

    class _StubPreparedEngramRequests:
        def __init__(
            self,
            inputs,
            token_ids,
            starts,
            history,
            counts,
            mailbox,
            sequence,
            *,
            layer,
            token_map,
            geometry,
            session,
            name,
            row_mapping=None,
            head_indices=None,
            shared_token_map=None,
        ):
            self.layer = layer
            self.max_tokens = token_ids.numel()
            self.head_indices = head_indices
            self.shared_token_map = shared_token_map

        def functional(self):
            return self

        def publish_draft_prefetch(
            self, token_ids, starts, history, counts, mailbox, *, live_rows=None, token_mask=None
        ):
            published_calls.append(
                {
                    "layer": self.layer,
                    "token_ids": token_ids.clone(),
                    "starts": starts,
                    "history": history.clone(),
                    "counts": counts,
                    "mailbox": mailbox,
                    "token_mask": token_mask.clone(),
                    "head_indices": self.head_indices,
                    "shared_token_map": self.shared_token_map,
                }
            )

    monkeypatch.setattr(ds_engram, "PreparedEngramRequests", _StubPreparedEngramRequests)
    monkeypatch.setattr(ds_engram, "_supports_draft_prefetch", lambda: True)
    monkeypatch.setattr(
        ds_engram,
        "gather_rows",
        lambda region, rows, out: out.copy_(region[rows]),
    )

    # Default targets layer 1 only (critical bottleneck before L0->L1).
    pf_l1 = tables.prepare_draft_prefetch(4, 5, pool, session=None, name="round_l1")
    assert pf_l1 is not None
    assert pf_l1.layers == (1,)
    assert len(pf_l1.operations) == 1

    # Explicit layers=(1, 14) prepares both layers cleanly.
    pf_both = tables.prepare_draft_prefetch(4, 5, pool, session=None, name="round_both", layers=(1, 14))
    assert pf_both is not None
    assert pf_both.layers == (1, 14)
    assert len(pf_both.operations) == 2

    # Exceeding staged token capacity fails closed.
    with pytest.raises(ValueError, match="exceeding staged Engram capacity"):
        tables.prepare_draft_prefetch(8, 5, pool, session=None, name="oversized")

    # Undersized prefetch mailbox fails closed.
    tiny_mb = torch.zeros((4 * 5 * 6 + 1,), dtype=torch.int64)
    bad_tables = replace(
        tables,
        prefetch_mailboxes={1: SimpleNamespace(host_view=tiny_mb, device_view=tiny_mb)},
    )
    with pytest.raises(ValueError, match="requiring at least"):
        bad_tables.prepare_draft_prefetch(4, 5, pool, session=None, name="tiny_mb")

    # Duplicate mailbox aliasing across layers fails closed (preserves single-write-per-sequence).
    dup_tables = replace(
        tables,
        prefetch_mailboxes={1: tables.prefetch_mailboxes[1], 14: tables.prefetch_mailboxes[1]},
    )
    with pytest.raises(ValueError, match="duplicate prefetch mailbox"):
        dup_tables.prepare_draft_prefetch(4, 5, pool, session=None, name="dup_mb", layers=(1, 14))

    candidates = torch.arange(20, dtype=torch.int64).view(4, 5)
    active = torch.tensor([True, True, False, True], dtype=torch.bool)
    valid = torch.tensor(
        [
            [True, True, False, False],
            [True, False, False, False],
            [True, True, True, True],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )
    starts_pos = torch.tensor([0, 2, 10, 5], dtype=torch.int64)
    state_rows = torch.tensor([0, 1, 0, 3], dtype=torch.int64)

    pf_l1(candidates, active, valid, starts_pos, state_rows)
    assert len(published_calls) == 1
    call = published_calls[0]
    assert call["layer"] == 1
    assert call["mailbox"] is tables.prefetch_mailboxes[1].device_view
    assert call["shared_token_map"] is tables.device_token_map
    assert len(call["head_indices"]) == 6
    expected_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
            [False, False, False, False, False],
            [True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(call["token_mask"], expected_mask)
    # Row 0 has starts_pos=0 -> all 3 history slots padded with pad token 2.
    assert call["history"][0].tolist() == [2, 2, 2]
    # Row 1 has starts_pos=2 -> first slot padded with 2, last 2 slots from history_region[1] = [8, 9, 10].
    assert call["history"][1].tolist() == [2, 9, 10]
    # Row 3 has starts_pos=5 -> all 3 slots from history_region[3] = [14, 15, 16].
    assert call["history"][3].tolist() == [14, 15, 16]


def test_packed_speculative_round_calls_draft_prefetch_immediately_after_propose_once(monkeypatch):
    """PreparedPackedSpeculativeRound calls draft_prefetch right after propose() and once per round."""
    from hyperflare_recipes.components import packed_speculation as ps

    b, w = 4, 4
    events: list[str] = []
    captured: list[tuple] = []

    class _StubAllocator:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, conf, slots, submitted, source_valid, prefix_lim, q_lengths):
            events.append("allocate")
            q_lengths.copy_(prefix_lim)
            return submitted

    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", _StubAllocator)

    def _draft_prefetch(candidates, active, valid, before, states):
        events.append("draft_prefetch")
        captured.append((candidates.clone(), active.clone(), valid.clone(), before.clone(), states.clone()))

    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.tensor([1, 3, -1, 0], dtype=torch.int32),
            row_generations=torch.zeros(b, dtype=torch.int64),
            live_rows=torch.tensor([4], dtype=torch.int32),
            query_lengths=torch.zeros(b, dtype=torch.int32),
            request_state_rows=torch.tensor([[10], [20], [30], [40]], dtype=torch.int64),
        ),
        requests=SimpleNamespace(
            capacity=b,
            generation=torch.zeros(b, dtype=torch.int64),
            status=torch.zeros(b, dtype=torch.int32),
        ),
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=1),
            draft=SimpleNamespace(confidence_head=None),
        ),
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
        frame=torch.tensor([0], dtype=torch.int32),
        session=None,
        prepare_draft_prefetch=lambda batch, width_, *, name: (
            events.append(f"prepare:{batch}x{width_}:{name}") or _draft_prefetch
        ),
    )

    @dataclass
    class _Proposal:
        candidates: torch.Tensor
        active: torch.Tensor
        valid: torch.Tensor
        before: torch.Tensor
        drafts: torch.Tensor
        confidence: torch.Tensor
        tile_masses: object = None

    proposal = _Proposal(
        candidates=torch.arange(b * w, dtype=torch.int64).view(b, w),
        active=torch.tensor([True, True, False, True], dtype=torch.bool),
        valid=torch.ones((b, w - 1), dtype=torch.bool),
        before=torch.tensor([12, 34, 0, 56], dtype=torch.int64),
        drafts=torch.zeros((b, w - 1), dtype=torch.int64),
        confidence=torch.full((b, w - 1), 0.9, dtype=torch.float32),
        tile_masses=None,
    )

    class _Source:
        batch = b
        width = w
        distribution_confidence = True
        probability_shape = (b, w - 1, 8)

        def __init__(self, o):
            self.owner = o

        def propose(self, advance_rng=True, probabilities=None, **kw):
            events.append("propose")
            return proposal

        def commit_draft_rng(self, *, proposal):
            events.append("commit_draft_rng")

    class _Target:
        batch = b
        width = w
        target_token_capacity = 16

        def __init__(self, o):
            self.owner = o

        def verify(self, admitted, *, probabilities, proposal, **kw):
            events.append("verify")
            return admitted

    source = _Source(owner)
    target = _Target(owner)
    limits = torch.full((b,), w, dtype=torch.int32)
    confidence_out = torch.zeros((2, b, w - 1), dtype=torch.float32)

    round_op = PreparedPackedSpeculativeRound(source, target, limits, confidence_out, name="spec_round")
    assert round_op.draft_prefetch is _draft_prefetch
    round_op()

    assert events == [
        f"prepare:{b}x{w}:spec_round",
        "propose",
        "draft_prefetch",
        "commit_draft_rng",
        "allocate",
        "verify",
    ]
    assert len(captured) == 1
    cand_c, act_c, val_c, bef_c, states_c = captured[0]
    assert torch.equal(cand_c, proposal.candidates)
    assert torch.equal(act_c, proposal.active)
    assert torch.equal(val_c, proposal.valid)
    assert torch.equal(bef_c, proposal.before)
    # Row 2 is inactive (slot=-1) -> safely clamped to state row 0.
    assert states_c.tolist() == [20, 40, 0, 10]


@pytest.mark.skipif(
    not hasattr(PreparedEngramRequests, "publish_draft_prefetch"),
    reason="Requires ignition with PreparedEngramRequests.publish_draft_prefetch (W91)",
)
def test_prepared_draft_table_prefetch_live_ignition_publish_draft_prefetch(monkeypatch, tmp_path):
    """End-to-end CPU integration against W91 ignition PreparedEngramRequests.publish_draft_prefetch."""
    tables = _make_tables(tmp_path, layers=(1, 14), world=4, rank=0, tokens=32, with_prefetch=True)
    history_region = torch.tensor(
        [
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
            [12, 13, 14],
        ],
        dtype=torch.int64,
    )
    pool = _fake_pool(history_region)
    monkeypatch.setattr(ds_engram, "gather_rows", lambda region, rows, out: out.copy_(region[rows]))

    # Provide a deterministic CPU hash backend matching b12x hash_op + publish_advisory_requests.
    monkeypatch.setattr(core_engram.engram, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        core_engram.engram,
        "plan",
        lambda caps, *, token_map, geometry, invocation: SimpleNamespace(
            handle=101,
            query=SimpleNamespace(operation="hash", vocab_size=len(token_map)),
            _device=caps.device,
            _materialize=lambda sel, dev: SimpleNamespace(token_map=torch.tensor(token_map, dtype=torch.int64)),
            request=lambda **kw: SimpleNamespace(**kw),
        ),
    )
    monkeypatch.setattr(core_engram, "declare", lambda session, reqs: None)
    monkeypatch.setattr(core_engram, "share_hash_token_map", lambda plan, tm: plan)

    def _fake_hash_op(
        handle, token_ids, mask, starts, slots, history, num_seqs, num_tokens, full_hashes, compressed, requests, tokens
    ):
        offsets = tables.geometry.offsets[0]
        for t in range(tokens):
            tok = int(token_ids[t].item())
            for h in range(24):
                full_hashes[t, h] = offsets[h] + (tok % 7)

    def _fake_publish_advisory(mapped, live_rows, mailbox, sequence):
        flat = mapped.reshape(-1)
        mailbox[: flat.numel()].copy_(flat)
        mailbox[-2].copy_(live_rows.reshape(()))
        mailbox[-1].copy_(sequence.reshape(()))

    monkeypatch.setattr(core_engram, "hash_op", _fake_hash_op)
    monkeypatch.setattr(core_engram, "publish_advisory_requests", _fake_publish_advisory)

    spec = object.__new__(SpeculativePreparation)
    spec.tables = tables
    spec.pool = pool
    spec.session = None

    pf = spec.prepare_draft_prefetch(4, 4, name="w91_e2e")
    assert pf is not None
    assert pf.layers == (1,)

    candidates = torch.arange(1, 17, dtype=torch.int64).view(4, 4)
    active = torch.tensor([True, False, True, False], dtype=torch.bool)
    valid = torch.tensor(
        [
            [True, False, False],
            [True, True, True],
            [True, True, False],
            [False, False, False],
        ],
        dtype=torch.bool,
    )
    before = torch.tensor([4, 4, 4, 4], dtype=torch.int64)
    states = torch.tensor([0, 0, 2, 0], dtype=torch.int64)

    pf(candidates, active, valid, before, states)

    mb1 = tables.prefetch_mailboxes[1].device_view
    mb14 = tables.prefetch_mailboxes[14].device_view
    # Sequence footer published on layer 1; layer 14 untouched when layers=(1,).
    assert int(mb1[-1].item()) == 17
    assert int(mb1[-2].item()) == 4 * 4 * 6
    assert int(mb14[-1].item()) == 0

    # Verify masked slots (inactive rows 1 & 3, and unoffered draft slots) map to -1,
    # while live slots (row 0 cols 0..1, row 2 cols 0..2) map to valid non-negative storage rows.
    staged = mb1[: 4 * 4 * 6].view(4, 4, 6)
    assert (staged[0, 0] >= 0).all()
    assert (staged[0, 1] >= 0).all()
    assert (staged[0, 2] == -1).all()
    assert (staged[0, 3] == -1).all()
    assert (staged[1] == -1).all()
    assert (staged[2, 0] >= 0).all()
    assert (staged[2, 1] >= 0).all()
    assert (staged[2, 2] >= 0).all()
    assert (staged[2, 3] == -1).all()
    assert (staged[3] == -1).all()

    # Verify PreparedTableRequests with lookahead_inputs=None (speculative verify graphs) never writes
    # engram_1_prefetch again for the same submission_sequence (single-write-per-sequence invariant).
    from hyperflare_recipes.components.paged_batch import Metadata

    lookahead_writes = 0
    orig_publish_lookahead = PreparedEngramRequests.publish_lookahead

    def _counting_lookahead(self, *args, **kwargs):
        nonlocal lookahead_writes
        lookahead_writes += 1
        return orig_publish_lookahead(self, *args, **kwargs)

    monkeypatch.setattr(PreparedEngramRequests, "publish_lookahead", _counting_lookahead)
    monkeypatch.setattr(
        core_engram,
        "publish_requests",
        lambda hashes, mailbox, sequence: (
            mailbox[: hashes.numel()].copy_(hashes.reshape(-1)),
            mailbox[-1].copy_(sequence.reshape(())),
        ),
    )
    verify_meta = Metadata.allocate(16, 4, 8, "cpu")
    table_reqs = ds_engram.PreparedTableRequests(
        tables, verify_meta, pool, session=None, name="verify_reqs", lookahead_inputs=None
    )
    assert table_reqs.lookahead_inputs is None
    mb1_snapshot = mb1.clone()
    table_reqs(verify_meta)
    assert lookahead_writes == 0
    assert torch.equal(mb1, mb1_snapshot)
