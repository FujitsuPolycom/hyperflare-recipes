# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dead per-step memset elision and poisoned-scratch safety in DeepSeek V4.1."""

from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from ignition.components.state import StateLayout, StateStorage
from ignition.preparation.tensor_metadata import NumericStorage
from torch.utils._python_dispatch import TorchDispatchMode

from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder
from hyperflare_recipes.recipes.deepseek41 import dfly2 as ds_dfly2
from hyperflare_recipes.recipes.deepseek41 import dspark as ds_dspark
from hyperflare_recipes.recipes.deepseek41 import engram as ds_engram

_POISON_BYTE = 0xA5
_POISON_INT64 = int.from_bytes(bytes([_POISON_BYTE]) * 8, "little", signed=True)


class _PoisonAndCountOps(TorchDispatchMode):
    """Fill every aten.empty allocation with 0xA5 bytes and record memset/fill ATen ops."""

    supports_higher_order_operators = True
    _MEMSET_OPS: ClassVar[frozenset[object]] = frozenset({
        torch.ops.aten.zeros.default,
        torch.ops.aten.zeros_like.default,
        torch.ops.aten.full.default,
        torch.ops.aten.full_like.default,
        torch.ops.aten.zero_.default,
        torch.ops.aten.fill_.Scalar,
    })

    def __init__(self, *, poison_empty: bool = True):
        super().__init__()
        self.poison_empty = poison_empty
        self.memset_ops: list[tuple[object, tuple[int, ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        out = func(*args, **kwargs)
        if func in self._MEMSET_OPS:
            shape = tuple(out.shape) if isinstance(out, torch.Tensor) else ()
            self.memset_ops.append((func, shape))
        if (
            self.poison_empty
            and func is torch.ops.aten.empty.memory_format
            and isinstance(out, torch.Tensor)
            and out.numel() > 0
        ):
            raw = out.view(torch.uint8)
            raw.fill_(_POISON_BYTE)
        return out


class _NoOpTableRequests:
    def __call__(self, metadata):
        return None

    def commit(self, *args):
        return None


def _make_engram_requests(pool, token_map_values):
    captured = []

    def record_op(token_ids, query_start_loc, history, live_counts):
        captured.append(history.clone())

    req = object.__new__(ds_engram.PreparedTableRequests)
    req.pool = pool
    req.token_map = torch.tensor(token_map_values, dtype=torch.int64)
    req.lookahead_inputs = None
    req.tokens = 8
    req.staged_heads = 24
    req.operations = (record_op,)
    req.prefetch_mailboxes = (None,)
    return req, captured


@pytest.mark.parametrize("case", ["single_active", "all_inactive", "mixed_active_padded"])
def test_engram_table_requests_overwrites_poisoned_raw_history_without_zero_fill(case):
    layout = StateLayout.from_specs([("engram_history", (3,), torch.int64)])
    pool = StateStorage.allocate(layout, slots=6, device="cpu")
    region = pool.region("engram_history")
    region[0] = torch.tensor([0, 0, 0], dtype=torch.int64)
    region[1] = torch.tensor([1, 2, 3], dtype=torch.int64)
    region[2] = torch.tensor([4, 5, 6], dtype=torch.int64)
    region[3] = torch.tensor([7, 99, 8], dtype=torch.int64)  # 99 is out-of-vocab image token
    token_map = [10 + i for i in range(16)]

    req, captured = _make_engram_requests(pool, token_map)
    if case == "single_active":
        state_rows = torch.tensor([2], dtype=torch.int64)
        starts = torch.tensor([2], dtype=torch.int64)
        lengths = torch.tensor([4], dtype=torch.int32)
    elif case == "all_inactive":
        # M_live = 0 across all static batch slots (every row inactive, pointing to null slot 0).
        state_rows = torch.tensor([0, 0, 0, 0], dtype=torch.int64)
        starts = torch.tensor([0, 0, 0, 0], dtype=torch.int64)
        lengths = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    else:
        # Mix active rows (starts=0, 1, 5) with an inactive padded row pointing to null slot 0.
        state_rows = torch.tensor([1, 3, 2, 0], dtype=torch.int64)
        starts = torch.tensor([0, 5, 1, 0], dtype=torch.int64)
        lengths = torch.tensor([3, 2, 1, 0], dtype=torch.int32)

    rows = state_rows.numel()
    meta = SimpleNamespace(
        starts=starts,
        state_rows=state_rows,
        lengths=lengths,
        token_ids=torch.arange(8, dtype=torch.int64),
        query_start_loc=torch.zeros(rows + 1, dtype=torch.int32),
        live_counts=torch.tensor([int(lengths.sum().item()), int((lengths > 0).sum().item())], dtype=torch.int32),
    )

    with _PoisonAndCountOps(poison_empty=True) as tracker:
        raw_history = req(meta)

    assert tracker.memset_ops == []
    expected_raw = region[state_rows]
    assert torch.equal(raw_history, expected_raw)
    assert not (raw_history == _POISON_INT64).any()

    cols = torch.arange(3)
    raw = torch.where(cols >= 3 - starts[:, None], expected_raw, 2)
    text = (raw >= 0) & (raw < len(token_map))
    expected_history = torch.where(text, req.token_map[raw.clamp(0, len(token_map) - 1)], -1)
    assert len(captured) == 1
    assert torch.equal(captured[0], expected_history)


def test_engram_poisoned_scratch_catches_incomplete_gather_rows(monkeypatch):
    """Negative sensitivity check: skipping an inactive row must leave 0xA5 poison visible."""
    layout = StateLayout.from_specs([("engram_history", (3,), torch.int64)])
    pool = StateStorage.allocate(layout, slots=4, device="cpu")
    pool.region("engram_history")[1] = torch.tensor([1, 2, 3], dtype=torch.int64)

    def broken_gather_rows(source, rows, destination):
        # Deliberately omit row 1 (simulating a buggy active-only write).
        destination[0].copy_(source[rows[0]])
        return destination

    monkeypatch.setattr(ds_engram, "gather_rows", broken_gather_rows)
    req, _ = _make_engram_requests(pool, [10 + i for i in range(16)])
    meta = SimpleNamespace(
        starts=torch.tensor([3, 3], dtype=torch.int64),
        state_rows=torch.tensor([1, 0], dtype=torch.int64),
        lengths=torch.tensor([2, 0], dtype=torch.int32),
        token_ids=torch.arange(4, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2, 2], dtype=torch.int32),
        live_counts=torch.tensor([2, 1], dtype=torch.int32),
    )

    with _PoisonAndCountOps(poison_empty=True):
        raw_history = req(meta)

    assert (raw_history[1] == _POISON_INT64).all()


@pytest.mark.parametrize("rows", [0, 1, 8])
def test_allocate_initial_pre_mix_registers_numeric_storage_and_values(rows):
    with NumericStorage() as numeric:
        table = ds_decoder._allocate_initial_pre_mix(rows, torch.device("cpu"))

    assert table.shape == (rows, 4)
    assert table.dtype == torch.float32
    assert table.is_contiguous()
    if rows > 0:
        assert torch.equal(table[:, 0], torch.ones(rows, dtype=torch.float32))
        assert torch.equal(table[:, 1:], torch.zeros((rows, 3), dtype=torch.float32))
        assert numeric.ranges() == [(table.data_ptr(), table.data_ptr() + table.nbytes)]
    else:
        assert numeric.ranges() == []


def test_prepared_decoder_reuses_persistent_pre_mix_and_elides_dead_selection_fills():
    tokens, hidden = 8, 16
    dec = object.__new__(ds_decoder.PreparedDecoder)
    dec.encoder_only = False
    dec.dfly2_indices = False
    dec.aux_layers = ()
    dec.auxiliary_shape = (tokens, 0)
    dec.auxiliary_dtype = torch.bfloat16
    dec.index_capture_layers = ()
    dec.engram_consumers = {}
    dec.engram_overlaps = {}
    dec.ffn_engram_overlaps = {}
    dec.engram_projects = {}
    dec.row_shard_dma = False
    dec.row_shard_roce = False
    dec.row_shard_roce_attn = False
    dec.row_shard_attention = False
    dec.staging_shape = None
    dec.compact_head = True
    dec.compact_logits = True
    dec.scoring = None
    dec.vision = None
    dec.mode = "decode"
    dec.window_metadata = lambda m: None
    dec.suffix_window_metadata = lambda m, replay_start=None: None
    dec.table_requests = _NoOpTableRequests()
    dec.weights = SimpleNamespace(
        config=SimpleNamespace(decoder_start=1, text={"rms_norm_eps": 1e-6}),
        norm=torch.ones(hidden, dtype=torch.bfloat16),
    )
    dec.head = lambda x, row_indices=None: x[:, :4]
    emb_tensor = torch.ones((tokens, hidden), dtype=torch.bfloat16)
    dec.embedding = lambda *, token_ids, num_rows: emb_tensor
    dec._initial_pre_mix = ds_decoder._allocate_initial_pre_mix(tokens, torch.device("cpu"))

    seen = []
    suffix_tokens = 4
    suffix_meta = SimpleNamespace(
        token_ids=torch.zeros(suffix_tokens, dtype=torch.int64),
        positions=torch.arange(suffix_tokens, dtype=torch.int64),
        live_counts=torch.tensor([suffix_tokens, 1], dtype=torch.int32),
        sample_indices=torch.arange(suffix_tokens, dtype=torch.int64),
        lengths=torch.tensor([suffix_tokens], dtype=torch.int32),
    )
    suffix_obj = SimpleNamespace(
        metadata=suffix_meta,
        replay_start=torch.zeros(1, dtype=torch.int64),
        live=torch.ones(suffix_tokens, dtype=torch.bool),
    )
    boundary_state = (
        torch.ones((suffix_tokens, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((suffix_tokens, 4), dtype=torch.float32),
        torch.zeros((suffix_tokens, 4, 4), dtype=torch.float32),
        torch.ones((suffix_tokens, hidden), dtype=torch.bfloat16),
    )
    boundary_mix = ds_decoder._allocate_initial_pre_mix(suffix_tokens, torch.device("cpu"))

    class FakeLayer:
        has_image_mask = False

        def __init__(self, idx, *, with_boundary=False):
            self.idx = idx
            self.attention = SimpleNamespace(selectors=[object()])
            self.boundary = (
                (lambda incoming, pre_mix, m, idx_arg, sel0: (suffix_obj, boundary_state, boundary_mix))
                if with_boundary else None
            )

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            seen.append((self.idx, pre_mix, selection))
            out_res = boundary_state[0] if self.boundary is not None else incoming[0]
            out_mix = boundary_mix if self.boundary is not None else pre_mix
            next_sel = (torch.empty((metadata.positions.numel(), 4), dtype=torch.int32), None, None)
            return (out_res,), out_mix, None, next_sel

    dec.layers = (FakeLayer(0), FakeLayer(1, with_boundary=True))
    meta = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
    )

    with _PoisonAndCountOps(poison_empty=False) as tracker:
        dec(meta)

    assert tracker.memset_ops == []
    assert seen[0][1] is dec._initial_pre_mix
    assert seen[0][2] == (None, None, None)
    assert seen[1][2] == (None, None, None)


def test_prepared_decoder_row_shard_dma_shares_persistent_pre_mix_for_both_halves():
    tokens, shard_tokens, hidden = 16, 4, 16
    dec = object.__new__(ds_decoder.PreparedDecoder)
    dec.encoder_only = True
    dec.dfly2_indices = False
    dec.aux_layers = ()
    dec.auxiliary_shape = (0, 0)
    dec.auxiliary_dtype = torch.bfloat16
    dec.index_capture_layers = ()
    dec.engram_consumers = {}
    dec.engram_overlaps = {}
    dec.ffn_engram_overlaps = {}
    dec.engram_projects = {}
    dec.row_shard_dma = True
    dec.row_shard_roce = False
    dec.row_shard_roce_attn = False
    dec.row_shard_attention = True
    dec.shard_tokens = shard_tokens
    dec.shard_rows_a = torch.arange(0, shard_tokens, dtype=torch.int64)
    dec.shard_rows_b = torch.arange(8, 8 + shard_tokens, dtype=torch.int64)
    dec.staging_shape = None
    dec.compact_head = False
    dec.compact_logits = False
    dec.scoring = None
    dec.vision = None
    dec.mode = "prefill"
    dec.window_metadata = lambda m: None
    dec.table_requests = _NoOpTableRequests()
    dec.weights = SimpleNamespace(config=SimpleNamespace(decoder_start=1, text={"rms_norm_eps": 1e-6}))
    emb_tensor = torch.ones((tokens, hidden), dtype=torch.bfloat16)
    dec.embedding = lambda *, token_ids, num_rows: emb_tensor
    dec._initial_pre_mix = ds_decoder._allocate_initial_pre_mix(shard_tokens, torch.device("cpu"))
    dec.encoder_boundary = lambda incoming, pre_mix, metadata, indices: (None, None, None)

    seen = []

    class FakeDMALayer:
        boundary = None
        has_image_mask = False

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            seen.append((pre_mix, selection))
            return incoming, pre_mix, None, selection

    dec.layers = (FakeDMALayer(),)
    meta = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
    )

    with _PoisonAndCountOps(poison_empty=False) as tracker:
        dec(meta)

    assert tracker.memset_ops == []
    pre_mix_a, pre_mix_b = seen[0][0]
    assert pre_mix_a is dec._initial_pre_mix
    assert pre_mix_b is dec._initial_pre_mix
    assert seen[0][1] == ((None, None), None, None)


def test_prepared_draft_reuses_persistent_pre_mix_and_passes_none_selection():
    tokens, hidden = 6, 16
    draft = object.__new__(ds_dspark.PreparedDraft)
    draft.weights = SimpleNamespace(
        config=SimpleNamespace(text={"rms_norm_eps": 1e-6}),
        draft=SimpleNamespace(norm=torch.ones(hidden, dtype=torch.bfloat16)),
    )
    emb_tensor = torch.ones((tokens, hidden), dtype=torch.bfloat16)
    draft.embedding = lambda *, token_ids, num_rows: emb_tensor
    draft.window_metadata = lambda m: None
    draft.head = lambda h: h[:, :4]
    draft._initial_pre_mix = ds_decoder._allocate_initial_pre_mix(tokens, torch.device("cpu"))

    seen = []

    class FakeDraftLayer:
        def __call__(self, incoming, pre_mix, metadata, indices, selection):
            seen.append((pre_mix, selection))
            return incoming, pre_mix, None, selection

    draft.layers = (FakeDraftLayer(), FakeDraftLayer())
    meta = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        starts=torch.zeros(1, dtype=torch.int64),
    )

    with _PoisonAndCountOps(poison_empty=False) as tracker:
        logits, _, features = draft(meta)

    assert tracker.memset_ops == []
    assert logits.shape == (tokens, 4)
    assert features["head_hidden"].shape == (1, tokens, hidden)
    assert seen[0][0] is draft._initial_pre_mix
    assert all(sel == (None, None, None) for _, sel in seen)


def test_prepared_dfly2_draft_reuses_persistent_pre_mix():
    b, block, hidden = 2, 6, 16
    tokens = b * block
    layout = StateLayout.from_specs([
        ("last_hidden", (hidden,), torch.bfloat16),
        ("draft_idx_0", (512,), torch.int32),
    ])
    storage = StateStorage.allocate(layout, slots=4, device="cpu")
    pool = SimpleNamespace(
        last_hidden=storage.region("last_hidden"),
        draft_index=lambda ordinal: storage.region("draft_idx_0"),
    )

    draft = object.__new__(ds_dfly2.PreparedDFly2Draft)
    draft.batch = b
    draft.block = block
    draft.eps = 1e-6
    draft.hidden_size = hidden
    draft.target_kv_layers = (28,)
    draft.pool = pool
    emb_tensor = torch.ones((tokens, hidden), dtype=torch.bfloat16)
    draft.embedding = lambda *, token_ids, num_rows: emb_tensor
    draft.mtp_enorm_w = torch.ones(hidden, dtype=torch.bfloat16)
    draft.mtp_hnorm_w = torch.ones(hidden, dtype=torch.bfloat16)
    draft.mtp_gate = torch.zeros(1, dtype=torch.bfloat16)
    draft.mtp_eh_proj = lambda x: x[:, :hidden]
    draft.final_norm_w = torch.ones(hidden, dtype=torch.bfloat16)
    draft.corr_h_norm = lambda x: x
    draft.corr_h_proj = lambda x: x
    draft.window_offsets = torch.arange(128, dtype=torch.int64)
    angles_stub = SimpleNamespace(angles={(True, 0): torch.zeros((tokens, 64), dtype=torch.float32)})
    draft.window_metadata = lambda m: angles_stub
    draft._initial_pre_mix = ds_decoder._allocate_initial_pre_mix(tokens, torch.device("cpu"))

    seen_pre_mix = []

    class FakeDFlyLayer:
        def __call__(self, incoming, pre_mix, metadata, indices, selection):
            seen_pre_mix.append(pre_mix)
            return incoming, pre_mix, None, selection

    draft.layers = (FakeDFlyLayer(),)
    meta = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens, b], dtype=torch.int32),
        query_start_loc=torch.tensor([0, block, tokens], dtype=torch.int32),
        state_rows=torch.tensor([1, 2], dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        starts=torch.tensor([4, 0], dtype=torch.int64),
        lengths=torch.tensor([block, block], dtype=torch.int32),
        requests=torch.tensor([0] * block + [1] * block, dtype=torch.int64),
        sample_indices=torch.arange(tokens, dtype=torch.int64),
        page_table=torch.zeros((b, 2), dtype=torch.int32),
    )

    with _PoisonAndCountOps(poison_empty=False) as tracker:
        _, _, features = draft(meta)

    assert tracker.memset_ops == []
    assert seen_pre_mix == [draft._initial_pre_mix]
    assert features["hidden"].shape == (tokens, hidden)


def test_boundary_select_local_i16_scalar_zero_preserves_dtype_without_zeros_like():
    """Verify scalar 0 fallback in torch.where preserves int16 dtype and exact values."""
    s, cols = 4, 8
    val_a = torch.arange(1, s * cols + 1, dtype=torch.int16).view(s, cols)
    val_b = -torch.arange(1, s * cols + 1, dtype=torch.int16).view(s, cols)
    in_a = torch.tensor([True, False, False, True])
    in_b = torch.tensor([False, True, False, False])
    loc_a = torch.tensor([0, 0, 0, 3])
    loc_b = torch.tensor([0, 2, 0, 0])

    with _PoisonAndCountOps(poison_empty=False) as tracker:
        sa = val_a.index_select(0, loc_a)
        sb = val_b.index_select(0, loc_b)
        out = torch.where(in_a[:, None], sa, torch.where(in_b[:, None], sb, 0))

    assert tracker.memset_ops == []
    assert out.dtype == torch.int16
    assert torch.equal(out[0], val_a[0])
    assert torch.equal(out[1], val_b[2])
    assert torch.equal(out[2], torch.zeros(cols, dtype=torch.int16))
    assert torch.equal(out[3], val_a[3])
