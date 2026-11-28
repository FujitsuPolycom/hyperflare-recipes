# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU wiring tests for DeepSeek V4.1 MXFP4 indexer dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import mxfp4_indexer
from hyperflare_recipes.fixtures import mxfp4_indexer as mxfp4_fixture
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention


def test_mxfp4_select_binds_request_ids_for_multiquery_and_expands_fallback(monkeypatch):
    rows, num_requests, blocks = 8, 2, 16
    query = torch.zeros((rows, 32, 64), dtype=torch.uint8)
    scales = torch.full((rows, 32, 4), 127, dtype=torch.uint8)
    weights = torch.ones((rows, 32), dtype=torch.float32)
    cache = torch.zeros((blocks, 64 * 68), dtype=torch.uint8)
    pages = torch.arange(num_requests * blocks, dtype=torch.int32).view(num_requests, blocks)
    lengths = torch.full((rows,), 640, dtype=torch.int32)
    active = torch.tensor([640], dtype=torch.int32)
    output = torch.empty((rows, 512), dtype=torch.int32)
    scratch = torch.empty(16, dtype=torch.uint8)
    request_ids = torch.tensor([1, 1, 0, 1, 0, 0, 1, 0], dtype=torch.int32)

    fake_plan = object()
    monkeypatch.setattr(mxfp4_indexer, "plan_from_handle", lambda handle: fake_plan)

    # Case 1: multiquery state + dsa.bind accepts request_ids.
    calls: list[tuple[str, dict]] = []
    mq_state = SimpleNamespace(multiquery_dense=object(), multiquery_hierarchical=None)
    monkeypatch.setattr(mxfp4_indexer, "require_prepared", lambda plan, name, dev: mq_state)

    def bind_with_req(
        plan, *, scratch, q_mxfp4, q_scales, query_weights, index_k_cache, page_table,
        cache_lengths, active_width, output_indices, candidate_indices=None,
        candidate_lengths=None, candidate_output=None, candidate_output_lengths=None,
        request_ids=None,
    ):
        calls.append(("dsa.bind", dict(page_table=page_table, request_ids=request_ids)))
        return "binding-dsa"

    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", bind_with_req)
    monkeypatch.setattr(mxfp4_indexer.dsa, "run", lambda binding: calls.append(("dsa.run", dict(binding=binding))))

    mxfp4_indexer._select(
        query, scales, weights, cache, pages, lengths, active, output, scratch,
        None, None, None, None, request_ids, 1,
    )
    assert [c[0] for c in calls] == ["dsa.bind", "dsa.run"]
    assert calls[0][1]["page_table"] is pages
    assert calls[0][1]["request_ids"] is request_ids

    # Case 2: multiquery state + dsa.bind lacks request_ids -> binds directly via state.bind/state.run.
    calls.clear()

    def bind_without_req(
        plan, *, scratch, q_mxfp4, q_scales, query_weights, index_k_cache, page_table,
        cache_lengths, active_width, output_indices, candidate_indices=None,
        candidate_lengths=None, candidate_output=None, candidate_output_lengths=None,
    ):
        calls.append(("dsa.bind", dict(page_table=page_table)))
        return "binding-dsa"

    def state_bind(**kwargs):
        calls.append(("state.bind", kwargs))
        return "binding-state"

    mq_state_direct = SimpleNamespace(
        multiquery_dense=None,
        multiquery_hierarchical=object(),
        bind=state_bind,
        run=lambda b: calls.append(("state.run", dict(binding=b))),
    )
    monkeypatch.setattr(mxfp4_indexer, "require_prepared", lambda plan, name, dev: mq_state_direct)
    monkeypatch.setattr(mxfp4_indexer.dsa, "bind", bind_without_req)

    mxfp4_indexer._select(
        query, scales, weights, cache, pages, lengths, active, output, scratch,
        None, None, None, None, request_ids, 1,
    )
    assert [c[0] for c in calls] == ["state.bind", "state.run"]
    assert calls[0][1]["page_table"] is pages
    assert calls[0][1]["request_ids"] is request_ids

    # Case 3: non-multiquery state must reject request_ids inside _select instead of allocating dynamically.
    calls.clear()
    plain_state = SimpleNamespace(multiquery_dense=None, multiquery_hierarchical=None)
    monkeypatch.setattr(mxfp4_indexer, "require_prepared", lambda plan, name, dev: plain_state)

    with pytest.raises(RuntimeError, match="multiquery MXFP4 indexer state"):
        mxfp4_indexer._select(
            query, scales, weights, cache, pages, lengths, active, output, scratch,
            None, None, None, None, request_ids, 1,
        )
    assert calls == []

    # Case 4: non-multiquery state with request_ids=None binds caller-owned per-token pages directly.
    token_pages = pages[request_ids.long()].contiguous()
    mxfp4_indexer._select(
        query, scales, weights, cache, token_pages, lengths, active, output, scratch,
        None, None, None, None, None, 1,
    )
    assert [c[0] for c in calls] == ["dsa.bind", "dsa.run"]
    assert calls[0][1]["page_table"] is token_pages


def test_mxfp4_indexer_validates_request_ids_and_fixture_bind_arguments(monkeypatch):
    rows, num_requests, blocks = 8, 2, 16
    query = torch.zeros((rows, 32, 128), dtype=torch.bfloat16)
    weights = torch.ones((rows, 32), dtype=torch.float32)
    cache = torch.zeros((blocks, 64 * 68), dtype=torch.uint8)
    pages = torch.zeros((num_requests, blocks), dtype=torch.int32)
    lengths = torch.full((rows,), 640, dtype=torch.int32)
    active = torch.tensor([640], dtype=torch.int32)
    output = torch.empty((rows, 512), dtype=torch.int32)

    monkeypatch.setattr(mxfp4_indexer, "supports_mxfp4_request_ids", lambda: False)
    with pytest.raises(ValueError, match="request_ids support"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            query, weights, cache, pages, lengths, active, output,
            page_size=64, session=object(), name="idx", workspace=object(),
            request_ids=torch.zeros(rows, dtype=torch.int32),
        )

    monkeypatch.setattr(mxfp4_indexer, "supports_mxfp4_request_ids", lambda: True)
    with pytest.raises(ValueError, match="non-empty 2D page_table"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            query, weights, cache, torch.zeros((0, blocks), dtype=torch.int32), lengths, active, output,
            page_size=64, session=object(), name="idx", workspace=object(),
            request_ids=torch.zeros(rows, dtype=torch.int32),
        )
    for bad_req_ids in (
        torch.zeros(rows, dtype=torch.int64),
        torch.zeros((rows, 1), dtype=torch.int32),
        torch.zeros(rows - 1, dtype=torch.int32),
        torch.arange(rows * 2, dtype=torch.int32)[::2],
    ):
        with pytest.raises(ValueError, match="contiguous int32"):
            mxfp4_indexer.PreparedMXFP4Indexer(
                query, weights, cache, pages, lengths, active, output,
                page_size=64, session=object(), name="idx", workspace=object(),
                request_ids=bad_req_ids,
            )

    # Functional PreparedMXFP4Indexer enforces matching request_ids contract and non-multiquery token_pages routing.
    indexer = object.__new__(mxfp4_indexer.PreparedMXFP4Indexer)
    indexer.arguments = None
    indexer.has_request_ids = True
    indexer.uses_multiquery = True
    with pytest.raises(ValueError, match="prepared contract"):
        indexer(query, weights, pages, lengths, active, request_ids=None)
    indexer.has_request_ids = False
    indexer.uses_multiquery = False
    with pytest.raises(ValueError, match="prepared contract"):
        indexer(query, weights, pages, lengths, active, request_ids=torch.zeros(rows, dtype=torch.int32))
    # Finalized non-multiquery plan rejects request_ids with multi-row pages unless caller provides token_pages.
    indexer.has_request_ids = True
    indexer.uses_multiquery = False
    with pytest.raises(ValueError, match="caller-owned per-token pages"):
        indexer(query, weights, pages, lengths, active, request_ids=torch.zeros(rows, dtype=torch.int32))

    # Verify fixtures/mxfp4_indexer.Inputs initializes valid request_ids and adapts non-multiquery candidates.
    fake_state = SimpleNamespace(
        caps=SimpleNamespace(max_page_table_width=blocks, page_size=64),
        quantize_query=lambda q, q_mxfp4, q_scales: None,
        write_index_keys=lambda k, index_k_cache, slot_mapping: None,
    )
    original = dict(
        q_mxfp4=torch.empty((rows, 32, 64), dtype=torch.uint8),
        q_scales=torch.empty((rows, 32, 4), dtype=torch.uint8),
        query_weights=torch.empty((rows, 32), dtype=torch.float32),
        index_k_cache=cache,
        page_table=torch.empty((num_requests, blocks), dtype=torch.int32),
        cache_lengths=torch.empty((rows,), dtype=torch.int32),
        active_width=torch.empty((1,), dtype=torch.int32),
        output_indices=torch.empty((rows, 512), dtype=torch.int32),
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
        request_ids=torch.full((rows,), -999, dtype=torch.int32),
    )
    inputs = mxfp4_fixture.Inputs(fake_state, original)
    assert inputs.arguments["request_ids"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert inputs.expanded_page_table is not None
    assert inputs.expanded_page_table.shape == (rows, blocks)

    mq_args = inputs.bind_arguments(SimpleNamespace(multiquery_dense=object(), multiquery_hierarchical=None))
    assert "request_ids" in mq_args
    assert mq_args["page_table"].shape == (num_requests, blocks)

    plain_args = inputs.bind_arguments(SimpleNamespace(multiquery_dense=None, multiquery_hierarchical=None))
    assert "request_ids" not in plain_args
    assert plain_args["page_table"] is inputs.expanded_page_table
    assert plain_args["page_table"].shape == (rows, blocks)


def test_attention_request_page_table_gating_and_sentinel_clamping(monkeypatch):
    assert ds_attention.INDEXER_QUERY_ROWS == ds_attention.indexer_query_rows()
    monkeypatch.setattr(ds_attention, "supports_wide_mxfp4_indexer", lambda: False)
    assert ds_attention.indexer_query_rows() == 512
    monkeypatch.setattr(ds_attention, "supports_wide_mxfp4_indexer", lambda: True)
    assert ds_attention.indexer_query_rows() == 2048
    monkeypatch.setattr(ds_attention, "supports_mxfp4_request_ids", lambda: True)

    base = dict(
        mode="verify",
        row_shard_attention=False,
        layer=2,
        candidate_source=20,
        idx_tokens=16,
        num_requests=2,
        width_cap=1024,
    )
    assert ds_attention._should_use_request_page_table(**base) is True
    assert ds_attention._should_use_request_page_table(**{**base, "mode": "decode", "num_requests": 2}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "mode": "draft", "layer": 20}) is True
    assert ds_attention._should_use_request_page_table(**{**base, "mode": "prefill"}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "row_shard_attention": True}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "layer": 26}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "idx_tokens": 8, "num_requests": 1}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "idx_tokens": 15}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "num_requests": 1}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "num_requests": 16}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "width_cap": 512}) is False
    assert ds_attention._should_use_request_page_table(**{**base, "layer": 20, "width_cap": 32769 * 8}) is False

    monkeypatch.setattr(ds_attention, "supports_mxfp4_request_ids", lambda: False)
    assert ds_attention._should_use_request_page_table(**base) is False

    # Drive PreparedAttention._run with negative and out-of-range request_ids sentinels.
    tokens, num_requests, blocks = 4, 2, 16
    selector_calls: list[dict] = []
    events: list[str] = []

    class _Selector:
        cache = torch.zeros(1)
        uses_multiquery = True

        def __call__(self, iq, iw, pages, lengths, active, **kwargs):
            events.append("selector")
            selector_calls.append(dict(pages=pages, request_ids=kwargs.get("request_ids")))
            return torch.zeros((tokens, 512), dtype=torch.int32)

    selector = _Selector()
    attn = object.__new__(ds_attention.PreparedAttention)
    attn.owns_window_metadata = False
    attn.mode = "verify"
    attn.dfly_indexed = False
    attn.use_compressed_rope = True
    attn.window_page_size = 128
    attn.window = torch.zeros((2, 128 * 528), dtype=torch.uint8)
    qkv_fn = lambda src, encoded_bases=None: torch.zeros((tokens, 1792), dtype=torch.bfloat16)  # noqa: E731
    qkv_fn.encoded_layout = None
    attn.projections = {"qkv_a": qkv_fn}
    attn.fused_qkv_norm_rope = False
    attn.norm_quant = None
    attn.norm_quant_fused_kv_rope = False
    attn.query_norm = lambda x: x
    attn.window_norm = lambda x: x
    attn.angles = SimpleNamespace(apply=lambda wv, ang: None)
    attn.concurrent_query = None
    attn._project_q_b_with_rope = lambda *args, **kwargs: torch.zeros((tokens, 4, 4))
    attn._project_index_q_with_rope = lambda *args: torch.zeros((tokens, 32, 128))
    attn.index_weight = lambda source: torch.ones((tokens, 32))
    attn.window_writer = lambda wv, slots, history_rows=None, cache=None: events.append("window_writer")
    attn.ratio = 2
    attn.layer = 2
    attn.candidate_source = 20
    attn.global_kv = lambda src, sel0, m, geom, angles=None: events.append("global_kv") or "records"
    attn.selectors = [selector]
    attn.use_request_page_table = True
    attn.query_shape = (tokens, 4, 4)
    attn.token_offsets = torch.arange(tokens, dtype=torch.int32)
    attn.attention = lambda q, wi, wl, **kw: events.append("attention") or q
    attn.output_projection = lambda att, **kw: events.append("output_projection") or att

    page_table = torch.arange(num_requests * blocks, dtype=torch.int32).view(num_requests, blocks)
    token_page_table = torch.arange(tokens * blocks, dtype=torch.int32).view(tokens, blocks)
    metadata = SimpleNamespace(
        starts=torch.zeros(num_requests, dtype=torch.int64),
        state_rows=torch.arange(num_requests, dtype=torch.int64),
        page_table=page_table,
        token_page_table=token_page_table,
        requests=torch.tensor([0, 1, -1, 99], dtype=torch.int64),
    )
    geometry = SimpleNamespace(
        lengths=torch.full((tokens,), 640, dtype=torch.int32),
        active_width=torch.tensor([640], dtype=torch.int32),
        index_lengths=torch.full((tokens,), 512, dtype=torch.int32),
    )
    indices = SimpleNamespace(
        position=torch.arange(tokens, dtype=torch.int64),
        angles={(True, 0): torch.zeros((tokens, 64)), (True, 2): torch.zeros((tokens, 64))},
        window_slots=torch.arange(tokens, dtype=torch.int64),
        window_indices=torch.zeros((tokens, 4), dtype=torch.int32),
        window_lengths=torch.ones(tokens, dtype=torch.int32),
        compressed=lambda ratio: geometry,
    )

    attn._run(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None), indices=indices)
    assert events == [
        "window_writer",
        "global_kv",
        "selector",
        "attention",
        "output_projection",
    ]
    assert len(selector_calls) == 1
    assert selector_calls[0]["pages"] is page_table
    req_ids = selector_calls[0]["request_ids"]
    assert req_ids.dtype == torch.int32 and req_ids.is_contiguous()
    assert req_ids.tolist() == [0, 1, 0, 1]

    # When tuning selects a non-multiquery plan, PreparedAttention binds token_page_table with request_ids=None.
    selector_calls.clear()
    events.clear()
    selector.uses_multiquery = False
    attn._run(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None), indices=indices)
    assert selector_calls[0]["pages"].data_ptr() == token_page_table.data_ptr()
    torch.testing.assert_close(selector_calls[0]["pages"], token_page_table, rtol=0, atol=0)
    assert selector_calls[0]["request_ids"] is None

    # Disabling use_request_page_table falls back to token_page_table and request_ids=None.
    selector_calls.clear()
    events.clear()
    selector.uses_multiquery = True
    attn.use_request_page_table = False
    attn._run(torch.zeros((tokens, 16), dtype=torch.bfloat16), metadata, (None, None, None), indices=indices)
    torch.testing.assert_close(selector_calls[0]["pages"], token_page_table, rtol=0, atol=0)
    assert selector_calls[0]["request_ids"] is None
