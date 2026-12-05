# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the seven fused decode SWA write dispatch guards in PreparedAttention._run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention


def _build_attention(
    *,
    events: list[str],
    fused_qkv_norm_rope: bool = True,
    mode: str = "decode",
    concurrent_query=None,
    window_gather=None,
    cr_window_gather=None,
    cache_format: str = "deepseek_v41",
    snapshot_tokens: int = 0,
):
    tokens = 2
    attn = object.__new__(ds_attention.PreparedAttention)
    attn.owns_window_metadata = False
    attn.mode = mode
    attn.dfly_indexed = False
    attn.use_compressed_rope = False
    attn.window_page_size = 128
    attn.eps = 1e-20
    attn.window = torch.zeros((2, 128 * 528), dtype=torch.uint8)
    projected_out = torch.ones((tokens, 1792), dtype=torch.bfloat16)

    def _qkv_a(src, encoded_bases=None):
        return projected_out

    _qkv_a.encoded_layout = None
    attn.projections = {"qkv_a": _qkv_a}
    attn.fused_qkv_norm_rope = fused_qkv_norm_rope
    attn.q_norm_weight = torch.ones(1280, dtype=torch.bfloat16)
    attn.kv_norm_weight = torch.ones(512, dtype=torch.bfloat16)
    attn.norm_quant = None
    attn.norm_quant_fused_kv_rope = False
    attn.query_norm = lambda x: (events.append("query_norm"), x)[1]
    attn.window_norm = lambda x: (events.append("window_norm"), x)[1]
    attn.angles = SimpleNamespace(apply=lambda wv, ang: events.append("angles_apply"))
    attn.concurrent_query = concurrent_query
    attn.window_gather = window_gather
    attn.cr_window_gather = cr_window_gather
    attn.query_shape = (tokens, 16, 512)
    attn.ratio = 0
    attn.token_offsets = torch.arange(tokens, dtype=torch.int32)
    attn._project_q_b_with_rope = lambda ql, ang, encoded_bases=None: torch.zeros(
        (tokens, 16, 512), dtype=torch.bfloat16
    )

    class _Writer:
        def __init__(self):
            self.plan = SimpleNamespace(
                query=SimpleNamespace(
                    cache_format=cache_format, snapshot_tokens=snapshot_tokens
                )
            )

        def __call__(self, wv, slots, history_rows=None, cache=None):
            events.append("window_writer")
            assert wv is not None

    attn.window_writer = _Writer()
    attn.attention = lambda q, wi, wl, **kw: q
    attn.output_projection = lambda att, **kw: att
    attn.commit = lambda counts, record, m: events.append("commit")

    source = torch.zeros((tokens, 5120), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        state_rows=torch.zeros(1, dtype=torch.int64),
        token_page_table=torch.zeros((tokens, 1), dtype=torch.int32),
    )
    angles = torch.zeros((tokens, 64), dtype=torch.float32)
    indices = SimpleNamespace(
        window_indices=torch.zeros((tokens, 1), dtype=torch.int32),
        window_lengths=torch.ones((tokens,), dtype=torch.int32),
        window_slots=torch.tensor([0, 1], dtype=torch.int64),
        angles={(False, 0): angles},
    )
    return attn, source, metadata, indices, projected_out, angles


def test_prepared_attention_dispatches_fused_swa_when_all_seven_guards_hold(
    monkeypatch,
):
    events: list[str] = []
    fused_calls: list[tuple] = []

    def _fake_fused(proj, qw, kw, angles, cache, slots, eps, *, page_size):
        events.append("fused_swa_write")
        fused_calls.append((proj, qw, kw, angles, cache, slots, eps, page_size))
        return torch.full((proj.shape[0], 1280), 2.0, dtype=torch.bfloat16)

    def _fail_unfused(*args, **kwargs):
        raise AssertionError("_q_kv_norm_rope must not run when all 7 guards hold")

    monkeypatch.setattr(ds_attention, "fused_q_kv_norm_rope_swa_write", _fake_fused)
    monkeypatch.setattr(ds_attention, "_q_kv_norm_rope", _fail_unfused)

    attn, source, metadata, indices, projected_out, angles = _build_attention(
        events=events
    )
    _, _, _, observed = attn._run(source, metadata, (None, None, None), indices=indices)

    assert events == ["fused_swa_write"]
    assert len(fused_calls) == 1
    proj, qw, kw, ang, cache, slots, eps, page_size = fused_calls[0]
    assert proj is projected_out
    assert qw is attn.q_norm_weight
    assert kw is attn.kv_norm_weight
    assert ang is angles
    assert cache is attn.window
    assert slots is indices.window_slots
    assert eps == attn.eps
    assert page_size == attn.window_page_size
    assert observed["window_values"] is None
    assert observed["query_low"].shape == (2, 1280)


@pytest.mark.parametrize(
    "guard_name",
    [
        "fused_qkv_norm_rope",
        "mode",
        "concurrent_query",
        "window_gather",
        "cr_window_gather",
        "cache_format",
        "snapshot_tokens",
    ],
)
def test_prepared_attention_falls_back_when_any_single_guard_is_false(
    monkeypatch, guard_name: str
):
    events: list[str] = []

    def _fail_fused(*args, **kwargs):
        raise AssertionError(
            f"fused_q_kv_norm_rope_swa_write must not run when {guard_name} fails"
        )

    def _fake_unfused(proj, qw, kw, angles, eps):
        events.append("_q_kv_norm_rope")
        return (
            torch.ones((proj.shape[0], 1280), dtype=torch.bfloat16),
            torch.ones((proj.shape[0], 512), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(ds_attention, "fused_q_kv_norm_rope_swa_write", _fail_fused)
    monkeypatch.setattr(ds_attention, "_q_kv_norm_rope", _fake_unfused)

    class _StubConcurrent:
        has_indexer = False

        def start(self, query_low, source, layer_angles, **kw):
            events.append("concurrent_start")
            return "pending"

        def finish(self, pending, dependency):
            events.append("concurrent_finish")
            return torch.zeros((2, 16, 512), dtype=torch.bfloat16)

    class _StubOverlapGather:
        def start(self, wv):
            events.append("cr_window_gather_start")
            return wv

        def finish(self, pending, query):
            events.append("cr_window_gather_finish")
            return pending

    overrides = {}
    if guard_name == "fused_qkv_norm_rope":
        overrides["fused_qkv_norm_rope"] = False
    elif guard_name == "mode":
        overrides["mode"] = "verify"
    elif guard_name == "concurrent_query":
        overrides["concurrent_query"] = _StubConcurrent()
    elif guard_name == "window_gather":
        overrides["window_gather"] = lambda wv: (events.append("window_gather"), wv)[1]
    elif guard_name == "cr_window_gather":
        overrides["cr_window_gather"] = _StubOverlapGather()
    elif guard_name == "cache_format":
        overrides["cache_format"] = "standard"
    elif guard_name == "snapshot_tokens":
        overrides["snapshot_tokens"] = 1

    attn, source, metadata, indices, _, _ = _build_attention(events=events, **overrides)
    _, _, _, observed = attn._run(source, metadata, (None, None, None), indices=indices)

    assert "fused_swa_write" not in events
    assert "window_writer" in events
    if guard_name == "fused_qkv_norm_rope":
        assert "query_norm" in events
        assert "window_norm" in events
        assert "angles_apply" in events
    else:
        assert "_q_kv_norm_rope" in events
    assert isinstance(observed["window_values"], torch.Tensor)
