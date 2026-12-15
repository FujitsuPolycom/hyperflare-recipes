# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA poisoned-scratch and read-only pre_mix tests for DeepSeek V4.1 memset elision."""

import os
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import PreparationSession
from ignition.components.state import StateLayout, StateStorage
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components.mhc import MHCScratch, MHCWeights, PreparedMHC
from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder
from hyperflare_recipes.recipes.deepseek41 import engram as ds_engram

from .test_deepseek41_dead_memsets import _POISON_INT64, _PoisonAndCountOps

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@torch.no_grad()
@pytest.mark.parametrize("case", ["single_active", "all_inactive", "mixed_active_padded"])
def test_cuda_engram_table_requests_overwrites_poisoned_raw_history(case):
    device = torch.device("cuda:0")
    layout = StateLayout.from_specs([("engram_history", (3,), torch.int64)])
    pool = StateStorage.allocate(layout, slots=6, device=device)
    region = pool.region("engram_history")
    region[0] = torch.tensor([0, 0, 0], dtype=torch.int64, device=device)
    region[1] = torch.tensor([1, 2, 3], dtype=torch.int64, device=device)
    region[2] = torch.tensor([4, 5, 6], dtype=torch.int64, device=device)
    region[3] = torch.tensor([7, 99, 8], dtype=torch.int64, device=device)
    region[4] = torch.tensor([9, 10, 11], dtype=torch.int64, device=device)

    captured = []
    req = object.__new__(ds_engram.PreparedTableRequests)
    req.pool = pool
    req.token_map = torch.arange(10, 26, dtype=torch.int64, device=device)
    req.lookahead_inputs = None
    req.tokens = 8
    req.staged_heads = 24
    req.operations = (lambda tids, qsl, hist, live: captured.append(hist.clone()),)
    req.prefetch_mailboxes = (None,)

    if case == "single_active":
        state_rows = torch.tensor([4], dtype=torch.int64, device=device)
        starts = torch.tensor([2], dtype=torch.int64, device=device)
        lengths = torch.tensor([3], dtype=torch.int32, device=device)
    elif case == "all_inactive":
        state_rows = torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=device)
        starts = torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=device)
        lengths = torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device)
    else:
        state_rows = torch.tensor([1, 3, 2, 0, 4], dtype=torch.int64, device=device)
        starts = torch.tensor([0, 5, 1, 0, 2], dtype=torch.int64, device=device)
        lengths = torch.tensor([3, 2, 1, 0, 4], dtype=torch.int32, device=device)

    rows = state_rows.numel()
    meta = SimpleNamespace(
        starts=starts,
        state_rows=state_rows,
        lengths=lengths,
        token_ids=torch.arange(8, dtype=torch.int64, device=device),
        query_start_loc=torch.zeros(rows + 1, dtype=torch.int32, device=device),
        live_counts=torch.tensor(
            [int(lengths.sum().item()), int((lengths > 0).sum().item())], dtype=torch.int32, device=device
        ),
    )

    with _PoisonAndCountOps(poison_empty=True) as tracker:
        raw_history = req(meta)

    assert tracker.memset_ops == []
    expected_raw = region[state_rows]
    assert torch.equal(raw_history, expected_raw)
    assert not (raw_history == _POISON_INT64).any()
    assert len(captured) == 1

    cols = torch.arange(3, device=device)
    raw = torch.where(cols >= 3 - starts[:, None], expected_raw, 2)
    text = (raw >= 0) & (raw < req.token_map.numel())
    expected_hist = torch.where(text, req.token_map[raw.clamp(0, req.token_map.numel() - 1)], -1)
    assert torch.equal(captured[0], expected_hist)


@torch.no_grad()
def test_cuda_persistent_initial_pre_mix_is_read_only_across_repeated_mhc_calls():
    device = torch.device("cuda:0")
    tokens, hidden = 8, 5120
    g = torch.Generator(device=device).manual_seed(17)
    residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device, generator=g)
    weights = MHCWeights(
        fn=torch.randn((24, 4 * hidden), dtype=torch.float32, device=device, generator=g) * 0.02,
        scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device),
        base=torch.zeros(24, dtype=torch.float32, device=device),
        norm=torch.ones(hidden, dtype=torch.bfloat16, device=device),
    )
    scratch = MHCScratch.allocate(tokens, hidden, device)
    persistent_mix = ds_decoder._allocate_initial_pre_mix(tokens, device)
    expected_mix = persistent_mix.clone()
    pre_out_decl = torch.empty_like(persistent_mix)

    with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
        mhc = PreparedMHC(
            (residual,), weights, scratch,
            session=session, name="test.mhc.pre_mix_ro", workspace=None,
            pre_mix=persistent_mix, pre_out=pre_out_decl, rms_eps=1e-20, norm_eps=1e-20,
            hc_eps=1e-6, sinkhorn_iters=20,
        ).functional()

        ref_mix = torch.zeros((tokens, 4), dtype=torch.float32, device=device)
        ref_mix[:, 0].fill_(1.0)
        ref_pre_out = torch.full_like(ref_mix, float("nan"))
        ref_out, ref_post, ref_comb, ref_norm = mhc(residual, pre_mix=ref_mix, pre_out=ref_pre_out)

        captured_pre_out = torch.full_like(persistent_mix, float("nan"))

        def run():
            result = mhc(residual, pre_mix=persistent_mix, pre_out=captured_pre_out)
            for destination, value in zip(scratch.bind_args().values(), result, strict=True):
                destination.copy_(value)

        compiled = torch.compile(run, fullgraph=True)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()

        for _ in range(3):
            captured_pre_out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(persistent_mix, expected_mix)
            assert torch.equal(scratch.residual, ref_out)
            assert torch.equal(scratch.post, ref_post)
            assert torch.equal(scratch.comb, ref_comb)
            assert torch.equal(scratch.normalized, ref_norm)
            assert torch.equal(captured_pre_out, ref_pre_out)


@torch.no_grad()
def test_cuda_engram_table_requests_fx_graph_has_no_zero_fill_op():
    device = torch.device("cuda:0")
    layout = StateLayout.from_specs([("engram_history", (3,), torch.int64)])
    pool = StateStorage.allocate(layout, slots=4, device=device)
    req = object.__new__(ds_engram.PreparedTableRequests)
    req.pool = pool
    req.token_map = torch.arange(16, dtype=torch.int64, device=device)
    req.lookahead_inputs = None
    req.tokens = 4
    req.staged_heads = 24
    req.operations = ()
    req.prefetch_mailboxes = ()

    starts = torch.tensor([0, 3], dtype=torch.int64, device=device)
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device=device)
    token_ids = torch.arange(4, dtype=torch.int64, device=device)
    qsl = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    live_counts = torch.tensor([4, 2], dtype=torch.int32, device=device)

    def traced(s, sr, tids, q, lc):
        meta = SimpleNamespace(starts=s, state_rows=sr, token_ids=tids, query_start_loc=q, live_counts=lc)
        return req(meta)

    gm = make_fx(traced)(starts, state_rows, token_ids, qsl, live_counts)
    targets = {n.target for n in gm.graph.nodes if n.op == "call_function"}
    assert torch.ops.aten.zeros.default not in targets
    assert torch.ops.aten.zero_.default not in targets
    assert torch.ops.aten.full.default not in targets
