# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives as recipe_collectives
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import decoder
from ignition.preparation.scratch import ScratchArena


class _FakeRoceRuntime:
    def __init__(
        self,
        *,
        world_size: int = 4,
        ring_rs_ag: bool = False,
        pipe_bytes: int = 128 << 20,
    ):
        self.world_size = world_size
        self.ring_rs_ag = ring_rs_ag
        self.pipe_bytes = pipe_bytes

    def should_reduce_scatter(self, tensor):
        return tensor.numel() * tensor.element_size() <= self.pipe_bytes

    def should_gather_shards(self, tensor):
        return (
            tensor.numel() * tensor.element_size() * self.world_size <= self.pipe_bytes
        )


def _build_decoder(
    monkeypatch,
    *,
    runtime,
    tokens: int = 1024,
    overlap: bool = True,
    encoder_only: bool = False,
    with_engram_full: bool = True,
):
    monkeypatch.setattr(
        recipe_collectives, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime)
    )
    monkeypatch.setattr(
        recipe_collectives,
        "row_shard_surfaces",
        lambda rt: isinstance(rt, _FakeRoceRuntime),
    )
    monkeypatch.setattr(
        decoder, "row_shard_surfaces", recipe_collectives.row_shard_surfaces
    )

    built_layers = []
    built_boundaries = []

    class FakeComponent:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, *args, **kwargs):
            return None

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.pipelined_ffn = kwargs["pipelined_ffn"]
            self.row_shard_dma = kwargs["row_shard_dma"]
            self.row_shard_roce = kwargs["row_shard_roce"]
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())
            self.post = None if kwargs["defer_post"] else object()
            self.cr_mlp_1 = SimpleNamespace(
                reduce=SimpleNamespace(plan=SimpleNamespace())
            )
            self.attention_hc = SimpleNamespace(plan=None)
            built_layers.append(self)

    class FakeBoundary:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.row_shard_dma = kwargs.get("row_shard_dma", False)
            self.row_shard_roce = kwargs.get("row_shard_roce", False)
            built_boundaries.append(self)

    monkeypatch.setattr(decoder, "PreparedTableRequests", FakeComponent)
    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeComponent)
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "AttentionIndices", FakeComponent)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder.PreparedDecoder,
        "_prepare_head",
        lambda self, *args, **kwargs: setattr(
            self, "head", lambda h, **kw: torch.zeros((1, 16))
        ),
    )

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    def make_attn(i):
        return {"compressor": object()} if i in (2, 8, 14, 20) else {}

    def make_engram(i):
        if i not in (1, 14):
            return None
        return (
            {"projection_full": object(), "projection": object()}
            if with_engram_full
            else {"projection": object()}
        )

    layers = tuple(
        FakeLayerWeights(engram=make_engram(i), attention=make_attn(i))
        for i in range(40)
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(
                SimpleNamespace(layer=2),
                SimpleNamespace(layer=8),
                SimpleNamespace(layer=14),
                SimpleNamespace(layer=20),
            ),
            text={
                "compress_ratios": [0, 0, *([2] * 18), *([1] * 20)],
                "rms_norm_eps": 1e-6,
            },
            draft=SimpleNamespace(target_layers=(37, 38, 39)),
        ),
        draft=None,
        layers=layers,
        replicated_attention={
            i: {"q_b_full": object(), "output_full": object(), "sink_full": object()}
            for i in range(20)
        },
        shard=TensorParallelShard(1, runtime.world_size),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
        attention=SimpleNamespace(
            output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
            window_values=torch.zeros((tokens, 512), dtype=torch.bfloat16),
        ),
        attention_output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        attention_hc=SimpleNamespace(
            normalized=torch.zeros((tokens, 5120), dtype=torch.bfloat16)
        ),
        hidden=torch.zeros((1, 5120), dtype=torch.bfloat16),
        local_logits=torch.zeros((1, 16), dtype=torch.float32),
        logits=torch.zeros((1, 16), dtype=torch.float32),
    )
    metadata = Metadata.allocate(tokens, 1, max(2, tokens // 128 + 2), "cpu")
    metadata.lengths.fill_(tokens)
    metadata.live_counts.copy_(torch.tensor([tokens, 1], dtype=torch.int32))
    workspace = ScratchArena("cpu", overlap=overlap)
    dec = decoder.PreparedDecoder(
        weights,
        None,
        scratch,
        metadata,
        None,
        mode="prefill",
        runtime=runtime,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name=f"test_roce_overlap_{tokens}",
        workspace=workspace,
        encoder_only=encoder_only,
        row_shard_prefill=True,
        row_shard_attention=True,
    )
    return dec, built_layers, built_boundaries


def test_prepared_decoder_roce_ring_rs_ag_enables_half_chunk_overlap(monkeypatch):
    rt_overlap = _FakeRoceRuntime(world_size=4, ring_rs_ag=True)
    dec, layers, boundaries = _build_decoder(
        monkeypatch, runtime=rt_overlap, tokens=1024, encoder_only=False
    )

    assert dec.row_shard_dma is True
    assert dec.row_shard_roce is False
    assert dec.shard_tokens == 128
    assert all(layer.row_shard_dma and layer.pipelined_ffn for layer in layers[:20])
    assert all(
        not layer.row_shard_dma and not layer.pipelined_ffn for layer in layers[20:]
    )
    assert len(boundaries) == 1 and boundaries[0].row_shard_dma is True


@pytest.mark.parametrize(
    ("ring_rs_ag", "tokens", "overlap"),
    [
        pytest.param(False, 1024, True, id="legacy-roce-runtime"),
        pytest.param(True, 1024, False, id="overlap-disabled"),
        pytest.param(True, 512, True, id="below-half-chunk-min-tokens"),
    ],
)
def test_prepared_decoder_roce_falls_back_to_serial_row_shard(
    monkeypatch, ring_rs_ag, tokens, overlap
):
    rt = _FakeRoceRuntime(world_size=4, ring_rs_ag=ring_rs_ag)
    dec, layers, _ = _build_decoder(
        monkeypatch, runtime=rt, tokens=tokens, overlap=overlap, encoder_only=True
    )

    assert dec.row_shard_dma is False
    assert dec.row_shard_roce is True
    assert all(not layer.row_shard_dma and layer.row_shard_roce for layer in layers)


def test_prepared_decoder_roce_overlap_requires_replicated_engram_projection(
    monkeypatch,
):
    rt_overlap = _FakeRoceRuntime(world_size=4, ring_rs_ag=True)
    dec, layers, _ = _build_decoder(
        monkeypatch,
        runtime=rt_overlap,
        tokens=1024,
        encoder_only=True,
        with_engram_full=False,
    )

    assert dec.row_shard_dma is False
    assert dec.row_shard_roce is False
    assert all(not layer.row_shard_dma and not layer.row_shard_roce for layer in layers)
