# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offloaded Gemma 4 per-layer token embeddings backed by Helios EngramTable delivery."""

from __future__ import annotations

import atexit
from contextlib import suppress
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
import weakref

import torch

from ignition.components.ngram_delivery import publish_requests
from ignition.components.readiness import PreparedReadinessWait, ReadinessTimings, wait_for_readiness
from ignition.preparation.runtime_core import FileSource

PLE_CHUNK_ROWS = 2048


def _unlink_path(path: Path | None) -> None:
    if path is None:
        return
    with suppress(FileNotFoundError, OSError):
        os.unlink(path)


def _write_tensor_bytes(output, tensor: torch.Tensor) -> None:
    contiguous = tensor.contiguous()
    if contiguous.device.type != "cpu":
        raise ValueError("CPU tensor required for raw byte serialization")
    if contiguous.nbytes > 0:
        output.write((ctypes.c_char * contiguous.nbytes).from_address(contiguous.data_ptr()))


def _validated_pad_token_id(config) -> int:
    raw_pad = config.text.get("pad_token_id")
    pad_token_id = 0 if raw_pad is None else raw_pad
    if type(pad_token_id) is not int or not 0 <= pad_token_id < config.ple_vocabulary:
        raise ValueError(
            f"Gemma 4 pad_token_id {pad_token_id!r} must be an integer in [0, {config.ple_vocabulary})"
        )
    return pad_token_id


def _dequantize_int8_pack_channel_chunk(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Match ``Gemma4WeightLoader.load_ple`` INT8_PACK_CHANNEL dequantization exactly."""
    if packed.ndim != 2 or packed.dtype != torch.int32:
        raise ValueError("INT8_PACK_CHANNEL packed chunk must be 2D int32")
    if scale.ndim != 2 or scale.shape != (packed.shape[0], 1) or scale.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("INT8_PACK_CHANNEL scale chunk must be 2D [rows, 1] BF16 or FP32")
    if not bool(torch.isfinite(scale.float()).all()):
        raise ValueError("INT8_PACK_CHANNEL weight_scale contains non-finite values")
    out = packed.contiguous().view(torch.uint8).to(torch.bfloat16)
    out.sub_(128.0).mul_(scale.to(torch.bfloat16))
    return out


@dataclass(frozen=True)
class PLESource:
    """Validated checkpoint span or streamed BF16 backing file for offloaded Gemma 4 PLE."""

    source: FileSource | None
    rows: int
    embedding_width: int
    row_bytes: int
    encoding: str
    global_scale: float
    temp_path: Path | None = None


def resolve_ple_source(
    manifest,
    config,
    *,
    materialize_source: bool = True,
    temp_dir: Path | str | None = None,
    chunk_rows: int = PLE_CHUNK_ROWS,
) -> PLESource:
    """Inspect Gemma 4 PLE checkpoint tensors and build a Helios EngramTable source span.

    Supports BF16 and F8_E4M3 zero-copy checkpoint spans as well as INT8_PACK_CHANNEL
    checkpoints streamed into a temporary BF16 file in bounded CPU chunks.
    """
    if config.ple_dim <= 0:
        raise ValueError("Gemma 4 checkpoint has no per-layer token embeddings (hidden_size_per_layer_input == 0)")
    if type(chunk_rows) is not int or chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer")

    rows = config.ple_vocabulary
    total_ple = config.num_layers * config.ple_dim
    ple_embed_name = f"{config.text_prefix}.embed_tokens_per_layer"
    ple_spec = config.quantization.get(ple_embed_name)

    if ple_spec is not None and ple_spec.get("quant_algo") == "INT8_PACK_CHANNEL":
        packed_name = f"{ple_embed_name}.weight_packed"
        scale_name = f"{ple_embed_name}.weight_scale"
        if packed_name not in manifest.tensors or scale_name not in manifest.tensors:
            raise ValueError(f"{ple_embed_name}: INT8_PACK_CHANNEL requires {packed_name} and {scale_name}")
        packed_meta = manifest.tensors[packed_name]
        scale_meta = manifest.tensors[scale_name]
        if total_ple % 4 != 0 or tuple(packed_meta.shape) != (rows, total_ple // 4) or packed_meta.dtype != "I32":
            raise ValueError(f"{ple_embed_name}: INT8_PACK_CHANNEL weight_packed shape or dtype mismatch")
        if tuple(scale_meta.shape) != (rows, 1) or scale_meta.dtype not in ("BF16", "F32"):
            raise ValueError(f"{ple_embed_name}: INT8_PACK_CHANNEL weight_scale shape or dtype mismatch")

        row_bytes = total_ple * 2
        if not materialize_source:
            return PLESource(
                source=None,
                rows=rows,
                embedding_width=total_ple,
                row_bytes=row_bytes,
                encoding="BF16",
                global_scale=0.0,
                temp_path=None,
            )

        from safetensors import safe_open

        packed_file = manifest.snapshot / packed_meta.shard
        scale_file = manifest.snapshot / scale_meta.shard
        fd, raw_temp = tempfile.mkstemp(prefix="gemma4-ple-bf16-", suffix=".bin", dir=temp_dir)
        temp_path = Path(raw_temp)
        try:
            with os.fdopen(fd, "wb") as output:
                with safe_open(str(packed_file), framework="pt", device="cpu") as sf_packed:
                    packed_slice = sf_packed.get_slice(packed_name)
                    if scale_file == packed_file:
                        scale_slice = sf_packed.get_slice(scale_name)
                        for start in range(0, rows, chunk_rows):
                            end = min(start + chunk_rows, rows)
                            chunk = _dequantize_int8_pack_channel_chunk(
                                packed_slice[start:end],
                                scale_slice[start:end],
                            )
                            _write_tensor_bytes(output, chunk)
                    else:
                        with safe_open(str(scale_file), framework="pt", device="cpu") as sf_scale:
                            scale_slice = sf_scale.get_slice(scale_name)
                            for start in range(0, rows, chunk_rows):
                                end = min(start + chunk_rows, rows)
                                chunk = _dequantize_int8_pack_channel_chunk(
                                    packed_slice[start:end],
                                    scale_slice[start:end],
                                )
                                _write_tensor_bytes(output, chunk)
                output.flush()
                os.fsync(output.fileno())
        except BaseException:
            _unlink_path(temp_path)
            raise

        total_nbytes = rows * row_bytes
        return PLESource(
            source=FileSource(temp_path, 0, total_nbytes),
            rows=rows,
            embedding_width=total_ple,
            row_bytes=row_bytes,
            encoding="BF16",
            global_scale=0.0,
            temp_path=temp_path,
        )

    tensor_name = f"{ple_embed_name}.weight"
    if tensor_name not in manifest.tensors:
        raise ValueError(f"{tensor_name}: missing per-layer token embedding tensor in checkpoint")
    meta = manifest.tensors[tensor_name]
    if tuple(meta.shape) != (rows, total_ple):
        raise ValueError(
            f"{tensor_name}: expected shape ({rows}, {total_ple}), got {meta.dtype} {tuple(meta.shape)}"
        )
    if meta.dtype == "BF16":
        encoding = "BF16"
        global_scale = 0.0
        row_bytes = total_ple * 2
    elif meta.dtype == "F8_E4M3":
        encoding = "FP8_E4M3_GLOBAL"
        scale_name = f"{ple_embed_name}.weight_scale"
        if scale_name not in manifest.tensors:
            raise ValueError(f"{tensor_name}: F8_E4M3 PLE table requires {scale_name}")
        from safetensors import safe_open

        scale_meta = manifest.tensors[scale_name]
        with safe_open(str(manifest.snapshot / scale_meta.shard), framework="pt", device="cpu") as sf:
            scale_tensor = sf.get_tensor(scale_name)
        if scale_tensor.numel() != 1:
            raise ValueError(f"{scale_name}: expected scalar FP8 global_scale, got shape {tuple(scale_tensor.shape)}")
        global_scale = float(scale_tensor.float().item())
        if not (math.isfinite(global_scale) and global_scale > 0.0):
            raise ValueError(f"{scale_name}: expected finite positive global_scale, got {global_scale}")
        row_bytes = total_ple
    else:
        raise ValueError(
            f"{tensor_name}: expected BF16 or F8_E4M3 ({rows}, {total_ple}), got {meta.dtype} {tuple(meta.shape)}"
        )

    expected_nbytes = rows * row_bytes
    if meta.nbytes != expected_nbytes:
        raise ValueError(f"{tensor_name}: expected {expected_nbytes} bytes, got {meta.nbytes}")

    source = FileSource(manifest.snapshot / meta.shard, meta.offset, meta.nbytes) if materialize_source else None
    return PLESource(
        source=source,
        rows=rows,
        embedding_width=total_ple,
        row_bytes=row_bytes,
        encoding=encoding,
        global_scale=global_scale,
        temp_path=None,
    )


def decode_staged_ple(
    raw_bytes: torch.Tensor,
    *,
    encoding: str,
    embedding_width: int,
    scale_multiplier: float = 1.0,
    apply_scale: bool = True,
) -> torch.Tensor:
    """Decode staged uint8 PLE rows into contiguous BF16 embeddings."""
    if raw_bytes.dtype != torch.uint8 or raw_bytes.ndim != 2:
        raise ValueError("staged PLE buffer must be a 2D uint8 tensor")
    if encoding == "BF16":
        expected_cols = embedding_width * 2
        if raw_bytes.shape[1] != expected_cols:
            raise ValueError(f"BF16 staged PLE expects {expected_cols} bytes per row, got {raw_bytes.shape[1]}")
        return raw_bytes.contiguous().view(torch.bfloat16)
    if encoding == "FP8_E4M3_GLOBAL":
        if raw_bytes.shape[1] != embedding_width:
            raise ValueError(
                f"FP8_E4M3_GLOBAL staged PLE expects {embedding_width} bytes per row, got {raw_bytes.shape[1]}"
            )
        decoded = raw_bytes.contiguous().view(torch.float8_e4m3fn).to(torch.bfloat16)
        if apply_scale:
            decoded = decoded * torch.tensor(scale_multiplier, dtype=torch.bfloat16, device=raw_bytes.device)
        return decoded
    raise ValueError(f"unsupported Gemma 4 PLE encoding: {encoding!r}")


@torch.library.custom_op(
    "flare::gemma4_ple_wait_and_read",
    mutates_args=("out", "timings", "barrier_output"),
)
def _wait_and_read_ple(
    source: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    interval: int,
    barrier: int,
    event: int,
    is_fp8: bool,
) -> None:
    wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
    if is_fp8:
        out.copy_(weights.view(torch.float8_e4m3fn))
    else:
        out.copy_(weights.view(torch.bfloat16))


@_wait_and_read_ple.register_fake
def _wait_and_read_ple_fake(
    source,
    weights,
    out,
    timings,
    frame,
    barrier_input,
    barrier_output,
    interval,
    barrier,
    event,
    is_fp8,
):
    pass


class Gemma4PLETable:
    """Offloaded Gemma 4 PLE table exported as a single-plane Helios EngramTable.

    Keeps the multi-GiB ``embed_tokens_per_layer`` matrix off GPU VRAM and exports it as a
    1-head ``IDENTITY`` table (``BF16`` or ``FP8_E4M3_GLOBAL``) backed by Helios RAM or disk
    storage. Only the ``[max_tokens, row_bytes]`` staging buffer and mapped host request
    mailbox remain resident on the GPU.
    """

    def __init__(
        self,
        *,
        source: FileSource | None,
        rows: int,
        embedding_width: int,
        row_bytes: int,
        encoding: str,
        global_scale: float,
        pad_token_id: int,
        weights: torch.Tensor,
        hashes: torch.Tensor,
        mailbox,
        ready,
        timings,
        sequence: torch.Tensor,
        readiness_runtime=None,
        temp_path: Path | None = None,
    ):
        self.source = source
        self.rows = rows
        self.embedding_width = embedding_width
        self.row_bytes = row_bytes
        self.encoding = encoding
        self.global_scale = float(global_scale)
        self.scale_multiplier = self.global_scale if encoding == "FP8_E4M3_GLOBAL" else 1.0
        self.pad_token_id = pad_token_id
        self.weights = weights
        self.hashes = hashes
        self.mailbox = mailbox
        self.ready = ready
        self.timings = timings
        self.sequence = sequence
        self.readiness_runtime = readiness_runtime
        self._temp_path = temp_path
        self._finalizer = None
        if temp_path is not None:
            self._finalizer = weakref.finalize(self, _unlink_path, temp_path)
            atexit.register(self._finalizer)

    @classmethod
    def allocate(
        cls,
        manifest,
        config,
        max_tokens: int,
        device,
        *,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        host_allocator=None,
        readiness_runtime=None,
        materialize_source: bool = True,
        temp_dir: Path | str | None = None,
        timings=None,
        ready_event=None,
        chunk_rows: int = PLE_CHUNK_ROWS,
    ) -> "Gemma4PLETable":
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        device = torch.device(device)
        if device.type != "cuda" and (host_allocator is None or timings is None or ready_event is None):
            raise ValueError(
                "Gemma4PLETable requires a CUDA device unless host_allocator, ready_event, and timings are provided"
            )
        pad_token_id = _validated_pad_token_id(config)
        resolved = resolve_ple_source(
            manifest,
            config,
            materialize_source=materialize_source,
            temp_dir=temp_dir,
            chunk_rows=chunk_rows,
        )
        mailbox = None
        try:
            shape = (max_tokens + 1,)
            if host_allocator is None:
                from ignition.preparation.storage_views import MappedHostAllocation

                mailbox = MappedHostAllocation(shape, torch.int64, device)
            else:
                mailbox = host_allocator("ple_requests", shape, torch.int64)
            mailbox.host_view.zero_()
            if ready_event is None:
                ready = torch.cuda.Event(external=True)
                ready.record(torch.cuda.current_stream(device))
            else:
                ready = ready_event
            resolved_timings = ReadinessTimings.allocate(frame, 1) if timings is None else timings
            weights = torch.zeros((max_tokens, resolved.row_bytes), dtype=torch.uint8, device=device)
            hashes = torch.full((max_tokens, 1), -1, dtype=torch.int64, device=device)
            return cls(
                source=resolved.source,
                rows=resolved.rows,
                embedding_width=resolved.embedding_width,
                row_bytes=resolved.row_bytes,
                encoding=resolved.encoding,
                global_scale=resolved.global_scale,
                pad_token_id=pad_token_id,
                weights=weights,
                hashes=hashes,
                mailbox=mailbox,
                ready=ready,
                timings=resolved_timings,
                sequence=sequence,
                readiness_runtime=readiness_runtime,
                temp_path=resolved.temp_path,
            )
        except BaseException:
            if mailbox is not None:
                with suppress(Exception):
                    mailbox.close()
            _unlink_path(resolved.temp_path)
            raise

    @property
    def offloaded_bytes(self) -> int:
        return self.rows * self.row_bytes

    @property
    def mapped_host_bytes(self) -> int:
        return self.mailbox.host_view.nbytes

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "ple_weights": self.weights,
            "ple_hashes": self.hashes,
            "ple_requests": self.mailbox.device_view,
            **self.timings.buffers(),
        }

    def events(self) -> dict[str, int]:
        return {"ple_ready": self.ready.cuda_event}

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((t.data_ptr(), t.nbytes) for t in (self.weights, self.hashes))

    def resident_catalog(self) -> dict:
        """Describe the single weight plane for ``ignition debug-serve`` RAM handoff."""
        if self.source is None:
            raise RuntimeError("PLE table source was not materialized on this rank")
        return {
            "vocabulary": self.rows,
            "tables": [
                {
                    "planes": [
                        {
                            "segments": [
                                {
                                    "path": str(self.source.path),
                                    "offset": self.source.offset,
                                    "nbytes": self.source.nbytes,
                                }
                            ],
                            "row_bytes": self.row_bytes,
                        }
                    ],
                    "heads": 1,
                    "weights": "ple_weights",
                    "scales": None,
                    "hashes": "ple_hashes",
                    "event": "ple_ready",
                    "request": "ple_requests",
                }
            ],
        }

    def export_metadata(self) -> dict:
        """Describe single-plane IDENTITY table geometry and spans for native core export."""
        if self.source is None:
            raise RuntimeError("PLE table source was not materialized on this rank")
        table = dict(
            layer=0,
            rows=self.rows,
            embedding_width=self.embedding_width,
            scale_block=0,
            encoding=self.encoding,
            weight_buffer="ple_weights",
            scale_buffer="",
            hash_buffer="ple_hashes",
            ready_event="ple_ready",
            request_buffer="ple_requests",
            global_scale=0.0 if self.encoding == "BF16" else self.global_scale,
            hash=dict(method="IDENTITY", orders=[], multipliers=[], primes=[], offsets=[]),
            weights=[
                dict(
                    path=str(self.source.path),
                    offset=self.source.offset,
                    nbytes=self.source.nbytes,
                )
            ],
        )
        return dict(
            pad_token_id=self.pad_token_id,
            compressed_vocabulary=self.rows,
            tables=[table],
        )

    def close(self) -> None:
        try:
            self.mailbox.close()
        finally:
            if self._finalizer is not None:
                atexit.unregister(self._finalizer)
                if self._finalizer.alive:
                    self._finalizer()
                self._finalizer = None
            elif self._temp_path is not None:
                _unlink_path(self._temp_path)
            self._temp_path = None


class PreparedGemma4PLERead:
    """Per-graph mailbox publisher and readiness-gated PLE reader for ``PreparedDecoder``."""

    def __init__(self, table: Gemma4PLETable, tokens: int, *, device, session, name: str, coordinator=None):
        if not 0 < tokens <= table.hashes.shape[0]:
            raise ValueError("Gemma 4 PLE graph tokens must fit the allocated staging buffer")
        from hyperflare_recipes.components.collectives import readiness_barrier

        self.table = table
        self.tokens = tokens
        self.weights = table.weights[:tokens]
        self.mailbox = table.mailbox.device_view
        self.sequence = table.sequence
        self.event = table.ready.cuda_event
        self.is_fp8 = table.encoding == "FP8_E4M3_GLOBAL"
        barrier = readiness_barrier(
            device,
            runtime=table.readiness_runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".readiness",
        )
        self.wait = PreparedReadinessWait(table.timings, 0, barrier=barrier)

    def functional(self, *, session):
        self.wait.functional(session=session)
        return self

    def publish(self, ple_ids: torch.Tensor) -> None:
        publish_requests(ple_ids.contiguous(), self.mailbox, self.sequence)

    def wait_and_read(self, source: torch.Tensor) -> torch.Tensor:
        out = torch.empty((self.tokens, self.table.embedding_width), dtype=torch.bfloat16, device=source.device)
        barrier_in, barrier_out = self.wait.operands(source)
        _wait_and_read_ple(
            source,
            self.weights,
            out,
            self.wait.timings.timestamps,
            self.wait.timings.frame,
            barrier_in,
            barrier_out,
            self.wait.interval,
            self.wait.handle,
            self.event,
            self.is_fp8,
        )
        return out
