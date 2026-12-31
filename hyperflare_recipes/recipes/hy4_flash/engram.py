# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-backed FP8_E4M3_E8M0 / NVFP4_E4M3_GLOBAL n-gram tables, GPU hashing, and 4-stream Engram injection.

Each delivered row contains one 96-element head. N-gram hashing runs in PyTorch (``PreparedTableRequests``) because
``ignition.components.engram.PreparedEngramRequests`` targets order-4 24-head hashing with a
3-token history window, whereas Hy4-flash hashes order-3 (2-gram and 3-gram) 16-head tables
over a 2-token continuation history.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import weakref

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.ihc import row_sum_fp32
from hyperflare_recipes.components.linear import prepare_projection
from ignition.components.engram import EngramInputs
from ignition.components.ngram_delivery import publish_requests
from ignition.components.readiness import PreparedReadinessWait, ReadinessTimings, wait_for_readiness
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.runtime_core import FileSource
from ignition.preparation.triton import warmup_triton
from ignition.progress import phase

from .config import (
    ENGRAM_HEADS,
    ENGRAM_HEADS_PER_NGRAM,
    ENGRAM_HEAD_DIM,
    ENGRAM_MAX_NGRAM,
    HC_MULT,
    HIDDEN_SIZE,
    IMAGE_NEWLINE_TOKEN,
    IMAGE_TOKEN,
    VIDEO_TOKEN,
    VOCABULARY,
    dense_activation_mode,
)

ENGRAM_FP8_SCALE_BLOCK = 32
ENGRAM_FP8_SCALE_BYTES = ENGRAM_HEAD_DIM // ENGRAM_FP8_SCALE_BLOCK  # 3
ENGRAM_NVFP4_ROW_BYTES = ENGRAM_HEAD_DIM // 2  # 48
ENGRAM_NVFP4_SCALE_BLOCK = 16
ENGRAM_NVFP4_SCALE_BYTES = ENGRAM_HEAD_DIM // ENGRAM_NVFP4_SCALE_BLOCK  # 6
_FP4_SIGNED_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP4_POSITIVE_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP8_E4M3_MAX = 448.0
_FP4_E2M1_MAX = 6.0
_ENGRAM_NVFP4_MSE_FACTORS = (0.88, 1.00, 1.25, 1.50)
_ENGRAM_STREAM_CHUNK_ROWS = 65_536
_ENGRAM_EVICT_STRIDE_BYTES = 256 << 20
_ENGRAM_RAMFS_THRESHOLD_BYTES = 1 << 30


def _read_exact_into(fin, view: memoryview, *, layer: int) -> None:
    filled = 0
    total = len(view)
    while filled < total:
        n = fin.readinto(view[filled:])
        if not n:
            raise ValueError(f"truncated BF16 Engram read on layer {layer}")
        filled += n


def _advise_dontneed(fd: int, offset: int, length: int) -> None:
    if length <= 0 or not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def _advise_sequential(fd: int, offset: int, length: int) -> None:
    if length <= 0 or not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_SEQUENTIAL"):
        return
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_SEQUENTIAL)
    except OSError:
        pass


def _flush_and_evict(f, offset: int, length: int) -> None:
    if length <= 0:
        return
    f.flush()
    fd = f.fileno()
    try:
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)
    except OSError:
        pass
    _advise_dontneed(fd, offset, length)


def _mount_fstype(path: Path, mountinfo: Path = Path("/proc/self/mountinfo")) -> str | None:
    """Return the Linux mount filesystem type containing ``path``, or None when unavailable."""
    if os.name == "nt" or not mountinfo.is_file():
        return None
    target = path.resolve()
    best_depth = -1
    best_fs: str | None = None
    try:
        lines = mountinfo.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if " - " not in line:
            continue
        left, right = line.split(" - ", 1)
        fields = left.split()
        right_fields = right.split()
        if len(fields) < 5 or not right_fields:
            continue
        mount_raw = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        mount_path = Path(mount_raw)
        if target == mount_path or target.is_relative_to(mount_path):
            depth = len(mount_path.parts)
            # Later mountinfo entries at the same mount point shadow earlier mounts.
            if depth >= best_depth:
                best_depth = depth
                best_fs = right_fields[0]
    return best_fs


def _is_ram_backed_fs(path: Path, mountinfo: Path = Path("/proc/self/mountinfo")) -> bool:
    return _mount_fstype(path, mountinfo) in ("tmpfs", "ramfs")


def _resolve_staging_root(
    staging_dir: Path | None,
    snapshot: Path,
    needed_bytes: int,
    *,
    mountinfo: Path = Path("/proc/self/mountinfo"),
) -> Path | None:
    """Select a disk-backed staging parent directory and reject RAM-backed tmpfs for multi-GiB tables."""
    if staging_dir is not None:
        root = Path(staging_dir)
        root.mkdir(parents=True, exist_ok=True)
        if needed_bytes >= _ENGRAM_RAMFS_THRESHOLD_BYTES and _is_ram_backed_fs(root, mountinfo):
            raise RuntimeError(
                f"Engram staging directory {root} is on a RAM-backed filesystem; "
                f"staging {needed_bytes / (1 << 30):.2f} GiB would exhaust host/unified memory. "
                "Set [paths] kernel_cache in config.toml to a directory on a disk-backed filesystem."
            )
        return root

    default_tmp = Path(tempfile.gettempdir())
    if needed_bytes < _ENGRAM_RAMFS_THRESHOLD_BYTES or not _is_ram_backed_fs(default_tmp, mountinfo):
        return None
    for candidate in (Path.home() / ".cache" / "flare", snapshot.parent):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if not _is_ram_backed_fs(candidate, mountinfo):
            return candidate
    raise RuntimeError(
        f"default temporary directory {default_tmp} is RAM-backed and no disk-backed fallback was writable "
        f"for {needed_bytes / (1 << 30):.2f} GiB of staged Engram tables; "
        "set [paths] kernel_cache in config.toml to a directory on a disk-backed filesystem."
    )


class _StagedEngramDirectory:
    """Owned temporary directory storing stream-quantized BF16 Engram planes until assembly finishes."""

    def __init__(self, staging_dir: Path | None = None):
        base = None
        if staging_dir is not None:
            base = Path(staging_dir)
            base.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(prefix="hy4-engram-", dir=base))
        self._finalizer = weakref.finalize(self, shutil.rmtree, self.path, True)
        self.retained_for_export = False

    def retain_for_export(self) -> None:
        """Keep staged plane files past PreparedModel.close() until core payload assembly completes."""
        self.retained_for_export = True

    def close(self, *, force: bool = False) -> None:
        if self.retained_for_export and not force:
            return
        self._finalizer()


def _quantize_e2m1_rtne(x: torch.Tensor, pos_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-to-nearest-even FP4 E2M1 quantization matching Blackwell cvt.rn.satfinite.e2m1x2.f32."""
    neg = x < 0
    sign_bit = neg.to(torch.uint8) << 3
    ax = x.abs()
    code = (
        (ax > 0.25).to(torch.uint8)
        + (ax >= 0.75).to(torch.uint8)
        + (ax > 1.25).to(torch.uint8)
        + (ax >= 1.75).to(torch.uint8)
        + (ax > 2.5).to(torch.uint8)
        + (ax >= 3.5).to(torch.uint8)
        + (ax > 5.0).to(torch.uint8)
    )
    deq = pos_grid[code.long()]
    deq = torch.where(neg, -deq, deq)
    return (code | sign_bit), deq


@torch.no_grad()
def quantize_engram_nvfp4_chunk(
    chunk: torch.Tensor,
    global_scale: float,
    *,
    mse_factors: tuple[float, ...] = _ENGRAM_NVFP4_MSE_FACTORS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[N, 96]`` BF16/FP32 Engram chunk into ``(uint8 [N, 48], float8_e4m3fn [N, 6])``."""
    if chunk.ndim != 2 or chunk.shape[1] != ENGRAM_HEAD_DIM:
        raise ValueError(f"expected Engram chunk shape (N, {ENGRAM_HEAD_DIM}), got {tuple(chunk.shape)}")
    if not (math.isfinite(global_scale) and global_scale > 0.0):
        raise ValueError(f"global_scale must be positive finite, got {global_scale!r}")
    n = chunk.shape[0]
    w = chunk.float().view(n, ENGRAM_NVFP4_SCALE_BYTES, ENGRAM_NVFP4_SCALE_BLOCK)
    block_amax = w.abs().amax(dim=-1)
    base_scale = block_amax / (_FP4_E2M1_MAX * global_scale)

    pos_grid = torch.tensor(_FP4_POSITIVE_VALUES, dtype=torch.float32, device=chunk.device)
    best_err = torch.full((n, ENGRAM_NVFP4_SCALE_BYTES), float("inf"), dtype=torch.float32, device=chunk.device)
    best_scale_fp8 = torch.zeros(
        (n, ENGRAM_NVFP4_SCALE_BYTES), dtype=torch.float8_e4m3fn, device=chunk.device
    )
    best_codes = torch.zeros(
        (n, ENGRAM_NVFP4_SCALE_BYTES, ENGRAM_NVFP4_SCALE_BLOCK), dtype=torch.uint8, device=chunk.device
    )
    min_fp8 = float(torch.finfo(torch.float8_e4m3fn).tiny)
    zero_mask = block_amax == 0.0

    for factor in mse_factors:
        cand_fp8 = (base_scale * factor).clamp(0.0, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        cand_f32 = cand_fp8.float()
        eff_scale = cand_f32 * global_scale
        inv_eff = torch.where(eff_scale > 0.0, eff_scale.reciprocal(), torch.zeros_like(eff_scale))
        codes, deq_q = _quantize_e2m1_rtne(w * inv_eff.unsqueeze(-1), pos_grid)
        err = (w - deq_q * eff_scale.unsqueeze(-1)).square().sum(dim=-1)
        err = torch.where(zero_mask & (cand_f32 > min_fp8), torch.full_like(err, float("inf")), err)
        improved = err < best_err
        best_err = torch.where(improved, err, best_err)
        best_scale_fp8 = torch.where(improved, cand_fp8, best_scale_fp8)
        best_codes = torch.where(improved.unsqueeze(-1), codes, best_codes)

    flat_codes = best_codes.view(n, ENGRAM_HEAD_DIM)
    packed = ((flat_codes[:, 0::2] & 0x0F) | ((flat_codes[:, 1::2] & 0x0F) << 4)).contiguous()
    return packed, best_scale_fp8.contiguous()


@torch.no_grad()
def quantize_engram_fp8_chunk(chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[N, 96]`` BF16/FP32 Engram chunk into ``(float8_e4m3fn [N, 96], uint8 E8M0 [N, 3])``."""
    if chunk.ndim != 2 or chunk.shape[1] != ENGRAM_HEAD_DIM:
        raise ValueError(f"expected Engram chunk shape (N, {ENGRAM_HEAD_DIM}), got {tuple(chunk.shape)}")
    n = chunk.shape[0]
    blocks = chunk.float().view(n, ENGRAM_FP8_SCALE_BYTES, ENGRAM_FP8_SCALE_BLOCK)
    amax = blocks.abs().amax(dim=-1)
    ratio = (amax / _FP8_E4M3_MAX).clamp_min(2.0 ** -127)
    exp_hi = torch.ceil(torch.log2(ratio)).clamp(-127.0, 127.0)
    exp_hi = torch.where(amax > 0.0, exp_hi, torch.zeros_like(exp_hi))
    exp_lo = (exp_hi - 1.0).clamp(-127.0, 127.0)

    def _eval(exp_cand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_s = torch.where(amax > 0.0, torch.exp2(-exp_cand), torch.zeros_like(exp_cand))
        s = torch.where(amax > 0.0, torch.exp2(exp_cand), torch.zeros_like(exp_cand))
        q_c = (blocks * inv_s.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        err = (blocks - q_c.float() * s.unsqueeze(-1)).square().sum(dim=-1)
        return q_c, err

    q_hi, err_hi = _eval(exp_hi)
    q_lo, err_lo = _eval(exp_lo)
    use_lo = (amax > 0.0) & (err_lo < err_hi)
    best_exp = torch.where(use_lo, exp_lo, exp_hi)
    best_q = torch.where(use_lo.unsqueeze(-1), q_lo, q_hi)
    scale_u8 = (best_exp.to(torch.int32) + 127).to(torch.uint8)
    return best_q.view(n, ENGRAM_HEAD_DIM).contiguous(), scale_u8.contiguous()


def _stream_quantize_bf16_engram_table(
    *,
    src_path: Path,
    src_offset: int,
    rows: int,
    layer: int,
    target_format: str,
    device: torch.device,
    out_dir: Path,
    chunk_rows: int = _ENGRAM_STREAM_CHUNK_ROWS,
    stage=None,
    layer_label: str = "",
) -> tuple[FileSource, FileSource, float | None]:
    """Stream-quantize a BF16 Engram table with bounded page cache and reusable host buffers."""
    row_bytes_in = ENGRAM_HEAD_DIM * 2
    total_in_bytes = rows * row_bytes_in
    w_path = out_dir / f"engram_layer_{layer}_weights.bin"
    s_path = out_dir / f"engram_layer_{layer}_scales.bin"
    in_buf = bytearray(min(rows, chunk_rows) * row_bytes_in)
    in_mv = memoryview(in_buf)
    report_step = max(chunk_rows, rows // 10)

    global_scale: float | None = None
    if target_format == "nvfp4":
        max_abs = 1e-6
        t_scan = time.monotonic()
        next_scan_report = report_step
        with open(src_path, "rb") as fin:
            fin_fd = fin.fileno()
            _advise_sequential(fin_fd, src_offset, total_in_bytes)
            fin.seek(src_offset)
            evict_start = src_offset
            cur_in = src_offset
            for start in range(0, rows, chunk_rows):
                count = min(chunk_rows, rows - start)
                nbytes = count * row_bytes_in
                _read_exact_into(fin, in_mv[:nbytes], layer=layer)
                cur_in += nbytes
                chunk = (
                    torch.frombuffer(in_buf, dtype=torch.uint8, count=nbytes)
                    .view(torch.bfloat16)
                    .view(count, ENGRAM_HEAD_DIM)
                    .to(device)
                )
                max_abs = max(max_abs, float(chunk.abs().amax().item()))
                del chunk
                if cur_in - evict_start >= _ENGRAM_EVICT_STRIDE_BYTES:
                    _advise_dontneed(fin_fd, evict_start, cur_in - evict_start)
                    evict_start = cur_in
                done = start + count
                if stage is not None and (done >= next_scan_report or done == rows):
                    pct = int((100 * done) // max(1, rows))
                    elapsed = max(1e-3, time.monotonic() - t_scan)
                    mib_s = ((cur_in - src_offset) / (1 << 20)) / elapsed
                    stage.update(f"{layer_label} (scan {pct}%, {mib_s:.0f} MiB/s in)")
                    while next_scan_report <= done:
                        next_scan_report += report_step
            _advise_dontneed(fin_fd, evict_start, cur_in - evict_start)
        global_scale = max_abs / (_FP8_E4M3_MAX * 4.0)
        row_bytes_out = ENGRAM_NVFP4_ROW_BYTES
        scale_bytes_out = ENGRAM_NVFP4_SCALE_BYTES
    else:
        row_bytes_out = ENGRAM_HEAD_DIM
        scale_bytes_out = ENGRAM_FP8_SCALE_BYTES

    t0 = time.monotonic()
    next_report = report_step
    with open(src_path, "rb") as fin, open(w_path, "wb") as fw, open(s_path, "wb") as fs:
        fin_fd = fin.fileno()
        _advise_sequential(fin_fd, src_offset, total_in_bytes)
        fin.seek(src_offset)
        in_evict_start = src_offset
        cur_in = src_offset
        w_evict_start = 0
        cur_w = 0
        s_evict_start = 0
        cur_s = 0
        for start in range(0, rows, chunk_rows):
            count = min(chunk_rows, rows - start)
            nbytes = count * row_bytes_in
            _read_exact_into(fin, in_mv[:nbytes], layer=layer)
            cur_in += nbytes
            chunk = (
                torch.frombuffer(in_buf, dtype=torch.uint8, count=nbytes)
                .view(torch.bfloat16)
                .view(count, ENGRAM_HEAD_DIM)
                .to(device)
            )
            if target_format == "nvfp4":
                assert global_scale is not None
                q_t, s_t = quantize_engram_nvfp4_chunk(chunk, global_scale)
            else:
                q_t, s_t = quantize_engram_fp8_chunk(chunk)
            q_cpu = q_t.contiguous().view(torch.uint8).reshape(-1).cpu()
            s_cpu = s_t.contiguous().view(torch.uint8).reshape(-1).cpu()
            del chunk, q_t, s_t
            fw.write(memoryview(q_cpu.numpy()))
            fs.write(memoryview(s_cpu.numpy()))
            cur_w += count * row_bytes_out
            cur_s += count * scale_bytes_out
            del q_cpu, s_cpu

            if cur_in - in_evict_start >= _ENGRAM_EVICT_STRIDE_BYTES:
                _advise_dontneed(fin_fd, in_evict_start, cur_in - in_evict_start)
                in_evict_start = cur_in
            if cur_w - w_evict_start >= _ENGRAM_EVICT_STRIDE_BYTES:
                _flush_and_evict(fw, w_evict_start, cur_w - w_evict_start)
                w_evict_start = cur_w
                _flush_and_evict(fs, s_evict_start, cur_s - s_evict_start)
                s_evict_start = cur_s
            done = start + count
            if stage is not None and (done >= next_report or done == rows):
                pct = int((100 * done) // max(1, rows))
                elapsed = max(1e-3, time.monotonic() - t0)
                mib_s = (cur_w / (1 << 20)) / elapsed
                stage.update(f"{layer_label} ({pct}%, {mib_s:.0f} MiB/s out)")
                while next_report <= done:
                    next_report += max(chunk_rows, rows // 10)

        _advise_dontneed(fin_fd, in_evict_start, cur_in - in_evict_start)
        _flush_and_evict(fw, w_evict_start, cur_w - w_evict_start)
        _flush_and_evict(fs, s_evict_start, cur_s - s_evict_start)

    del in_mv, in_buf
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        FileSource(w_path, 0, rows * row_bytes_out),
        FileSource(s_path, 0, rows * scale_bytes_out),
        global_scale,
    )


def _build_token_map(lookup: list[int], pad_id: int) -> tuple[list[int], int]:
    """Extend a frozen lookup table to VOCABULARY and alias IMAGE_NEWLINE_TOKEN to IMAGE_TOKEN."""
    if len(lookup) > VOCABULARY:
        raise ValueError(f"lookup_table length {len(lookup)} exceeds vocabulary {VOCABULARY}")
    if not 0 <= pad_id < len(lookup):
        raise ValueError(f"engram_pad_id {pad_id} out of range for lookup_table length {len(lookup)}")
    pad_mapped = int(lookup[pad_id])
    # Extend to full vocabulary with pad_mapped; align IMAGE_NEWLINE_TOKEN to IMAGE_TOKEN
    # so n-grams crossing image boundaries match Transformers bit-for-bit.
    token_map = [int(v) for v in lookup] + [pad_mapped] * (VOCABULARY - len(lookup))
    token_map[IMAGE_NEWLINE_TOKEN] = token_map[IMAGE_TOKEN]
    compressed_vocab = max(lookup) + 1
    return token_map, compressed_vocab


def dequantize_nvfp4_engram(
    packed: torch.Tensor,
    scales: torch.Tensor,
    global_scale: float,
    lut: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed ``uint8 [..., 48]`` E2M1 + ``uint8 [..., 6]`` E4M3 rows to ``[..., 96]``."""
    prefix = packed.shape[:-1]
    raw = packed.view(*prefix, ENGRAM_NVFP4_SCALE_BYTES, ENGRAM_NVFP4_SCALE_BLOCK // 2)
    low = (raw & 0x0F).long()
    high = ((raw >> 4) & 0x0F).long()
    codes = torch.stack((low, high), dim=-1).reshape(*prefix, ENGRAM_NVFP4_SCALE_BYTES, ENGRAM_NVFP4_SCALE_BLOCK)
    vals = lut[codes]
    s = scales.view(torch.float8_e4m3fn).view(*prefix, ENGRAM_NVFP4_SCALE_BYTES, 1).float() * global_scale
    return (vals * s).reshape(*prefix, ENGRAM_HEAD_DIM).to(dtype)


def _draw_hash_multipliers(layer_id_1based: int, compressed_vocab_size: int, seed: int) -> tuple[int, ...]:
    """Match ``HYV4FlashEngramLayer.draw_hash_multipliers`` bit-for-bit."""
    half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
    generator = np.random.default_rng(seed + 10007 * layer_id_1based)
    drawn = generator.integers(0, half_bound, size=ENGRAM_MAX_NGRAM, dtype=np.int64)
    return tuple(int(v) * 2 + 1 for v in drawn.tolist())


def _head_offsets(primes: tuple[int, ...]) -> tuple[int, ...]:
    offsets = []
    acc = 0
    for p in primes:
        offsets.append(acc)
        acc += p
    return tuple(offsets)


@dataclass(frozen=True)
class LayerHashSpec:
    layer: int  # 0-based decoder layer index
    rows: int
    primes: tuple[int, ...]
    offsets: tuple[int, ...]
    multipliers: tuple[int, ...]
    encoding: str = "FP8_E4M3_E8M0"
    row_bytes: int = ENGRAM_HEAD_DIM
    scale_bytes: int = ENGRAM_FP8_SCALE_BYTES
    scale_block: int = ENGRAM_FP8_SCALE_BLOCK
    global_scale: float | None = None


def resolve_engram_table_sources(
    manifest,
    config,
    *,
    compressed_vocab: int,
    seed: int,
    device: torch.device,
    engram_quantization: str | None = None,
    staging_dir: Path | None = None,
    stage=None,
) -> tuple[tuple[LayerHashSpec, ...], dict[int, tuple[FileSource, FileSource]], _StagedEngramDirectory | None]:
    """Validate pre-quantized Engram tables or stream-quantize BF16 tables into owned staged files."""
    from safetensors import safe_open

    if engram_quantization not in (None, "nvfp4", "fp8"):
        raise ValueError(
            f"Hy4-flash engram_quantization must be None, 'nvfp4', or 'fp8', got {engram_quantization!r}"
        )
    specs: list[LayerHashSpec] = []
    sources: dict[int, tuple[FileSource, FileSource]] = {}
    staged: _StagedEngramDirectory | None = None
    try:
        bf16_target = engram_quantization or "nvfp4"
        bf16_layers = [
            layer
            for layer in config.engram_layers
            if f"model.layers.{layer}.engram_layer.multi_head_embedding.weight" not in manifest.tensors
            and f"model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight" in manifest.tensors
        ]
        if bf16_layers:
            per_row = (
                (ENGRAM_NVFP4_ROW_BYTES + ENGRAM_NVFP4_SCALE_BYTES)
                if bf16_target == "nvfp4"
                else (ENGRAM_HEAD_DIM + ENGRAM_FP8_SCALE_BYTES)
            )
            needed_bytes = sum(sum(config.engram_head_vocab_sizes[layer]) * per_row for layer in bf16_layers)
            resolved_root = _resolve_staging_root(staging_dir, manifest.snapshot, needed_bytes)
            staged = _StagedEngramDirectory(resolved_root)
            free_bytes = shutil.disk_usage(staged.path).free
            if free_bytes < needed_bytes:
                raise RuntimeError(
                    f"insufficient staging disk space in {staged.path} for BF16->{bf16_target} Engram tables: "
                    f"need {needed_bytes / (1 << 30):.2f} GiB, available {free_bytes / (1 << 30):.2f} GiB "
                    "(set [paths] kernel_cache in config.toml to a filesystem with sufficient free space)"
                )

        for index, layer in enumerate(config.engram_layers):
            primes = config.engram_head_vocab_sizes[layer]
            offsets = _head_offsets(primes)
            rows = sum(primes)
            multipliers = _draw_hash_multipliers(layer + 1, compressed_vocab, seed)

            w_name = f"model.layers.{layer}.engram_layer.multi_head_embedding.weight"
            s_name = f"model.layers.{layer}.engram_layer.multi_head_embedding.scale"
            bf16_name = f"model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight"
            if w_name in manifest.tensors and s_name in manifest.tensors:
                w_meta = manifest.tensors[w_name]
                s_meta = manifest.tensors[s_name]
                if w_meta.dtype == "F8_E4M3":
                    if engram_quantization == "nvfp4":
                        raise ValueError(
                            f"{w_name}: checkpoint Engram table is already FP8_E4M3_E8M0; "
                            "omit --engram-quantization or pass --engram-quantization fp8"
                        )
                    encoding = "FP8_E4M3_E8M0"
                    row_bytes = ENGRAM_HEAD_DIM
                    scale_bytes = ENGRAM_FP8_SCALE_BYTES
                    scale_block = ENGRAM_FP8_SCALE_BLOCK
                    global_scale = None
                    if (
                        w_meta.shape != (rows, row_bytes)
                        or s_meta.dtype != "F8_E8M0"
                        or s_meta.shape != (rows, scale_bytes)
                    ):
                        raise ValueError(
                            f"{w_name}: expected F8_E4M3 ({rows}, {row_bytes}) + "
                            f"F8_E8M0 ({rows}, {scale_bytes}), got {w_meta.dtype} {w_meta.shape} + "
                            f"{s_meta.dtype} {s_meta.shape}"
                        )
                elif w_meta.dtype == "U8":
                    if engram_quantization == "fp8":
                        raise ValueError(
                            f"{w_name}: checkpoint Engram table is already NVFP4_E4M3_GLOBAL; "
                            "omit --engram-quantization or pass --engram-quantization nvfp4"
                        )
                    encoding = "NVFP4_E4M3_GLOBAL"
                    row_bytes = ENGRAM_NVFP4_ROW_BYTES
                    scale_bytes = ENGRAM_NVFP4_SCALE_BYTES
                    scale_block = ENGRAM_NVFP4_SCALE_BLOCK
                    if (
                        w_meta.shape != (rows, row_bytes)
                        or s_meta.dtype != "F8_E4M3"
                        or s_meta.shape != (rows, scale_bytes)
                    ):
                        raise ValueError(
                            f"{w_name}: expected U8 ({rows}, {row_bytes}) + "
                            f"F8_E4M3 ({rows}, {scale_bytes}), got {w_meta.dtype} {w_meta.shape} + "
                            f"{s_meta.dtype} {s_meta.shape}"
                        )
                    gs_name = f"model.layers.{layer}.engram_layer.multi_head_embedding.weight_scale_2"
                    if gs_name not in manifest.tensors:
                        raise ValueError(f"{gs_name} missing for NVFP4_E4M3_GLOBAL Engram table")
                    gs_meta = manifest.tensors[gs_name]
                    from ignition.preparation.checkpoint_source import read_small_tensor, source_for

                    if source_for(manifest.snapshot) is not None:
                        gs_t = read_small_tensor(manifest, gs_name, limit=4096)
                    else:
                        with safe_open(str(manifest.snapshot / gs_meta.shard), framework="pt", device="cpu") as h:
                            gs_t = h.get_tensor(gs_name)
                    if gs_t.dtype != torch.float32 or gs_t.numel() != 1:
                        raise ValueError(
                            f"{gs_name}: expected FP32 scalar, got {gs_t.dtype} {tuple(gs_t.shape)}"
                        )
                    global_scale = float(gs_t.item())
                    if not (np.isfinite(global_scale) and global_scale > 0.0):
                        raise ValueError(
                            f"{gs_name}: global scale must be positive finite, got {global_scale}"
                        )
                else:
                    raise ValueError(
                        f"{w_name}: unsupported Engram table dtype {w_meta.dtype}; expected F8_E4M3 or U8"
                    )
                sources[layer] = (
                    FileSource(manifest.snapshot / w_meta.shard, w_meta.offset, rows * row_bytes),
                    FileSource(manifest.snapshot / s_meta.shard, s_meta.offset, rows * scale_bytes),
                )
            elif bf16_name in manifest.tensors:
                assert staged is not None
                bf16_meta = manifest.tensors[bf16_name]
                if bf16_meta.dtype != "BF16" or bf16_meta.shape != (rows, ENGRAM_HEAD_DIM):
                    raise ValueError(
                        f"{bf16_name}: expected BF16 ({rows}, {ENGRAM_HEAD_DIM}), "
                        f"got {bf16_meta.dtype} {bf16_meta.shape}"
                    )
                layer_label = f"quantizing BF16 layer {layer} ({index + 1}/{len(config.engram_layers)}) -> {bf16_target}"
                if stage is not None:
                    stage.update(layer_label)
                w_src, s_src, global_scale = _stream_quantize_bf16_engram_table(
                    src_path=manifest.snapshot / bf16_meta.shard,
                    src_offset=bf16_meta.offset,
                    rows=rows,
                    layer=layer,
                    target_format=bf16_target,
                    device=device,
                    out_dir=staged.path,
                    stage=stage,
                    layer_label=layer_label,
                )
                if bf16_target == "nvfp4":
                    encoding = "NVFP4_E4M3_GLOBAL"
                    row_bytes = ENGRAM_NVFP4_ROW_BYTES
                    scale_bytes = ENGRAM_NVFP4_SCALE_BYTES
                    scale_block = ENGRAM_NVFP4_SCALE_BLOCK
                else:
                    encoding = "FP8_E4M3_E8M0"
                    row_bytes = ENGRAM_HEAD_DIM
                    scale_bytes = ENGRAM_FP8_SCALE_BYTES
                    scale_block = ENGRAM_FP8_SCALE_BLOCK
                sources[layer] = (w_src, s_src)
            else:
                raise ValueError(
                    f"{w_name} / {s_name} (and BF16 {bf16_name}) missing; expected Engram tables in "
                    "FP8_E4M3_E8M0, NVFP4_E4M3_GLOBAL, or BF16"
                )

            specs.append(
                LayerHashSpec(
                    layer,
                    rows,
                    primes,
                    offsets,
                    multipliers,
                    encoding=encoding,
                    row_bytes=row_bytes,
                    scale_bytes=scale_bytes,
                    scale_block=scale_block,
                    global_scale=global_scale,
                )
            )
        return tuple(specs), sources, staged
    except BaseException:
        if staged is not None:
            staged.close()
        raise


@dataclass(frozen=True)
class Tables:
    """Host-backed FP8_E4M3_E8M0 or NVFP4_E4M3_GLOBAL Engram tables and device delivery buffers."""

    specs: tuple[LayerHashSpec, ...]
    token_map: tuple[int, ...]
    pad_token_id: int
    compressed_vocabulary: int
    sources: dict[int, tuple[FileSource, FileSource]]
    inputs: dict[int, EngramInputs]
    mailboxes: dict[int, object]
    sequence: torch.Tensor
    timings: ReadinessTimings
    readiness_runtime: object = None
    staged_dir: _StagedEngramDirectory | None = None
    head_range: tuple[int, int] = (0, ENGRAM_HEADS)
    world_size: int = 1

    @property
    def local_heads(self) -> int:
        return self.head_range[1] - self.head_range[0]

    def close(self, *, release_staged: bool | None = None) -> None:
        # Release CUDA and pinned-host buffer references during Release preparation resources.
        self.inputs.clear()
        self.mailboxes.clear()
        object.__setattr__(self, "sequence", None)
        object.__setattr__(self, "timings", None)
        object.__setattr__(self, "readiness_runtime", None)
        self.__dict__.pop("device_token_map", None)
        if self.staged_dir is not None:
            self.staged_dir.close(force=bool(release_staged))

    @staticmethod
    def load_token_map(manifest, config) -> tuple[tuple[int, ...], int, int]:
        """Load the checkpoint's frozen normalized Engram vocabulary map."""
        from safetensors import safe_open

        text = config.text
        pad_id = int(text["engram_pad_id"])
        if not config.engram_layers:
            raise ValueError("Hy4-flash requires declared Engram layers")
        first_layer = config.engram_layers[0]
        lt_name = f"model.layers.{first_layer}.engram_layer.lookup_table"
        lt_meta = manifest.tensors[lt_name]
        from ignition.preparation.checkpoint_source import read_small_tensor, source_for

        if source_for(manifest.snapshot) is not None:
            lookup = read_small_tensor(manifest, lt_name, limit=4 << 20).to(torch.int64).tolist()
        else:
            with safe_open(str(manifest.snapshot / lt_meta.shard), framework="pt", device="cpu") as h:
                lookup = h.get_tensor(lt_name).to(torch.int64).tolist()
        if len(lookup) > VOCABULARY:
            raise ValueError(f"{lt_name}: lookup_table length {len(lookup)} exceeds vocabulary {VOCABULARY}")
        token_map, compressed_vocab = _build_token_map(lookup, pad_id)
        return tuple(token_map), pad_id, compressed_vocab

    @classmethod
    def prepare(cls, manifest, config, *, tokens: int, device: torch.device, sequence: torch.Tensor,
                frame: torch.Tensor, host_allocator, progress=None,
                extra_readiness_intervals: int = 0,
                engram_quantization: str | None = None,
                staging_dir: Path | None = None,
                preloaded_sources: tuple[
                    tuple[LayerHashSpec, ...],
                    dict[int, tuple[FileSource, FileSource]],
                    _StagedEngramDirectory | None,
                ] | None = None,
                token_map_info: tuple[tuple[int, ...], int, int] | None = None,
                head_range: tuple[int, int] = (0, ENGRAM_HEADS),
                world_size: int = 1) -> Tables:
        if engram_quantization not in (None, "nvfp4", "fp8"):
            raise ValueError(
                f"Hy4-flash engram_quantization must be None, 'nvfp4', or 'fp8', got {engram_quantization!r}"
            )
        h0, h1 = head_range
        if not (0 <= h0 < h1 <= ENGRAM_HEADS):
            raise ValueError(f"invalid Engram head_range {head_range!r} for {ENGRAM_HEADS} heads")
        local_heads = h1 - h0
        token_map, pad_id, compressed_vocab = (
            token_map_info if token_map_info is not None else cls.load_token_map(manifest, config)
        )
        seed = int(config.text["engram_seed"])

        inputs: dict[int, EngramInputs] = {}
        mailboxes: dict[int, object] = {}
        timings = ReadinessTimings.allocate(frame, len(config.engram_layers) + extra_readiness_intervals)
        staged: _StagedEngramDirectory | None = None if preloaded_sources is None else preloaded_sources[2]
        try:
            phase_title = (
                "Bind Engram delivery buffers" if preloaded_sources is not None else "Prepare Engram tables"
            )
            with phase(progress, phase_title) as stage:
                if preloaded_sources is not None:
                    specs, sources, staged = preloaded_sources
                else:
                    specs, sources, staged = resolve_engram_table_sources(
                        manifest,
                        config,
                        compressed_vocab=compressed_vocab,
                        seed=seed,
                        device=device,
                        engram_quantization=engram_quantization,
                        staging_dir=staging_dir,
                        stage=stage,
                    )
                for index, spec in enumerate(specs):
                    inputs[spec.layer] = EngramInputs.allocate(
                        tokens,
                        device,
                        timings=timings,
                        interval=index,
                        heads=local_heads,
                        row_bytes=spec.row_bytes,
                        scale_bytes=spec.scale_bytes,
                        canonical_heads=ENGRAM_HEADS,
                    )
                    mailboxes[spec.layer] = host_allocator(
                        f"engram_{spec.layer}_requests", (tokens * local_heads + 1,), torch.int64
                    )
                    mailboxes[spec.layer].host_view.zero_()
                if preloaded_sources is not None:
                    stage.update(f"{len(specs)} tables ({local_heads}/{ENGRAM_HEADS} heads)")
                else:
                    total_gib = sum(src.nbytes for pair in sources.values() for src in pair) / (1 << 30)
                    enc_label = "/".join(sorted({spec.encoding for spec in specs}))
                    stage.update(f"{total_gib:.2f} GiB across {len(specs)} {enc_label} tables")

            return cls(
                specs=specs,
                token_map=tuple(token_map),
                pad_token_id=pad_id,
                compressed_vocabulary=compressed_vocab,
                sources=sources,
                inputs=inputs,
                mailboxes=mailboxes,
                sequence=sequence,
                timings=timings,
                staged_dir=staged,
                head_range=(h0, h1),
                world_size=int(world_size),
            )
        except BaseException:
            if staged is not None:
                staged.close()
            raise

    @cached_property
    def device_token_map(self) -> torch.Tensor:
        device = next(iter(self.inputs.values())).hashes.device
        return persistent_copy(torch.tensor(self.token_map, dtype=torch.int64, device=device))

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            **{name: tensor for layer, inp in self.inputs.items() for name, tensor in inp.buffers(layer).items()},
            **{f"engram_{layer}_requests": mb.device_view for layer, mb in self.mailboxes.items()},
            **next(iter(self.inputs.values())).timings.buffers(),
        }

    def events(self) -> dict[str, int]:
        return {f"engram_{layer}_ready": inp.ready.cuda_event for layer, inp in self.inputs.items()}

    def _head_row_slice(self, spec: LayerHashSpec) -> tuple[int, int]:
        h0, h1 = self.head_range
        row_base = int(spec.offsets[h0])
        local_rows = int(sum(spec.primes[h0:h1]))
        return row_base, local_rows

    def resident_catalog(self) -> dict:
        """Native catalog for host-RAM/disk delivery without core export."""
        tables = []
        for spec in self.specs:
            row_base, local_rows = self._head_row_slice(spec)
            tables.append(
                {
                    "planes": [
                        {
                            "segments": [
                                {
                                    "path": str(source.path),
                                    "offset": source.offset + row_base * row_bytes,
                                    "nbytes": local_rows * row_bytes,
                                }
                            ],
                            "row_bytes": row_bytes,
                        }
                        for source, row_bytes in zip(
                            self.sources[spec.layer], (spec.row_bytes, spec.scale_bytes), strict=True
                        )
                    ],
                    "heads": self.local_heads,
                    "weights": f"engram_{spec.layer}_weights",
                    "scales": f"engram_{spec.layer}_scales",
                    "hashes": f"engram_{spec.layer}_hashes",
                    "event": f"engram_{spec.layer}_ready",
                    "request": f"engram_{spec.layer}_requests",
                }
            )
        return {
            "vocabulary": len(self.token_map),
            "tables": tables,
        }

    def export_metadata(self) -> dict:
        """Runtime-core protobuf metadata describing the 4 FP8_E4M3_E8M0 or NVFP4_E4M3_GLOBAL Engram tables.

        When Engram is head-sharded across TP ranks (``head_range != (0, ENGRAM_HEADS)``), emits
        Helios-native per-rank ``shards`` covering all ``world_size`` ranks in order while keeping
        the full 16-head table ``rows`` and ``hash`` geometry required by ``helios/src/runtime_core/engram.rs``.
        """
        if self.staged_dir is not None:
            self.staged_dir.retain_for_export()
        sharded = self.head_range != (0, ENGRAM_HEADS)
        if sharded and (self.world_size < 2 or ENGRAM_HEADS % self.world_size != 0):
            raise ValueError(
                f"sharded Engram export requires world_size >= 2 dividing {ENGRAM_HEADS}, got {self.world_size}"
            )
        tables = []
        orders = [order for order in range(2, ENGRAM_MAX_NGRAM + 1) for _ in range(ENGRAM_HEADS_PER_NGRAM)]
        heads_per_rank = ENGRAM_HEADS // self.world_size if sharded else ENGRAM_HEADS
        for spec in self.specs:
            w_src, s_src = self.sources[spec.layer]
            entry = {
                "layer": spec.layer,
                "rows": spec.rows,
                "embedding_width": ENGRAM_HEAD_DIM,
                "scale_block": spec.scale_block,
                "encoding": spec.encoding,
                "weight_buffer": f"engram_{spec.layer}_weights",
                "scale_buffer": f"engram_{spec.layer}_scales",
                "hash_buffer": f"engram_{spec.layer}_hashes",
                "ready_event": f"engram_{spec.layer}_ready",
                "request_buffer": f"engram_{spec.layer}_requests",
                "hash": {
                    "method": "XOR_MODULO",
                    "orders": orders,
                    "multipliers": list(spec.multipliers),
                    "primes": list(spec.primes),
                    "offsets": list(spec.offsets),
                },
            }
            if sharded:
                shards = []
                for rank_idx in range(self.world_size):
                    r_h0 = rank_idx * heads_per_rank
                    r_h1 = r_h0 + heads_per_rank
                    first_row = int(spec.offsets[r_h0])
                    shard_rows = int(sum(spec.primes[r_h0:r_h1]))
                    shards.append(
                        {
                            "rank": rank_idx,
                            "first_row": first_row,
                            "rows": shard_rows,
                            "weights": [
                                {
                                    "path": str(w_src.path),
                                    "offset": w_src.offset + first_row * spec.row_bytes,
                                    "nbytes": shard_rows * spec.row_bytes,
                                }
                            ],
                            "scales": [
                                {
                                    "path": str(s_src.path),
                                    "offset": s_src.offset + first_row * spec.scale_bytes,
                                    "nbytes": shard_rows * spec.scale_bytes,
                                }
                            ],
                        }
                    )
                entry["shards"] = shards
            else:
                entry["weights"] = [{"path": str(w_src.path), "offset": w_src.offset, "nbytes": w_src.nbytes}]
                entry["scales"] = [{"path": str(s_src.path), "offset": s_src.offset, "nbytes": s_src.nbytes}]
            if spec.global_scale is not None:
                entry["global_scale"] = spec.global_scale
            tables.append(entry)
        return {
            "token_map": list(self.token_map),
            "pad_token_id": self.pad_token_id,
            "compressed_vocabulary": self.compressed_vocabulary,
            "tables": tables,
        }


class PreparedTableRequests:
    """Compute order-3 16-head XOR-modulo hashes in PyTorch and publish delivery mailboxes."""

    def __init__(self, tables: Tables, metadata, pool):
        self.pool = pool
        self.tables = tables
        device = metadata.starts.device
        tokens = metadata.token_ids.numel()
        self.token_map = tables.device_token_map
        self.pad_id = tables.pad_token_id
        self.pad_compressed = tables.token_map[tables.pad_token_id]
        h0, h1 = getattr(tables, "head_range", (0, ENGRAM_HEADS))
        self.local_heads = h1 - h0
        is_trigram = persistent_copy(
            torch.tensor([h >= ENGRAM_HEADS_PER_NGRAM for h in range(h0, h1)], dtype=torch.bool, device=device)
        )
        self.layer_params = tuple(
            (
                spec.layer,
                tables.inputs[spec.layer].hashes[:tokens],
                tables.mailboxes[spec.layer].device_view,
                persistent_copy(torch.tensor(spec.multipliers, dtype=torch.int64, device=device)),
                persistent_copy(torch.tensor(spec.primes[h0:h1], dtype=torch.int64, device=device)),
                persistent_copy(
                    torch.tensor([o - spec.offsets[h0] for o in spec.offsets[h0:h1]], dtype=torch.int64, device=device)
                ),
                is_trigram,
            )
            for spec in tables.specs
        )
        self.sequence = tables.sequence

    def __call__(self, metadata) -> torch.Tensor:
        m = metadata
        device = m.token_ids.device
        tokens = m.token_ids.numel()
        rows = m.starts.numel()
        raw_history = torch.zeros((rows, 2), dtype=torch.int64, device=device)
        gather_rows(self.pool.region("engram_history"), m.state_rows, raw_history)

        # Build the 3-token window [t, t-1, t-2] for every packed token, pulling from
        # raw_history for the first 2 tokens of each request and padding before position 0.
        t_idx = torch.arange(tokens, dtype=torch.int64, device=device)
        req = m.requests.long()
        req_begin = m.query_start_loc[:-1].long()[req]
        local_off = t_idx - req_begin
        logical_pos = m.positions  # -1 for inactive rows
        live = logical_pos >= 0

        def shifted_token(lag: int) -> torch.Tensor:
            if lag == 0:
                return torch.where(live, m.token_ids, self.pad_id)
            in_chunk = local_off >= lag
            chunk_tok = m.token_ids[(t_idx - lag).clamp(0, tokens - 1)]
            # History column 0 holds start-2, column 1 holds start-1.
            hist_col = (2 - lag + local_off).clamp(0, 1)
            hist_tok = raw_history[req, hist_col]
            tok = torch.where(in_chunk, chunk_tok, hist_tok)
            return torch.where(live & (logical_pos >= lag), tok, self.pad_id)

        t0 = shifted_token(0)
        t1 = shifted_token(1)
        t2 = shifted_token(2)
        window = torch.stack((t0, t1, t2), dim=-1)  # [T, 3]
        in_range = (window >= 0) & (window < self.token_map.numel())
        comp = torch.where(
            in_range,
            self.token_map[window.clamp(0, self.token_map.numel() - 1)],
            self.pad_compressed,
        )

        # Mask out inactive, image, video, and pad tokens so host skips unnecessary disk I/O.
        active_engram = (
            live
            & (m.token_ids != IMAGE_TOKEN)
            & (m.token_ids != IMAGE_NEWLINE_TOKEN)
            & (m.token_ids != VIDEO_TOKEN)
            & (m.token_ids != self.pad_id)
        )

        for _, hashes_buf, mailbox, multipliers, local_primes, local_offsets, is_trigram in self.layer_params:
            mixed = comp * multipliers[None, :]  # [T, 3]
            h2 = torch.bitwise_xor(mixed[:, 0], mixed[:, 1])  # order-2 bigram
            h3 = torch.bitwise_xor(h2, mixed[:, 2])  # order-3 trigram
            h_local = torch.where(is_trigram[None, :], h3[:, None], h2[:, None])  # [T, local_heads]
            all_ids = (h_local % local_primes[None, :]) + local_offsets[None, :]  # [T, local_heads]
            all_ids = torch.where(active_engram[:, None], all_ids, -1)
            hashes_buf.copy_(all_ids)
            publish_requests(hashes_buf, mailbox, self.sequence)

        return raw_history

    def commit(self, counts: torch.Tensor, raw_history: torch.Tensor, metadata) -> None:
        """Persist the last two accepted token IDs per request into continuation state."""
        m = metadata
        cols = torch.arange(2, dtype=torch.int64, device=m.token_ids.device)
        relative = counts[:, None].long() + cols - 2
        indices = (m.query_start_loc[:-1, None].long() + relative).clamp(0, m.token_ids.numel() - 1)
        history = torch.where(
            relative >= 0,
            m.token_ids[indices],
            raw_history.gather(1, (relative + 2).clamp(0, 1)),
        )
        save_hidden(history, self.pool.region("engram_history"), m.state_rows, counts > 0)


@dataclass(frozen=True)
class EngramScratch:
    """Intermediate projection storage shared across serialized Engram layers."""

    embeddings: torch.Tensor
    kv_proj: torch.Tensor
    key_proj: torch.Tensor
    value_proj: torch.Tensor
    kv_reduced: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, local_heads: int = ENGRAM_HEADS) -> EngramScratch:
        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        kv_proj = zeros(tokens, (HC_MULT + 1) * HIDDEN_SIZE)
        return cls(
            zeros(tokens, local_heads * ENGRAM_HEAD_DIM),
            kv_proj,
            kv_proj.view(-1)[: tokens * HIDDEN_SIZE].view(tokens, HIDDEN_SIZE),
            kv_proj.view(-1)[tokens * HIDDEN_SIZE : 2 * tokens * HIDDEN_SIZE].view(tokens, HIDDEN_SIZE),
            zeros(tokens, HIDDEN_SIZE),
        )

    def rows(self, tokens: int) -> EngramScratch:
        return EngramScratch(
            self.embeddings[:tokens],
            self.kv_proj[:tokens],
            self.kv_proj.view(-1)[: tokens * HIDDEN_SIZE].view(tokens, HIDDEN_SIZE),
            self.kv_proj.view(-1)[tokens * HIDDEN_SIZE : 2 * tokens * HIDDEN_SIZE].view(tokens, HIDDEN_SIZE),
            self.kv_reduced[:tokens],
        )


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Compute RMSNorm in FP32 and round to ``x.dtype`` before weight multiply, matching ``nn.RMSNorm``."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    out = (xf * inv_rms).to(x.dtype)
    return out if weight is None else out * weight


@torch.library.custom_op(
    "flare::engram_wait_ready",
    mutates_args=("timings", "barrier_output", "weights", "scales"),
)
def _wait_ready_op(
    source: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    interval: int,
    barrier: int,
    event: int,
) -> None:
    del weights, scales
    wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)


@_wait_ready_op.register_fake
def _wait_ready_fake(
    source, timings, frame, barrier_input, barrier_output, weights, scales, interval, barrier, event
):
    pass


@triton.jit
def _head_kernel(W, Scale, Hash, Gain, Lut, Out, GLOBAL: tl.constexpr, NVFP4: tl.constexpr,
                 D: tl.constexpr, HEADS: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128)
    valid = col[None, :] < D
    if NVFP4:
        byte = tl.load(W + row[:, None] * (D // 2) + col[None, :] // 2, valid, 0)
        idx = (byte >> ((col[None, :] % 2) * 4)) & 15
        value = tl.load(Lut + idx)
        block = tl.load(Scale + row[:, None] * (D // 16) + col[None, :] // 16, valid, 0)
        scale = block.to(tl.float8e4nv, bitcast=True).to(tl.float32) * GLOBAL
    else:
        byte = tl.load(W + row[:, None] * D + col[None, :], valid, 0)
        value = byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        exp = tl.load(Scale + row[:, None] * (D // 32) + col[None, :] // 32, valid, 127)
        # E8M0 byte 0 encodes 2**-127 (FP32 subnormal 1 << 22); byte 255 encodes NaN.
        bits = tl.where(exp == 0, 1 << 22, tl.where(exp == 255, 0x7FC0_0000, exp.to(tl.int32) << 23))
        scale = bits.to(tl.float32, bitcast=True)
    x = tl.where(valid & (tl.load(Hash + row) >= 0)[:, None], value * scale, 0.).to(tl.bfloat16).to(tl.float32)
    lo, hi = tl.split(tl.permute(tl.reshape(x * x, (ROWS, 2, 64)), (0, 2, 1)))
    first, second = tl.split(tl.permute(tl.reshape(lo, (ROWS, 2, 32)), (0, 2, 1)))
    third, _ = tl.split(tl.permute(tl.reshape(hi, (ROWS, 2, 32)), (0, 2, 1)))
    squares = (first + second) + third
    for level in tl.static_range(5):
        lo, hi = tl.split(tl.permute(tl.reshape(squares, (ROWS, 2, 16 >> level)), (0, 2, 1)))
        squares = lo + hi
    # Match torch.nn.RMSNorm(..., eps=None), which promotes BF16 inputs to FP32
    # and adds torch.finfo(torch.float32).eps (2**-23).
    inv = tl.rsqrt(squares * (1. / D) + 1.1920928955078125e-07)
    normalized = (x * inv).to(tl.bfloat16).to(tl.float32)
    gain = tl.load(Gain + (row[:, None] % HEADS) * D + col[None, :], valid, 0).to(tl.float32)
    tl.store(Out + row[:, None] * D + col[None, :], normalized * gain, valid)


@torch.library.custom_op("flare::hy4_engram_heads", mutates_args=())
def _decode_heads_op(weights: torch.Tensor, scales: torch.Tensor, hashes: torch.Tensor,
                  gains: torch.Tensor, lut: torch.Tensor | None, global_scale: float, rows: int) -> torch.Tensor:
    tokens, heads = hashes.shape
    width = gains.shape[1]
    out = torch.empty((tokens, heads * width), dtype=torch.bfloat16, device=weights.device)
    _dispatch_heads(weights, scales, hashes, gains, lut, out, global_scale, rows)
    return out


@_decode_heads_op.register_fake
def _decode_heads_fake(weights, scales, hashes, gains, lut, global_scale, rows):
    return weights.new_empty((hashes.shape[0], hashes.shape[1] * gains.shape[1]), dtype=torch.bfloat16)


def _dispatch_heads(weights, scales, hashes, gains, lut, out, global_scale, rows, *, warmup=False):
    tokens, heads = hashes.shape
    grid = (tokens * heads // rows,)
    args = (weights, scales, hashes, gains, lut, out, global_scale, lut is not None, gains.shape[1], heads, rows)
    if warmup:
        warmup_triton(_head_kernel, args, grid, enable_fp_fusion=False)._init_handles()
    else:
        _head_kernel[grid](*args, enable_fp_fusion=False)


def _decode_heads(weights, scales, hashes, gains, lut, global_scale):
    heads = int(hashes.shape[1])
    rows = heads if hashes.shape[0] > 64 else 1
    return _decode_heads_op(weights, scales, hashes, gains, lut, global_scale, rows)


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _unit(x, D: tl.constexpr, ROWS: tl.constexpr):
    # Match torch.nn.RMSNorm(..., eps=None), which uses torch.finfo(torch.float32).eps (2**-23).
    return _bf16(x * tl.rsqrt(row_sum_fp32(x * x, D, ROWS) * (1. / D) + 1.1920928955078125e-07))


@triton.jit
def _mix_kernel(S, K, V, KG, QG, Gamma, Scale, Pos, Id, Out, KS: tl.constexpr,
                VS: tl.constexpr, PS: tl.constexpr, IDS: tl.constexpr, D: tl.constexpr,
                BLOCK: tl.constexpr, PAD: tl.constexpr, IMAGE: tl.constexpr,
                NEWLINE: tl.constexpr, VIDEO: tl.constexpr, ROWS: tl.constexpr):
    t, lane = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, BLOCK)
    valid = col < D
    offset = lane * D + col
    x = tl.load(S + t * 4 * D + offset, valid, 0).to(tl.float32)
    k = tl.load(K + t * KS + offset, valid, 0).to(tl.float32)
    v = tl.load(V + t * VS + col, valid, 0).to(tl.float32)
    kg = tl.load(KG + offset, valid, 0).to(tl.float32)
    qg = tl.load(QG + offset, valid, 0).to(tl.float32)
    key = _bf16(_unit(k, D, ROWS * 4) * kg)
    query = _bf16(_unit(x, D, ROWS * 4) * qg)
    dot = row_sum_fp32(key * query, D, ROWS * 4) * (D ** -0.5)
    signed = tl.sqrt(tl.maximum(tl.abs(dot), 1.e-6)) * ((dot > 0).to(tl.int32) - (dot < 0).to(tl.int32))
    gate = _bf16(tl.div_rn(1., 1. + libdevice.exp(-signed)))
    main = _bf16(_unit(v, D, ROWS) * tl.load(Gamma + col, valid, 0).to(tl.float32))
    branch = _bf16(main * tl.load(Scale + offset, valid, 0).to(tl.float32))
    delta = _bf16(_bf16(gate * main) + branch)
    token = tl.load(Id + t * IDS)
    live = (tl.load(Pos + t * PS) >= 0) & (token != PAD) & (token != IMAGE) & (token != NEWLINE) & (token != VIDEO)
    tl.store(Out + t * 4 * D + offset, x + tl.where(live, delta, 0.), valid)


@torch.library.custom_op("flare::hy4_engram_mix", mutates_args=())
def _mix_streams(streams: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                 k_gain: torch.Tensor, q_gain: torch.Tensor, gamma: torch.Tensor, scales: torch.Tensor,
                 positions: torch.Tensor, tokens: torch.Tensor, pad: int) -> torch.Tensor:
    out = torch.empty_like(streams)
    _dispatch_mix(streams, keys, values, k_gain, q_gain, gamma, scales, positions, tokens, out, pad)
    return out


@_mix_streams.register_fake
def _mix_fake(streams, keys, values, k_gain, q_gain, gamma, scales, positions, tokens, pad):
    return torch.empty_like(streams)


def _dispatch_mix(streams, keys, values, k_gain, q_gain, gamma, scales, positions, tokens, out, pad, *, warmup=False):
    rows, lanes, d = streams.shape
    args = (streams, keys, values, k_gain, q_gain, gamma, scales, positions, tokens, out, keys.stride(0),
            values.stride(0), positions.stride(0), tokens.stride(0), d, triton.next_power_of_2(d),
            pad, IMAGE_TOKEN, IMAGE_NEWLINE_TOKEN, VIDEO_TOKEN, rows)
    if warmup:
        warmup_triton(_mix_kernel, args, (rows, lanes), enable_fp_fusion=False)._init_handles()
    else:
        _mix_kernel[(rows, lanes)](*args, enable_fp_fusion=False)


class PreparedEngram:
    """Wait for host-staged FP8_E4M3_E8M0 or NVFP4_E4M3_GLOBAL rows, dequantize, normalize, project, and gate."""

    def __init__(self, layer: int, weights: dict, tables: Tables, source: torch.Tensor, metadata, *,
                 scratch: EngramScratch, session, name: str, workspace, runtime=None, coordinator=None):
        tokens = metadata.token_ids.numel()
        self.pad_id = tables.pad_token_id
        spec = next(s for s in tables.specs if s.layer == layer)
        self.encoding = spec.encoding
        self.global_scale = spec.global_scale
        self.sharded = bool(weights.get("sharded", False))
        h0, h1 = weights.get("head_range", tables.head_range)
        self.local_heads = h1 - h0
        self.fp4_lut = (
            persistent_copy(torch.tensor(_FP4_SIGNED_VALUES, dtype=torch.float32, device=source.device))
            if self.encoding == "NVFP4_E4M3_GLOBAL"
            else None
        )
        inp = tables.inputs[layer]
        self.weights_buf = inp.weights[: tokens * self.local_heads]
        self.scales_buf = inp.scales[: tokens * self.local_heads]
        self.hashes_buf = inp.hashes[:tokens]
        self.event_handle = inp.ready.cuda_event
        self.wait = PreparedReadinessWait(inp.timings, inp.interval).functional(session=session)

        self.head_norms = persistent_copy(
            torch.stack([weights[f"lookup_per_head_norms.{h}"] for h in range(self.local_heads)], dim=0)
        )  # [local_heads, 96]
        dense_mode = dense_activation_mode(session)
        if "kv_proj" in weights:
            self.kv_proj = prepare_projection(
                scratch.embeddings,
                weights["kv_proj"],
                scratch.kv_proj,
                bias=weights["kv_bias"],
                session=session,
                name=f"{name}.kv_proj",
                workspace=workspace,
                activation_mode=dense_mode,
            ).functional(session=session)
            self.key_projs = None
            self.value_proj = None
        else:
            self.kv_proj = None
            self.key_projs = tuple(
                prepare_projection(
                    scratch.embeddings,
                    weights[f"key_projs.{hc}"],
                    scratch.key_proj,
                    bias=weights[f"key_projs.{hc}.bias"],
                    session=session,
                    name=f"{name}.key_proj{hc}",
                    workspace=workspace,
                    activation_mode=dense_mode,
                ).functional(session=session)
                for hc in range(HC_MULT)
            )
            self.value_proj = prepare_projection(
                scratch.embeddings,
                weights["value_proj"],
                scratch.value_proj,
                bias=weights["value_proj.bias"],
                session=session,
                name=f"{name}.value_proj",
                workspace=workspace,
                activation_mode=dense_mode,
            ).functional(session=session)
        batched_rows = tokens * (HC_MULT + 1)
        max_ar_bytes = max(
            int(getattr(runtime, "max_size", 0) or 0),
            int(getattr(runtime, "pipe_bytes", 0) or 0),
        ) if runtime is not None else 0
        can_batch_kv_ar = (
            self.sharded
            and runtime is not None
            and self.kv_proj is not None
            and (max_ar_bytes == 0 or batched_rows * HIDDEN_SIZE * 2 <= max_ar_bytes)
        )
        self.kv_reduction_batched = (
            PreparedAllReduce(
                scratch.kv_proj.view(batched_rows, HIDDEN_SIZE),
                torch.empty((batched_rows, HIDDEN_SIZE), dtype=scratch.kv_proj.dtype, device=scratch.kv_proj.device),
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.kv_reduce_batched",
            ).functional(session=session)
            if can_batch_kv_ar
            else None
        )
        self.kv_reductions = (
            tuple(
                PreparedAllReduce(
                    scratch.key_proj,
                    scratch.kv_reduced,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name}.kv_reduce{idx}",
                ).functional(session=session)
                for idx in range(HC_MULT + 1)
            )
            if (self.sharded and runtime is not None and self.kv_reduction_batched is None)
            else None
        )
        self.norm_keys = persistent_copy(
            torch.stack([weights[f"norm_key.{hc}"] for hc in range(HC_MULT)], dim=0)
        )  # [4, 3072]
        self.norm_queries = persistent_copy(
            torch.stack([weights[f"norm_query.{hc}"] for hc in range(HC_MULT)], dim=0)
        )  # [4, 3072]
        self.unified_pre_gamma = weights["unified_pre_gamma"]
        self.branch_scales = persistent_copy(
            torch.stack([weights[f"unified_per_hc_scales.{hc}"] for hc in range(HC_MULT)], dim=0)
        )  # [4, 3072]

        if not isinstance(source, torch._subclasses.FakeTensor):
            _dispatch_heads(self.weights_buf, self.scales_buf, self.hashes_buf, self.head_norms, self.fp4_lut,
                            scratch.embeddings, self.global_scale or 1.0, self.local_heads if tokens > 64 else 1,
                            warmup=True)
            if self.kv_proj is None:
                keys, values = source, scratch.value_proj
            else:
                kv = scratch.kv_proj.view(tokens, HC_MULT + 1, HIDDEN_SIZE)
                keys, values = kv[:, :HC_MULT], kv[:, HC_MULT]
            _dispatch_mix(source, keys, values, self.norm_keys, self.norm_queries, self.unified_pre_gamma,
                          self.branch_scales, metadata.positions, metadata.token_ids, source, self.pad_id, warmup=True)

    def __call__(self, streams: torch.Tensor, metadata) -> torch.Tensor:
        tokens = streams.shape[0]
        barrier_in, barrier_out = self.wait.operands(streams)
        _wait_ready_op(
            streams,
            self.wait.timings.timestamps,
            self.wait.timings.frame,
            barrier_in,
            barrier_out,
            self.weights_buf,
            self.scales_buf,
            self.wait.interval,
            self.wait.handle,
            self.event_handle,
        )

        flat_emb = _decode_heads(self.weights_buf, self.scales_buf, self.hashes_buf, self.head_norms,
                                 self.fp4_lut, self.global_scale or 1.0)

        if self.kv_proj is not None:
            kv_flat = self.kv_proj(flat_emb)
            if self.kv_reduction_batched is not None:
                kv = self.kv_reduction_batched(kv_flat.view(tokens * (HC_MULT + 1), HIDDEN_SIZE)).view(
                    tokens, HC_MULT + 1, HIDDEN_SIZE
                )
                keys_raw = kv[:, :HC_MULT, :]
                val_raw = kv[:, HC_MULT, :]
            elif self.kv_reductions is not None:
                kv = kv_flat.view(tokens, HC_MULT + 1, HIDDEN_SIZE)
                reduced = [self.kv_reductions[i](kv[:, i, :].contiguous()) for i in range(HC_MULT + 1)]
                keys_raw = torch.stack(reduced[:HC_MULT], dim=1)
                val_raw = reduced[HC_MULT]
            else:
                kv = kv_flat.view(tokens, HC_MULT + 1, HIDDEN_SIZE)
                keys_raw = kv[:, :HC_MULT, :]
                val_raw = kv[:, HC_MULT, :]
        else:
            key_list = [proj(flat_emb) for proj in self.key_projs]
            val_raw = self.value_proj(flat_emb)
            if self.kv_reductions is not None:
                key_list = [self.kv_reductions[i](k) for i, k in enumerate(key_list)]
                val_raw = self.kv_reductions[HC_MULT](val_raw)
            keys_raw = torch.stack(key_list, dim=1)

        return _mix_streams(streams, keys_raw, val_raw, self.norm_keys, self.norm_queries,
                            self.unified_pre_gamma, self.branch_scales, metadata.positions,
                            metadata.token_ids, self.pad_id)
