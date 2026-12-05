# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU validation guard tests for fused_q_kv_norm_rope_swa_write."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.fused_norm_rope_kv import (
    fused_q_kv_norm_rope_swa_write,
)


def _valid_tensors(rows: int = 4, page_size: int = 128, device: str = "cpu"):
    projected = torch.empty((rows, 1792), dtype=torch.bfloat16, device=device)
    qw = torch.empty((1280,), dtype=torch.bfloat16, device=device)
    kw = torch.empty((512,), dtype=torch.bfloat16, device=device)
    angles = torch.empty((rows, 64), dtype=torch.float32, device=device)
    kv_cache = torch.empty((2, page_size * 528), dtype=torch.uint8, device=device)
    slots = torch.zeros((rows,), dtype=torch.int64, device=device)
    return dict(
        projected=projected,
        qw=qw,
        kw=kw,
        angles=angles,
        kv_cache=kv_cache,
        slots=slots,
    )


@pytest.mark.parametrize("bad_page_size", [0, -1, -128])
def test_rejects_non_positive_page_size(bad_page_size: int):
    t = _valid_tensors()
    with pytest.raises(ValueError, match="page_size"):
        fused_q_kv_norm_rope_swa_write(
            t["projected"],
            t["qw"],
            t["kw"],
            t["angles"],
            t["kv_cache"],
            t["slots"],
            1e-20,
            page_size=bad_page_size,
        )


@pytest.mark.parametrize(
    "case,match",
    [
        ("projected_ndim", "projected"),
        ("projected_width", "projected"),
        ("projected_dtype", "projected"),
        ("projected_noncontig", "projected"),
        ("qw_shape", "qw"),
        ("qw_dtype", "qw"),
        ("qw_noncontig", "qw"),
        ("kw_shape", "kw"),
        ("kw_dtype", "kw"),
        ("kw_noncontig", "kw"),
        ("angles_shape", "angles"),
        ("angles_dtype", "angles"),
        ("angles_noncontig", "angles"),
        ("slots_ndim", "slots"),
        ("slots_len", "slots"),
        ("slots_dtype", "slots"),
        ("slots_noncontig", "slots"),
        ("kv_ndim", "kv_cache"),
        ("kv_dtype", "kv_cache"),
        ("kv_width", "kv_cache"),
        ("kv_stride1", "kv_cache"),
        ("kv_stride0", "kv_cache"),
    ],
)
def test_rejects_invalid_tensor_contracts(case: str, match: str):
    t = _valid_tensors(rows=4, page_size=128)
    if case == "projected_ndim":
        t["projected"] = torch.empty((1, 4, 1792), dtype=torch.bfloat16)
    elif case == "projected_width":
        t["projected"] = torch.empty((4, 1791), dtype=torch.bfloat16)
    elif case == "projected_dtype":
        t["projected"] = torch.empty((4, 1792), dtype=torch.float32)
    elif case == "projected_noncontig":
        t["projected"] = torch.empty((1792, 4), dtype=torch.bfloat16).t()
    elif case == "qw_shape":
        t["qw"] = torch.empty((1279,), dtype=torch.bfloat16)
    elif case == "qw_dtype":
        t["qw"] = torch.empty((1280,), dtype=torch.float32)
    elif case == "qw_noncontig":
        t["qw"] = torch.empty((2560,), dtype=torch.bfloat16)[::2]
    elif case == "kw_shape":
        t["kw"] = torch.empty((511,), dtype=torch.bfloat16)
    elif case == "kw_dtype":
        t["kw"] = torch.empty((512,), dtype=torch.float32)
    elif case == "kw_noncontig":
        t["kw"] = torch.empty((1024,), dtype=torch.bfloat16)[::2]
    elif case == "angles_shape":
        t["angles"] = torch.empty((4, 32), dtype=torch.float32)
    elif case == "angles_dtype":
        t["angles"] = torch.empty((4, 64), dtype=torch.bfloat16)
    elif case == "angles_noncontig":
        t["angles"] = torch.empty((64, 4), dtype=torch.float32).t()
    elif case == "slots_ndim":
        t["slots"] = torch.zeros((4, 1), dtype=torch.int64)
    elif case == "slots_len":
        t["slots"] = torch.zeros((3,), dtype=torch.int64)
    elif case == "slots_dtype":
        t["slots"] = torch.zeros((4,), dtype=torch.int16)
    elif case == "slots_noncontig":
        t["slots"] = torch.zeros((8,), dtype=torch.int64)[::2]
    elif case == "kv_ndim":
        t["kv_cache"] = torch.empty((2, 128, 528), dtype=torch.uint8)
    elif case == "kv_dtype":
        t["kv_cache"] = torch.empty((2, 128 * 528), dtype=torch.int8)
    elif case == "kv_width":
        t["kv_cache"] = torch.empty((2, 128 * 528 - 1), dtype=torch.uint8)
    elif case == "kv_stride1":
        t["kv_cache"] = torch.empty((128 * 528, 2), dtype=torch.uint8).t()
    elif case == "kv_stride0":
        t["kv_cache"] = torch.empty((1, 128 * 528), dtype=torch.uint8).expand(2, -1)

    with pytest.raises(ValueError, match=match):
        fused_q_kv_norm_rope_swa_write(
            t["projected"],
            t["qw"],
            t["kw"],
            t["angles"],
            t["kv_cache"],
            t["slots"],
            1e-20,
            page_size=128,
        )


def test_rejects_cpu_and_mismatched_devices():
    cpu_t = _valid_tensors(rows=4, page_size=128, device="cpu")
    with pytest.raises(ValueError, match="CUDA device"):
        fused_q_kv_norm_rope_swa_write(
            cpu_t["projected"],
            cpu_t["qw"],
            cpu_t["kw"],
            cpu_t["angles"],
            cpu_t["kv_cache"],
            cpu_t["slots"],
            1e-20,
            page_size=128,
        )

    with FakeTensorMode():
        for mismatch_key in ("qw", "kw", "angles", "kv_cache", "slots"):
            t = _valid_tensors(rows=4, page_size=128, device="cuda:0")
            t[mismatch_key] = t[mismatch_key].to("cuda:1")
            with pytest.raises(ValueError, match="CUDA device"):
                fused_q_kv_norm_rope_swa_write(
                    t["projected"],
                    t["qw"],
                    t["kw"],
                    t["angles"],
                    t["kv_cache"],
                    t["slots"],
                    1e-20,
                    page_size=128,
                )


def test_zero_rows_returns_empty_without_launching_triton(monkeypatch):
    def _fail_wrap(*args, **kwargs):
        raise AssertionError("Triton kernel must not launch when rows == 0")

    monkeypatch.setattr(torch.library, "wrap_triton", _fail_wrap)
    with FakeTensorMode():
        t = _valid_tensors(rows=0, page_size=128, device="cuda:0")
        out = fused_q_kv_norm_rope_swa_write(
            t["projected"],
            t["qw"],
            t["kw"],
            t["angles"],
            t["kv_cache"],
            t["slots"],
            1e-20,
            page_size=128,
        )
        assert out.shape == (0, 1280)
        assert out.dtype == torch.bfloat16
        assert out.device == torch.device("cuda:0")
