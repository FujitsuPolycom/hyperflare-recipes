# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared variable-length attention with explicit compiler-visible storage."""

from functools import partial

import torch
from b12x.attention import varlen
from b12x.preparation import PreparedCall

from hyperflare_recipes.fixtures import varlen_attention as fixtures
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer


class PreparedVarlenAttention:
    def __init__(self, q, k, v, cu, out, *, session, workspace, name, window=None, sink=None, max_seqlen=None,
                 cu_k=None, max_seqlen_k=None, causal=False, math_mode="flash", softmax_scale=None):
        self.q, self.k, self.v, self.cu, self.cu_k, self.out = q, k, v, cu, cu_k, out
        self.workspace = workspace
        self.sink = sink
        self.causal = bool(causal)
        self.max_seqlen = q.shape[0] if max_seqlen is None else max_seqlen
        self.max_seqlen_k = (
            (k.shape[0] if max_seqlen_k is None else max_seqlen_k)
            if cu_k is not None or max_seqlen_k is not None
            else self.max_seqlen
        )
        self.softmax_scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        if type(self.max_seqlen) is not int or not 0 < self.max_seqlen <= q.shape[0]:
            raise ValueError("maximum attention sequence must fit the prepared query capacity")
        if type(self.max_seqlen_k) is not int or not 0 < self.max_seqlen_k <= k.shape[0]:
            raise ValueError("maximum attention KV sequence must fit the prepared KV capacity")
        if type(self.softmax_scale) is not float or not 0 < self.softmax_scale < float("inf"):
            raise ValueError("attention softmax_scale must be a positive finite float")
        arithmetic = {} if math_mode == "flash" else {"math_mode": math_mode}
        plan_args = (q, k, v, cu) if cu_k is None else (q, k, v, cu, cu_k)
        self.plan = varlen.plan(*plan_args, max_seqlen_q=self.max_seqlen, max_seqlen_k=self.max_seqlen_k,
                               causal=self.causal, window_size=window, attention_sink_bias=sink, **arithmetic)
        arguments = {
            "out": out,
            "q": q,
            "k": k,
            "v": v,
            "cu_seqlens_q": cu,
            "max_seqlen_q": self.max_seqlen,
            "max_seqlen_k": self.max_seqlen_k,
            "softmax_scale": self.softmax_scale,
            "causal": self.causal,
            "attention_sink_bias": sink,
        }
        if cu_k is not None:
            arguments["cu_seqlens_k"] = cu_k

        def prepare(state):
            scratch = planned_scratch(state.scratch_plan.scratch_specs(), workspace)
            bind_args = {**arguments, "cu_seqlens_q": torch.zeros_like(cu)}
            if cu_k is not None:
                bind_args["cu_seqlens_k"] = torch.zeros_like(cu_k)
            binding = state.bind(scratch=scratch, **bind_args)
            return PreparedCall(
                run=lambda: state.run(binding), owners=prime_owners(workspace, scratch, binding)
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=prepare,
                    benchmark_call=partial(fixtures.benchmark_call, arguments=arguments, workspace=workspace,
                        inputs=fixtures.input_factory(arguments, storage=getattr(session, "benchmark_storage", None),
                                                      session=session)),
                ),
            ),
        )
        register_finalizer(session, self.rebind, workspace=workspace)

    def rebind(self):
        self.scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session):
        self.output_layout = (tuple(self.out.shape), tuple(self.out.stride()), self.out.dtype)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.q = self.k = self.v = self.cu = self.cu_k = self.out = self.workspace = self.scratch = None

    def __call__(self, q=None, k=None, v=None, cu=None, *, cu_k=None):
        if self.out is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=q.device).zero_()
            scratch, = (torch.empty(shape, dtype=dtype, device=q.device) for shape, dtype in self.scratch_layout)
        else:
            q, k, v, cu, cu_k, output, scratch = self.q, self.k, self.v, self.cu, self.cu_k, self.out, self.scratch
        extra = {} if cu_k is None else {"cu_seqlens_k": cu_k}
        varlen.run_out(q, k, v, cu, out=output,
            scratch=scratch, plan=self.plan, attention_sink_bias=self.sink,
            max_seqlen_q=self.max_seqlen, max_seqlen_k=self.max_seqlen_k,
            softmax_scale=self.softmax_scale, **extra)
        return output
