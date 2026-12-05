# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact finite-vocabulary TV=0 proof for shortlist-bounded (K < V) DFlash2 survival truncation.

Verifies that truncating shortlist-bounded draft proposals (where tokens outside
the top-K shortlist have exact q_j(v) == 0 while target p_j(v) > 0) using
non-peeking distribution functionals preserves the exact target sequence
distribution (exact Fraction(0) and FP64 TV < 1e-15), while a peeking confidence
q_j(d_{j+1}) introduces detectable bias (TV > 0.05).
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import itertools
import math

import pytest

from hyperflare_recipes.components.causal_prefix import _min_survival_bits
from tests.components.causal_prefix_oracle import allocate as allocate_oracle

VOCAB = (0, 1, 2, 3)
V = len(VOCAB)
SEQ_LEN = 3
DRAFT_DEPTH = 3  # Verification width W = 4.


def _effective_limit_fp64(confs: list[float], host_limit: int, min_survival: float) -> int:
    lengths, valid = allocate_oracle(
        [confs], [0], [True], [True], [host_limit], DRAFT_DEPTH + 1, 4, min_survival=min_survival,
    )
    assert valid == [True]
    return lengths[0]


def p_rat(hist: tuple[int, ...]) -> tuple[Fraction, ...]:
    last = hist[-1]
    if last == 0:
        return (Fraction(1, 10), Fraction(5, 10), Fraction(3, 10), Fraction(1, 10))
    if last == 1:
        return (Fraction(3, 10), Fraction(2, 10), Fraction(3, 10), Fraction(2, 10))
    if last == 2:
        return (Fraction(6, 10), Fraction(2, 10), Fraction(1, 10), Fraction(1, 10))
    return (Fraction(4, 10), Fraction(4, 10), Fraction(2, 10), Fraction(0, 1))


def q_shortlist_rat(hist: tuple[int, ...]) -> tuple[Fraction, ...]:
    """Shortlist-truncated (K=2 of V=4) proposal: two tokens have q=0 while p>0."""
    last = hist[-1]
    if last == 0:
        return (Fraction(0, 1), Fraction(4, 5), Fraction(1, 5), Fraction(0, 1))
    if last == 1:
        return (Fraction(11, 20), Fraction(0, 1), Fraction(9, 20), Fraction(0, 1))
    if last == 2:
        return (Fraction(7, 10), Fraction(3, 10), Fraction(0, 1), Fraction(0, 1))
    return (Fraction(1, 2), Fraction(1, 2), Fraction(0, 1), Fraction(0, 1))


def verify_chain_rat(p_l, q_l, drafts, length, rem):
    out: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
    reach = Fraction(1)
    for j in range(length - 1):
        d = drafts[j]
        pj, qj = p_l[j], q_l[j]
        alpha = min(Fraction(1), pj[d] / qj[d])
        rej = reach * (1 - alpha)
        if rej > 0:
            raw = [max(pv - qv, Fraction(0)) for pv, qv in zip(pj, qj)]
            mass = sum(raw)
            for v, rv in enumerate(raw):
                if rv > 0:
                    out[(drafts[:j] + (v,))[:rem]] += rej * rv / mass
        reach *= alpha
    if reach > 0:
        for v, pv in enumerate(p_l[length - 1]):
            if pv > 0:
                out[(drafts[: length - 1] + (v,))[:rem]] += reach * pv
    return out


def _ref_rat(init_prefix: tuple[int, ...], seq_len: int) -> dict[tuple[int, ...], Fraction]:
    memo: dict[tuple[tuple[int, ...], int], dict[tuple[int, ...], Fraction]] = {}

    def solve(prefix, rem):
        if rem == 0:
            return {(): Fraction(1)}
        key = (prefix, rem)
        if key in memo:
            return memo[key]
        out = defaultdict(Fraction)
        for v, pv in enumerate(p_rat(prefix)):
            if pv > 0:
                for tail, pt in solve(prefix + (v,), rem - 1).items():
                    out[(v,) + tail] += pv * pt
        res = dict(out)
        memo[key] = res
        return res

    return solve(init_prefix, seq_len)


@pytest.mark.parametrize("proxy", ["max_q", "l2sq"])
def test_shortlist_exact_rational_tv_literal_zero(proxy):
    ref = _ref_rat((0,), SEQ_LEN)
    assert sum(ref.values()) == Fraction(1)

    for tau in (Fraction(0), Fraction(1, 5), Fraction(4, 10), Fraction(7, 10), Fraction(95, 100)):
        observed_lengths: set[int] = set()
        memo: dict[tuple[tuple[int, ...], int], dict[tuple[int, ...], Fraction]] = {}

        def solve(prefix, rem):
            if rem == 0:
                return {(): Fraction(1)}
            key = (prefix, rem)
            if key in memo:
                return memo[key]
            host_limit = min(DRAFT_DEPTH + 1, rem)
            rdist = defaultdict(Fraction)
            for d in itertools.product(VOCAB, repeat=DRAFT_DEPTH):
                q_l, dp, cur = [], Fraction(1), prefix
                for tok in d:
                    q = q_shortlist_rat(cur)
                    if q[tok] == 0:
                        dp = Fraction(0)
                        break
                    q_l.append(q)
                    dp *= q[tok]
                    cur = cur + (tok,)
                if dp == 0:
                    continue
                p_l = [p_rat(prefix + d[:c]) for c in range(DRAFT_DEPTH + 1)]
                surv, length = Fraction(1), 1
                for j in range(host_limit - 1):
                    qj = q_l[j]
                    cj = max(qj) if proxy == "max_q" else sum(x * x for x in qj)
                    surv *= cj
                    if tau > 0 and surv < tau:
                        break
                    length += 1
                observed_lengths.add(length)
                for chunk, pc in verify_chain_rat(p_l, q_l, d, length, rem).items():
                    rdist[chunk] += dp * pc
            out = defaultdict(Fraction)
            for chunk, pe in rdist.items():
                for tail, pt in solve(prefix + chunk, rem - len(chunk)).items():
                    out[chunk + tail] += pe * pt
            res = dict(out)
            memo[key] = res
            return res

        got = solve((0,), SEQ_LEN)
        tv = sum(abs(got.get(k, Fraction(0)) - ref.get(k, Fraction(0))) for k in set(got) | set(ref)) / 2
        assert tv == Fraction(0), f"Shortlist exact rational TV != 0 for proxy={proxy} tau={tau}: {tv}"
        if tau == Fraction(95, 100):
            assert observed_lengths == {1}


@pytest.mark.parametrize("proxy", ["max_q", "l2sq", "exp_neg_h"])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_shortlist_fp64_tv_zero_and_peeking_bias_guard(proxy, temperature):
    def p_f(hist):
        raw = [float(x) for x in p_rat(hist)]
        if temperature == 0.0:
            best = max(range(V), key=lambda i: (raw[i], -i))
            return tuple(1.0 if i == best else 0.0 for i in range(V))
        return tuple(raw)

    def q_f(hist):
        return tuple(float(x) for x in q_shortlist_rat(hist))

    def conf_val(q, d_tok, *, peek=False):
        if peek:
            return q[d_tok]
        if proxy == "max_q":
            return max(q)
        if proxy == "l2sq":
            return sum(x * x for x in q)
        ent = -sum(x * math.log(x) for x in q if x > 0.0)
        return min(max(math.exp(-ent), 0.0), 1.0)

    def verify_f(p_l, q_l, d, length, rem):
        out = defaultdict(float)
        reach = 1.0
        for j in range(length - 1):
            tok = d[j]
            alpha = min(1.0, p_l[j][tok] / q_l[j][tok])
            rej = reach * (1.0 - alpha)
            if rej > 0.0:
                raw = [max(pv - qv, 0.0) for pv, qv in zip(p_l[j], q_l[j])]
                mass = sum(raw)
                for v, rv in enumerate(raw):
                    if rv > 0.0:
                        out[(d[:j] + (v,))[:rem]] += rej * (rv / mass)
            reach *= alpha
        if reach > 0.0:
            for v, pv in enumerate(p_l[length - 1]):
                if pv > 0.0:
                    out[(d[: length - 1] + (v,))[:rem]] += reach * pv
        return out

    ref_memo: dict[tuple[tuple[int, ...], int], dict[tuple[int, ...], float]] = {}

    def ref_solve(prefix, rem):
        if rem == 0:
            return {(): 1.0}
        key = (prefix, rem)
        if key in ref_memo:
            return ref_memo[key]
        out = defaultdict(float)
        for v, pv in enumerate(p_f(prefix)):
            if pv > 0.0:
                for tail, pt in ref_solve(prefix + (v,), rem - 1).items():
                    out[(v,) + tail] += pv * pt
        res = dict(out)
        ref_memo[key] = res
        return res

    ref = ref_solve((0,), SEQ_LEN)

    def run_spec(tau: float, *, peek: bool):
        spec_memo: dict[tuple[tuple[int, ...], int], dict[tuple[int, ...], float]] = {}

        def spec_solve(prefix, rem):
            if rem == 0:
                return {(): 1.0}
            key = (prefix, rem)
            if key in spec_memo:
                return spec_memo[key]
            host_limit = min(DRAFT_DEPTH + 1, rem)
            rterms = defaultdict(list)
            for d in itertools.product(VOCAB, repeat=DRAFT_DEPTH):
                q_l, dp, cur = [], 1.0, prefix
                for tok in d:
                    q = q_f(cur)
                    if q[tok] == 0.0:
                        dp = 0.0
                        break
                    q_l.append(q)
                    dp *= q[tok]
                    cur = cur + (tok,)
                if dp == 0.0:
                    continue
                p_l = [p_f(prefix + d[:c]) for c in range(DRAFT_DEPTH + 1)]
                confs = [conf_val(q_l[j], d[j], peek=peek) for j in range(DRAFT_DEPTH)]
                length = _effective_limit_fp64(confs, host_limit, tau)
                for chunk, pc in verify_f(p_l, q_l, d, length, rem).items():
                    rterms[chunk].append(dp * pc)
            rdist = {k: math.fsum(v) for k, v in rterms.items()}
            sterms = defaultdict(list)
            for chunk, pe in rdist.items():
                for tail, pt in spec_solve(prefix + chunk, rem - len(chunk)).items():
                    sterms[chunk + tail].append(pe * pt)
            res = {k: math.fsum(v) for k, v in sterms.items()}
            spec_memo[key] = res
            return res

        return spec_solve((0,), SEQ_LEN)

    for tau in (0.0, 0.10, 0.35, 0.60, 0.99):
        got = run_spec(tau, peek=False)
        tv = 0.5 * sum(abs(got.get(k, 0.0) - ref.get(k, 0.0)) for k in set(got) | set(ref))
        assert tv < 1e-15, f"proxy={proxy} T={temperature} tau={tau}: TV={tv:.3e}"

    if temperature == 1.0 and proxy == "max_q":
        got_peek = run_spec(0.50, peek=True)
        tv_peek = 0.5 * sum(abs(got_peek.get(k, 0.0) - ref.get(k, 0.0)) for k in set(got_peek) | set(ref))
        assert tv_peek > 0.05, f"Expected peeking confidence bias > 0.05, got {tv_peek:.6f}"


def test_shortlist_min_survival_boundaries():
    assert _min_survival_bits(0.0) == 0
    assert _min_survival_bits(1.0) == 0x3FF0000000000000
    assert _effective_limit_fp64([0.0, 0.0, 0.0], 4, 0.0) == 4
    assert _effective_limit_fp64([0.0, 0.0, 0.0], 4, 1e-300) == 1
