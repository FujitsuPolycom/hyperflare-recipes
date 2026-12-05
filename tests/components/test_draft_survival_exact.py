# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact finite-vocabulary total-variation proofs for cumulative-survival draft truncation.

Uses exact enumeration and dynamic programming (no Monte Carlo noise) to verify:
  1. Multi-round speculative decoding under cumulative-survival truncation
     matches the target sequence distribution (exact ``Fraction(0)`` and FP64
     ``TV < 1e-15``) across temperatures ``T in {0.0, 1.0}``, chain and
     vocabulary-parallel block verifiers, single-row and budget-contended
     multi-row allocations, and non-peeking confidence functions (causal draft
     confidence head, ``||q_j||_2^2``, ``exp(-H(q_j))``, and ``max_v q_j(v)``).
  2. Regression guard: a peeking confidence ``q_j(d_{j+1})`` that discards the
     boundary draft ``d_{j+1}`` introduces measurable bias (``TV > 0.05``),
     whereas verifying the boundary draft restores ``TV < 1e-15``.
  3. Causal prefix allocation invariants under positive ``min_survival``
     thresholds: slot-permutation invariance, monotonicity, ``length >= 1``
     floor, and causal independence from tail confidences.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import itertools
import math
import random

import pytest

from tests.components.causal_prefix_oracle import allocate as allocate_oracle

VOCAB = (0, 1, 2)
VOCAB_SIZE = len(VOCAB)
SEQ_LEN = 3
DRAFT_DEPTH = 3  # Verification width W = D + 1 = 4.
THRESHOLDS = (0.0, 0.05, 0.15, 0.35, 0.99)


def _softmax(logits: tuple[float, ...]) -> tuple[float, ...]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return tuple(e / s for e in exps)


def _target_logits(history: tuple[int, ...]) -> tuple[float, ...]:
    """Deterministic history-dependent target logits with varied entropy."""
    h = sum((i + 1) * (tok + 2) for i, tok in enumerate(history))
    last = history[-1]
    if len(history) == 1:
        return (0.9, 0.4, -0.3)
    if last == 0:
        return (-1.2, 2.1 + 0.1 * (h % 3), -0.8)
    if last == 1:
        return (0.15, 0.05 + 0.05 * (h % 2), 0.10)
    return (1.1, -0.4 + 0.1 * (h % 3), -0.9)


def target_probs(history: tuple[int, ...], temperature: float) -> tuple[float, ...]:
    logits = _target_logits(history)
    if temperature == 0.0:
        best = max(range(VOCAB_SIZE), key=lambda i: (logits[i], -i))
        return tuple(1.0 if i == best else 0.0 for i in range(VOCAB_SIZE))
    scaled = tuple(x / temperature for x in logits)
    # Include an exact-zero target support state at T=1.0 to stress p=0 handling.
    if len(history) == 3 and history[-1] == 2 and history[-2] == 0:
        p01 = _softmax(scaled[:2])
        return (p01[0], p01[1], 0.0)
    return _softmax(scaled)


def proposal_probs(history: tuple[int, ...], *, greedy_proposal: bool = False) -> tuple[float, ...]:
    """Imperfect history-dependent proposal q != p with varied peakedness."""
    h = sum((i + 3) * (tok + 1) for i, tok in enumerate(history))
    last = history[-1]
    if last == 0:
        logits = (-0.6, 1.45, -0.5)
    elif last == 1:
        logits = (0.25, -0.10 + 0.05 * (h % 2), 0.15)
    else:
        logits = (0.55, 0.35, -0.45)
    if greedy_proposal:
        best = max(range(VOCAB_SIZE), key=lambda i: (logits[i], -i))
        return tuple(1.0 if i == best else 0.0 for i in range(VOCAB_SIZE))
    return _softmax(logits)


def confidence_dspark_head(
    prefix: tuple[int, ...],
    drafts_before: tuple[int, ...],
    _draft_j: int,
    _q_j: tuple[float, ...],
) -> float:
    """Non-peeking causal head depending only on prefix, slot index, and preceding token."""
    j = len(drafts_before)
    preceding = prefix[-1] if j == 0 else drafts_before[-1]
    h_feat = 0.7 * (prefix[-1] - 1.0) - 0.55 * j + 0.2 * (len(prefix) % 3)
    m_feat = (1.3, -1.1, 0.25)[preceding]
    return 1.0 / (1.0 + math.exp(-(0.4 + h_feat + m_feat)))


def confidence_l2sq(
    _prefix: tuple[int, ...],
    _drafts_before: tuple[int, ...],
    _draft_j: int,
    q_j: tuple[float, ...],
) -> float:
    """Non-peeking distribution confidence ||q_j||_2^2 = sum_v q_j(v)^2."""
    return min(max(sum(p * p for p in q_j), 0.0), 1.0)


def confidence_exp_neg_entropy(
    _prefix: tuple[int, ...],
    _drafts_before: tuple[int, ...],
    _draft_j: int,
    q_j: tuple[float, ...],
) -> float:
    """Non-peeking exp(-H(q_j)) in (0, 1]."""
    ent = -sum(p * math.log(p) for p in q_j if p > 0.0)
    return min(max(math.exp(-ent), 0.0), 1.0)


def confidence_max_q(
    _prefix: tuple[int, ...],
    _drafts_before: tuple[int, ...],
    _draft_j: int,
    q_j: tuple[float, ...],
) -> float:
    """Non-peeking max_v q_j(v) in (0, 1]."""
    return max(q_j)


def confidence_peeking_q_of_d(
    _prefix: tuple[int, ...],
    _drafts_before: tuple[int, ...],
    draft_j: int,
    q_j: tuple[float, ...],
) -> float:
    """Peeking confidence that depends on the realized draft token d_{j+1}."""
    return q_j[draft_j]


def _residual_dist(p: tuple[float, ...], q: tuple[float, ...]) -> tuple[float, ...]:
    raw = [max(pv - qv, 0.0) for pv, qv in zip(p, q)]
    mass = sum(raw)
    if mass <= 0.0:
        return tuple(0.0 for _ in p)
    return tuple(v / mass for v in raw)


def verify_chain_exact(
    p_list: list[tuple[float, ...]],
    q_list: list[tuple[float, ...]],
    drafts: tuple[int, ...],
    length: int,
    max_emit: int,
) -> dict[tuple[int, ...], float]:
    """Exact chain speculative verification with dummy-e0 tail padding at columns >= L-1."""
    assert 1 <= length <= len(p_list)
    width = len(p_list)
    dummy = (1.0, 0.0, 0.0)
    safe_p = [p_list[c] if c < length else dummy for c in range(width)]
    safe_q = [q_list[c] if c < length - 1 else dummy for c in range(width - 1)]
    safe_d = [drafts[c] if c < length - 1 else 0 for c in range(width - 1)]

    out: dict[tuple[int, ...], float] = defaultdict(float)
    prob_reach = 1.0
    for j in range(width - 1):
        d = safe_d[j]
        pj, qj = safe_p[j], safe_q[j]
        alpha = min(1.0, pj[d] / qj[d]) if qj[d] > 0.0 else (1.0 if pj[d] > 0.0 else 0.0)
        reject_prob = prob_reach * (1.0 - alpha)
        if reject_prob > 0.0:
            res = _residual_dist(pj, qj)
            eff_acc = min(j, length - 1)
            for v, rv in enumerate(res):
                if rv > 0.0:
                    if j < length - 1:
                        emitted = tuple(safe_d[:j]) + (v,)
                    else:
                        tok_l_minus_1 = v if j == length - 1 else safe_d[length - 1]
                        emitted = tuple(safe_d[:eff_acc]) + (tok_l_minus_1,)
                    out[emitted[:max_emit]] += reject_prob * rv
        prob_reach *= alpha
        if prob_reach == 0.0:
            break
    if prob_reach > 0.0:
        eff_acc = min(width - 1, length - 1)
        if length == width:
            for v, pv in enumerate(safe_p[width - 1]):
                if pv > 0.0:
                    out[(tuple(safe_d[:eff_acc]) + (v,))[:max_emit]] += prob_reach * pv
        else:
            out[(tuple(safe_d[:eff_acc]) + (0,))[:max_emit]] += prob_reach
    return out


def verify_block_exact(
    p_list: list[tuple[float, ...]],
    q_list: list[tuple[float, ...]],
    drafts: tuple[int, ...],
    length: int,
    max_emit: int,
) -> dict[tuple[int, ...], float]:
    """Exact vocabulary-parallel block verification for query length L in [1, D+1]."""
    assert 1 <= length <= len(p_list)
    if length == 1:
        return {(v,)[:max_emit]: pv for v, pv in enumerate(p_list[0]) if pv > 0.0}

    r = [1.0] * length
    for step in range(length - 1):
        d = drafts[step]
        p_c, q_c = p_list[step][d], q_list[step][d]
        r[step + 1] = 0.0 if (p_c == 0.0 or r[step] == 0.0) else min(r[step] * p_c / q_c, 1.0)

    d_raw: list[list[float]] = []
    d_mass: list[float] = []
    for pos in range(length):
        raw = (
            [max(r[pos] * pv - qv, 0.0) for pv, qv in zip(p_list[pos], q_list[pos])]
            if pos < length - 1
            else list(p_list[pos])
        )
        d_raw.append(raw)
        d_mass.append(sum(raw))

    h = [0.0] * (length - 1)
    for step in range(length - 1):
        if step < length - 2:
            mass_next = d_mass[step + 1]
            denom = mass_next + 1.0 - r[step + 1]
            h[step] = (mass_next / denom) if denom > 0.0 else 1.0
        else:
            h[step] = r[step + 1]

    out: dict[tuple[int, ...], float] = defaultdict(float)
    for k in range(length):
        prob_k = 1.0 if k == 0 else h[k - 1]
        for m in range(k, length - 1):
            prob_k *= 1.0 - h[m]
        if prob_k <= 0.0:
            continue
        mass_k = d_mass[k]
        assert mass_k > 0.0
        for v, dv in enumerate(d_raw[k]):
            if dv > 0.0:
                out[(tuple(drafts[:k]) + (v,))[:max_emit]] += prob_k * (dv / mass_k)
    return out


def exact_target_sequence_dist(
    init_prefix: tuple[int, ...],
    seq_len: int,
    temperature: float,
) -> dict[tuple[int, ...], float]:
    memo: dict[tuple[tuple[int, ...], int], dict[tuple[int, ...], float]] = {}

    def solve(prefix: tuple[int, ...], remaining: int) -> dict[tuple[int, ...], float]:
        if remaining == 0:
            return {(): 1.0}
        key = (prefix, remaining)
        if key in memo:
            return memo[key]
        dist: dict[tuple[int, ...], float] = defaultdict(float)
        for v, pv in enumerate(target_probs(prefix, temperature)):
            if pv <= 0.0:
                continue
            for tail, pt in solve(prefix + (v,), remaining - 1).items():
                dist[(v,) + tail] += pv * pt
        result = dict(dist)
        memo[key] = result
        return result

    return solve(init_prefix, seq_len)


def exact_spec_sequence_dist(
    init_prefix: tuple[int, ...],
    seq_len: int,
    *,
    temperature: float,
    min_survival: float,
    conf_fn,
    verifier: str,
    greedy_proposal: bool = False,
    verify_boundary_on_stop: bool = False,
    batch_contend_budget: int | None = None,
) -> tuple[dict[tuple[int, ...], float], set[int]]:
    verify_fn = verify_chain_exact if verifier == "chain" else verify_block_exact
    observed_lengths: set[int] = set()

    contender_prefix = (2,)
    contender_scenarios: list[tuple[float, list[float]]] = []
    if batch_contend_budget is not None:
        for d1 in itertools.product(VOCAB, repeat=DRAFT_DEPTH):
            prob1 = 1.0
            q1_list = []
            cur = contender_prefix
            for tok in d1:
                q = proposal_probs(cur, greedy_proposal=greedy_proposal)
                prob1 *= q[tok]
                q1_list.append(q)
                cur = cur + (tok,)
            if prob1 == 0.0:
                continue
            c1 = [conf_fn(contender_prefix, d1[:j], d1[j], q1_list[j]) for j in range(DRAFT_DEPTH)]
            contender_scenarios.append((prob1, c1))

    memo: dict[tuple[tuple[int, ...], int], dict[tuple[int, ...], float]] = {}

    def solve(prefix: tuple[int, ...], remaining: int) -> dict[tuple[int, ...], float]:
        if remaining == 0:
            return {(): 1.0}
        key = (prefix, remaining)
        if key in memo:
            return memo[key]
        host_limit = min(DRAFT_DEPTH + 1, remaining)
        round_terms: dict[tuple[int, ...], list[float]] = defaultdict(list)

        for drafts in itertools.product(VOCAB, repeat=DRAFT_DEPTH):
            draft_prob = 1.0
            q_list: list[tuple[float, ...]] = []
            cur = prefix
            for tok in drafts:
                q = proposal_probs(cur, greedy_proposal=greedy_proposal)
                draft_prob *= q[tok]
                q_list.append(q)
                cur = cur + (tok,)
            if draft_prob == 0.0:
                continue

            p_list = [target_probs(prefix + drafts[:c], temperature) for c in range(DRAFT_DEPTH + 1)]
            confs = [conf_fn(prefix, drafts[:j], drafts[j], q_list[j]) for j in range(DRAFT_DEPTH)]

            if batch_contend_budget is None:
                lengths, valid = allocate_oracle(
                    [confs], [0], [True], [True], [host_limit],
                    DRAFT_DEPTH + 1, 4, min_survival=min_survival,
                )
                assert valid == [True]
                length = lengths[0]
                if verify_boundary_on_stop and length < host_limit:
                    length = min(length + 1, host_limit)
                observed_lengths.add(length)
                for chunk, pc in verify_fn(p_list, q_list, drafts, length, remaining).items():
                    round_terms[chunk].append(draft_prob * pc)
            else:
                for p_other, c_other in contender_scenarios:
                    lengths, valid = allocate_oracle(
                        [confs, c_other], [0, 1], [True, True], [True, True],
                        [host_limit, DRAFT_DEPTH + 1], batch_contend_budget, 4,
                        min_survival=min_survival,
                    )
                    assert valid == [True, True]
                    length = lengths[0]
                    observed_lengths.add(length)
                    w_pair = draft_prob * p_other
                    for chunk, pc in verify_fn(p_list, q_list, drafts, length, remaining).items():
                        round_terms[chunk].append(w_pair * pc)

        round_dist = {chunk: math.fsum(terms) for chunk, terms in round_terms.items()}
        seq_terms: dict[tuple[int, ...], list[float]] = defaultdict(list)
        for chunk, pe in round_dist.items():
            for tail, pt in solve(prefix + chunk, remaining - len(chunk)).items():
                seq_terms[chunk + tail].append(pe * pt)
        result = {seq: math.fsum(terms) for seq, terms in seq_terms.items()}
        memo[key] = result
        return result

    return solve(init_prefix, seq_len), observed_lengths


def total_variation(p: dict[tuple[int, ...], float], q: dict[tuple[int, ...], float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


NON_PEEKING_CONFIDENCES = [
    ("dspark_head", confidence_dspark_head),
    ("l2sq", confidence_l2sq),
    ("exp_neg_entropy", confidence_exp_neg_entropy),
    ("max_q", confidence_max_q),
]


@pytest.mark.parametrize("verifier", ["chain", "block"])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("conf_name,conf_fn", NON_PEEKING_CONFIDENCES)
def test_survival_truncation_exact_tv_zero_single_row(verifier, temperature, conf_name, conf_fn):
    ref = exact_target_sequence_dist((0,), SEQ_LEN, temperature)
    assert abs(sum(ref.values()) - 1.0) < 1e-15

    all_observed: set[int] = set()
    for tau in THRESHOLDS:
        dist, observed = exact_spec_sequence_dist(
            (0,), SEQ_LEN, temperature=temperature, min_survival=tau,
            conf_fn=conf_fn, verifier=verifier,
        )
        assert abs(sum(dist.values()) - 1.0) < 1e-14
        tv = total_variation(dist, ref)
        assert tv < 1e-15, f"verifier={verifier} T={temperature} conf={conf_name} tau={tau}: TV={tv:.3e}"
        all_observed |= observed
        if tau == 0.99:
            assert 1 in observed

    assert 1 in all_observed
    assert any(1 < length < DRAFT_DEPTH + 1 for length in all_observed)


@pytest.mark.parametrize("verifier", ["chain", "block"])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("conf_name,conf_fn", [
    ("dspark_head", confidence_dspark_head),
    ("l2sq", confidence_l2sq),
])
def test_survival_truncation_exact_tv_zero_multi_row_contention(verifier, temperature, conf_name, conf_fn):
    ref = exact_target_sequence_dist((0,), SEQ_LEN, temperature)
    for tau in THRESHOLDS:
        dist, observed = exact_spec_sequence_dist(
            (0,), SEQ_LEN, temperature=temperature, min_survival=tau,
            conf_fn=conf_fn, verifier=verifier, batch_contend_budget=4,
        )
        tv = total_variation(dist, ref)
        assert tv < 1e-15, f"B=2 verifier={verifier} T={temperature} conf={conf_name} tau={tau}: TV={tv:.3e}"
        if tau == 0.99:
            assert 1 in observed


@pytest.mark.parametrize("verifier", ["chain", "block"])
def test_survival_truncation_greedy_proposal_at_zero_temperature(verifier):
    ref = exact_target_sequence_dist((0,), SEQ_LEN, 0.0)
    for tau in THRESHOLDS:
        dist, _ = exact_spec_sequence_dist(
            (0,), SEQ_LEN, temperature=0.0, min_survival=tau,
            conf_fn=confidence_dspark_head, verifier=verifier, greedy_proposal=True,
        )
        assert total_variation(dist, ref) < 1e-15


@pytest.mark.parametrize("verifier", ["chain", "block"])
def test_peeking_confidence_biases_distribution_and_boundary_verify_restores_tv_zero(verifier):
    ref = exact_target_sequence_dist((0,), SEQ_LEN, 1.0)
    dist_peeking, observed = exact_spec_sequence_dist(
        (0,), SEQ_LEN, temperature=1.0, min_survival=0.35,
        conf_fn=confidence_peeking_q_of_d, verifier=verifier, verify_boundary_on_stop=False,
    )
    assert total_variation(dist_peeking, ref) > 0.05
    assert 1 in observed

    dist_fixed, _ = exact_spec_sequence_dist(
        (0,), SEQ_LEN, temperature=1.0, min_survival=0.35,
        conf_fn=confidence_peeking_q_of_d, verifier=verifier, verify_boundary_on_stop=True,
    )
    assert total_variation(dist_fixed, ref) < 1e-15


def test_allocate_oracle_permutation_monotonicity_and_causal_non_peeking():
    rng = random.Random(345)
    for _ in range(100):
        batch, depth = 6, 5
        conf = [[rng.choice([0.0, -0.0, 1.0, 0.5, rng.random()]) for _ in range(depth)] for _ in range(batch)]
        slots = rng.sample(range(32), batch)
        submitted = [rng.choice([False, True]) for _ in range(batch)]
        limits = [rng.randint(1, depth + 1) for _ in range(batch)]
        budget = rng.randint(sum(submitted), batch * (depth + 1))

        prev_lengths = None
        for tau in (0.0, 0.05, 0.15, 0.35, 0.99, 1.0):
            lengths, valid = allocate_oracle(conf, slots, submitted, [True] * batch, limits, budget, 32, min_survival=tau)
            assert valid == submitted
            for r in range(batch):
                assert (1 <= lengths[r] <= limits[r]) if submitted[r] else (lengths[r] == 0)
            assert sum(lengths) <= budget
            perm = rng.sample(range(batch), batch)
            p_len, p_val = allocate_oracle(
                [conf[i] for i in perm], [slots[i] for i in perm],
                [submitted[i] for i in perm], [True] * batch,
                [limits[i] for i in perm], budget, 32, min_survival=tau,
            )
            assert p_len == [lengths[i] for i in perm]
            assert p_val == [valid[i] for i in perm]
            if prev_lengths is not None:
                assert sum(lengths) <= sum(prev_lengths)
            prev_lengths = lengths

        base_len, _ = allocate_oracle(conf, slots, submitted, [True] * batch, limits, budget, 32, min_survival=0.2)
        for pos in range(depth):
            mutated = [list(row) for row in conf]
            for tail_idx in range(pos + 1, depth):
                mutated[0][tail_idx] = 1.0 if conf[0][tail_idx] < 0.5 else 0.0
            mut_len, _ = allocate_oracle(mutated, slots, submitted, [True] * batch, limits, budget, 32, min_survival=0.2)
            assert (mut_len[0] >= pos + 2) == (base_len[0] >= pos + 2)


@pytest.mark.parametrize("verifier", ["chain", "block"])
def test_exact_rational_tv_literal_zero(verifier):
    def p_rat(hist: tuple[int, ...]) -> tuple[Fraction, ...]:
        last = hist[-1]
        if last == 0:
            return (Fraction(1, 5), Fraction(3, 5), Fraction(1, 5))
        if last == 1:
            return (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
        return (Fraction(7, 10), Fraction(3, 10), Fraction(0, 1))

    def q_rat(hist: tuple[int, ...]) -> tuple[Fraction, ...]:
        last = hist[-1]
        if last == 0:
            return (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4))
        if last == 1:
            return (Fraction(2, 5), Fraction(1, 5), Fraction(2, 5))
        return (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6))

    def verify_rat_chain(p_l, q_l, d, length, rem):
        out: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
        reach = Fraction(1)
        for j in range(length - 1):
            alpha = min(Fraction(1), p_l[j][d[j]] / q_l[j][d[j]])
            rej = reach * (1 - alpha)
            if rej > 0:
                raw = [max(pv - qv, Fraction(0)) for pv, qv in zip(p_l[j], q_l[j])]
                mass = sum(raw)
                for v, rv in enumerate(raw):
                    if rv > 0:
                        out[(d[:j] + (v,))[:rem]] += rej * rv / mass
            reach *= alpha
        if reach > 0:
            for v, pv in enumerate(p_l[length - 1]):
                if pv > 0:
                    out[(d[: length - 1] + (v,))[:rem]] += reach * pv
        return out

    def verify_rat_block(p_l, q_l, d, length, rem):
        if length == 1:
            return {(v,)[:rem]: pv for v, pv in enumerate(p_l[0]) if pv > 0}
        r = [Fraction(1)] * length
        for s in range(length - 1):
            r[s + 1] = min(r[s] * p_l[s][d[s]] / q_l[s][d[s]], Fraction(1))
        d_raw = [
            [max(r[pos] * pv - qv, Fraction(0)) for pv, qv in zip(p_l[pos], q_l[pos])]
            if pos < length - 1
            else list(p_l[pos])
            for pos in range(length)
        ]
        d_mass = [sum(row) for row in d_raw]
        h = [
            (d_mass[s + 1] / (d_mass[s + 1] + 1 - r[s + 1]))
            if (s < length - 2 and d_mass[s + 1] + 1 - r[s + 1] > 0)
            else (Fraction(1) if s < length - 2 else r[s + 1])
            for s in range(length - 1)
        ]
        out: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
        for k in range(length):
            pk = Fraction(1) if k == 0 else h[k - 1]
            for m in range(k, length - 1):
                pk *= 1 - h[m]
            if pk > 0:
                for v, dv in enumerate(d_raw[k]):
                    if dv > 0:
                        out[(d[:k] + (v,))[:rem]] += pk * dv / d_mass[k]
        return out

    vfn = verify_rat_chain if verifier == "chain" else verify_rat_block
    ref_memo: dict[tuple[tuple[int, ...], int], dict[tuple[int, ...], Fraction]] = {}

    def ref_solve(prefix, rem):
        if rem == 0:
            return {(): Fraction(1)}
        key = (prefix, rem)
        if key in ref_memo:
            return ref_memo[key]
        out = defaultdict(Fraction)
        for v, pv in enumerate(p_rat(prefix)):
            if pv > 0:
                for tail, pt in ref_solve(prefix + (v,), rem - 1).items():
                    out[(v,) + tail] += pv * pt
        res = dict(out)
        ref_memo[key] = res
        return res

    ref = ref_solve((0,), 3)
    for tau in (Fraction(0), Fraction(1, 5), Fraction(1, 3), Fraction(9, 10)):
        spec_memo: dict[tuple[tuple[int, ...], int], dict[tuple[int, ...], Fraction]] = {}

        def spec_solve(prefix, rem):
            if rem == 0:
                return {(): Fraction(1)}
            key = (prefix, rem)
            if key in spec_memo:
                return spec_memo[key]
            limit = min(4, rem)
            rdist = defaultdict(Fraction)
            for d in itertools.product(VOCAB, repeat=3):
                q_l, dp, cur = [], Fraction(1), prefix
                for tok in d:
                    q = q_rat(cur)
                    q_l.append(q)
                    dp *= q[tok]
                    cur = cur + (tok,)
                p_l = [p_rat(prefix + d[:c]) for c in range(4)]
                surv, length = Fraction(1), 1
                for j in range(limit - 1):
                    cj = sum(x * x for x in q_l[j])
                    surv *= cj
                    if tau > 0 and surv < tau:
                        break
                    length += 1
                for chunk, pc in vfn(p_l, q_l, d, length, rem).items():
                    rdist[chunk] += dp * pc
            out = defaultdict(Fraction)
            for chunk, pe in rdist.items():
                for tail, pt in spec_solve(prefix + chunk, rem - len(chunk)).items():
                    out[chunk + tail] += pe * pt
            res = dict(out)
            spec_memo[key] = res
            return res

        got = spec_solve((0,), 3)
        tv = sum(abs(got.get(k, Fraction(0)) - ref.get(k, Fraction(0))) for k in set(got) | set(ref)) / 2
        assert tv == Fraction(0), f"Exact rational TV != 0 for {verifier} tau={tau}: {tv}"
