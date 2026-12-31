# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-0 dense FFN and layers 1..41 LatentMoE (512 experts, top-16, 1536 latent width)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.expert_overlap import (
    SHARED_EXPERT_SCHEDULE_SERIAL,
    ConcurrentSharedExpert,
    SharedExpertScheduleTrial,
    bind_shared_expert_schedule,
    build_moe_schedule_trial,
    child_plans_digest,
    collect_shared_expert_schedule_plans,
    default_shared_expert_schedule,
    make_shared_expert_schedule_key,
    register_shared_expert_schedule_target,
    schedule_launch_order,
    session_autotune_enabled,
    weight_format_signature,
)
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import declare

from .config import HIDDEN_SIZE, dense_activation_mode, prefill_dense_activation_mode


@dataclass(frozen=True)
class MoEScratch:
    dense_mlp: MLPScratch
    shared_mlp: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    latent_in: torch.Tensor
    latent_out: torch.Tensor
    latent_reduced: torch.Tensor
    routed_out: torch.Tensor
    combined: torch.Tensor
    combined_reduced: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, dense_width: int = 13824,
                 latent_dim: int = 1536, shared_dim: int = 1536, experts: int = 512, top_k: int = 16) -> MoEScratch:
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            dense_mlp=MLPScratch.allocate(tokens, HIDDEN_SIZE, dense_width, device),
            shared_mlp=MLPScratch.allocate(tokens, HIDDEN_SIZE, shared_dim, device),
            router_logits=zeros(tokens, experts, dtype=torch.float32),
            router=RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k),
            latent_in=zeros(tokens, latent_dim),
            latent_out=zeros(tokens, latent_dim),
            latent_reduced=zeros(tokens, latent_dim),
            routed_out=zeros(tokens, HIDDEN_SIZE),
            combined=zeros(tokens, HIDDEN_SIZE),
            combined_reduced=zeros(tokens, HIDDEN_SIZE),
            output=zeros(tokens, HIDDEN_SIZE),
        )

    def rows(self, tokens: int) -> MoEScratch:
        return MoEScratch(
            dense_mlp=self.dense_mlp.rows(tokens),
            shared_mlp=self.shared_mlp.rows(tokens),
            router_logits=self.router_logits[:tokens],
            router=self.router.rows(tokens),
            latent_in=self.latent_in[:tokens],
            latent_out=self.latent_out[:tokens],
            latent_reduced=self.latent_reduced[:tokens],
            routed_out=self.routed_out[:tokens],
            combined=self.combined[:tokens],
            combined_reduced=self.combined_reduced[:tokens],
            output=self.output[:tokens],
        )


class PreparedDenseMLP:
    """Layer-0 dense SwiGLU FFN closed with ``post_fc2_norm`` (with optional Full-TP2 AllReduce)."""

    def __init__(self, weights, source: torch.Tensor, scratch: MoEScratch, *, eps: float,
                 session, name: str, workspace, mode: str = "decode", apply_post_norm: bool = True,
                 runtime=None, coordinator=None, sharded: bool = False):
        self.mlp = PreparedMLP(
            source,
            weights.mlp,
            scratch.dense_mlp.gate_up,
            scratch.dense_mlp.intermediate,
            scratch.dense_mlp.output,
            session=session,
            name=f"{name}.mlp",
            workspace=workspace,
            round_silu=False,
            activation_mode=prefill_dense_activation_mode(session, mode=mode, weight=weights.mlp.gate_up),
        ).functional(session=session)
        self.reduction = (
            PreparedAllReduce(
                scratch.dense_mlp.output,
                scratch.combined_reduced,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.mlp_reduce",
            ).functional(session=session)
            if (sharded and runtime is not None)
            else None
        )
        self.post_norm = (
            PreparedRMSNorm(
                scratch.combined_reduced if self.reduction is not None else scratch.dense_mlp.output,
                weights.post_fc2_norm,
                scratch.output,
                eps=eps,
                session=session,
                name=f"{name}.post_fc2_norm",
            ).functional()
            if apply_post_norm
            else None
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = self.mlp(x)
        if self.reduction is not None:
            out = self.reduction(out)
        return out if self.post_norm is None else self.post_norm(out)


class PreparedLatentMoE:
    """LatentMoE block: full-width router/shared expert + 1536-wide NVFP4 routed experts."""

    def __init__(self, weights, source: torch.Tensor, scratch: MoEScratch, *, config, mode: str,
                 session, name: str, workspace, apply_combine_norm: bool = True,
                 num_valid_tokens: torch.Tensor | None = None,
                 runtime=None, coordinator=None, fuse_shared_reduce: bool = False):
        text = config.text
        eps = float(text["rms_norm_eps"])
        self._fuse_shared_reduce = bool(fuse_shared_reduce and runtime is not None)
        self.router_proj = UnquantizedProjection(
            source,
            weights.router,
            scratch.router_logits,
            session=session,
            name=f"{name}.router",
        )
        self.router = PreparedRouter(
            scratch.router_logits,
            scratch.router,
            session=session,
            name=f"{name}.topk",
            score_func="sigmoid",
            renormalize=bool(text["norm_topk_prob"]),
            routed_scaling_factor=float(text["routed_scaling_factor"]),
            correction_bias=weights.correction,
            num_valid_tokens=num_valid_tokens,
        )
        from b12x.gemm.blockscaled import MXFP8LinearWeight

        self._tokens = int(source.shape[0])
        self._device = source.device
        self._mode = mode
        self._has_num_valid_tokens = num_valid_tokens is not None
        dense_mode = dense_activation_mode(session)
        self._shared_encoded = (
            mode == "prefill"
            and source.shape[0] >= 128
            and dense_mode == "quantized"
            and isinstance(weights.down_proj, MXFP8LinearWeight)
            and isinstance(weights.shared.gate_up, MXFP8LinearWeight)
        )
        autotune_overlap = session_autotune_enabled(session) and runtime is None
        overlap_eligible = (
            not self._shared_encoded
            and (runtime is None or self._fuse_shared_reduce)
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and (
                source.shape[0] <= 64
                if autotune_overlap
                else (mode in ("decode", "verify") and source.shape[0] <= 64)
            )
        )
        if self._shared_encoded:
            from b12x.norm.hyperconnection import api as hyperconnection
            from b12x.preparation import PreparedCall

            self.down_proj = QuantizedProjection(
                source,
                weights.down_proj,
                scratch.latent_in,
                session=session,
                name=f"{name}.pre_expert",
                workspace=workspace,
                activation_mode="quantized",
                mxfp8_min_amax=1e-4,
            )
            self.shared_gate_up = QuantizedProjection(
                source,
                weights.shared.gate_up,
                scratch.shared_mlp.gate_up,
                session=session,
                name=f"{name}.shared.up",
                workspace=workspace,
                activation_mode="quantized",
                encoded=self.down_proj.encoded,
            )
            self.shared_act_plan = hyperconnection.plan(
                hyperconnection.Caps(
                    device=source.device,
                    max_tokens=source.shape[0],
                    hidden_size=scratch.shared_mlp.intermediate.shape[1],
                    streams=1,
                    lowrank=1,
                    dtype=source.dtype,
                ),
                invocation={"operation": "swiglu", "limit": float("inf"), "round_silu": False},
            )
            declare(
                session,
                (
                    self.shared_act_plan.request(
                        name=f"{name}.shared.activation",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.launch(
                                scratch.shared_mlp.gate_up,
                                scratch.shared_mlp.intermediate,
                                limit=float("inf"),
                                round_silu=False,
                            )
                        ),
                    ),
                ),
            )
            self.shared_down = prepare_projection(
                scratch.shared_mlp.intermediate,
                weights.shared.down,
                scratch.shared_mlp.output,
                session=session,
                name=f"{name}.shared.down",
                workspace=workspace,
                activation_mode=dense_mode,
            )
            self._shared_inter_shape = tuple(scratch.shared_mlp.intermediate.shape)
            self.shared = None
        else:
            self.down_proj = prepare_projection(
                source,
                weights.down_proj,
                scratch.latent_in,
                session=session,
                name=f"{name}.pre_expert",
                workspace=workspace,
                activation_mode=dense_mode,
            )
            self.shared_gate_up = self.shared_act_plan = self.shared_down = None
            self.shared = PreparedMLP(
                source,
                weights.shared,
                scratch.shared_mlp.gate_up,
                scratch.shared_mlp.intermediate,
                scratch.shared_mlp.output,
                session=session,
                name=f"{name}.shared",
                workspace=workspace,
                round_silu=False,
                activation_mode=dense_mode,
            )
        use_a4_prefill = (mode == "prefill") and weights.experts_a4_prefill
        a4_terms = weights.experts_a4_prefill_terms if use_a4_prefill else None
        self.experts = PreparedRoutedExperts(
            scratch.latent_in,
            weights.experts,
            scratch.router.ids,
            scratch.router.weights,
            scratch.latent_out,
            session=session,
            name=f"{name}.experts",
            workspace=workspace,
            router_plan=self.router.plan,
            a4_prefill=use_a4_prefill,
            a4_prefill_terms=a4_terms,
            reserve_sms=0,
        )
        # Minimal-TP2: reduce the 1536-wide routed latent before replicated up_proj (shared expert replicated).
        # Full-TP2 (fuse_shared_reduce=True): because up_proj is purely linear with no pre-norm or bias,
        # up_proj(L0 + L1) + (S0 + S1) == (up_proj(L0) + S0) + (up_proj(L1) + S1). We skip the latent
        # reduction, sum up_proj(routed_local) + shared_local locally, and run one [M, 3072] AllReduce.
        self.reduction = (
            PreparedAllReduce(
                scratch.latent_out,
                scratch.latent_reduced,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.experts_reduce",
            )
            if (runtime is not None and not self._fuse_shared_reduce)
            else None
        )
        self.up_proj = prepare_projection(
            scratch.latent_reduced if self.reduction is not None else scratch.latent_out,
            weights.up_proj,
            scratch.routed_out,
            session=session,
            name=f"{name}.post_expert",
            workspace=workspace,
            activation_mode=dense_mode,
        )
        self.combined_reduction = (
            PreparedAllReduce(
                scratch.combined,
                scratch.combined_reduced,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.combined_reduce",
            )
            if self._fuse_shared_reduce
            else None
        )
        self._overlap_owner = None
        self.concurrent_shared = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL
        self.combine_norm = (
            PreparedRMSNorm(
                scratch.combined_reduced if self.combined_reduction is not None else scratch.combined,
                weights.combine_norm,
                scratch.output,
                eps=eps,
                session=session,
                name=f"{name}.combine_norm",
            ).functional()
            if apply_combine_norm
            else None
        )
        if overlap_eligible:
            default_overlap = mode in ("decode", "verify") and source.shape[0] <= 64
            default_defer = 1 < source.shape[0] <= 8
            default_schedule = default_shared_expert_schedule(
                overlap=default_overlap,
                defer_launch=default_defer,
            )
            self._overlap_owner = ConcurrentSharedExpert(
                self.shared,
                parallel_plans=(
                    self.router_proj.plan,
                    self.router.plan,
                    self.down_proj.plan,
                    self.experts.plan,
                    self.up_proj.plan,
                ),
                session=session,
                workspace=workspace,
                defer_launch=default_defer,
            )
            bind_shared_expert_schedule(
                self, default_schedule, release_unused_owner=not autotune_overlap
            )
            if autotune_overlap:
                schedule_key = make_shared_expert_schedule_key(
                    hidden=HIDDEN_SIZE,
                    sh_intermediate=int(scratch.shared_mlp.intermediate.shape[-1]),
                    routed_signature={
                        "recipe": "hy4_flash",
                        "cls": "PreparedLatentMoE",
                        "mode": str(mode),
                        "num_experts": int(scratch.router_logits.shape[-1]),
                        "top_k": int(scratch.router.ids.shape[-1]),
                        "latent_dim": int(scratch.latent_in.shape[-1]),
                        "dense_mode": str(dense_mode),
                        "a4_prefill": bool(use_a4_prefill),
                        "a4_prefill_terms": a4_terms,
                        "has_num_valid_tokens": self._has_num_valid_tokens,
                        "apply_combine_norm": self.combine_norm is not None,
                        "experts_format": weight_format_signature(weights.experts),
                        "down_proj_format": weight_format_signature(weights.down_proj),
                        "up_proj_format": weight_format_signature(weights.up_proj),
                        "shared_gate_up_format": weight_format_signature(
                            getattr(weights.shared, "gate_up", None)
                        ),
                        "shared_down_format": weight_format_signature(
                            getattr(weights.shared, "down", None)
                        ),
                        "router_dtype": str(weights.router.dtype),
                    },
                    rows=self._tokens,
                    device=self._device,
                )
                register_shared_expert_schedule_target(
                    session,
                    key=schedule_key,
                    default_schedule=default_schedule,
                    make_trial=self._build_schedule_trial,
                    apply_schedule=self.apply_shared_expert_schedule,
                    plan_signature=self._schedule_plan_digest,
                )

        self.router_proj.functional(session=session)
        self.router.functional(session=session)
        self.down_proj.functional(session=session)
        self.experts.functional(session=session)
        if self.reduction is not None:
            self.reduction.functional(session=session)
        self.up_proj.functional(session=session)
        if self.combined_reduction is not None:
            self.combined_reduction.functional(session=session)
        if self._shared_encoded:
            self.shared_gate_up.functional(session=session)
            self.shared_down.functional(session=session)
        else:
            self.shared.functional(session=session)
            if self._overlap_owner is not None:
                self._overlap_owner.functional(session=session)
            elif self.concurrent_shared is not None:
                self.concurrent_shared.functional(session=session)

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        """Bind the selected shared-expert schedule before forward compilation."""
        bind_shared_expert_schedule(self, schedule)

    def _run_schedule(self, x: torch.Tensor, *, schedule: str, num_valid_tokens: torch.Tensor | None = None):
        launch_order = schedule_launch_order(schedule)
        if launch_order is None:
            overlap = None
        else:
            overlap = self._overlap_owner
            if overlap is None:
                raise ValueError(
                    f"cannot run overlapped shared-expert schedule {schedule!r} without an active overlap owner"
                )
        pending = None if overlap is None else overlap.start(x, launch_order=launch_order)
        router_logits = self.router_proj(x)
        route = (
            self.router(router_logits, num_valid_tokens=num_valid_tokens)
            if self._has_num_valid_tokens
            else self.router(router_logits)
        )
        latent = self.down_proj(x)
        routed_latent = self.experts(
            latent,
            route.ids,
            route.weights,
            router_logits=router_logits,
            selected_logits=route.selected_logits,
        )
        if self.reduction is not None:
            routed_latent = self.reduction(routed_latent)
        routed = self.up_proj(routed_latent)
        shared = (
            self.shared(x)
            if pending is None
            else overlap.finish(pending, routed, launch_order=launch_order)
        )
        if self.combined_reduction is not None:
            combined = self.combined_reduction(torch.add(routed, shared))
            return combined if self.combine_norm is None else self.combine_norm(combined)
        if self.combine_norm is None:
            return torch.add(routed, shared)
        return self.combine_norm(routed + shared)

    def _schedule_plans(self) -> tuple[tuple[str, object], ...]:
        return collect_shared_expert_schedule_plans(
            router_projection=self.router_proj,
            router_role="router",
            router=self.router,
            experts=self.experts,
            shared=self.shared,
            extra_projections=(("down_proj", self.down_proj), ("up_proj", self.up_proj)),
        )

    def _schedule_plan_digest(self) -> str:
        return child_plans_digest(self._schedule_plans())

    def _build_schedule_trial(self) -> SharedExpertScheduleTrial:
        return build_moe_schedule_trial(
            self,
            tokens=self._tokens,
            hidden=HIDDEN_SIZE,
            device=self._device,
            plans=self._schedule_plans(),
            has_num_valid_tokens=self._has_num_valid_tokens,
            live_arg_name="num_valid_tokens",
            signature_kind="prefill" if self._mode == "prefill" else "decode",
        )

    def __call__(self, x: torch.Tensor, *, num_valid_tokens: torch.Tensor | None = None):
        pending = None if self.concurrent_shared is None else self.concurrent_shared.start(x)
        router_logits = self.router_proj(x)
        route = (
            self.router(router_logits)
            if num_valid_tokens is None
            else self.router(router_logits, num_valid_tokens=num_valid_tokens)
        )
        if self._shared_encoded:
            bases = tuple(
                torch.empty(shape, dtype=dtype, device=x.device)
                for shape, dtype in self.down_proj.encoded_layout
            )
            latent = self.down_proj(x, encoded_bases=bases)
            shared_gu = self.shared_gate_up(x, encoded_bases=bases)
            shared_inter = torch.empty(self._shared_inter_shape, dtype=x.dtype, device=x.device)
            torch.ops.b12x.hyperconnection_swiglu(
                shared_gu, shared_inter, float("inf"), False, self.shared_act_plan.handle
            )
            shared = self.shared_down(shared_inter)
        else:
            latent = self.down_proj(x)
        routed_latent = self.experts(
            latent,
            route.ids,
            route.weights,
            router_logits=router_logits,
            selected_logits=route.selected_logits,
        )
        reduction = getattr(self, "reduction", None)
        combined_reduction = getattr(self, "combined_reduction", None)
        if reduction is not None:
            routed_latent = reduction(routed_latent)
        routed = self.up_proj(routed_latent)
        if not self._shared_encoded:
            shared = (
                self.shared(x)
                if self.concurrent_shared is None
                else self.concurrent_shared.finish(pending, routed)
            )
        if combined_reduction is not None:
            combined = combined_reduction(torch.add(routed, shared))
            if self.combine_norm is None:
                return combined, None
            return self.combine_norm(combined)
        if self.combine_norm is None:
            return routed, shared
        return self.combine_norm(routed + shared)
