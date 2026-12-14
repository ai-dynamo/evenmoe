# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from evenmoe.adapters.sglang import placement as placement_adapter
from evenmoe.core.policy import (
    A2A_DEEPEP,
    A2A_MEGAMOE,
    ExpertDeploymentConfig,
    RoutingCapabilities,
)
from evenmoe.core.types import (
    PlacementSnapshot,
    RoutingDecision,
    RoutingPolicyConfig,
    RoutingRequest,
    RoutingStage,
    TensorLike,
)

if TYPE_CHECKING:
    import torch
    from sglang.srt.runtime_context import RuntimeContext


# SGLang --moe-a2a-backend -> EvenMoE backend name.
_SGLANG_A2A_BACKENDS = {"deepep": A2A_DEEPEP, "megamoe": A2A_MEGAMOE}


def a2a_backend_from_sglang(name: str | None) -> str | None:
    """Map SGLang's ``--moe-a2a-backend`` onto EvenMoE's name, or None if it has none."""

    if name is None:
        return None
    return _SGLANG_A2A_BACKENDS.get(name)


def resolve_sglang_a2a_backend(capabilities: RoutingCapabilities, requested: str) -> str:
    """The ``--moe-a2a-backend`` value SGLang should run the pipeline with.

    Keeps ``requested`` when the pipeline supports it; otherwise falls back to
    the first supported backend SGLang has, in the pipeline's preference order.
    """

    if capabilities.supports_a2a_backend(a2a_backend_from_sglang(requested)):
        return requested
    for name in capabilities.supported_a2a_backends or ():
        for sglang_name, evenmoe_name in _SGLANG_A2A_BACKENDS.items():
            if evenmoe_name == name:
                return sglang_name
    raise ValueError(
        f"SGLang has no A2A backend the pipeline supports: {capabilities.supported_a2a_backends}."
    )


class _SGLangCollectives:
    def __init__(self, context: RuntimeContext):
        self.context = context

    @property
    def rank(self) -> int:
        return self.context.parallel.moe_ep_group.rank_in_group

    @property
    def world_size(self) -> int:
        return self.context.parallel.moe_ep_group.world_size

    @property
    def device_group(self):
        return self.context.parallel.moe_ep_group.device_group

    def all_reduce_sum(self, payload):
        return self.context.parallel.moe_ep_group.all_reduce(payload)

    def all_gather(self, payload):
        group = self.context.parallel.moe_ep_group
        output = payload.new_empty(group.world_size * payload.numel())
        group.all_gather_into_tensor(output, payload)
        return output


def _deployment_a2a_backend(raw_a2a: str | None) -> str | None:
    """Resolve SGLang's ``moe_a2a_backend`` while preserving unrecognized names."""

    if raw_a2a is None:
        return None
    mapped = a2a_backend_from_sglang(raw_a2a)
    # Preserve unrecognized backend names (for example ``"none"`` or
    # ``"deepep_v2"``) so policies and auto know the backend is not DeepEP/MegaMoE.
    return mapped if mapped is not None else raw_a2a


def to_deployment_config(
    context: RuntimeContext, *, routes_shared_expert: bool
) -> ExpertDeploymentConfig:
    """What SGLang knows about the deployment, for ``is_applicable`` and ``auto``.

    ``routes_shared_expert`` is SGLang's shared-expert fusion decision, which
    the context does not hold. Placement metadata is carried: this adapter
    threads ``PlacementPlan.metadata`` into the committed snapshot. The EP size,
    expert count, and A2A backend let policies validate preconditions and let
    unified ``auto`` choose concrete L1 and L2 policies.
    """

    moe = context.config_bag("exec").moe
    model_info = context.resources.mlb_model_info
    a2a_backend = _deployment_a2a_backend(getattr(moe, "moe_a2a_backend", None))
    concurrent = bool(
        getattr(moe, "enable_two_batch_overlap", False)
        or getattr(moe, "enable_single_batch_overlap", False)
    )
    return ExpertDeploymentConfig(
        num_redundant_experts=moe.ep_num_redundant_experts,
        routes_shared_expert=routes_shared_expert,
        carries_placement_metadata=True,
        ep_size=context.parallel.ep_size,
        num_logical_experts=(
            None if model_info is None else int(model_info["num_logical_experts"])
        ),
        a2a_backend=a2a_backend,
        supports_committed_placement=True,
        supports_concurrent_microbatches=concurrent,
    )


def configure_load_balancer_for_deployment(
    mlb,
    context: RuntimeContext,
    *,
    routes_shared_expert: bool,
):
    """Resolve unified ``auto`` (or validate an explicit pipeline) at model load."""

    deployment = to_deployment_config(
        context, routes_shared_expert=routes_shared_expert
    )
    mlb.configure_for_deployment(deployment)
    return mlb.routing_pipeline


def to_load_balancer_kwargs(context: RuntimeContext) -> dict:
    """Translate engine configuration to the generic EvenMoE constructor arguments.

    ``placement_policy`` is the L1 policy SGLang runs, the same one
    :func:`to_placement_request` names, so the balancer's default L1 matches it.
    For unified ``auto``, leaving ``--eplb-algorithm`` at its default
    (``"auto"``) hands L1 selection to ``auto`` (defaulting to ``adaptive``).
    """
    from evenmoe.core.routing_pipeline import RoutingPipeline

    layout = placement_adapter._expert_layout(context)
    moe = context.config_bag("exec").moe
    algorithm = moe.moe_load_balancer_algorithm
    pipeline = RoutingPipeline.from_value(algorithm)
    if pipeline.is_auto and moe.eplb_algorithm in (None, "auto"):
        placement_policy = None
    else:
        placement_policy = placement_adapter._placement_policy_name(context)
    return {
        "algorithm": algorithm,
        "placement_policy": placement_policy,
        "ep_size": layout["ep_size"],
        "source_rank": context.parallel.moe_ep_rank,
        "experts_per_rank": layout["num_local_physical_experts"],
        "collectives": _SGLangCollectives(context),
        "a2a_backend": _deployment_a2a_backend(getattr(moe, "moe_a2a_backend", None)),
    }


@dataclass(frozen=True)
class SGLangRoutingOutput:
    """Plain tensors that SGLang Glue writes into ``StandardTopKOutput``."""

    topk_weights: TensorLike
    topk_ids: TensorLike
    router_logits: TensorLike | None
    recorded_physical_topk_ids: TensorLike


def count_logical_experts(
    logical_topk_ids: TensorLike,
    num_logical_experts: int,
    dtype: torch.dtype | None = None,
) -> TensorLike:
    """Compatibility export for the EvenMoE-owned logical count helper."""

    from evenmoe.kernels.ops.counting import count_logical_experts as count

    return count(logical_topk_ids, num_logical_experts, dtype=dtype)


def to_routing_request(
    *,
    context: RuntimeContext | None = None,
    layer_id: int,
    logical_topk_ids: TensorLike,
    topk_weights: TensorLike,
    policies: Sequence[RoutingPolicyConfig | str] = (),
    placement: PlacementSnapshot | None = None,
    stage: RoutingStage | str | None = None,
    token_count: TensorLike | None = None,
    routed_scaling_factor: float = 1.0,
) -> RoutingRequest:
    """Translate TopK and placement, reading context when no snapshot is supplied."""

    if placement is None and context is not None:
        placement = placement_adapter.to_placement_snapshot(
            placement_adapter._placement(context), layer_id
        )
    normalized_stage = None if stage is None else RoutingStage.from_str(stage)
    return RoutingRequest(
        layer_id=layer_id,
        logical_topk_ids=logical_topk_ids,
        topk_weights=topk_weights,
        policies=tuple(policies),
        placement=placement,
        stage=normalized_stage,
        token_count=token_count,
        routed_scaling_factor=routed_scaling_factor,
    )


def to_sglang_routing_output(
    decision: RoutingDecision,
    *,
    context: RuntimeContext | None = None,
    router_logits: TensorLike | None = None,
    num_routed_experts: int | None = None,
    world_size: int | None = None,
    routed_scaling_factor: float = 1.0,
) -> SGLangRoutingOutput:
    """Translate an EvenMoE decision into the tensors consumed by SGLang Glue.

    The unexpanded physical IDs are returned separately for SGLang's recorder.
    If an L2 policy selected a shared rank, this function appends the shared
    expert and converts routed IDs into DeepEP's interleaved ID layout.
    Context supplies geometry unless explicit counts are provided.
    """

    physical_ids = decision.routed_physical_topk_ids
    weights = decision.topk_weights
    if decision.shared_expert_rank is None:
        return SGLangRoutingOutput(
            topk_weights=weights,
            topk_ids=physical_ids,
            router_logits=router_logits,
            recorded_physical_topk_ids=physical_ids,
        )

    if context is not None and (num_routed_experts is None or world_size is None):
        metadata = placement_adapter._placement(context)
        if num_routed_experts is None:
            num_routed_experts = metadata.num_physical_experts
        if world_size is None:
            world_size = metadata.ep_size
    if num_routed_experts is None or world_size is None:
        raise ValueError(
            "Shared-expert materialization requires num_routed_experts and world_size."
        )
    if num_routed_experts <= 0 or world_size <= 0:
        raise ValueError("num_routed_experts and world_size must be positive.")
    if num_routed_experts % world_size != 0:
        raise ValueError("num_routed_experts must be divisible by world_size.")

    import torch

    if not isinstance(physical_ids, torch.Tensor) or not isinstance(weights, torch.Tensor):
        raise TypeError("SGLang routing materialization requires torch.Tensor inputs.")
    chosen_rank = decision.shared_expert_rank
    if not isinstance(chosen_rank, torch.Tensor):
        chosen_rank = torch.as_tensor(chosen_rank, device=physical_ids.device)

    expanded_ids, expanded_weights = _materialize_shared_expert_output(
        physical_ids,
        weights,
        chosen_rank,
        num_routed_experts=num_routed_experts,
        world_size=world_size,
        routed_scaling_factor=routed_scaling_factor,
    )

    return SGLangRoutingOutput(
        topk_weights=expanded_weights,
        topk_ids=expanded_ids,
        # Router logits are indexed by logical routed expert and are not part
        # of DeepEP's physical TopK layout.  Expanding this [tokens, experts]
        # tensor was unnecessary and copied O(tokens * num_experts) data.
        router_logits=router_logits,
        recorded_physical_topk_ids=physical_ids,
    )


def _materialize_shared_expert_output(
    physical_ids: TensorLike,
    weights: TensorLike,
    chosen_rank: TensorLike,
    *,
    num_routed_experts: int,
    world_size: int,
    routed_scaling_factor: float,
) -> tuple[TensorLike, TensorLike]:
    """Translate a shared-rank decision into SGLang's DeepEP TopK layout."""

    import torch

    if physical_ids.ndim != 2 or weights.shape != physical_ids.shape:
        raise ValueError("physical_ids and weights must have the same 2-D shape.")
    if chosen_rank.shape != (physical_ids.shape[0],):
        raise ValueError("chosen_rank must have one entry per token.")

    old_experts_per_rank = num_routed_experts // world_size
    new_experts_per_rank = old_experts_per_rank + 1
    shared_weight = 1.0 / routed_scaling_factor if routed_scaling_factor != 0 else 1.0

    if not physical_ids.is_cuda:
        valid = physical_ids >= 0
        interleaved = torch.where(
            valid,
            physical_ids + physical_ids // old_experts_per_rank,
            physical_ids,
        )
        routed_weights = torch.where(valid, weights, torch.zeros_like(weights))
        has_valid = valid.any(dim=1)
        shared_ids = chosen_rank.to(physical_ids.dtype) * new_experts_per_rank
        shared_ids = shared_ids + old_experts_per_rank
        shared_ids = torch.where(
            has_valid & (chosen_rank >= 0),
            shared_ids,
            torch.full_like(shared_ids, -1),
        )
        shared_weights = torch.where(
            has_valid,
            torch.full_like(has_valid, shared_weight, dtype=weights.dtype),
            torch.zeros_like(has_valid, dtype=weights.dtype),
        )
        return (
            torch.cat((interleaved, shared_ids[:, None]), dim=1),
            torch.cat((routed_weights, shared_weights[:, None]), dim=1),
        )

    num_tokens, topk = physical_ids.shape
    expanded_ids = torch.empty(
        (num_tokens, topk + 1),
        dtype=physical_ids.dtype,
        device=physical_ids.device,
    )
    expanded_weights = torch.empty(
        (num_tokens, topk + 1),
        dtype=weights.dtype,
        device=weights.device,
    )
    if num_tokens == 0:
        return expanded_ids, expanded_weights

    from evenmoe.kernels.ops.shared_expert import (
        materialize_shared_expert_cuda,
    )

    materialize_shared_expert_cuda(
        physical_ids,
        weights,
        chosen_rank,
        expanded_ids,
        expanded_weights,
        old_experts_per_rank,
        new_experts_per_rank,
        shared_weight,
    )
    return expanded_ids, expanded_weights
