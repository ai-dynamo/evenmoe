# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified L1 + L2 ``auto`` policy resolution.

When a user selects ``auto``, EvenMoE owns both levels of load balancing:

- **L1 (expert placement):** chooses ``adaptive`` (per-layer drift and
  covariance-aware EPLB with a cost gate) when the runtime passes committed
  placements, otherwise falls back to standard ``auto`` EPLB.
- **L2 (routed physical replicas):** chooses ``dynamic`` when redundant
  experts exist (zero-collective, CUDA-graph- and overlap-safe uniform spread)
  and ``static`` when ``num_redundant_experts == 0``.
- **L2 (shared expert):** automatically attaches ``waterfill`` when the model
  and runtime can dispatch a fused shared expert on a supported A2A backend,
  and silently omits it otherwise (for example on models with no shared expert
  such as Qwen, or on backends that do not dispatch shared experts).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from evenmoe.core.policy import ExpertDeploymentConfig, PolicyRegistry
from evenmoe.core.types import RoutingPolicyConfig
from evenmoe.kernels.ops.local_waterfill import MAX_K as _LOCAL_WATERFILL_MAX_K

if TYPE_CHECKING:
    from evenmoe.core.routing_pipeline import RoutingPipeline

AUTO_ALGORITHM = "auto"


@dataclass(frozen=True)
class AutoPolicySelection:
    """Concrete L1 placement and L2 routing resolved by unified ``auto``."""

    placement_policy: str
    routing_pipeline: RoutingPipeline
    reasons: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", MappingProxyType(dict(self.reasons)))


def default_auto_placement_policy(registry: PolicyRegistry | None = None) -> str | None:
    """The default L1 placement policy unified ``auto`` targets."""

    if registry is None:
        from evenmoe.policies.registry import builtin_registry

        registry = builtin_registry()
    if "adaptive" in registry.placement_planners:
        return "adaptive"
    if "auto" in registry.placement_planners:
        return "auto"
    if registry.placement_planners:
        return next(iter(registry.placement_planners))
    return None


def resolve_auto_policy(
    deployment: ExpertDeploymentConfig | None = None,
    *,
    registry: PolicyRegistry | None = None,
) -> AutoPolicySelection:
    """Resolve unified ``auto`` into concrete L1 placement and L2 routing.

    ``deployment=None`` returns the safe deployment-agnostic default
    (``adaptive`` L1 + ``dynamic`` L2, without assuming shared-expert dispatch
    is available). Once a framework supplies ``ExpertDeploymentConfig`` at
    model load, calling this again attaches ``waterfill`` automatically when
    supported and switches zero-redundancy deployments to ``static``.
    """

    from evenmoe.core.routing_pipeline import RoutingPipeline

    if registry is None:
        from evenmoe.policies.registry import builtin_registry

        registry = builtin_registry()

    reasons: dict[str, str] = {}

    # 1. L1 placement policy.
    if (
        (deployment is None or deployment.supports_committed_placement)
        and "adaptive" in registry.placement_planners
    ):
        placement_policy = "adaptive"
        reasons["l1"] = "adaptive (per-layer drift and covariance-aware placement with cost gate)"
    elif "auto" in registry.placement_planners:
        placement_policy = "auto"
        reasons["l1"] = "auto EPLB (runtime does not supply committed placements)"
    elif registry.placement_planners:
        placement_policy = next(iter(registry.placement_planners))
        reasons["l1"] = f"{placement_policy} (only available placement planner)"
    else:
        raise ValueError("PolicyRegistry has no registered placement planners for 'auto'.")

    # 2. L2 physical replica router.
    if (
        deployment is not None
        and deployment.num_redundant_experts == 0
        and deployment.a2a_backend != "none"
        and "static" in registry.physical_routers
    ):
        physical_name = "static"
        reasons["l2_physical"] = "static (no redundant experts)"
    elif (
        deployment is not None
        and deployment.num_redundant_experts > 0
        and deployment.ep_size is not None
        and 1 < deployment.ep_size <= _LOCAL_WATERFILL_MAX_K
        and "local_waterfill" in registry.physical_routers
    ):
        physical_name = "local_waterfill"
        reasons["l2_physical"] = (
            "local_waterfill (zero-collective per-step waterfill on prefill, dynamic on decode)"
        )
    elif "dynamic" in registry.physical_routers:
        physical_name = "dynamic"
        reasons["l2_physical"] = (
            "dynamic (uniform replica routing, zero collectives)"
            if deployment is not None
            else "dynamic (safe default before deployment metadata is available)"
        )
    elif registry.default_physical_router is not None:
        physical_name = registry.default_physical_router
        reasons["l2_physical"] = f"{physical_name} (registry default physical router)"
    else:
        raise ValueError("PolicyRegistry has no registered physical routers for 'auto'.")

    # 3. L2 shared-expert router (Waterfill when applicable and supported).
    parts = [physical_name]
    waterfill_spec = registry.shared_expert_routers.get("waterfill")
    if deployment is None:
        reasons["l2_shared"] = "deferred (deployment shared-expert capability not yet known)"
    elif waterfill_spec is None:
        reasons["l2_shared"] = "disabled (waterfill policy is not registered)"
    else:
        resolved_wf = waterfill_spec.resolve(RoutingPolicyConfig(name=waterfill_spec.name))
        inapplicable_reason = resolved_wf.is_applicable(deployment)
        backend_ok = (
            deployment.a2a_backend is None
            or resolved_wf.supported_a2a_backends is None
            or deployment.a2a_backend in resolved_wf.supported_a2a_backends
        )
        concurrency_ok = (
            not deployment.supports_concurrent_microbatches
            or resolved_wf.supports_concurrent_microbatches
        )
        compatible_with_physical = physical_name not in resolved_wf.incompatible_with
        if inapplicable_reason is not None:
            reasons["l2_shared"] = f"disabled ({inapplicable_reason})"
        elif not backend_ok:
            reasons["l2_shared"] = (
                f"disabled (A2A backend {deployment.a2a_backend!r} does not support waterfill)"
            )
        elif not concurrency_ok:
            reasons["l2_shared"] = "disabled (concurrent microbatches incompatible with waterfill)"
        elif not compatible_with_physical:
            reasons["l2_shared"] = f"disabled (incompatible with {physical_name})"
        else:
            parts.append(resolved_wf.name)
            reasons["l2_shared"] = "waterfill (shared-expert load balancing enabled)"

    pipeline = RoutingPipeline.from_value("+".join(parts), registry=registry)
    return AutoPolicySelection(
        placement_policy=placement_policy,
        routing_pipeline=pipeline,
        reasons=reasons,
    )
