# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse, order, and validate one L2 policy selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from evenmoe.core.auto import (
    AUTO_ALGORITHM,
    default_auto_placement_policy,
    resolve_auto_policy,
)
from evenmoe.core.policy import (
    ExpertDeploymentConfig,
    InputTransformSpec,
    PolicyRegistry,
    RoutingCapabilities,
    RoutingPolicySpec,
)
from evenmoe.core.types import RoutingPhase, RoutingPolicyConfig

_PHASE_ORDER = {RoutingPhase.PHYSICAL_ROUTING: 0, RoutingPhase.SHARED_EXPERT: 1}


@dataclass(frozen=True)
class _RoutingStep:
    """One selected policy: its resolved declaration and its configuration."""

    spec: RoutingPolicySpec
    config: RoutingPolicyConfig
    implicit: bool = False


@dataclass(frozen=True)
class RoutingPipeline:
    """The selected L2 policies in execution order."""

    steps: tuple[_RoutingStep, ...] = ()
    input_transform: InputTransformSpec | None = None
    is_auto: bool = False
    default_placement: str | None = None
    capabilities: RoutingCapabilities = field(init=False)

    def __post_init__(self) -> None:
        steps = tuple(sorted(self.steps, key=lambda step: _PHASE_ORDER[step.spec.phase]))
        phases = [step.spec.phase for step in steps]
        if len(phases) != len(set(phases)):
            raise ValueError(
                "At most one physical-routing policy and one shared-expert policy are supported."
            )

        names = {step.spec.name for step in steps}
        for step in steps:
            conflicts = step.spec.incompatible_with & names
            if conflicts:
                raise ValueError(
                    f"{step.spec.name} cannot be combined with {sorted(conflicts)}."
                )
        required_l1 = {step.spec.required_placement for step in steps} - {None}
        if len(required_l1) > 1:
            raise ValueError("Routing policies require incompatible L1 placement policies.")

        object.__setattr__(self, "steps", steps)
        capabilities = _merge_capabilities(steps)
        if self.is_auto:
            capabilities = replace(
                capabilities,
                requires_post_topk_routing=True,
                requires_rank_dispatch_map=True,
                prefers_shared_expert_routing=True,
                dispatch_fixed_by_placement=False,
            )
        object.__setattr__(self, "capabilities", capabilities)

    @property
    def name(self) -> str:
        if self.is_auto:
            return AUTO_ALGORITHM
        parts = [self.input_transform.name] if self.input_transform else []
        parts += [
            step.spec.name
            for step in self.steps
            if self.input_transform is None or not step.implicit
        ]
        return "+".join(parts) or "disabled"

    @property
    def policies(self) -> tuple[str, ...]:
        return tuple(step.spec.name for step in self.steps)

    @property
    def post_topk_policies(self) -> tuple[RoutingPolicyConfig, ...]:
        """The selected policy configs in execution order.

        TODO: Orchestrator.route_tokens iterates these configs and then looks
        the resolved spec back up through ``spec_for``. Make it iterate
        ``steps`` directly (each step already pairs spec and config) and build
        a request-level override with ``from_value(request.policies)``; then
        this property, ``spec_for``, and ``Orchestrator._policy_spec`` go away.
        The one open question is routers registered under a name with no
        declaration (see the ``"custom"`` router in tests/test_orchestrator.py):
        ``from_value`` rejects unknown names, so that path must either be
        dropped or given a synthesised spec.
        """

        return tuple(step.config for step in self.steps)

    def spec_for(self, name: str) -> RoutingPolicySpec | None:
        """The resolved declaration of one selected policy, if it is selected.

        Transitional; see the TODO on ``post_topk_policies``.
        """

        return next((step.spec for step in self.steps if step.spec.name == name), None)

    @property
    def placement_policy(self) -> str | None:
        return next(
            (
                step.spec.required_placement
                for step in self.steps
                if step.spec.required_placement is not None
            ),
            None,
        )

    @property
    def default_placement_policy(self) -> str | None:
        """L1 policy required by a coupled pipeline, or recommended by ``auto``."""

        return self.placement_policy or self.default_placement

    def resolve_for_deployment(
        self,
        deployment: ExpertDeploymentConfig,
        *,
        registry: PolicyRegistry | None = None,
    ) -> RoutingPipeline:
        """Resolve an ``auto`` pipeline for a concrete deployment; no-op otherwise."""

        if not self.is_auto:
            return self
        return resolve_auto_policy(deployment, registry=registry).routing_pipeline

    def is_applicable(self, deployment: ExpertDeploymentConfig) -> str | None:
        if self.is_auto:
            return self.resolve_for_deployment(deployment).is_applicable(deployment)
        for step in self.steps:
            reason = step.spec.is_applicable(deployment)
            if reason is not None:
                return reason
        return None

    @classmethod
    def default_replica_routing(
        cls, *, registry: PolicyRegistry | None = None
    ) -> RoutingPipeline:
        if registry is None:
            from evenmoe.policies.registry import builtin_registry

            registry = builtin_registry()
        if registry.default_physical_router is None:
            raise ValueError("The policy registry has no default physical router.")
        return cls.from_value(registry.default_physical_router, registry=registry)

    @classmethod
    def from_value(
        cls,
        value: RoutingPipeline | str | Sequence[RoutingPolicyConfig | str] | None,
        *,
        registry: PolicyRegistry | None = None,
        deployment: ExpertDeploymentConfig | None = None,
    ) -> RoutingPipeline:
        if isinstance(value, cls):
            if value.is_auto and deployment is not None:
                return value.resolve_for_deployment(deployment, registry=registry)
            return value
        if registry is None:
            from evenmoe.policies.registry import builtin_registry

            registry = builtin_registry()
        # None is the only "no routing" selection; a string must name a policy.
        if value is None:
            return cls()

        if isinstance(value, str):
            raw = tuple(part.strip().lower() for part in value.split("+"))
            if any(not part for part in raw):
                raise ValueError(f"Invalid routing algorithm expression {value!r}.")
            configs = tuple(RoutingPolicyConfig(name=part) for part in raw)
        elif isinstance(value, (tuple, list)):
            configs = tuple(RoutingPolicyConfig.from_value(item) for item in value)
        else:
            raise TypeError(
                "Routing configuration must be a string, a sequence of policy configs, "
                f"or a RoutingPipeline; got {type(value).__name__}."
            )

        if any(config.name.strip().lower() == AUTO_ALGORITHM for config in configs):
            if len(configs) > 1 or any(
                config.enabled_stages is not None or config.metadata for config in configs
            ):
                raise ValueError(
                    "Routing algorithm 'auto' selects the full L1+L2 pipeline "
                    "automatically and cannot be combined with other policies or options."
                )
            if deployment is not None:
                return resolve_auto_policy(deployment, registry=registry).routing_pipeline
            default_name = (
                "dynamic"
                if "dynamic" in registry.physical_routers
                else registry.default_physical_router
            )
            if default_name is None or default_name not in registry.physical_routers:
                raise ValueError("The policy registry has no physical router for 'auto'.")
            default_spec = registry.physical_routers[default_name]
            default_config = RoutingPolicyConfig(name=default_spec.name)
            return cls(
                steps=(_RoutingStep(default_spec.resolve(default_config), default_config, implicit=True),),
                is_auto=True,
                default_placement=default_auto_placement_policy(registry),
            )

        transform: InputTransformSpec | None = None
        steps: list[_RoutingStep] = []
        selected: set[str] = set()
        for config in configs:
            name = config.name.strip().lower()
            if name in registry.input_transforms:
                if transform is not None:
                    raise ValueError("At most one input transform is supported.")
                if config.enabled_stages is not None or config.metadata:
                    raise ValueError("Input transforms do not accept stage gates or metadata.")
                transform = registry.input_transforms[name]
                continue

            spec = registry.lookup(name)
            if spec is None:
                raise ValueError(
                    f"Unknown routing algorithm {name!r}; supported algorithms are "
                    f"{list(registry.names)}."
                )
            if spec.name in selected:
                raise ValueError(f"Routing algorithm {spec.name!r} is selected twice.")
            selected.add(spec.name)
            if config.name != spec.name:
                config = replace(config, name=spec.name)
            steps.append(_RoutingStep(spec.resolve(config), config))

        if steps or transform:
            has_physical = any(
                step.spec.phase is RoutingPhase.PHYSICAL_ROUTING for step in steps
            )
            if not has_physical:
                default_name = (
                    transform.physical_routing
                    if transform is not None
                    else registry.default_physical_router
                )
                if default_name is None:
                    raise ValueError("The policy registry has no default physical router.")
                default = registry.physical_routers.get(default_name)
                if default is None:
                    raise ValueError(
                        f"Default physical router {default_name!r} is not registered."
                    )
                config = RoutingPolicyConfig(name=default.name)
                steps.append(_RoutingStep(default.resolve(config), config, implicit=True))

        return cls(steps=tuple(steps), input_transform=transform)


def _merge_capabilities(steps: Sequence[_RoutingStep]) -> RoutingCapabilities:
    specs = [step.spec for step in steps]
    supported_backends: tuple[str, ...] | None = None
    for spec in specs:
        if spec.supported_a2a_backends is None:
            continue
        if supported_backends is None:
            supported_backends = spec.supported_a2a_backends
        else:
            supported_backends = tuple(
                backend for backend in supported_backends if backend in spec.supported_a2a_backends
            )
        if not supported_backends:
            raise ValueError("Routing policies have no common supported A2A backend.")
    return RoutingCapabilities(
        requires_post_topk_routing=bool(steps),
        requires_placement_state=any(spec.requires_placement_state for spec in specs),
        requires_rank_dispatch_map=any(spec.requires_rank_dispatch_map for spec in specs),
        routes_shared_expert=any(
            step.spec.phase is RoutingPhase.SHARED_EXPERT for step in steps
        ),
        supported_a2a_backends=supported_backends,
        # An input transform only perturbs the pre-TopK stimulus; it does not
        # make the logical->physical answer depend on the batch, so ``fake+static``
        # stays a deterministic, placement-fixed dispatch.
        dispatch_fixed_by_placement=bool(steps)
        and all(spec.dispatch_fixed_by_placement for spec in specs),
        consumes_global_logical_count=any(spec.logical_count == "global" for spec in specs),
        supports_concurrent_microbatches=all(
            spec.supports_concurrent_microbatches for spec in specs
        ),
        graph_stability=(
            "realloc_on_placement_change"
            if any(spec.graph_stability == "realloc_on_placement_change" for spec in specs)
            else "stable"
        ),
    )
