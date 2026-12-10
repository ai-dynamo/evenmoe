# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import replace

from evenmoe.core.auto import AutoPolicySelection, resolve_auto_policy
from evenmoe.core.l1 import _L1_DATA_VIEWS, _L1_REFRESH_MODES, PlacementPlanner
from evenmoe.core.l2 import (
    GlobalLogicalCountConsumer,
    RoutingCollectives,
    TokenRouter,
)
from evenmoe.core.policy import (
    ExpertDeploymentConfig,
    PolicyRegistry,
    RouterBuildContext,
    RoutingCapabilities,
    RoutingPolicySpec,
)
from evenmoe.core.routing_pipeline import RoutingPipeline
from evenmoe.core.types import (
    PlacementPlan,
    PlacementPolicyConfig,
    PlacementRequest,
    PlacementSnapshot,
    PlacementStats,
    PlacementTopology,
    RoutingDecision,
    RoutingPhase,
    RoutingPolicyConfig,
    RoutingRequest,
    TensorLike,
)

logger = logging.getLogger(__name__)

RankLoadCounter = Callable[[object, PlacementSnapshot | None, RoutingPolicyConfig], object]


class MoELoadBalancer:
    """Framework-neutral entry point for L1 placement and L2 routing.

    ``placement_policy`` and ``routing_pipeline`` are defaults selected once
    at construction. A non-disabled ``PlacementRequest.policy`` or a non-empty
    ``RoutingRequest.policies`` overrides the corresponding default for one
    call.
    """

    def __init__(
        self,
        *,
        placement_planners: Mapping[str, PlacementPlanner] | None = None,
        routing_policies: Mapping[str, TokenRouter] | None = None,
        rank_load_counter: RankLoadCounter | None = None,
        placement_policy: PlacementPolicyConfig | str | None = None,
        routing_pipeline: RoutingPipeline | str | None = None,
        collectives: RoutingCollectives | None = None,
        registry: PolicyRegistry | None = None,
    ) -> None:
        if registry is None:
            from evenmoe.policies.registry import builtin_registry

            registry = builtin_registry()
        self._registry = registry
        if placement_planners is None:
            placement_planners = {
                name: build() for name, build in registry.placement_planners.items()
            }
        if rank_load_counter is None:
            rank_load_counter = _count_routed_per_rank
        self._placement_planners = dict(placement_planners)
        self._routing_policies = dict(routing_policies or {})
        self._rank_load_counter = rank_load_counter
        self._routing_pipeline = RoutingPipeline.from_value(
            routing_pipeline, registry=registry
        )
        configured_placement = PlacementPolicyConfig.from_value(
            PlacementPolicyConfig.DISABLED
            if placement_policy is None
            else placement_policy
        )
        self._explicit_placement_policy = not configured_placement.is_disabled
        required_placement = self._routing_pipeline.placement_policy
        if configured_placement.is_disabled and required_placement is not None:
            configured_placement = PlacementPolicyConfig(name=required_placement)
        elif (
            required_placement is not None
            and configured_placement.name != required_placement
        ):
            raise ValueError(
                f"Routing pipeline {self._routing_pipeline.name!r} requires placement "
                f"policy {required_placement!r}, not {configured_placement.name!r}."
            )
        elif (
            configured_placement.is_disabled
            and self._routing_pipeline.default_placement_policy is not None
        ):
            configured_placement = PlacementPolicyConfig(
                name=self._routing_pipeline.default_placement_policy
            )
        # TODO: Apply the same compatibility check to request-time overrides:
        # PlacementRequest.policy against the configured L2 pipeline, and
        # RoutingRequest.policies against the configured L1 policy.
        self._configured_placement_policy = configured_placement
        self._collectives = collectives
        self._is_auto = self._routing_pipeline.is_auto
        self._auto_selection: AutoPolicySelection | None = None
        self._router_build_context: RouterBuildContext | None = None

    @classmethod
    def from_algorithm(
        cls,
        algorithm: RoutingPipeline | str,
        *,
        ep_size: int,
        source_rank: int,
        experts_per_rank: int,
        collectives: RoutingCollectives | None = None,
        registry: PolicyRegistry | None = None,
        placement_policy: PlacementPolicyConfig | str | None = None,
        deployment: ExpertDeploymentConfig | None = None,
        **options: object,
    ) -> MoELoadBalancer:
        """Build the routers one algorithm expression selects.

        Each selected policy constructs its own router through
        ``RoutingPolicySpec.build_router``; ``options`` is handed to every
        builder for policy-specific injections (for example ``lplb_kernels``).

        ``placement_policy`` sets the default L1 policy at construction, for a
        framework that selects it separately from the routing algorithm
        (vLLM's ``VLLM_EVENMOE_L1_ALGORITHM``, SGLang's ``eplb_algorithm``). A
        per-call ``placement_policy`` argument or ``PlacementRequest.policy``
        still overrides it for one call, and the constructor's L1/L2
        compatibility check applies to it. It is not part of ``options``.

        When ``algorithm`` is unified ``"auto"``, passing ``deployment``
        resolves both L1 placement and L2 routing (including ``waterfill`` on
        shared-expert models) immediately; omitting it defers resolution until
        :meth:`configure_for_deployment` is called at model load.
        """

        if registry is None:
            from evenmoe.policies.registry import builtin_registry

            registry = builtin_registry()

        parsed = RoutingPipeline.from_value(algorithm, registry=registry)
        was_auto = parsed.is_auto
        selection: AutoPolicySelection | None = None
        effective_placement = placement_policy
        explicit_placement = (
            placement_policy is not None
            and not PlacementPolicyConfig.from_value(placement_policy).is_disabled
        )
        if was_auto and deployment is not None:
            if deployment.ep_size is None:
                deployment = replace(deployment, ep_size=ep_size)
            selection = resolve_auto_policy(deployment, registry=registry)
            pipeline = selection.routing_pipeline
            if not explicit_placement:
                effective_placement = selection.placement_policy
        else:
            pipeline = parsed

        context_options = dict(options)
        if collectives is not None:
            context_options.setdefault("ep_collectives", collectives)
        if deployment is not None and deployment.a2a_backend is not None:
            context_options.setdefault("a2a_backend", deployment.a2a_backend)
        context = RouterBuildContext(
            ep_size=ep_size,
            source_rank=source_rank,
            experts_per_rank=experts_per_rank,
            options=context_options,
        )
        routers = _build_routers_for_pipeline(pipeline, context)
        balancer = cls(
            routing_policies=routers,
            routing_pipeline=pipeline,
            placement_policy=effective_placement,
            collectives=collectives,
            registry=registry,
        )
        balancer._is_auto = was_auto
        balancer._auto_selection = selection
        balancer._explicit_placement_policy = explicit_placement
        balancer._router_build_context = context
        return balancer

    @property
    def is_auto(self) -> bool:
        """Whether this balancer was configured in unified L1+L2 ``auto`` mode."""

        return self._is_auto

    @property
    def auto_selection(self) -> AutoPolicySelection | None:
        """The resolved L1+L2 selection when unified ``auto`` has resolved."""

        return self._auto_selection

    def configure_for_deployment(
        self, deployment: ExpertDeploymentConfig
    ) -> AutoPolicySelection | None:
        """Resolve unified ``auto`` for a concrete deployment, or validate an explicit pipeline.

        Frameworks whose load balancer is created before the model layout is
        known (for example SGLang, which builds the balancer before resolving
        shared-expert fusion) call this once model facts are available.

        - In unified ``auto`` mode, this resolves both L1 placement and L2
          routing (including ``waterfill`` when supported), builds the active
          routers, and returns the :class:`AutoPolicySelection`.
        - For an explicit pipeline, this validates applicability via
          :meth:`RoutingPipeline.is_applicable` and returns ``None``.
        """

        if not self._is_auto:
            reason = self._routing_pipeline.is_applicable(deployment)
            if reason is not None:
                raise ValueError(reason)
            return None

        if deployment.ep_size is None and self._router_build_context is not None:
            deployment = replace(deployment, ep_size=self._router_build_context.ep_size)
        selection = resolve_auto_policy(deployment, registry=self._registry)
        pipeline = selection.routing_pipeline
        if self._router_build_context is not None:
            build_ctx = self._router_build_context
            build_opts = dict(build_ctx.options)
            changed = False
            if self._collectives is not None and "ep_collectives" not in build_opts:
                build_opts["ep_collectives"] = self._collectives
                changed = True
            if deployment.a2a_backend is not None and "a2a_backend" not in build_opts:
                build_opts["a2a_backend"] = deployment.a2a_backend
                changed = True
            if changed:
                build_ctx = replace(build_ctx, options=build_opts)
            routers = _build_routers_for_pipeline(pipeline, build_ctx)
        else:
            missing = [
                step.spec.name
                for step in pipeline.steps
                if step.spec.name not in self._routing_policies
            ]
            if missing:
                raise ValueError(
                    f"Cannot configure 'auto' for deployment: missing router(s) {missing} "
                    "and balancer was not constructed via MoELoadBalancer.from_algorithm."
                )
            routers = {
                step.spec.name: self._routing_policies[step.spec.name]
                for step in pipeline.steps
            }
        self._routing_pipeline = pipeline
        self._routing_policies = routers
        if not self._explicit_placement_policy:
            self._configured_placement_policy = PlacementPolicyConfig(
                name=selection.placement_policy
            )
        self._auto_selection = selection
        logger.info(
            "EvenMoE auto resolved: L1=%s, L2=%s (%s)",
            self.placement_policy,
            pipeline.name,
            "; ".join(f"{k}: {v}" for k, v in selection.reasons.items()),
        )
        return selection

    @property
    def routing_pipeline(self) -> RoutingPipeline:
        return self._routing_pipeline

    @property
    def routing_capabilities(self) -> RoutingCapabilities:
        return self._routing_pipeline.capabilities

    @property
    def placement_policy(self) -> str | None:
        """Return the configured default L1 policy, if any."""

        if self._configured_placement_policy.is_disabled:
            return None
        return self._configured_placement_policy.name

    def _policy_spec(self, config: RoutingPolicyConfig) -> RoutingPolicySpec | None:
        """The declaration for one executing L2 policy, if it has one.

        The configured pipeline already resolved its specs; request-time
        overrides fall back to the registry. A router registered under a name
        with no declaration (test doubles, out-of-tree experiments) gets
        ``None`` and the default data views.
        """

        spec = self._routing_pipeline.spec_for(config.name)
        if spec is not None:
            return spec
        spec = self._registry.lookup(config.name)
        return None if spec is None else spec.resolve(config)

    def on_placement_committed(self, placement: PlacementSnapshot) -> None:
        """Notify active policies that a framework placement was committed.

        No placement version or snapshot cache is maintained by the
        orchestrator. Policies that derive execution state consume the
        framework's current snapshot at this explicit lifecycle event.
        """

        policy_names = (
            tuple(policy.name for policy in self._routing_pipeline.post_topk_policies)
            if self._routing_pipeline.post_topk_policies
            else tuple(self._routing_policies)
        )
        for policy_name in policy_names:
            router = self._routing_policies[policy_name]
            prepare = getattr(router, "prepare_layer", None)
            if prepare is not None:
                prepare(placement)

    def prepare_routing_layer(
        self,
        policy_name: str,
        placement: PlacementSnapshot,
    ) -> None:
        """Prepare one router's per-layer state for a freshly staged placement.

        A single-policy form of on_placement_committed: a framework driving
        exactly one policy through the route_prepared_tokens fast path needs
        that policy's prepare_layer called before the fast path is, but has
        no reason to also notify every other registered policy the way
        on_placement_committed does for a framework driving the full
        route_tokens pipeline.
        """

        try:
            router = self._routing_policies[policy_name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown routing policy {policy_name!r}; registered policies are "
                f"{sorted(self._routing_policies)}."
            ) from exc
        prepare = getattr(router, "prepare_layer", None)
        if prepare is not None:
            prepare(placement)

    def route_prepared_tokens(
        self,
        policy_name: str,
        layer_id: int,
        logical_topk_ids: TensorLike,
    ) -> TensorLike:
        """Run one prepared physical router without rebuilding an L2 request."""

        try:
            router = self._routing_policies[policy_name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown routing policy {policy_name!r}; registered policies are "
                f"{sorted(self._routing_policies)}."
            ) from exc
        route_prepared = getattr(router, "route_prepared_tokens", None)
        if route_prepared is None:
            raise ValueError(
                f"Routing policy {policy_name!r} has no prepared-token fast path."
            )
        return route_prepared(layer_id, logical_topk_ids)

    def plan_placement(self, request: PlacementRequest) -> PlacementPlan:
        """Run the selected L1 policy and return an uncommitted candidate."""

        policy = self._request_placement_policy(request)
        planner = self._placement_planner(policy.name)
        return planner.plan(replace(request, policy=policy))

    def plan_layer_placement(self, request: PlacementRequest, local_count: object) -> PlacementPlan:
        """Re-plan one layer from this rank's logical counts for it.

        ``request`` describes the layer's topology and policy; its ``stats``
        are replaced. ``local_count`` is this rank's ``[num_logical_experts]``
        count for the layer. The counts are combined over the EP group with
        :meth:`aggregate_logical_count`, in the view the request's policy (or
        the configured one) declares, and the layer is planned with
        :meth:`plan_placement`. The returned plan has a leading layer
        dimension of 1.

        Every EP rank must call it together: it runs one collective through
        the injected :class:`RoutingCollectives`. The framework decides when,
        moves the weights and commits the placement. It takes counts rather
        than TopK ids because a framework may already hold them: vLLM
        accumulates per-layer counts inside its CUDA graph.
        """

        import torch

        if not isinstance(local_count, torch.Tensor) or local_count.dim() != 1:
            raise ValueError("local_count must be a 1-D [num_logical_experts] tensor.")
        topology = request.topology
        if local_count.numel() > topology.num_physical_experts:
            raise ValueError(
                "local_count has more logical experts than the topology has physical slots."
            )
        policy = self._request_placement_policy(request)
        logical_count = self.aggregate_logical_count(
            local_count[None, :],
            ep_size=topology.num_physical_experts // topology.num_local_physical_experts,
            placement_policy=policy.name,
        )
        return self.plan_placement(
            replace(request, policy=policy, stats=PlacementStats(logical_count=logical_count))
        )

    def _request_placement_policy(self, request: PlacementRequest) -> PlacementPolicyConfig:
        """The request's L1 policy, or the configured one when it names none."""

        policy = PlacementPolicyConfig.from_value(request.policy)
        if policy.is_disabled:
            policy = self._configured_placement_policy
        if policy.is_disabled:
            raise ValueError(
                "Placement policy is disabled. The framework must skip the "
                "plan_placement call when it decides not to rebalance."
            )
        return policy

    def plan_initial_placement(
        self,
        topology: PlacementTopology,
        *,
        num_logical_experts: int,
        num_layers: int,
        placement_policy: str | None = None,
    ) -> PlacementPlan | None:
        """An L1 policy's placement before any statistics exist.

        ``placement_policy`` defaults to the configured one, as in
        :meth:`placement_logical_count`, so a framework that
        selects its L1 policy separately from the routing pipeline (vLLM) can
        ask for the policy it will run. None when no placement policy is
        configured or the policy has no layout of its own; the framework then
        keeps its default initial placement. The returned plan is uncommitted,
        exactly like :meth:`plan_placement`'s.
        """

        if placement_policy is None:
            if self._configured_placement_policy.is_disabled:
                return None
            placement_policy = self._configured_placement_policy.name
        initial_plan = getattr(self._placement_planner(placement_policy), "initial_plan", None)
        if initial_plan is None:
            return None
        return initial_plan(
            topology, num_logical_experts=num_logical_experts, num_layers=num_layers
        )

    def placement_logical_count(self, placement_policy: str | None = None) -> str:
        """The ``logical_count`` data view an L1 policy solves from.

        ``"per_source_rank"``: the framework keeps the rank dimension while it
        aggregates recorded statistics and passes
        ``[ep_size, layers, logical_experts]``. ``"global"``: it may sum over
        ranks. ``placement_policy`` defaults to the configured one, so a
        framework that selects its L1 policy separately from the routing
        pipeline (vLLM) can ask about the policy it will run. ``"global"``
        when no placement policy is configured.
        """

        if placement_policy is None:
            if self._configured_placement_policy.is_disabled:
                return "global"
            placement_policy = self._configured_placement_policy.name
        planner = self._placement_planner(placement_policy)
        view = getattr(planner, "logical_count", "global")
        if view not in _L1_DATA_VIEWS:
            raise ValueError(
                f"Placement policy {placement_policy!r} declares logical_count={view!r}; "
                f"an L1 policy may declare one of {_L1_DATA_VIEWS}."
            )
        return view

    def placement_uses_committed(self, placement_policy: str | None = None) -> bool:
        """Whether an L1 policy reads the framework's committed placement.

        A policy that declares ``uses_committed_placement = True`` reads
        ``PlacementRequest.current``, so the framework passes the placement it
        has committed. ``placement_policy`` defaults to the configured one, as
        in :meth:`placement_logical_count`. False when no placement policy is
        configured.
        """

        if placement_policy is None:
            if self._configured_placement_policy.is_disabled:
                return False
            placement_policy = self._configured_placement_policy.name
        planner = self._placement_planner(placement_policy)
        return bool(getattr(planner, "uses_committed_placement", False))

    def placement_refresh_mode(self, placement_policy: str | None = None) -> str:
        """Whether an L1 policy refreshes periodically or per layer inside forward.

        ``"periodic"`` (the default): whole-model rebalances driven by the
        framework's periodic EPLB scheduler (``eplb``, ``adaptive``).
        ``"per_layer"``: one layer at a time inside forward (``ultraep``).
        """

        if placement_policy is None:
            if self._configured_placement_policy.is_disabled:
                return "periodic"
            placement_policy = self._configured_placement_policy.name
        planner = self._placement_planner(placement_policy)
        mode = getattr(planner, "refresh_mode", "periodic")
        if mode not in _L1_REFRESH_MODES:
            raise ValueError(
                f"Placement policy {placement_policy!r} declares refresh_mode={mode!r}; "
                f"an L1 policy may declare one of {_L1_REFRESH_MODES}."
            )
        return mode

    def aggregate_logical_count(
        self,
        local_count: object,
        *,
        ep_size: int,
        placement_policy: str | None = None,
    ) -> object:
        """Combine this rank's ``[layers, logical_experts]`` counts over the EP group.

        Returns ``PlacementStats.logical_count`` for ``placement_policy`` (the
        configured one by default): ``[ep_size, layers, logical_experts]`` with
        one row per source rank when :meth:`placement_logical_count` is
        ``"per_source_rank"``, otherwise the ``[1, layers, logical_experts]``
        EP-wide sum. Runs one collective
        through the injected :class:`RoutingCollectives`, so every EP rank
        must call it together: its ``all_gather`` for per-source-rank counts
        when it has one, otherwise an AllReduce. The payload is 1-D: a
        framework all-reduce may pick its kernel by shape and treat a 2-D
        tensor as activations.
        """

        import torch

        if not isinstance(local_count, torch.Tensor) or local_count.dim() != 2:
            raise ValueError("local_count must be a [layers, logical_experts] tensor.")
        if self.placement_logical_count(placement_policy) == "global":
            reduced = self._all_reduce_sum(local_count.reshape(-1), ep_size)
            if not isinstance(reduced, torch.Tensor):
                raise TypeError("Logical-count AllReduce must return a torch.Tensor.")
            return reduced.view(1, *local_count.shape)
        collectives = self._collectives
        all_gather = getattr(collectives, "all_gather", None)
        if collectives is not None and all_gather is not None:
            if collectives.world_size != ep_size:
                raise ValueError("RoutingCollectives.world_size does not match the EP size.")
            gathered = all_gather(local_count.reshape(-1).contiguous())
            if not isinstance(gathered, torch.Tensor):
                raise TypeError("Logical-count AllGather must return a torch.Tensor.")
            if gathered.numel() != ep_size * local_count.numel():
                raise ValueError("Logical-count AllGather must return every EP rank's counts.")
            return gathered.view(ep_size, *local_count.shape)
        rank = 0 if ep_size == 1 and self._collectives is None else self._collective_rank()
        if not 0 <= rank < ep_size:
            raise ValueError("Collective rank is outside the EP group.")
        payload = local_count.new_zeros(ep_size * local_count.numel())
        payload.view(ep_size, -1)[rank] = local_count.reshape(-1)
        reduced = self._all_reduce_sum(payload, ep_size)
        if not isinstance(reduced, torch.Tensor):
            raise TypeError("Logical-count AllReduce must return a torch.Tensor.")
        return reduced.view(ep_size, *local_count.shape)

    def _placement_planner(self, name: str) -> PlacementPlanner:
        try:
            return self._placement_planners[name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown placement policy {name!r}; registered "
                f"policies are {sorted(self._placement_planners)}."
            ) from exc

    def transform_topk_inputs(
        self,
        router_logits: TensorLike,
        correction_bias: TensorLike | None = None,
    ) -> tuple[TensorLike, TensorLike | None]:
        """Run the configured pipeline's optional transform before TopK.

        Production physical-routing policies normally leave these inputs
        untouched. This hook keeps experimental stimuli such as ``fake`` in
        EvenMoE without moving framework-owned TopK selection into EvenMoE.
        """

        transform = self._routing_pipeline.input_transform
        if transform is None:
            return router_logits, correction_bias
        return transform.apply(router_logits, correction_bias)

    def route_tokens(self, request: RoutingRequest) -> RoutingDecision:
        """Run physical routing and shared-expert policies in order."""

        current_physical = request.routed_physical_topk_ids
        current_weights = request.topk_weights
        shared_expert_rank = None
        ran_physical_policy = False
        ran_shared_policy = False
        physical_decision_metadata: Mapping[str, object] = {}
        executed: list[str] = []
        skipped: list[str] = []

        policy_values = request.policies or self._routing_pipeline.post_topk_policies
        for policy_value in policy_values:
            policy_config = RoutingPolicyConfig.from_value(policy_value)
            if not policy_config.should_run_for_stage(request.stage):
                skipped.append(policy_config.name)
                continue
            try:
                router = self._routing_policies[policy_config.name]
            except KeyError as exc:
                raise ValueError(
                    f"Unknown routing policy {policy_config.name!r}; registered "
                    f"policies are {sorted(self._routing_policies)}."
                ) from exc

            if router.phase is RoutingPhase.PHYSICAL_ROUTING:
                if ran_physical_policy or ran_shared_policy:
                    raise ValueError(
                        "A physical-routing policy must be the first and only "
                        "physical-routing policy in the L2 pipeline."
                    )
                policy_request = replace(
                    request,
                    topk_weights=current_weights,
                    routed_physical_topk_ids=None,
                    routed_rank_load=None,
                    active_rank_token_count=None,
                    global_logical_count=self._resolve_global_logical_count(
                        router, request, policy_config
                    ),
                )
                decision = router.route_tokens(policy_request, policy_config)
                current_physical = decision.routed_physical_topk_ids
                current_weights = decision.topk_weights
                physical_decision_metadata = decision.metadata
                ran_physical_policy = True
            elif router.phase is RoutingPhase.SHARED_EXPERT:
                if ran_shared_policy:
                    raise ValueError(
                        "Only one shared-expert policy is supported in one L2 pipeline."
                    )
                if current_physical is None:
                    current_physical = _default_physical_routing(request)

                # The shared-expert policy levels this rank's own contribution,
                # so it reads this rank's realised routed load.
                routed_rank_load = self._rank_load_counter(
                    current_physical,
                    request.placement,
                    policy_config,
                )

                spec = self._policy_spec(policy_config)
                if spec is not None and spec.rank_load == "global":
                    routed_rank_load, active_rank_token_count = self._global_rank_load(
                        routed_rank_load, request
                    )
                else:
                    active_rank_token_count = None

                policy_request = replace(
                    request,
                    topk_weights=current_weights,
                    routed_physical_topk_ids=current_physical,
                    routed_rank_load=routed_rank_load,
                    active_rank_token_count=active_rank_token_count,
                )
                decision = router.route_tokens(policy_request, policy_config)
                current_physical = decision.routed_physical_topk_ids
                current_weights = decision.topk_weights
                shared_expert_rank = decision.shared_expert_rank
                ran_shared_policy = True
            else:
                raise ValueError(
                    f"Unsupported routing phase {router.phase!r} for policy {policy_config.name!r}."
                )
            executed.append(policy_config.name)

        if current_physical is None:
            current_physical = _default_physical_routing(request)

        return RoutingDecision(
            routed_physical_topk_ids=current_physical,
            topk_weights=current_weights,
            shared_expert_rank=shared_expert_rank,
            # The executing policy's own metadata is part of its decision, not
            # scratch space: LPLB's ``lp_probability`` and ``planned_rank_load``
            # live there and nothing else carries them, so dropping this would
            # silently make every policy-level diagnostic disappear. The
            # pipeline's own keys are written last so a policy cannot shadow
            # them.
            metadata={
                **physical_decision_metadata,
                "executed_policies": tuple(executed),
                "skipped_policies": tuple(skipped),
            },
        )

    def _resolve_global_logical_count(
        self,
        router: TokenRouter,
        request: RoutingRequest,
        policy: RoutingPolicyConfig,
    ) -> object:
        """Gather the EP-wide per-logical token count, but only if it is used.

        Two things have to hold before paying for it. The router has to consume
        the count at all -- asked through ``GlobalLogicalCountConsumer`` rather
        than by policy name -- and it has to consume it *for this placement*.
        LPLB's LP is degenerate on a layer where no logical expert is
        replicated; it answers ``False`` there and returns identity dispatch, so
        counting would buy an EP collective per layer per forward whose result
        is discarded.

        Whether the count is the EP-wide sum or this rank's own histogram is
        the policy's declaration (``RoutingPolicySpec.logical_count``), not an
        orchestrator decision.

        A framework that already holds the count passes it in and none of this
        runs: vLLM accumulates per-layer counts inside its CUDA graph and
        all-reduces once per step for every layer at once, because a collective
        cannot be captured.
        """
        if request.global_logical_count is not None:
            return request.global_logical_count
        if not isinstance(router, GlobalLogicalCountConsumer):
            return None
        if not router.needs_global_logical_count(request):
            return None
        spec = self._policy_spec(policy)
        use_local_count = spec is not None and spec.logical_count == "local"
        return self._logical_count(request, use_local_count=use_local_count)

    def _logical_count(
        self, request: RoutingRequest, *, use_local_count: bool = False
    ) -> object:
        if request.placement is None:
            raise ValueError("Logical-count routing requires a committed placement.")
        from evenmoe.kernels.ops.counting import count_logical_experts

        local_count = count_logical_experts(
            request.logical_topk_ids,
            request.placement.num_logical_experts,
        )
        # A policy declaring the local view approximates the global
        # distribution with this rank's own float32 histogram, without scaling
        # by the EP size.
        if use_local_count:
            return local_count
        return self._all_reduce_sum(local_count, request.placement.ep_size)

    def _global_rank_load(
        self,
        local_routed_rank_load: object,
        request: RoutingRequest,
    ) -> tuple[object, object]:
        """AllReduce per-rank load and per-rank active token count in one collective."""

        if request.placement is None:
            raise ValueError("Global rank-load routing requires a committed placement.")

        import torch

        if not isinstance(local_routed_rank_load, torch.Tensor):
            raise TypeError("Global rank load must be a torch.Tensor.")
        world_size = request.placement.ep_size
        rank = 0 if world_size == 1 and self._collectives is None else self._collective_rank()
        if not 0 <= rank < world_size:
            raise ValueError("Routing collective rank is outside the placement EP group.")

        payload = torch.zeros(
            world_size * 2,
            dtype=torch.int64,
            device=local_routed_rank_load.device,
        )
        payload[:world_size].copy_(local_routed_rank_load.to(torch.int64))
        local_token_count = request.token_count
        token_slot = payload[world_size + rank]
        if local_token_count is None:
            token_slot.fill_(request.logical_topk_ids.shape[0])
        elif isinstance(local_token_count, torch.Tensor):
            token_slot.copy_(local_token_count.reshape(-1)[0].to(torch.int64))
        else:
            token_slot.fill_(int(local_token_count))

        reduced = self._all_reduce_sum(payload, world_size)
        if not isinstance(reduced, torch.Tensor):
            raise TypeError("Global rank-load AllReduce must return a torch.Tensor.")
        return reduced[:world_size], reduced[world_size:]

    def _all_reduce_sum(self, payload: object, expected_world_size: int) -> object:
        if expected_world_size == 1 and self._collectives is None:
            return payload
        if self._collectives is None:
            raise RuntimeError(
                "This EvenMoE call needs an EP AllReduce, but no RoutingCollectives "
                "adapter was provided."
            )
        if self._collectives.world_size != expected_world_size:
            raise ValueError(
                "RoutingCollectives.world_size does not match the EP size."
            )
        return self._collectives.all_reduce_sum(payload)

    def _collective_rank(self) -> int:
        if self._collectives is None:
            raise RuntimeError("RoutingCollectives is required for this routing pipeline.")
        return self._collectives.rank


def _build_routers_for_pipeline(
    pipeline: RoutingPipeline,
    context: RouterBuildContext,
) -> dict[str, TokenRouter]:
    routers: dict[str, TokenRouter] = {}
    for step in pipeline.steps:
        if step.spec.build_router is None:
            raise ValueError(
                f"Routing policy {step.spec.name!r} does not declare build_router; "
                "construct MoELoadBalancer with an explicit routing_policies mapping."
            )
        routers[step.spec.name] = step.spec.build_router(context)
    return routers


def _count_routed_per_rank(
    physical_topk_ids: object,
    placement: PlacementSnapshot | None,
    policy: RoutingPolicyConfig,
) -> object:
    """Resolve routing metadata for the default rank-load counter."""

    import torch

    from evenmoe.kernels.ops.counting import count_routed_per_rank

    if not isinstance(physical_topk_ids, torch.Tensor):
        raise TypeError("Rank-load counting requires torch.Tensor physical_topk_ids.")

    rank_map = None
    if placement is not None:
        world_size = placement.ep_size
        experts_per_rank = placement.num_local_physical_experts
        if placement.physical_to_rank_map is not None:
            rank_map = placement.physical_to_rank_map
            if not isinstance(rank_map, torch.Tensor):
                rank_map = torch.as_tensor(rank_map, device=physical_topk_ids.device)
    else:
        try:
            world_size = int(policy.metadata["world_size"])
            experts_per_rank = int(policy.metadata["experts_per_rank"])
        except KeyError as exc:
            raise ValueError(
                "Rank-load counting without PlacementSnapshot requires "
                "policy.metadata['world_size'] and ['experts_per_rank']."
            ) from exc

    return count_routed_per_rank(
        physical_topk_ids,
        world_size=world_size,
        experts_per_rank=experts_per_rank,
        physical_to_rank_map=rank_map,
    )


def _default_physical_routing(request: RoutingRequest) -> object:
    snapshot = request.placement
    if snapshot is None:
        raise ValueError(
            "RoutingRequest requires either routed_physical_topk_ids or a "
            "committed PlacementSnapshot."
        )
    if snapshot.default_physical_for_logical is None:
        if snapshot.num_logical_experts == snapshot.num_physical_experts:
            return request.logical_topk_ids
        raise ValueError(
            "PlacementSnapshot.default_physical_for_logical is required when "
            "no physical-routing policy runs and logical/physical counts differ."
        )

    import torch

    logical_ids = request.logical_topk_ids
    if not isinstance(logical_ids, torch.Tensor):
        raise TypeError("Default physical routing requires torch.Tensor logical_topk_ids.")
    mapping = snapshot.default_physical_for_logical
    if not isinstance(mapping, torch.Tensor):
        mapping = torch.as_tensor(mapping, device=logical_ids.device)
    valid = logical_ids >= 0
    safe_ids = logical_ids.clamp(min=0).to(torch.int64)
    physical = mapping[safe_ids]
    return torch.where(valid, physical.to(logical_ids.dtype), logical_ids)
