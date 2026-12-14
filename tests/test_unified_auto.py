# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from evenmoe import (
    A2A_DEEPEP,
    A2A_MEGAMOE,
    ExpertDeploymentConfig,
    MoELoadBalancer,
    PlacementSnapshot,
    RoutingPipeline,
    RoutingPolicyConfig,
    RoutingRequest,
    RoutingStage,
    resolve_auto_policy,
)
from evenmoe.adapters.sglang import (
    configure_load_balancer_for_deployment,
    to_deployment_config,
    to_load_balancer_kwargs,
    to_placement_request,
    to_routing_request,
    to_sglang_routing_output,
)
from evenmoe.adapters.vllm import to_deployment_config as to_vllm_deployment_config

pytestmark = pytest.mark.unit


def _snapshot() -> PlacementSnapshot:
    return PlacementSnapshot(
        layer_id=0,
        num_logical_experts=2,
        num_physical_experts=4,
        ep_size=2,
        num_local_physical_experts=2,
        physical_to_logical_map=torch.tensor([0, 1, 0, 1]),
        logical_to_physical_candidates=torch.tensor([[0, 2], [1, 3]]),
        logical_to_physical_count=torch.tensor([2, 2]),
        default_physical_for_logical=torch.tensor([0, 1]),
    )


def _sglang_ctx(
    *,
    mlb_algorithm: str = "auto",
    eplb_algorithm: str = "auto",
    num_redundant: int = 2,
    a2a_backend: str = "deepep",
    tbo: bool = False,
):
    metadata = SimpleNamespace(
        ep_size=2,
        num_logical_experts=2,
        num_physical_experts=2 + num_redundant,
        num_local_physical_experts=(2 + num_redundant) // 2,
        physical_to_logical_map=torch.tensor([[0, 1, 0, 1][: 2 + num_redundant]]),
        logical_to_all_physical_map=torch.tensor([[[0, 2], [1, 3]]]),
        logical_to_all_physical_map_num_valid=torch.tensor([[2, 2]]),
        logical_to_rank_dispatch_physical_map=torch.tensor([[0, 1]]),
    )
    config = SimpleNamespace(
        moe=SimpleNamespace(
            moe_load_balancer_algorithm=mlb_algorithm,
            eplb_algorithm=eplb_algorithm,
            ep_num_redundant_experts=num_redundant,
            ep_join_mode=None,
            moe_a2a_backend=a2a_backend,
            enable_two_batch_overlap=tbo,
            enable_single_batch_overlap=False,
        )
    )
    return SimpleNamespace(
        config_bag=lambda name: config,
        parallel=SimpleNamespace(
            moe_ep_rank=0,
            nnodes=1,
            moe_ep_group=Mock(),
            ep_size=2,
            elastic_ep_initial_size=None,
            ep_join_rank_offset=0,
            tp_size=2,
        ),
        resources=SimpleNamespace(
            mlb_model_info={"num_logical_experts": 2, "num_groups": 1},
            expert_location_metadata=metadata,
            moe_load_balancer=None,
        ),
    )


def test_auto_pipeline_parses_with_safe_capabilities_before_deployment():
    pipeline = RoutingPipeline.from_value("AUTO")

    assert pipeline.is_auto is True
    assert pipeline.name == "auto"
    assert pipeline.placement_policy is None
    assert pipeline.default_placement_policy == "adaptive"
    assert pipeline.capabilities.requires_post_topk_routing is True
    assert pipeline.capabilities.requires_rank_dispatch_map is True
    assert pipeline.capabilities.prefers_shared_expert_routing is True
    assert pipeline.capabilities.routes_shared_expert is False
    assert pipeline.capabilities.supported_a2a_backends is None
    assert pipeline.capabilities.supports_concurrent_microbatches is True
    assert pipeline.capabilities.graph_stability == "stable"
    assert pipeline.is_applicable(ExpertDeploymentConfig(routes_shared_expert=False)) is None
    assert pipeline.is_applicable(ExpertDeploymentConfig(routes_shared_expert=True)) is None


@pytest.mark.parametrize(
    "expr",
    [
        "auto+waterfill",
        "auto+lplb",
        "fake+auto",
        "dynamic+auto",
        [RoutingPolicyConfig("auto", enabled_stages=frozenset({"prefill"}))],
        [RoutingPolicyConfig("auto", metadata={"x": 1})],
    ],
)
def test_auto_cannot_be_composed_with_other_policies_or_options(expr):
    with pytest.raises(ValueError, match="auto"):
        RoutingPipeline.from_value(expr)


@pytest.mark.parametrize(
    ("deployment", "expected_l1", "expected_l2"),
    [
        (
            ExpertDeploymentConfig(
                num_redundant_experts=32,
                ep_size=8,
                routes_shared_expert=True,
                a2a_backend=A2A_DEEPEP,
                supports_committed_placement=True,
            ),
            "adaptive",
            "local_waterfill+waterfill",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=32,
                ep_size=8,
                routes_shared_expert=True,
                a2a_backend=A2A_MEGAMOE,
                supports_committed_placement=True,
            ),
            "adaptive",
            "local_waterfill+waterfill",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=32,
                ep_size=8,
                routes_shared_expert=False,
                a2a_backend=A2A_DEEPEP,
                supports_committed_placement=True,
            ),
            "adaptive",
            "local_waterfill",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=0,
                ep_size=8,
                routes_shared_expert=True,
                a2a_backend=A2A_DEEPEP,
                supports_committed_placement=True,
            ),
            "adaptive",
            "static+waterfill",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=0,
                ep_size=8,
                routes_shared_expert=False,
                a2a_backend=A2A_DEEPEP,
                supports_committed_placement=True,
            ),
            "adaptive",
            "static",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=32,
                ep_size=8,
                routes_shared_expert=True,
                a2a_backend="deepep_v2",
                supports_committed_placement=True,
            ),
            "adaptive",
            "local_waterfill",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=32,
                ep_size=8,
                routes_shared_expert=True,
                a2a_backend=A2A_DEEPEP,
                supports_committed_placement=False,
            ),
            "auto",
            "local_waterfill+waterfill",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=32,
                ep_size=16,
                routes_shared_expert=True,
                a2a_backend=A2A_MEGAMOE,
                supports_committed_placement=True,
            ),
            "adaptive",
            "dynamic+waterfill",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=32,
                ep_size=None,
                routes_shared_expert=False,
                a2a_backend=A2A_MEGAMOE,
                supports_committed_placement=True,
            ),
            "adaptive",
            "dynamic",
        ),
        (
            ExpertDeploymentConfig(
                num_redundant_experts=32,
                ep_size=1,
                routes_shared_expert=False,
                a2a_backend=A2A_MEGAMOE,
                supports_committed_placement=True,
            ),
            "adaptive",
            "dynamic",
        ),
        (None, "adaptive", "dynamic"),
    ],
)
def test_resolve_auto_policy_matrix(deployment, expected_l1, expected_l2):
    selection = resolve_auto_policy(deployment)

    assert selection.placement_policy == expected_l1
    assert selection.routing_pipeline.name == expected_l2
    assert selection.routing_pipeline.is_auto is False
    assert set(selection.reasons) == {"l1", "l2_physical", "l2_shared"}


def _stub_waterfill_select(monkeypatch):
    def fake_select(*, topk_ids, source_rank, **kwargs):
        del kwargs
        return torch.full(
            (topk_ids.shape[0],),
            source_rank,
            dtype=torch.int64,
            device=topk_ids.device,
        )

    monkeypatch.setattr("evenmoe.policies.l2.waterfill.waterfill_select", fake_select)


def test_balancer_from_algorithm_auto_one_shot_and_end_to_end_routing(monkeypatch):
    _stub_waterfill_select(monkeypatch)
    deployment = ExpertDeploymentConfig(
        num_redundant_experts=2,
        routes_shared_expert=True,
        a2a_backend=A2A_DEEPEP,
    )
    mlb = MoELoadBalancer.from_algorithm(
        "auto",
        ep_size=2,
        source_rank=0,
        experts_per_rank=2,
        deployment=deployment,
    )

    assert mlb.is_auto is True
    assert mlb.placement_policy == "adaptive"
    assert mlb.placement_uses_committed() is True
    assert mlb.placement_refresh_mode() == "periodic"
    assert mlb.routing_pipeline.name == "local_waterfill+waterfill"
    assert mlb.auto_selection is not None

    decision = mlb.route_tokens(
        RoutingRequest(
            layer_id=0,
            logical_topk_ids=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
            topk_weights=torch.tensor([[0.6, 0.4], [0.5, 0.5]]),
            placement=_snapshot(),
            stage=RoutingStage.PREFILL,
        )
    )
    assert decision.shared_expert_rank is not None
    assert decision.shared_expert_rank.shape == (2,)
    assert decision.metadata["executed_policies"] == ("local_waterfill", "waterfill")


def test_balancer_two_phase_configure_for_deployment_enables_waterfill(monkeypatch):
    _stub_waterfill_select(monkeypatch)
    mlb = MoELoadBalancer.from_algorithm(
        "auto",
        ep_size=2,
        source_rank=0,
        experts_per_rank=2,
    )
    assert mlb.is_auto is True
    assert mlb.placement_policy == "adaptive"
    assert mlb.routing_pipeline.name == "auto"

    selection = mlb.configure_for_deployment(
        ExpertDeploymentConfig(
            num_redundant_experts=2,
            routes_shared_expert=True,
            a2a_backend=A2A_DEEPEP,
        )
    )
    assert selection is not None
    assert mlb.routing_pipeline.name == "local_waterfill+waterfill"
    assert mlb.routing_capabilities.routes_shared_expert is True

    decision = mlb.route_tokens(
        RoutingRequest(
            layer_id=0,
            logical_topk_ids=torch.tensor([[0, 1]], dtype=torch.int64),
            topk_weights=torch.tensor([[0.7, 0.3]]),
            placement=_snapshot(),
        )
    )
    assert decision.shared_expert_rank is not None


def test_balancer_auto_respects_explicit_l1_override():
    mlb = MoELoadBalancer.from_algorithm(
        "auto",
        ep_size=2,
        source_rank=0,
        experts_per_rank=2,
        placement_policy="deepseek",
    )
    assert mlb.placement_policy == "deepseek"
    mlb.configure_for_deployment(
        ExpertDeploymentConfig(
            num_redundant_experts=2,
            routes_shared_expert=True,
            a2a_backend=A2A_DEEPEP,
        )
    )
    assert mlb.placement_policy == "deepseek"
    assert mlb.routing_pipeline.name == "local_waterfill+waterfill"


def test_configure_for_deployment_validates_explicit_pipelines():
    mlb = MoELoadBalancer.from_algorithm(
        "waterfill",
        ep_size=2,
        source_rank=0,
        experts_per_rank=2,
    )
    assert mlb.is_auto is False
    assert (
        mlb.configure_for_deployment(ExpertDeploymentConfig(routes_shared_expert=True))
        is None
    )
    with pytest.raises(ValueError, match="shared expert"):
        mlb.configure_for_deployment(ExpertDeploymentConfig(routes_shared_expert=False))


def test_placement_refresh_mode_distinguishes_periodic_and_per_layer():
    mlb = MoELoadBalancer()
    assert mlb.placement_refresh_mode("adaptive") == "periodic"
    assert mlb.placement_refresh_mode("auto") == "periodic"
    assert mlb.placement_refresh_mode("deepseek") == "periodic"
    assert mlb.placement_refresh_mode("ultraep") == "per_layer"


def test_sglang_adapter_unified_auto_shared_expert_and_non_shared_models(monkeypatch):
    _stub_waterfill_select(monkeypatch)
    # Shared-expert model (DeepSeek / GLM / Kimi) on DeepEP
    ctx = _sglang_ctx(mlb_algorithm="auto", eplb_algorithm="auto", num_redundant=2)
    mlb = MoELoadBalancer.from_algorithm(**to_load_balancer_kwargs(ctx))
    ctx.resources.moe_load_balancer = mlb

    resolved = configure_load_balancer_for_deployment(mlb, ctx, routes_shared_expert=True)
    assert resolved.name == "local_waterfill+waterfill"
    assert mlb.placement_policy == "adaptive"
    assert mlb.placement_refresh_mode() == "periodic"

    req = to_placement_request(torch.ones((1, 2)), context=ctx)
    assert req.policy.name == "adaptive"
    assert req.current is not None

    routing_req = to_routing_request(
        context=ctx,
        layer_id=0,
        logical_topk_ids=torch.tensor([[0, 1]], dtype=torch.int64),
        topk_weights=torch.tensor([[0.6, 0.4]]),
        stage="prefill",
    )
    output = to_sglang_routing_output(mlb.route_tokens(routing_req), context=ctx)
    # Routed top-2 + fused shared expert column = 3
    assert output.topk_ids.shape == (1, 3)

    # Non-shared-expert model (Qwen) on DeepEP: silently omits waterfill, keeps adaptive L1
    qwen_ctx = _sglang_ctx(mlb_algorithm="auto", eplb_algorithm="auto", num_redundant=2)
    qwen_mlb = MoELoadBalancer.from_algorithm(**to_load_balancer_kwargs(qwen_ctx))
    qwen_ctx.resources.moe_load_balancer = qwen_mlb
    qwen_resolved = configure_load_balancer_for_deployment(
        qwen_mlb, qwen_ctx, routes_shared_expert=False
    )
    assert qwen_resolved.name == "local_waterfill"
    assert qwen_mlb.placement_policy == "adaptive"

    # Unsupported backend (deepep_v2): omits waterfill even if routes_shared_expert=True
    v2_ctx = _sglang_ctx(
        mlb_algorithm="auto",
        eplb_algorithm="auto",
        num_redundant=2,
        a2a_backend="deepep_v2",
    )
    dep = to_deployment_config(v2_ctx, routes_shared_expert=True)
    assert dep.a2a_backend == "deepep_v2"
    assert resolve_auto_policy(dep).routing_pipeline.name == "local_waterfill"


def test_sglang_adapter_unified_auto_preserves_explicit_eplb_override():
    ctx = _sglang_ctx(mlb_algorithm="auto", eplb_algorithm="deepseek", num_redundant=2)
    mlb = MoELoadBalancer.from_algorithm(**to_load_balancer_kwargs(ctx))
    ctx.resources.moe_load_balancer = mlb
    configure_load_balancer_for_deployment(mlb, ctx, routes_shared_expert=True)
    assert mlb.placement_policy == "deepseek"
    assert mlb.routing_pipeline.name == "local_waterfill+waterfill"
    req = to_placement_request(torch.ones((1, 2)), context=ctx)
    assert req.policy.name == "deepseek"


def test_vllm_adapter_to_deployment_config_selects_standard_eplb_and_waterfill():
    deployment = to_vllm_deployment_config(
        num_redundant_experts=32,
        routes_shared_expert=True,
        ep_size=8,
        num_logical_experts=256,
        all2all_backend="deepep_high_throughput",
    )
    selection = resolve_auto_policy(deployment)
    assert selection.placement_policy == "auto"
    assert selection.routing_pipeline.name == "local_waterfill+waterfill"


def test_standard_ep_a2a_none_auto_resolution_and_rank_invariant_local_waterfill():
    # Standard EP (AllGather + ReduceScatter, a2a_backend="none"):
    # - with redundancy: auto resolves to adaptive + local_waterfill (no shared-expert waterfill)
    # - without redundancy: auto resolves to rank-invariant dynamic, never rank-dependent static
    with_red = resolve_auto_policy(
        ExpertDeploymentConfig(
            num_redundant_experts=32,
            ep_size=8,
            routes_shared_expert=True,
            a2a_backend="none",
            supports_committed_placement=True,
        )
    )
    assert with_red.placement_policy == "adaptive"
    assert with_red.routing_pipeline.name == "local_waterfill"

    no_red = resolve_auto_policy(
        ExpertDeploymentConfig(
            num_redundant_experts=0,
            ep_size=8,
            routes_shared_expert=False,
            a2a_backend="none",
            supports_committed_placement=True,
        )
    )
    assert no_red.placement_policy == "adaptive"
    assert no_red.routing_pipeline.name == "dynamic"

    # SGLang adapter preserves a2a_backend="none" in to_load_balancer_kwargs
    ctx = _sglang_ctx(
        mlb_algorithm="auto",
        eplb_algorithm="auto",
        num_redundant=2,
        a2a_backend="none",
    )
    kwargs = to_load_balancer_kwargs(ctx)
    assert kwargs["a2a_backend"] == "none"

    # Generic LocalWaterfillL2Router path is bit-for-bit rank-invariant under a2a_backend="none"
    snap = PlacementSnapshot(
        layer_id=0,
        num_logical_experts=4,
        num_physical_experts=8,
        ep_size=4,
        num_local_physical_experts=2,
        physical_to_logical_map=torch.tensor([0, 1, 0, 2, 1, 3, 0, 2]),
        logical_to_physical_candidates=torch.tensor(
            [[0, 2, 6], [1, 4, -1], [3, 7, -1], [5, -1, -1]]
        ),
        logical_to_physical_count=torch.tensor([3, 2, 2, 1]),
        default_physical_for_logical=torch.tensor([0, 1, 3, 5]),
    )
    batch = torch.tensor([[0, 1], [0, 2], [1, 2], [0, 3]] * 32, dtype=torch.int64)
    weights = torch.full((batch.shape[0], 2), 0.5)
    outputs = []
    for rank in (0, 1, 2, 3):
        mlb = MoELoadBalancer.from_algorithm(
            "local_waterfill",
            ep_size=4,
            source_rank=rank,
            experts_per_rank=2,
            a2a_backend="none",
        )
        router = mlb._routing_policies["local_waterfill"]
        assert router.source_rank == -1
        assert router.rank_seed == 0
        assert router.local_affinity == 0.0
        decision = mlb.route_tokens(
            RoutingRequest(
                layer_id=0,
                logical_topk_ids=batch,
                topk_weights=weights,
                placement=snap,
                stage=RoutingStage.PREFILL,
            )
        )
        outputs.append(decision.routed_physical_topk_ids)
    for rank in (1, 2, 3):
        assert torch.equal(outputs[0], outputs[rank])
