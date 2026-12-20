# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from evenmoe import MoELoadBalancer, PlacementRequest, PlacementStats, PlacementTopology
from evenmoe.adapters.sglang import to_placement_request, to_sglang_maps

pytestmark = pytest.mark.unit


def _request(counts, physical=4, nodes=1, active=None):
    return PlacementRequest(
        stats=PlacementStats(logical_count=counts),
        topology=PlacementTopology(physical, physical // 2, None, nodes, active),
        policy="static_cov",
    )


def test_coactivation_changes_placement_with_identical_marginals():
    # Every expert has the same mean and variance. The hot pairs differ by layer.
    counts = torch.tensor([[[8, 8, 0, 0], [8, 0, 8, 0]], [[0, 0, 8, 8], [0, 8, 0, 8]]] * 2)
    plan = MoELoadBalancer().plan_placement(_request(counts))
    placement = plan.physical_to_logical_map
    assert plan.metadata["covariance_layers"].tolist() == [False, True]
    assert plan.metadata["validation_gain"].tolist() == [0.0, 1.0]
    assert placement.tolist() == [[0, 2, 1, 3], [0, 3, 1, 2]]
    assert plan.logical_to_physical_count.tolist() == [[1] * 4] * 2
    assert torch.equal(plan.logical_to_all_physical_map.squeeze(-1), placement.argsort(1))
    loads = counts.gather(2, placement.expand_as(counts)).reshape(4, 2, 2, 2).sum(-1)
    assert (loads == 8).all()


@pytest.mark.parametrize("delta, use_cov", [(1, False), (2, False), (3, True)])
def test_improvement_must_exceed_absolute_margin(delta, use_cov):
    high, low = 1000 + delta, 1000 - delta
    counts = torch.tensor([[[high, low, high, low]], [[low, high, low, high]]] * 2)
    plan = MoELoadBalancer().plan_placement(_request(counts))
    assert plan.metadata["validation_gain"].item() == pytest.approx(delta / 1000)
    assert plan.metadata["covariance_layers"].item() is use_cov


def test_changing_hot_pairs_fall_back_to_eplb_and_calls_are_independent():
    mlb = MoELoadBalancer(placement_policy="static_cov")
    counts = torch.tensor([[[8, 8, 0, 0]], [[0, 0, 8, 8]], [[8, 0, 8, 0]], [[0, 8, 0, 8]]])
    original = counts.clone()
    request = PlacementRequest(
        stats=PlacementStats(logical_count=counts),
        topology=PlacementTopology(4, 2, None, 1),
    )
    plan = mlb.plan_placement(request)
    assert not plan.metadata["covariance_layers"].any()
    assert plan.physical_to_logical_map.tolist() == [[0, 2, 1, 3]]
    idle = mlb.plan_placement(_request(torch.zeros_like(counts)))
    assert idle.metadata["validation_gain"].tolist() == [0.0]
    assert torch.equal(
        mlb.plan_placement(request).physical_to_logical_map, plan.physical_to_logical_map
    )
    assert torch.equal(counts, original)


def test_raw_window_sizes_affect_layer_selection_and_replica_counts():
    # The second layer has the same proportions as the first, but the
    # second window of each fold contains ten times as many assignments.
    counts = torch.tensor([[[6, 0, 1, 3], [6, 0, 1, 3]], [[0, 6, 1, 3], [0, 60, 10, 30]]] * 2)
    plan = MoELoadBalancer().plan_placement(_request(counts, physical=6))
    assert plan.metadata["covariance_layers"].tolist() == [True, False]
    assert plan.metadata["validation_gain"].tolist() == pytest.approx([0.1, -0.1])
    assert plan.logical_to_physical_count.tolist() == [[2, 2, 1, 1], [1, 2, 1, 2]]
    for layer, mapping in enumerate(plan.logical_to_all_physical_map):
        for expert, slots in enumerate(mapping):
            match = plan.physical_to_logical_map[layer] == expert
            assert torch.equal(slots[slots >= 0], match.nonzero().flatten())


def test_sglang_replica_maps_round_trip_and_spread_replicas():
    request = to_placement_request(
        torch.tensor([[[6, 0, 1, 3]], [[0, 6, 1, 3]]] * 2 + [[[0, 0, 0, 0]]]),
        num_physical_experts=6,
        num_local_physical_experts=3,
        num_groups=1,
        num_nodes=1,
        active_ranks=torch.tensor([True, True]),
        algorithm="static_cov",
    )
    plan = MoELoadBalancer().plan_placement(request)
    assert plan.metadata["validation_gain"].item() == pytest.approx(0.1)
    maps = to_sglang_maps(plan)
    placement = maps.physical_to_logical_map[0]
    assert placement.device.type == "cpu"
    assert placement.dtype == torch.int64
    assert maps.logical_to_physical_count.tolist() == [[2, 2, 1, 1]]
    for expert, n in enumerate(maps.logical_to_physical_count[0].tolist()):
        slots = maps.logical_to_all_physical_map[0, expert]
        assert torch.equal(slots[:n], (placement == expert).nonzero().flatten())
        assert (slots[n:] == -1).all()
        assert (slots[:n] // 3).unique().numel() == n


@pytest.mark.parametrize(
    "counts, error",
    [
        (None, "logical_count"),
        (torch.ones(2, 4), "at least two samples"),
        (torch.ones(1, 2, 4), "at least two samples"),
        (torch.empty(2, 0, 4), "at least two samples"),
        (torch.ones(2, 1, 5), "one physical slot"),
        (torch.full((2, 1, 4), -1), "nonnegative"),
        (torch.full((2, 1, 4), float("nan")), "finite"),
        (torch.full((2, 1, 4), float("inf")), "finite"),
        (torch.ones(2, 1, 4, dtype=torch.complex64), "real counts"),
    ],
)
def test_invalid_history(counts, error):
    with pytest.raises(ValueError, match=error):
        MoELoadBalancer().plan_placement(_request(counts))


def test_static_cov_requires_a_fully_active_node():
    mlb = MoELoadBalancer()
    counts = torch.ones(2, 1, 4)
    with pytest.raises(ValueError, match="single node"):
        mlb.plan_placement(_request(counts, nodes=2))
    with pytest.raises(ValueError, match="all EP ranks"):
        mlb.plan_placement(_request(counts, active=[True, False]))
