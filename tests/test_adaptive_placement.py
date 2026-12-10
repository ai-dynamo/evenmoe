# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from evenmoe import MoELoadBalancer
from evenmoe.adapters.sglang import to_load_balancer_kwargs, to_placement_request
from evenmoe.adapters.sglang.placement import _committed_placement
from evenmoe.core.types import (
    PlacementPolicyConfig,
    PlacementRequest,
    PlacementSnapshot,
    PlacementStats,
    PlacementTopology,
)
from evenmoe.policies.l1.adaptive import (
    AdaptivePlacementPlanner,
    covariance_pack_layers,
    maps_from_physical_to_logical,
    rank_imbalance,
    relabel_to_committed,
    sample_rank_imbalance,
)
from evenmoe.policies.l1.eplb import EPLBPlacementPlanner

pytestmark = pytest.mark.unit

EP, LOCAL, LOGICAL, LAYERS = 4, 5, 16, 6
PHYSICAL = EP * LOCAL
TOPOLOGY = PlacementTopology(
    num_physical_experts=PHYSICAL, num_local_physical_experts=LOCAL, num_groups=1, num_nodes=1
)


def skewed_counts(seed: int, hot: list[int], samples: int = 4) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    base = torch.randint(50, 100, (samples, LAYERS, LOGICAL), generator=gen).float()
    for e in hot:
        base[..., e] *= 8
    return base


def eplb_plan(counts: torch.Tensor):
    return EPLBPlacementPlanner("auto").plan(
        PlacementRequest(
            stats=PlacementStats(logical_count=counts), topology=TOPOLOGY, policy="auto"
        )
    )


def snapshots(p2l: torch.Tensor, l2p=None) -> dict[int, PlacementSnapshot]:
    built, count = maps_from_physical_to_logical(p2l, LOGICAL)
    l2p = built if l2p is None else l2p
    return {
        layer: PlacementSnapshot(
            layer_id=layer,
            num_logical_experts=LOGICAL,
            num_physical_experts=PHYSICAL,
            ep_size=EP,
            num_local_physical_experts=LOCAL,
            physical_to_logical_map=p2l[layer],
            logical_to_physical_candidates=l2p[layer],
            logical_to_physical_count=count[layer],
        )
        for layer in range(p2l.shape[0])
    }


def adaptive_plan(counts, current=None, **kw):
    kw.setdefault("min_rows_per_slot", 0.0)
    return AdaptivePlacementPlanner(**kw).plan(
        PlacementRequest(
            stats=PlacementStats(logical_count=counts),
            topology=TOPOLOGY,
            policy=PlacementPolicyConfig(name="adaptive"),
            current=current,
        )
    )


GATE_OFF = {"update_cost_rows": 0.0, "slot_cost_rows": 0.0}
DRIFTED = [0, 3, 4]


def adaptive_request(counts, current=None, topology=TOPOLOGY) -> PlacementRequest:
    return PlacementRequest(
        stats=PlacementStats(logical_count=counts),
        topology=topology,
        policy=PlacementPolicyConfig(name="adaptive"),
        current=current,
    )


def planner_for_tests(**kw) -> AdaptivePlacementPlanner:
    kw.setdefault("min_rows_per_slot", 0.0)
    return AdaptivePlacementPlanner(**kw)


def run_checks(planner, committed, windows):
    """Feed the windows to one planner in order, committing every plan."""
    plans = []
    for window in windows:
        plan = planner.plan(adaptive_request(window, snapshots(committed)))
        committed = plan.physical_to_logical_map
        plans.append(plan)
    return plans


def recorded_and_drifted():
    """The recorded traffic, its EPLB placement, and traffic whose layers 0, 3, 4 drifted."""
    recorded = skewed_counts(0, [1, 2])
    drifted = recorded.clone()
    drifted[:, DRIFTED] = skewed_counts(3, [9, 10, 11])[:, DRIFTED]
    return recorded, eplb_plan(recorded).physical_to_logical_map, drifted


def same_rank_groups(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two placements of a layer put the same expert multisets on their ranks."""
    return sorted(map(sorted, map(Counter.elements, rank_groups(a)))) == sorted(
        map(sorted, map(Counter.elements, rank_groups(b)))
    )


def moves(plans) -> list[tuple[int, ...]]:
    return [plan.metadata["replanned_layers"] for plan in plans]


def rank_groups(p2l_layer: torch.Tensor) -> list[Counter]:
    rows = p2l_layer.tolist()
    return [Counter(rows[r * LOCAL : (r + 1) * LOCAL]) for r in range(EP)]


def test_without_committed_placement_it_is_plain_eplb():
    counts = skewed_counts(0, [1, 2])
    plan = adaptive_plan(counts)
    assert torch.equal(plan.physical_to_logical_map, eplb_plan(counts).physical_to_logical_map)


def test_layers_whose_traffic_still_fits_never_move():
    recorded = skewed_counts(0, [1, 2])
    first = eplb_plan(recorded)
    committed = first.physical_to_logical_map
    # the same traffic mix at other volumes, for long enough to use the history too
    windows = [recorded * k for k in (1, 3, 2, 5, 1, 4, 2, 3)]
    planner = planner_for_tests(**GATE_OFF)
    plans = []
    current = snapshots(committed, first.logical_to_all_physical_map)
    for window in windows:
        plans.append(planner.plan(adaptive_request(window, current)))
    assert moves(plans) == [()] * len(windows)
    assert all(plan.metadata["moved_slots"] == 0 for plan in plans)
    plan = plans[-1]
    assert torch.equal(plan.physical_to_logical_map, committed)
    # kept layers keep the committed replica lists, order included
    committed_l2p = first.logical_to_all_physical_map
    width = committed_l2p.shape[-1]
    assert torch.equal(plan.logical_to_all_physical_map[..., :width], committed_l2p)
    assert bool((plan.logical_to_all_physical_map[..., width:] == -1).all())


def test_a_lasting_drift_moves_the_drifted_layers_once_from_the_second_window():
    recorded, committed, drifted = recorded_and_drifted()
    again = recorded.clone()  # the same drift, other samples
    again[:, DRIFTED] = skewed_counts(4, [9, 10, 11])[:, DRIFTED]
    planner = planner_for_tests(**GATE_OFF)
    windows = [recorded * 2, recorded * 3, drifted, again, again * 3, again * 2]
    plans = run_checks(planner, committed, windows)
    # the first drifted window only arms the fast path; the second confirms it
    assert moves(plans) == [(), (), (), tuple(DRIFTED), (), ()]
    plan = plans[3]
    assert plan.metadata["fast_layers"] == tuple(DRIFTED)
    out = plan.physical_to_logical_map
    for layer in set(range(LAYERS)) - set(DRIFTED):
        assert torch.equal(out[layer], committed[layer])
    window = windows[3].sum(0)
    fresh = eplb_plan(windows[3]).physical_to_logical_map
    before = rank_imbalance(committed, window, EP)
    after = rank_imbalance(out, window, EP)
    for layer in DRIFTED:
        assert after[layer] < before[layer] - 0.05
        # the re-plan is fitted on this window, relabelled: the fresh plan's rank groups
        assert same_rank_groups(out[layer], fresh[layer])
        assert not same_rank_groups(out[layer], eplb_plan(drifted).physical_to_logical_map[layer])
        assert torch.isclose(after[layer], rank_imbalance(fresh, window, EP)[layer])
    assert plan.metadata["imbalance_after"] == after.tolist()
    # maps agree with the placement and every logical expert keeps a replica
    l2p, count = plan.logical_to_all_physical_map, plan.logical_to_physical_count
    assert torch.equal(count.sum(-1), torch.full((LAYERS,), PHYSICAL))
    assert bool((count >= 1).all())
    for layer in range(LAYERS):
        for logical in range(LOGICAL):
            phys = [p for p in l2p[layer, logical].tolist() if p >= 0]
            assert len(phys) == int(count[layer, logical])
            assert all(int(out[layer, p]) == logical for p in phys)


def test_a_fast_replan_restarts_the_layer_statistics_from_its_window():
    recorded, committed, drifted = recorded_and_drifted()
    planner = planner_for_tests(**GATE_OFF)
    run_checks(planner, committed, [recorded, recorded * 2, drifted, drifted * 2])
    # the windows before the re-plan no longer count for the re-planned layers
    older, current = list(planner._recent)[:-1], planner._recent[-1]
    for window in older:
        assert bool((window[DRIFTED] == 0).all())
        assert bool((window[[1, 2, 5]] > 0).all())
    assert torch.equal(current, (drifted * 2).to(torch.float64).sum(0))


def test_a_burst_that_fills_one_window_moves_nothing():
    recorded, committed, drifted = recorded_and_drifted()
    planner = planner_for_tests(**GATE_OFF)
    windows = [recorded * 2, recorded * 3, drifted * 2] + [recorded * k for k in (2, 3, 1, 2, 3)]
    assert moves(run_checks(planner, committed, windows)) == [()] * len(windows)


def test_a_drift_below_the_fast_path_is_caught_by_the_slow_path():
    recorded, committed, _ = recorded_and_drifted()
    windows = []
    for i in range(6):  # the same drift, other samples every window
        window = recorded.clone()
        window[:, DRIFTED] = skewed_counts(20 + i, [9, 10, 11])[:, DRIFTED]
        windows.append(window)
    planner = planner_for_tests(drift_threshold=100.0, **GATE_OFF)
    plans = run_checks(planner, committed, windows)
    # it needs the recent windows plus an older one to fit on
    assert moves(plans) == [(), (), (), (), tuple(DRIFTED), ()]
    assert plans[4].metadata["fast_layers"] == ()
    window = windows[4].sum(0)
    before = rank_imbalance(committed, window, EP)
    out = plans[4].physical_to_logical_map
    after = rank_imbalance(out, window, EP)
    assert bool((after[DRIFTED] < before[DRIFTED] - 0.03).all())
    # the re-plan is fitted on every window so far, not only the older ones
    everything = eplb_plan(torch.cat(windows[:5])).physical_to_logical_map
    older = eplb_plan(windows[0]).physical_to_logical_map
    for layer in DRIFTED:
        assert same_rank_groups(out[layer], everything[layer])
        assert not same_rank_groups(out[layer], older[layer])


def test_windows_older_than_the_recent_ones_decay_with_the_half_life():
    recorded, committed, _ = recorded_and_drifted()
    planner = planner_for_tests(recent_checks=1, half_life_checks=1.0, **GATE_OFF)
    run_checks(planner, committed, [recorded, recorded * 2, recorded * 3])
    # one recent window (x3); the older ones (x1, x2) halve every check
    expected = (0.5 * recorded + 2 * recorded).to(torch.float64).sum(0)
    assert torch.allclose(planner._history, expected)


def test_the_fast_path_needs_the_drift_in_both_windows():
    recorded, committed, drifted = recorded_and_drifted()
    # the previous window holds a little of the new traffic: a plan fitted on it
    # would already help layer 0, but it was not over the drift threshold yet
    mild = 0.9 * recorded + 0.1 * drifted
    planner = planner_for_tests(drift_threshold=1.5, **GATE_OFF)
    plans = run_checks(planner, committed, [recorded, mild, drifted, drifted * 2])
    assert moves(plans) == [(), (), (), (0, 4)]
    assert plans[3].metadata["fast_layers"] == (0, 4)


def test_the_fast_path_judges_a_plan_on_the_window_after_the_one_it_was_fitted_on():
    recorded, committed, drifted = recorded_and_drifted()
    # two different bursts in a row, both over the drift threshold
    other = recorded.clone()
    other[:, DRIFTED] = skewed_counts(5, [4, 6, 13])[:, DRIFTED]
    plans = run_checks(planner_for_tests(**GATE_OFF), committed, [recorded, drifted, other])
    window = other.sum(0)
    before = rank_imbalance(committed, window, EP)
    assert bool((rank_imbalance(committed, drifted.sum(0), EP)[DRIFTED] > 1.1).all())
    assert bool((before[DRIFTED] > 1.1).all())
    held_up = before - rank_imbalance(eplb_plan(drifted).physical_to_logical_map, window, EP)
    expected = tuple(layer for layer in DRIFTED if held_up[layer] >= 0.05)
    assert moves(plans) == [(), (), expected]
    # judged on the window it was fitted on, every plan would have looked worth it
    in_window = before - rank_imbalance(eplb_plan(other).physical_to_logical_map, window, EP)
    assert len(expected) < len(DRIFTED)
    assert bool((in_window[DRIFTED] >= 0.05).all())


def test_threshold_and_min_gain_gate_the_slow_path():
    _, committed, drifted = recorded_and_drifted()
    windows = [drifted * k for k in (1, 2, 3, 1, 2, 3)]
    for kw in ({"threshold": 100.0}, {"min_gain": 100.0}):
        planner = planner_for_tests(drift_threshold=100.0, **kw, **GATE_OFF)
        assert moves(run_checks(planner, committed, windows)) == [()] * len(windows)


def test_drift_threshold_and_fast_gain_gate_the_fast_path():
    recorded, committed, drifted = recorded_and_drifted()
    windows = [recorded, drifted, drifted * 2]
    for kw in ({"drift_threshold": 100.0}, {"fast_gain": 100.0}):
        assert moves(run_checks(planner_for_tests(**kw, **GATE_OFF), committed, windows)) == [
            (),
            (),
            (),
        ]


def test_the_cost_gate_waits_until_a_move_pays_for_the_update(monkeypatch):
    recorded, committed, drifted = recorded_and_drifted()
    windows = [recorded, drifted, drifted * 2]
    # a few thousand rows per window: worth less than one update at the defaults
    plans = run_checks(planner_for_tests(), committed, windows)
    assert moves(plans) == [(), (), ()]
    meta = plans[2].metadata
    assert meta["proposed_layers"] == tuple(DRIFTED)
    assert 0.0 < meta["worth_rows"] < AdaptivePlacementPlanner().tunables().update_cost_rows
    # the same mix at production volume pays for it: the layers move together
    plans = run_checks(planner_for_tests(), committed, [w * 1e4 for w in windows])
    assert moves(plans) == [(), (), tuple(DRIFTED)]
    assert plans[2].metadata["worth_rows"] > 3.6e5
    # a layer that does not pay for its own slots stays, whatever the update costs
    plans = run_checks(
        planner_for_tests(update_cost_rows=0.0, slot_cost_rows=1e12), committed, windows
    )
    assert moves(plans) == [(), (), ()]
    assert plans[2].metadata["proposed_layers"] == tuple(DRIFTED)
    # the environment sets the costs when the constructor does not
    monkeypatch.setenv("EVENMOE_ADAPTIVE_UPDATE_COST_ROWS", "0")
    monkeypatch.setenv("EVENMOE_ADAPTIVE_SLOT_COST_ROWS", "0")
    assert moves(run_checks(planner_for_tests(), committed, windows))[-1] == tuple(DRIFTED)


def test_every_rank_planning_the_same_windows_decides_the_same():
    recorded, committed, drifted = recorded_and_drifted()
    gen = torch.Generator().manual_seed(7)
    windows = []
    for i in range(12):
        base = drifted if i >= 5 else recorded
        windows.append(base * torch.empty_like(base).uniform_(0.5, 1.5, generator=gen))
    a = run_checks(planner_for_tests(**GATE_OFF), committed, windows)
    b = run_checks(planner_for_tests(**GATE_OFF), committed, windows)
    assert any(moves(a))
    for x, y in zip(a, b):
        assert torch.equal(x.physical_to_logical_map, y.physical_to_logical_map)
        assert torch.equal(x.logical_to_all_physical_map, y.logical_to_all_physical_map)


def test_a_fallback_for_the_whole_model_restarts_the_history():
    _, committed, drifted = recorded_and_drifted()
    current = snapshots(committed)
    # one drifted window arms the fast path ...
    planner = planner_for_tests(**GATE_OFF)
    planner.plan(adaptive_request(drifted, current))
    # ... a request without the committed placement plans every layer and forgets it
    planner.plan(adaptive_request(drifted))
    assert planner.plan(adaptive_request(drifted * 2, current)).metadata["replanned_layers"] == ()
    assert planner.plan(adaptive_request(drifted, current)).metadata["replanned_layers"] == tuple(
        DRIFTED
    )
    # a request for other layers leaves the model's history alone
    planner = planner_for_tests(**GATE_OFF)
    planner.plan(adaptive_request(drifted, current))
    one_layer = planner.plan(adaptive_request(drifted[:, 2:3, :], current))
    assert one_layer.metadata["adaptive"] == "committed placement covers other layers"
    assert planner.plan(adaptive_request(drifted * 2, current)).metadata[
        "replanned_layers"
    ] == tuple(DRIFTED)


def test_relabelling_a_permuted_copy_moves_nothing():
    committed = eplb_plan(skewed_counts(0, [1, 2])).physical_to_logical_map[0]
    groups = [committed[r * LOCAL : (r + 1) * LOCAL].tolist() for r in range(EP)]
    shuffled = []
    for g in reversed(groups):
        shuffled += list(reversed(g))
    assert relabel_to_committed(shuffled, committed.tolist(), ep_size=EP) == committed.tolist()


def test_relabelling_moves_at_most_what_the_rank_groups_differ_by():
    committed = eplb_plan(skewed_counts(0, [1, 2])).physical_to_logical_map[1].tolist()
    fresh = eplb_plan(skewed_counts(5, [7, 8, 12])).physical_to_logical_map[1].tolist()
    out = relabel_to_committed(fresh, committed, ep_size=EP)
    moved = sum(a != b for a, b in zip(out, committed))
    naive = sum(a != b for a, b in zip(fresh, committed))
    assert moved <= naive
    assert sorted(Counter(out).items()) == sorted(Counter(fresh).items())


def _sglang_context(live, eplb_algorithm="adaptive"):
    config = SimpleNamespace(
        moe=SimpleNamespace(
            moe_load_balancer_algorithm="dynamic",
            eplb_algorithm=eplb_algorithm,
            ep_num_redundant_experts=2,
            ep_join_mode=None,
        )
    )
    ctx = SimpleNamespace(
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
            expert_location_metadata=live,
            expert_distribution_recorder=Mock(),
            experts_capturer=Mock(),
            moe_load_balancer=None,
        ),
    )
    return ctx, config


def test_sglang_adapter_hands_the_committed_placement_to_adaptive_only():
    live = SimpleNamespace(
        ep_size=2,
        num_logical_experts=2,
        num_physical_experts=4,
        num_local_physical_experts=2,
        physical_to_logical_map=torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]]),
        logical_to_all_physical_map=torch.tensor([[[0, 2], [1, 3]], [[1, 3], [0, 2]]]),
        logical_to_all_physical_map_num_valid=torch.tensor([[2, 2], [2, 2]]),
        logical_to_rank_dispatch_physical_map=None,
    )
    ctx, config = _sglang_context(live)
    mlb = MoELoadBalancer.from_algorithm(**to_load_balancer_kwargs(ctx))
    ctx.resources.moe_load_balancer = mlb
    counts = torch.tensor([[[10.0, 10.0], [10.0, 10.0]]])
    request = to_placement_request(counts, context=ctx)
    assert request.policy.name == "adaptive"
    assert sorted(request.current) == [0, 1]
    assert torch.equal(request.current[1].physical_to_logical_map, live.physical_to_logical_map[1])
    # balanced traffic: the committed placement stays as it is
    plan = mlb.plan_placement(request)
    assert torch.equal(plan.physical_to_logical_map, live.physical_to_logical_map)
    # startup (nothing committed yet) and other policies get no committed placement
    ctx.resources.expert_location_metadata = None
    assert to_placement_request(counts, context=ctx).current is None
    ctx.resources.expert_location_metadata = live
    config.moe.eplb_algorithm = "deepseek"
    assert to_placement_request(counts, context=ctx).current is None


def test_windows_too_small_to_judge_move_nothing():
    recorded, committed, drifted = recorded_and_drifted()
    windows = [recorded, drifted, drifted * 2]
    rows = windows[-1].sum(0).sum(-1)  # rows per layer in the deciding window
    per_slot = float(rows.min()) / PHYSICAL
    judged = run_checks(
        planner_for_tests(min_rows_per_slot=per_slot * 0.5, **GATE_OFF), committed, windows
    )
    skipped = run_checks(
        planner_for_tests(min_rows_per_slot=per_slot * 1e3, **GATE_OFF), committed, windows
    )
    assert moves(judged)[-1] == tuple(DRIFTED)
    assert moves(skipped) == [(), (), ()]
    assert torch.equal(skipped[-1].physical_to_logical_map, committed)


def test_sglang_adapter_reads_the_committed_placement_from_host_copies():
    # Device tensors on "meta" have no data: reading them would fail, so the
    # snapshots must come from SGLang's host copies.
    p2l = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]])
    l2p = torch.tensor([[[0, 2, -1, -1], [1, 3, -1, -1]], [[1, 3, -1, -1], [0, 2, -1, -1]]])
    live = SimpleNamespace(
        num_logical_experts=2,
        num_physical_experts=4,
        num_local_physical_experts=2,
        physical_to_logical_map=p2l.to("meta"),
        physical_to_logical_map_cpu=p2l,
        logical_to_all_physical_map=l2p.to("meta"),
        logical_to_all_physical_map_cpu=l2p,
        logical_to_all_physical_map_num_valid=torch.full((2, 2), 2, device="meta"),
        mlb_routing_metadata={},
    )
    current = _committed_placement(live)
    assert sorted(current) == [0, 1]
    for layer in (0, 1):
        snap = current[layer]
        assert snap.physical_to_logical_map.device.type == "cpu"
        assert torch.equal(snap.physical_to_logical_map, p2l[layer])
        # the planner reads only the used part of SGLang's padded candidate table
        assert torch.equal(snap.logical_to_physical_candidates[:, :2], l2p[layer][:, :2])
        assert snap.logical_to_physical_count.tolist() == [2, 2]
        assert snap.ep_size == 2


def test_sglang_adapter_asks_the_balancer_instead_of_matching_names():
    live = SimpleNamespace(
        num_logical_experts=2,
        num_physical_experts=4,
        num_local_physical_experts=2,
        physical_to_logical_map=torch.tensor([[0, 1, 0, 1]]),
        logical_to_all_physical_map=torch.tensor([[[0, 2], [1, 3]]]),
        logical_to_all_physical_map_num_valid=torch.tensor([[2, 2]]),
        logical_to_rank_dispatch_physical_map=None,
    )
    ctx, _ = _sglang_context(live)
    counts = torch.tensor([[[10.0, 10.0]]])
    # a policy that declares it reads the committed placement gets it, whatever its name
    ctx.resources.moe_load_balancer = SimpleNamespace(
        placement_uses_committed=lambda name: name == "my-planner"
    )
    assert sorted(to_placement_request(counts, context=ctx, algorithm="my-planner").current) == [0]
    assert to_placement_request(counts, context=ctx, algorithm="adaptive").current is None
    # without a balancer to ask, nothing is passed
    ctx.resources.moe_load_balancer = None
    assert to_placement_request(counts, context=ctx, algorithm="adaptive").current is None


def test_balancer_reports_which_placement_policies_read_the_committed_placement():
    mlb = MoELoadBalancer.from_algorithm(
        "dynamic", ep_size=2, source_rank=0, experts_per_rank=2, placement_policy="adaptive"
    )
    assert mlb.placement_uses_committed() is True
    assert mlb.placement_uses_committed("adaptive") is True
    assert mlb.placement_uses_committed("auto") is False
    with pytest.raises(ValueError, match="Unknown placement policy"):
        mlb.placement_uses_committed("no-such-policy")


def test_inactive_ep_ranks_fall_back_to_plain_eplb_for_every_layer():
    recorded = skewed_counts(0, [1, 2])
    committed = eplb_plan(recorded).physical_to_logical_map
    drifted = skewed_counts(3, [9, 10, 11])
    topology = PlacementTopology(
        num_physical_experts=PHYSICAL,
        num_local_physical_experts=LOCAL,
        num_groups=1,
        num_nodes=1,
        active_ranks=torch.tensor([True, True, True, False]),
    )
    request = PlacementRequest(
        stats=PlacementStats(logical_count=drifted),
        topology=topology,
        policy=PlacementPolicyConfig(name="adaptive"),
        current=snapshots(committed),
    )
    plan = AdaptivePlacementPlanner(min_rows_per_slot=0.0).plan(request)
    assert plan.metadata["adaptive"] == "inactive EP ranks"
    assert torch.equal(plan.physical_to_logical_map, eplb_plan(drifted).physical_to_logical_map)
    # every rank active: the per-layer decision applies again
    active = PlacementRequest(
        stats=request.stats,
        topology=TOPOLOGY,
        policy=request.policy,
        current=request.current,
    )
    assert "adaptive" not in AdaptivePlacementPlanner(min_rows_per_slot=0.0).plan(active).metadata


def test_tunables_are_validated():
    counts = skewed_counts(0, [1, 2])
    for kw in (
        {"threshold": 0.9},
        {"drift_threshold": 0.5},
        {"min_gain": -0.1},
        {"fast_gain": -0.1},
        {"recent_checks": 0},
        {"half_life_checks": 0.0},
        {"horizon_checks": -1.0},
        {"update_cost_rows": -1.0},
        {"slot_cost_rows": -1.0},
        {"min_rows_per_slot": -1.0},
        {"cov_min_samples": -1},
        {"cov_max_samples": 1},
        {"cov_min_gain": -0.1},
        {"cov_rel_gain": -0.1},
        {"cov_shrinkage": -1.0},
        {"cov_beta_std": -0.1},
        {"cov_cooldown_samples": -1},
        {"cov_check_gap_samples": -1},
        {"cov_min_samples": 16, "cov_max_samples": 8},
    ):
        with pytest.raises(ValueError, match="Adaptive placement needs"):
            adaptive_plan(counts, **kw)


def test_tunables_come_from_the_constructor_else_the_environment(monkeypatch):
    defaults = AdaptivePlacementPlanner().tunables()
    assert (defaults.threshold, defaults.drift_threshold, defaults.recent_checks) == (1.05, 1.1, 4)
    assert (defaults.update_cost_rows, defaults.slot_cost_rows, defaults.base) == (
        3.6e5,
        100.0,
        "auto",
    )
    assert (defaults.cov_min_samples, defaults.cov_max_samples, defaults.cov_min_gain) == (
        14,
        128,
        0.03,
    )
    monkeypatch.setenv("EVENMOE_ADAPTIVE_RECENT_CHECKS", "6")
    monkeypatch.setenv("EVENMOE_ADAPTIVE_DRIFT_THRESHOLD", "1.2")
    monkeypatch.setenv("EVENMOE_ADAPTIVE_COV_MIN_SAMPLES", "24")
    tun = AdaptivePlacementPlanner(drift_threshold=1.3).tunables()
    assert (tun.recent_checks, tun.drift_threshold, tun.cov_min_samples) == (6, 1.3, 24)


def test_only_a_check_that_moves_something_logs_at_info(caplog):
    recorded, committed, drifted = recorded_and_drifted()
    logger = "evenmoe.policies.l1.adaptive"
    with caplog.at_level("DEBUG", logger=logger):
        run_checks(planner_for_tests(**GATE_OFF), committed, [recorded, drifted, drifted * 2])
    levels = [r.levelname for r in caplog.records if r.name == logger]
    assert levels == ["DEBUG", "DEBUG", "INFO"]


def _blocks(ep_size: int, local: int, seed: int = 0) -> list[list[int]]:
    """Per-rank expert lists with distinct experts on every rank."""
    gen = torch.Generator().manual_seed(seed)
    experts = torch.randperm(ep_size * local, generator=gen).tolist()
    return [experts[r * local : (r + 1) * local] for r in range(ep_size)]


def test_relabelling_matches_nodes_before_ranks():
    groups = _blocks(ep_size=8, local=3)  # 2 nodes x 4 ranks
    committed = [e for g in groups for e in g]
    # the fresh plan holds node 1's ranks on node 0 and the other way round,
    # each node's ranks also in another order
    swapped = groups[4:][::-1] + groups[:4][::-1]
    fresh = [e for g in swapped for e in g]
    out = relabel_to_committed(fresh, committed, ep_size=8, num_nodes=2)
    assert out == committed


def test_large_matchings_use_a_greedy_match_that_still_finds_exact_overlaps():
    groups = _blocks(ep_size=32, local=2, seed=1)  # beyond the exact Hungarian size
    committed = [e for g in groups for e in g]
    fresh = [e for g in groups[::-1] for e in g]
    assert relabel_to_committed(fresh, committed, ep_size=32) == committed


def test_requests_that_do_not_match_the_committed_placement_fall_back_to_eplb():
    recorded = skewed_counts(0, [1, 2])
    committed = eplb_plan(recorded).physical_to_logical_map
    drifted = skewed_counts(3, [9, 10, 11])
    # a one-layer request (per-layer refresh) with the whole model's committed placement
    one_layer = drifted[:, 2:3, :]
    plan = adaptive_plan(one_layer, snapshots(committed))
    assert plan.metadata["adaptive"] == "committed placement covers other layers"
    assert torch.equal(plan.physical_to_logical_map, eplb_plan(one_layer).physical_to_logical_map)
    # a committed placement of another physical width (elastic EP scaling)
    wider = {
        layer: PlacementSnapshot(
            layer_id=layer,
            num_logical_experts=LOGICAL,
            num_physical_experts=PHYSICAL + LOCAL,
            ep_size=EP + 1,
            num_local_physical_experts=LOCAL,
            physical_to_logical_map=torch.zeros(PHYSICAL + LOCAL, dtype=torch.int64),
            logical_to_physical_candidates=torch.zeros(LOGICAL, 1, dtype=torch.int64),
            logical_to_physical_count=torch.ones(LOGICAL, dtype=torch.int64),
        )
        for layer in range(LAYERS)
    }
    plan = adaptive_plan(drifted, wider)
    assert plan.metadata["adaptive"] == "committed placement has another physical width"


def test_an_unknown_base_variant_is_rejected_with_the_valid_names():
    with pytest.raises(ValueError, match="not an EPLB variant"):
        adaptive_plan(skewed_counts(0, [1, 2]), base="adaptive")


def test_a_framework_that_never_passes_the_committed_placement_is_warned_once(caplog):
    planner = AdaptivePlacementPlanner(min_rows_per_slot=0.0)
    request = PlacementRequest(
        stats=PlacementStats(logical_count=skewed_counts(0, [1, 2])),
        topology=TOPOLOGY,
        policy=PlacementPolicyConfig(name="adaptive"),
    )
    with caplog.at_level("WARNING", logger="evenmoe.policies.l1.adaptive"):
        for _ in range(4):  # startup, then three rebalances without it
            planner.plan(request)
    assert sum("does not pass PlacementRequest.current" in r.message for r in caplog.records) == 1


def _coactivated_windows(
    *,
    num_windows: int,
    samples_per_window: int = 4,
    coactive_layers: tuple[int, ...] = (0, 3),
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Traffic with uniform per-window means yet strong per-sample co-activation.

    On ``coactive_layers``, experts ``4*r .. 4*r+3`` fire together on sample
    ``s % 4 == r`` while the committed placement puts those exact four experts
    on rank ``r``. Every expert has the exact same mean across each window, so
    mean-only paths see rank imbalance 1.00 while per-sample imbalance is high.
    """

    assert samples_per_window % EP == 0
    # Committed placement: rank r holds [4*r..4*r+3] plus a second replica of
    # 4*((r+1)%EP), so every rank carries 4.0 logical-expert equivalents (exact
    # mean imbalance 1.00) with no duplicate expert on any rank.
    row = [e for r in range(EP) for e in (*range(4 * r, 4 * (r + 1)), 4 * ((r + 1) % EP))]
    committed = torch.tensor([row for _ in range(LAYERS)], dtype=torch.int64)
    windows: list[torch.Tensor] = []
    for _ in range(num_windows):
        win = torch.full((samples_per_window, LAYERS, LOGICAL), 100.0)
        for s in range(samples_per_window):
            burst_rank = s % EP
            for layer in coactive_layers:
                win[s, layer, 4 * burst_rank : 4 * (burst_rank + 1)] = 600.0
        windows.append(win)
    return committed, windows


def test_covariance_path_reduces_per_sample_imbalance_with_balanced_means():
    coactive = (0, 3)
    committed, windows = _coactivated_windows(num_windows=6, coactive_layers=coactive)
    # Mean imbalance is ~1.0 on every layer, so mean-only adaptive moves nothing.
    disabled = planner_for_tests(cov_min_samples=0, **GATE_OFF)
    assert moves(run_checks(disabled, committed, windows)) == [()] * len(windows)

    planner = planner_for_tests(**GATE_OFF)
    plans = run_checks(planner, committed, windows)
    assert moves(plans) == [(), (), (), (), coactive, ()]
    meta = plans[4].metadata
    assert meta["fast_layers"] == ()
    assert meta["cov_layers"] == coactive
    out = plans[4].physical_to_logical_map
    for layer in range(LAYERS):
        if layer not in coactive:
            assert torch.equal(out[layer], committed[layer])
    held_out = windows[-1].to(torch.float64).permute(1, 0, 2)
    before = sample_rank_imbalance(committed[list(coactive)], held_out[list(coactive)], EP)
    after = sample_rank_imbalance(out[list(coactive)], held_out[list(coactive)], EP)
    assert bool((after < before - 0.3).all())


def test_covariance_path_ignores_uncorrelated_noise():
    row = [e for r in range(EP) for e in (*range(4 * r, 4 * (r + 1)), 4 * ((r + 1) % EP))]
    committed = torch.tensor([row for _ in range(LAYERS)], dtype=torch.int64)
    windows = []
    for i in range(8):
        gen = torch.Generator().manual_seed(100 + i)
        windows.append(torch.randint(80, 120, (4, LAYERS, LOGICAL), generator=gen).float())
    planner = planner_for_tests(**GATE_OFF)
    assert moves(run_checks(planner, committed, windows)) == [()] * len(windows)


def test_covariance_pack_layers_multi_node_and_hierarchical_invariants():
    num_layers, num_samples, num_experts = 2, 16, 16
    num_physical, ep_size, num_nodes, num_groups = 20, 4, 2, 4
    group_size = num_experts // num_groups
    samples = torch.full((num_layers, num_samples, num_experts), 10.0, dtype=torch.float64)
    # Co-activate pairs of groups and experts within each group across samples.
    for s in range(num_samples):
        g = s % num_groups
        samples[:, s, g * group_size : (g + 1) * group_size] = 80.0
    samples = samples / samples.sum(-1, keepdim=True)

    for hierarchical in (False, True):
        p2l = covariance_pack_layers(
            samples,
            num_physical,
            ep_size,
            num_nodes=num_nodes,
            num_groups=num_groups,
            hierarchical=hierarchical,
        )
        assert p2l.shape == (num_layers, num_physical)
        l2p, count = maps_from_physical_to_logical(p2l, num_experts)
        assert bool((count >= 1).all())
        assert int(count[0].sum()) == num_physical
        assert l2p.shape[:2] == (num_layers, num_experts)
        if hierarchical:
            # Every expert group must reside on a single node (group-limited routing).
            per_node = num_physical // num_nodes
            for layer in range(num_layers):
                node0_groups = {int(e) // group_size for e in p2l[layer, :per_node].tolist()}
                node1_groups = {int(e) // group_size for e in p2l[layer, per_node:].tolist()}
                assert node0_groups.isdisjoint(node1_groups)
                assert len(node0_groups) == num_groups // num_nodes


def test_covariance_path_is_deterministic_and_fast_replan_resets_cov_history():
    committed, windows = _coactivated_windows(num_windows=6, coactive_layers=(0, 3))
    p1 = run_checks(planner_for_tests(**GATE_OFF), committed, windows)
    p2 = run_checks(planner_for_tests(**GATE_OFF), committed, windows)
    for a, b in zip(p1, p2):
        assert torch.equal(a.physical_to_logical_map, b.physical_to_logical_map)
        assert a.metadata["cov_layers"] == b.metadata["cov_layers"]

    # A fast-path replan records the restart sample sequence for the replanned layers
    # and prevents pre-switch co-activation samples from triggering cov right after.
    recorded, base_committed, drifted = recorded_and_drifted()
    planner = planner_for_tests(**GATE_OFF)
    run_checks(planner, base_committed, [recorded, recorded * 2, drifted, drifted * 2])
    assert set(planner._cov_reset_seq) == set(DRIFTED)
    for layer in DRIFTED:
        assert planner._cov_reset_seq[layer] == 12
    # The next window has only 8 post-switch samples (< cov_min_samples=14) for DRIFTED.
    follow = planner.plan(
        adaptive_request(drifted, snapshots(base_committed)),
    )
    assert not (set(follow.metadata["cov_layers"]) & set(DRIFTED))


def test_covariance_path_rejects_single_window_coactivated_burst():
    committed, coactive_wins = _coactivated_windows(num_windows=1, coactive_layers=(0, 3))
    calm = torch.full((4, LAYERS, LOGICAL), 100.0)
    # One co-activated burst window surrounded by calm traffic must move nothing.
    windows = [calm, calm, coactive_wins[0], calm, calm, calm, calm]
    planner = planner_for_tests(**GATE_OFF)
    assert moves(run_checks(planner, committed, windows)) == [()] * len(windows)


def test_covariance_path_handles_zero_redundancy_and_2d_single_sample_windows():
    # Zero redundant experts (num_physical == num_logical == 16) + 2D [L, E] inputs.
    topo_no_red = PlacementTopology(
        num_physical_experts=LOGICAL,
        num_local_physical_experts=LOGICAL // EP,
        num_groups=1,
        num_nodes=1,
    )
    committed = torch.arange(LOGICAL, dtype=torch.int64).unsqueeze(0).expand(LAYERS, -1).clone()
    l2p, cnt = maps_from_physical_to_logical(committed, LOGICAL)
    cur_snaps = {
        layer: PlacementSnapshot(
            layer_id=layer,
            num_logical_experts=LOGICAL,
            num_physical_experts=LOGICAL,
            ep_size=EP,
            num_local_physical_experts=LOGICAL // EP,
            physical_to_logical_map=committed[layer],
            logical_to_physical_candidates=l2p[layer],
            logical_to_physical_count=cnt[layer],
        )
        for layer in range(LAYERS)
    }
    planner = planner_for_tests(
        drift_threshold=100.0, cov_min_samples=8, recent_checks=2, **GATE_OFF
    )
    moved_any = False
    for s in range(12):
        # 2D [layers, experts] integer counts: rank s%EP bursts on layer 0.
        counts_2d = torch.full((LAYERS, LOGICAL), 100, dtype=torch.int64)
        burst_rank = s % EP
        counts_2d[0, 4 * burst_rank : 4 * (burst_rank + 1)] = 600
        req = PlacementRequest(
            stats=PlacementStats(logical_count=counts_2d),
            topology=topo_no_red,
            policy=PlacementPolicyConfig(name="adaptive"),
            current=cur_snaps,
        )
        plan = planner.plan(req)
        if plan.metadata["cov_layers"]:
            moved_any = True
            assert plan.metadata["cov_layers"] == (0,)
            # Update committed snaps after move.
            out = plan.physical_to_logical_map
            l2p_o, cnt_o = maps_from_physical_to_logical(out, LOGICAL)
            cur_snaps = {
                layer: PlacementSnapshot(
                    layer_id=layer,
                    num_logical_experts=LOGICAL,
                    num_physical_experts=LOGICAL,
                    ep_size=EP,
                    num_local_physical_experts=LOGICAL // EP,
                    physical_to_logical_map=out[layer],
                    logical_to_physical_candidates=l2p_o[layer],
                    logical_to_physical_count=cnt_o[layer],
                )
                for layer in range(LAYERS)
            }
    assert moved_any


def test_covariance_burst_aware_replication_gives_extra_replicas_to_bursty_experts():
    # Every expert has identical mean load (100), but expert 0 is bursty (0 or 200)
    # while experts 1..15 are constant (100). With beta_std > 0, expert 0 gets
    # extra replicas; with beta_std == 0, mean-only ties go arbitrarily by id/tie.
    samples = torch.full((1, 16, LOGICAL), 100.0, dtype=torch.float64)
    samples[0, ::2, 15] = 300.0
    samples[0, 1::2, 15] = 0.0
    samples[0, :, :15] = 150.0  # identical mean=150 for expert 15 and 0..14!
    samples = samples / samples.sum(-1, keepdim=True)
    p_burst = covariance_pack_layers(samples, PHYSICAL, EP, beta_std=1.0)
    p_mean = covariance_pack_layers(samples, PHYSICAL, EP, beta_std=0.0)
    _, cnt_burst = maps_from_physical_to_logical(p_burst, LOGICAL)
    _, cnt_mean = maps_from_physical_to_logical(p_mean, LOGICAL)
    assert int(cnt_burst[0, 15]) > int(cnt_mean[0, 15])


def test_covariance_cooldown_and_non_divisible_nodes_and_zero_load_layer():
    # 1. Non-divisible ep_size % num_nodes != 0 must not corrupt placement or relabelling.
    samples = torch.rand((2, 8, 12), dtype=torch.float64) + 0.1
    p2l = covariance_pack_layers(samples, num_physical=15, ep_size=3, num_nodes=2)
    assert p2l.shape == (2, 15)
    _, cnt = maps_from_physical_to_logical(p2l, 12)
    assert bool((cnt >= 1).all()) and int(cnt[0].sum()) == 15
    relabelled = relabel_to_committed(p2l[0].tolist(), p2l[1].tolist(), ep_size=3, num_nodes=2)
    assert Counter(relabelled) == Counter(p2l[0].tolist())
    with pytest.raises(ValueError, match="num_physical"):
        covariance_pack_layers(samples, num_physical=8, ep_size=4)

    # 2. Single-sample input and zero-load samples do not produce NaN.
    one_sample = torch.zeros((1, 1, LOGICAL), dtype=torch.float64)
    assert torch.equal(
        sample_rank_imbalance(torch.arange(LOGICAL).unsqueeze(0), one_sample, EP),
        torch.ones(1, dtype=torch.float64),
    )
    p_one = covariance_pack_layers(one_sample, PHYSICAL, EP)
    assert p_one.shape == (1, PHYSICAL)

    # 3. Cooldown prevents back-to-back covariance moves even if traffic changes again.
    committed, windows = _coactivated_windows(num_windows=8, coactive_layers=(0, 3))
    planner = planner_for_tests(cov_cooldown_samples=100, **GATE_OFF)
    plans = run_checks(planner, committed, windows)
    cov_checks = [i for i, p in enumerate(plans) if p.metadata["cov_layers"]]
    assert cov_checks == [4]


def test_covariance_check_gap_throttles_even_when_cost_gate_holds_back(monkeypatch):
    # A sub-threshold worth_rows must still advance _cov_last_check_seq so the
    # expensive packing solver is throttled instead of running every window.
    import evenmoe.policies.l1.adaptive as adaptive_mod

    checked_windows: set[int] = set()
    cur_win = -1
    orig_pack = adaptive_mod.covariance_pack_layers

    def counted_pack(*args, **kwargs):
        checked_windows.add(cur_win)
        return orig_pack(*args, **kwargs)

    monkeypatch.setattr(adaptive_mod, "covariance_pack_layers", counted_pack)
    committed, windows = _coactivated_windows(num_windows=8, coactive_layers=(0, 3))
    planner = planner_for_tests(update_cost_rows=1e9, slot_cost_rows=0.0)
    plans = []
    for i, win in enumerate(windows):
        cur_win = i
        plans.append(planner.plan(adaptive_request(win, snapshots(committed))))
    assert moves(plans) == [()] * len(windows)
    # Without advancing _cov_last_check_seq, windows 4, 5, 6, 7 would all run.
    assert checked_windows == {4}
    assert plans[4].metadata["worth_rows"] > 0.0


def test_covariance_path_end_to_end_multi_node_hierarchical_and_cost_gate():
    # 2 nodes x 2 ranks/node, 4 groups of 4 experts; co-activate groups (0,1) and (2,3)
    # on layer 0 so node-level + rank-level hierarchical covariance packing cuts imbalance
    # while keeping each expert group intact on a single node after relabelling.
    topo_h = PlacementTopology(
        num_physical_experts=PHYSICAL,
        num_local_physical_experts=LOCAL,
        num_groups=4,
        num_nodes=2,
    )
    # Committed puts groups {0,1} on node 0 and {2,3} on node 1, each group on 1 rank.
    row = [
        *([0, 1, 2, 3, 4]),  # rank 0 (node 0)
        *([4, 5, 6, 7, 0]),  # rank 1 (node 0)
        *([8, 9, 10, 11, 12]),  # rank 2 (node 1)
        *([12, 13, 14, 15, 8]),  # rank 3 (node 1)
    ]
    committed = torch.tensor([row for _ in range(LAYERS)], dtype=torch.int64)
    windows = []
    for _ in range(6):
        win = torch.full((4, LAYERS, LOGICAL), 100.0)
        for s in range(4):
            # Groups 0 and 1 fire together on even samples; groups 2 and 3 on odd samples.
            if s % 2 == 0:
                win[s, 0, 0:8] = 600.0
            else:
                win[s, 0, 8:16] = 600.0
        windows.append(win)

    l2p, cnt = maps_from_physical_to_logical(committed, LOGICAL)
    cur = {
        layer: PlacementSnapshot(
            layer_id=layer,
            num_logical_experts=LOGICAL,
            num_physical_experts=PHYSICAL,
            ep_size=EP,
            num_local_physical_experts=LOCAL,
            physical_to_logical_map=committed[layer],
            logical_to_physical_candidates=l2p[layer],
            logical_to_physical_count=cnt[layer],
        )
        for layer in range(LAYERS)
    }
    planner = AdaptivePlacementPlanner(
        base="deepseek_hierarchical",
        min_rows_per_slot=0.0,
        update_cost_rows=100.0,
        slot_cost_rows=1.0,
    )
    moved_plan = None
    for win in windows:
        plan = planner.plan(
            PlacementRequest(
                stats=PlacementStats(logical_count=win),
                topology=topo_h,
                policy=PlacementPolicyConfig(name="adaptive"),
                current=cur,
            )
        )
        if plan.metadata["cov_layers"]:
            moved_plan = plan
            break
    assert moved_plan is not None
    assert moved_plan.metadata["cov_layers"] == (0,)
    out_l0 = moved_plan.physical_to_logical_map[0].tolist()
    per_node = PHYSICAL // 2
    node0_groups = {e // 4 for e in out_l0[:per_node]}
    node1_groups = {e // 4 for e in out_l0[per_node:]}
    assert node0_groups.isdisjoint(node1_groups)
    assert len(node0_groups) == 2
    # Sample imbalance on layer 0 dropped substantially.
    assert moved_plan.metadata["sample_imbalance_after"][0] < (
        moved_plan.metadata["sample_imbalance_before"][0] - 0.1
    )


def test_fast_path_cov_upgrade_pools_previous_and_current_window_samples():
    """Fast-path cov_pack upgrade pools both confirmed drifted windows."""
    _, committed, _ = recorded_and_drifted()
    # Two drifted windows with S=8 samples each (cov_min_samples=8):
    # experts 0..3 are hot on rank 0 in committed (creating drift > 1.1), and
    # pairs (0, 1) and (2, 3) co-activate on alternating steps so cov_pack
    # separates them while mean-only EPLB does not.
    win1 = torch.full((8, LAYERS, LOGICAL), 100.0)
    win2 = torch.full((8, LAYERS, LOGICAL), 100.0)
    for win in (win1, win2):
        for s in range(8):
            if s % 2 == 0:
                win[s, 0, 0:2] = 900.0
                win[s, 0, 2:4] = 300.0
            else:
                win[s, 0, 0:2] = 300.0
                win[s, 0, 2:4] = 900.0
    planner = planner_for_tests(cov_min_samples=8, **GATE_OFF)
    plans = run_checks(planner, committed, [win1, win2])
    assert 0 in plans[1].metadata["fast_layers"]
    pooled = torch.cat([win1, win2], dim=0)
    norm_pooled = (pooled / pooled.sum(-1, keepdim=True).clamp_min(1.0)).transpose(0, 1)
    expected = covariance_pack_layers(norm_pooled[0:1], PHYSICAL, EP)[0]
    assert same_rank_groups(plans[1].physical_to_logical_map[0], expected)


def test_physics_locality_pack_layers_skewed_and_uniform():
    from evenmoe.kernels.ops.local_waterfill import build_local_waterfill_tables
    from evenmoe.policies.l1.adaptive import physics_locality_pack_layers

    # Skewed: EP=4, E=16, P=20 (r=4 -> k_full_max=1, leftover=1 slot filled via same-GPU dup!)
    gen = torch.Generator().manual_seed(7)
    x = torch.randint(40, 80, (2, 40, 16), generator=gen).double()
    x[:, :, 0] *= 15.0  # super-hot expert 0 (> 30% share -> k=4 local cache)
    p2l = physics_locality_pack_layers(x, num_physical=20, ep_size=4)
    assert p2l.shape == (2, 20)
    for layer in range(2):
        # Expert 0 must be on every rank
        for g in range(4):
            assert 0 in p2l[layer, g * 5 : (g + 1) * 5].tolist()
        # Every expert must map 1-to-1 via LUT with local_affinity=1.0 on EVERY rank!
        for r in range(4):
            tables = build_local_waterfill_tables(
                p2l[layer], num_logical=16, num_ranks=4, my_rank=r, local_affinity=1.0
            )
            assert tables.all_single_rank_target is True
            assert int(tables.rank_lut[0].item()) // 5 == r

    # Uniform traffic: adaptive k_full search must select k_full = 0 (pure k=1
    # concentration with same-GPU duplicate coalescing, no full-rank lock-in).
    u = torch.full((1, 16, 16), 100.0, dtype=torch.float64)
    p2l_u = physics_locality_pack_layers(u, num_physical=20, ep_size=4)
    assert p2l_u.shape == (1, 20)
    assert set(p2l_u[0].tolist()) == set(range(16))
    for r in range(4):
        tables = build_local_waterfill_tables(
            p2l_u[0], num_logical=16, num_ranks=4, my_rank=r, local_affinity=1.0
        )
        assert tables.all_single_rank_target is True
        assert tables.has_replicated is False

    # Moderately skewed layer (top expert clears min_hot_ratio=2.0 at 2.4x mean,
    # yet fits cleanly on 1 GPU without creating a tile straggler):
    # adaptive k_full search selects k_full = 0 to avoid extra active-slot weight loads.
    m = torch.full((1, 32, 32), 180.0, dtype=torch.float64)
    m[:, :, 0] = 440.0
    m[:, :, 1:4] = 90.0
    p2l_m = physics_locality_pack_layers(m, num_physical=36, ep_size=4)
    assert set(p2l_m[0].tolist()) == set(range(32))
    assert sum(1 for g in range(4) if 0 in p2l_m[0, g * 9 : (g + 1) * 9].tolist()) == 1


def test_adaptive_megamoe_startup_and_online_migration():
    from evenmoe.core.policy import A2A_MEGAMOE
    from evenmoe.policies.l1.adaptive import _full_rank_expert_mask

    # EP=4, E=16, P=20 (r=4 -> k_full_max=1)
    gen = torch.Generator().manual_seed(11)
    counts = torch.randint(40, 60, (16, 2, 16), generator=gen).double()
    counts[:, :, 0] *= 18.0  # ~40% of tokens on expert 0

    topo = PlacementTopology(
        num_physical_experts=20, num_local_physical_experts=5, num_groups=1, num_nodes=1
    )
    planner = AdaptivePlacementPlanner(
        min_rows_per_slot=0.0, cov_min_samples=8, recent_checks=2, **GATE_OFF
    )
    # 1. Startup (current=None) under MegaMoE produces physics_locality layout directly.
    startup = planner.plan(
        PlacementRequest(
            stats=PlacementStats(logical_count=counts),
            topology=topo,
            policy=PlacementPolicyConfig(name="adaptive", metadata={"a2a_backend": A2A_MEGAMOE}),
        )
    )
    assert startup.metadata.get("physics_locality") is True
    assert bool(_full_rank_expert_mask(startup.physical_to_logical_map, 16, 4)[:, 0].all())

    # 2. Online starting from a balanced fractional placement without k=4 full-rank caches
    #    must detect the >8% local-hit gain and migrate online to full-rank local caches.
    #    Make expert 0 dominant (>45% share) so k=4 full-rank cache strictly minimizes
    #    peak GPU composite cost on both layers.
    counts_bal = torch.randint(40, 60, (16, 2, 16), generator=gen).double()
    counts_bal[:, :, 0] *= 18.0  # >45% share -> requires k=4 full-rank cache
    counts_bal[:, :, 1] *= 2.0
    p_frac = torch.tensor(
        [
            [0, 2, 3, 4, 5, 0, 6, 7, 8, 9, 1, 10, 11, 12, 13, 1, 14, 15, 2, 3],
            [0, 2, 3, 4, 5, 0, 6, 7, 8, 9, 1, 10, 11, 12, 13, 1, 14, 15, 2, 3],
        ],
        dtype=torch.int64,
    )
    planner_online = AdaptivePlacementPlanner(
        min_rows_per_slot=0.0, cov_min_samples=8, recent_checks=2, **GATE_OFF
    )
    cur = snapshots(p_frac)
    migrated = None
    for _ in range(5):
        plan = planner_online.plan(
            PlacementRequest(
                stats=PlacementStats(logical_count=counts_bal[:6]),
                topology=topo,
                policy=PlacementPolicyConfig(
                    name="adaptive", metadata={"a2a_backend": A2A_MEGAMOE}
                ),
                current=cur,
            )
        )
        if plan.metadata["replanned_layers"]:
            migrated = plan
            cur = snapshots(plan.physical_to_logical_map)
            break
    assert migrated is not None
    assert migrated.metadata["replanned_layers"] == (0, 1)
    assert bool(_full_rank_expert_mask(migrated.physical_to_logical_map, 16, 4)[:, 0].all())

    # 3. Once migrated onto the physics layout, steady-state traffic causes 0 slot moves!
    for _ in range(5):
        steady = planner_online.plan(
            PlacementRequest(
                stats=PlacementStats(logical_count=counts_bal[:6]),
                topology=topo,
                policy=PlacementPolicyConfig(
                    name="adaptive", metadata={"a2a_backend": A2A_MEGAMOE}
                ),
                current=cur,
            )
        )
        assert steady.metadata["moved_slots"] == 0


def test_fast_path_no_thrash_on_physics_locality_kfull0_layer():
    """A k_full=0 physics layout whose mean imbalance barely exceeds drift_threshold
    must not repeatedly trigger fast-path slot moves when physics_locality returns
    another k_full=0 layout with no actual imbalance reduction."""
    from evenmoe.core.policy import A2A_MEGAMOE

    topo = PlacementTopology(
        num_physical_experts=20, num_local_physical_experts=5, num_groups=1, num_nodes=1
    )
    # 16 experts on EP=4; expert 0 is hot enough that a k_full=0 layout has mean rank
    # imbalance > drift_threshold=1.10 while still winning peak composite cost over k_full=1.
    counts = torch.full((8, 1, 16), 180.0, dtype=torch.float64)
    counts[:, :, 0] = 430.0
    counts[:, :, 1] = 260.0

    planner = AdaptivePlacementPlanner(min_rows_per_slot=0.0, **GATE_OFF)
    startup = planner.plan(
        PlacementRequest(
            stats=PlacementStats(logical_count=counts),
            topology=topo,
            policy=PlacementPolicyConfig(name="adaptive", metadata={"a2a_backend": A2A_MEGAMOE}),
        )
    )
    cur = snapshots(startup.physical_to_logical_map)
    for _ in range(5):
        step = planner.plan(
            PlacementRequest(
                stats=PlacementStats(logical_count=counts),
                topology=topo,
                policy=PlacementPolicyConfig(
                    name="adaptive", metadata={"a2a_backend": A2A_MEGAMOE}
                ),
                current=cur,
            )
        )
        assert step.metadata["moved_slots"] == 0


def test_cov_upgrade_respects_required_mean_gain():
    """Covariance upgrade on a fast/slow proposal must never replace a proposal
    with a plan whose actual mean-imbalance gain falls below required gain."""
    from evenmoe.core.policy import A2A_MEGAMOE

    topo = PlacementTopology(
        num_physical_experts=20, num_local_physical_experts=5, num_groups=1, num_nodes=1
    )
    gen = torch.Generator().manual_seed(17)
    # Build two correlated windows where committed is mildly above drift_threshold
    # on a physics-locality layout; steady-state windows must not thrash through
    # _apply_cov_upgrade either.
    base = torch.full((12, 1, 16), 160.0, dtype=torch.float64)
    noise = torch.randint(-15, 16, (12, 1, 16), generator=gen).double()
    counts = (base + noise).clamp_min(10.0)
    counts[:, :, 0] = 440.0
    counts[:, :, 1] = 270.0

    planner = AdaptivePlacementPlanner(min_rows_per_slot=0.0, cov_min_samples=8, **GATE_OFF)
    startup = planner.plan(
        PlacementRequest(
            stats=PlacementStats(logical_count=counts),
            topology=topo,
            policy=PlacementPolicyConfig(name="adaptive", metadata={"a2a_backend": A2A_MEGAMOE}),
        )
    )
    cur = snapshots(startup.physical_to_logical_map)
    for _ in range(6):
        step = planner.plan(
            PlacementRequest(
                stats=PlacementStats(logical_count=counts),
                topology=topo,
                policy=PlacementPolicyConfig(
                    name="adaptive", metadata={"a2a_backend": A2A_MEGAMOE}
                ),
                current=cur,
            )
        )
        assert step.metadata["moved_slots"] == 0


def test_adaptive_rejects_non_finite_tunables():
    for kwargs in (
        {"threshold": float("nan")},
        {"min_gain": float("inf")},
        {"cov_shrinkage": float("nan")},
        {"update_cost_rows": float("inf")},
    ):
        planner = AdaptivePlacementPlanner(**kwargs)
        with pytest.raises(ValueError, match="finite"):
            planner.tunables()


def test_adaptive_retains_multiple_windows_when_buffer_exceeds_cov_max_samples():
    """Large recorder buffers (e.g. 250 steps > cov_max_samples=128) must retain
    stratified samples across >= 2 windows instead of evicting prior windows."""
    from evenmoe.core.policy import A2A_MEGAMOE

    topo = PlacementTopology(
        num_physical_experts=20, num_local_physical_experts=5, num_groups=1, num_nodes=1
    )
    gen = torch.Generator().manual_seed(23)
    # Fractional-replica committed layout (experts 0..3 each replicated 2x on 2 GPUs).
    committed_p2l = torch.tensor(
        [[0, 1, 4, 5, 6, 0, 2, 7, 8, 9, 1, 3, 10, 11, 12, 2, 3, 13, 14, 15]],
        dtype=torch.int64,
    )
    cur = snapshots(committed_p2l)
    planner = AdaptivePlacementPlanner(
        min_rows_per_slot=0.0,
        recent_checks=2,
        cov_min_samples=8,
        cov_max_samples=32,
        **GATE_OFF,
    )
    moved_total = 0
    for _ in range(3):
        # 80 samples per window >> cov_max_samples=32!
        win = torch.randint(40, 70, (80, 1, 16), generator=gen).double()
        win[:, :, 0] *= 15.0  # dominant straggler (> 1/4 share)
        plan = planner.plan(
            PlacementRequest(
                stats=PlacementStats(logical_count=win),
                topology=topo,
                policy=PlacementPolicyConfig(
                    name="adaptive", metadata={"a2a_backend": A2A_MEGAMOE}
                ),
                current=cur,
            )
        )
        moved_total += plan.metadata["moved_slots"]
        cur = snapshots(plan.physical_to_logical_map)
    # Verify multiple distinct windows were retained and fractional layout migrated.
    retained_wids = {wid for _, wid, _, _ in planner._samples}
    assert len(retained_wids) >= 2
    assert moved_total > 0
