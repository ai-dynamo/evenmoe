# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the EasyBalance complementary microbatch pairing planner."""

from __future__ import annotations

import pytest
import torch

from evenmoe.scheduling import (
    EasyBalanceScheduler,
    PendingMicrobatch,
    compute_imbalance_ratio,
)


@pytest.mark.unit
def test_complementary_pairing_reduces_imbalance():
    sched = EasyBalanceScheduler(world_size=4)
    # Distinct batch_ids (independent microbatches at layer 0)
    pending = [
        PendingMicrobatch(0, 0, (1000, 0, 0, 0)),
        PendingMicrobatch(1, 0, (0, 1000, 0, 0)),
        PendingMicrobatch(2, 0, (0, 0, 1000, 0)),
        PendingMicrobatch(3, 0, (0, 0, 0, 1000)),
    ]
    steps = sched.schedule(pending, max_joint_items=4)
    assert len(steps) == 1
    assert steps[0].combined_rank_loads == (1000, 1000, 1000, 1000)
    assert steps[0].imbalance_ratio == pytest.approx(1.0)


@pytest.mark.unit
def test_default_max_joint_items_two_and_deterministic_greedy():
    sched = EasyBalanceScheduler(world_size=4)
    # Four single-rank-skewed microbatches with default max_joint_items=2
    # must form two balanced 2-item steps (imbalance 4.0 -> 2.0 each).
    pending = [
        PendingMicrobatch(0, 0, (1000, 0, 0, 0)),
        PendingMicrobatch(1, 0, (0, 1000, 0, 0)),
        PendingMicrobatch(2, 0, (0, 0, 1000, 0)),
        PendingMicrobatch(3, 0, (0, 0, 0, 1000)),
    ]
    steps = sched.schedule(pending)  # default max_joint_items=2
    assert len(steps) == 2
    assert all(len(s.scheduled_pairs) == 2 for s in steps)
    assert all(s.imbalance_ratio == pytest.approx(2.0) for s in steps)
    # Reversed input order yields the same deterministic grouping via ID tie-break.
    steps_rev = sched.schedule(list(reversed(pending)))
    assert [s.scheduled_pairs for s in steps_rev] == [s.scheduled_pairs for s in steps]


@pytest.mark.unit
def test_max_joint_items_one_disables_merging():
    sched = EasyBalanceScheduler(world_size=2)
    pending = [
        PendingMicrobatch(0, 0, (900, 100)),
        PendingMicrobatch(1, 0, (100, 900)),
    ]
    steps = sched.schedule(pending, max_joint_items=1)
    assert len(steps) == 2
    assert [s.scheduled_pairs for s in steps] == [((0, 0),), ((1, 0),)]
    assert all(s.imbalance_ratio == pytest.approx(1.8) for s in steps)


@pytest.mark.unit
def test_eight_rank_pair_smoothing_and_conservation():
    sched = EasyBalanceScheduler(world_size=8)
    raw = [
        (0, 0, [1000, 100, 50, 50, 50, 50, 50, 50]),
        (1, 0, [50, 50, 50, 50, 50, 50, 100, 1000]),
        (2, 0, [50, 900, 100, 50, 50, 50, 50, 50]),
        (3, 0, [50, 50, 50, 50, 50, 100, 900, 50]),
    ]
    raw_ratios = [compute_imbalance_ratio(r[2]) for r in raw]
    steps = sched.schedule(raw, max_joint_items=2)
    assert len(steps) == 2
    # Exact analytical paired ratios:
    #   (0,0)+(1,0) -> max=1050, mean=350 -> 3.0
    #   (2,0)+(3,0) -> max=950,  mean=325 -> 950/325
    assert steps[0].scheduled_pairs == ((0, 0), (1, 0))
    assert steps[0].imbalance_ratio == pytest.approx(1050.0 / 350.0)
    assert steps[1].scheduled_pairs == ((2, 0), (3, 0))
    assert steps[1].imbalance_ratio == pytest.approx(950.0 / 325.0)
    assert max(s.imbalance_ratio for s in steps) < min(raw_ratios)

    # Exact token-load conservation across all ranks
    total_before = [sum(row[2][r] for row in raw) for r in range(8)]
    total_after = [sum(s.combined_rank_loads[r] for s in steps) for r in range(8)]
    assert total_before == total_after
    # All items scheduled once
    seen = sorted(pair for s in steps for pair in s.scheduled_pairs)
    assert seen == [(0, 0), (1, 0), (2, 0), (3, 0)]


@pytest.mark.unit
def test_same_batch_cross_layer_dependency_guard():
    sched = EasyBalanceScheduler(world_size=2)
    # Layers 0 and 1 belong to the SAME batch_id=0 (data dependency).
    same_batch = [
        PendingMicrobatch(0, 0, (900, 100)),
        PendingMicrobatch(0, 1, (100, 900)),
    ]
    # Default forbids merging layers of the same batch.
    guarded = sched.schedule(same_batch, max_joint_items=2)
    assert len(guarded) == 2
    assert [s.scheduled_pairs for s in guarded] == [((0, 0),), ((0, 1),)]

    # Explicit opt-in permits offline upper-bound cross-layer study.
    relaxed = sched.schedule(
        same_batch, max_joint_items=2, allow_same_batch_cross_layer=True
    )
    assert len(relaxed) == 1
    assert relaxed[0].combined_rank_loads == (1000, 1000)
    assert relaxed[0].imbalance_ratio == pytest.approx(1.0)


@pytest.mark.unit
def test_already_balanced_items_stay_separate():
    sched = EasyBalanceScheduler(world_size=2)
    steps = sched.schedule([(0, 0, (5, 5)), (1, 0, (5, 5))], max_joint_items=2)
    assert len(steps) == 2
    assert all(s.imbalance_ratio == pytest.approx(1.0) for s in steps)


@pytest.mark.unit
def test_zero_load_filtering_and_opt_in_retention():
    sched = EasyBalanceScheduler(world_size=2)
    assert sched.schedule([]) == []

    # Default drop_zero_load=True filters empty items cleanly
    assert sched.schedule([(0, 0, (0, 0))]) == []
    mixed = sched.schedule(
        [(0, 0, (900, 100)), (1, 0, (100, 900)), (2, 0, (0, 0))],
        max_joint_items=2,
    )
    assert len(mixed) == 1
    assert mixed[0].scheduled_pairs == ((0, 0), (1, 0))
    assert mixed[0].combined_rank_loads == (1000, 1000)

    # Opt-in drop_zero_load=False preserves zero-load items with ratio 1.0
    kept = sched.schedule([(0, 0, (0, 0))], drop_zero_load=False)
    assert len(kept) == 1
    assert kept[0].scheduled_pairs == ((0, 0),)
    assert kept[0].imbalance_ratio == pytest.approx(1.0)


@pytest.mark.unit
def test_imbalance_ratio_preserves_full_float_precision():
    sched = EasyBalanceScheduler(world_size=3)
    steps = sched.schedule([(0, 0, (10, 0, 0))])
    assert len(steps) == 1
    # Exact 3.0 (10 / (10/3)) vs non-terminating fraction: (10, 1, 1) -> mean=4, max=10 -> 2.5
    # Use (10, 2, 1): total=13, mean=13/3, ratio = 30/13 = 2.3076923076923075 (not rounded to 4 dp)
    steps2 = sched.schedule([(0, 0, (10, 2, 1))])
    expected = 30.0 / 13.0
    assert steps2[0].imbalance_ratio == pytest.approx(expected, rel=1e-12)
    assert steps2[0].imbalance_ratio != round(expected, 4)


@pytest.mark.unit
def test_schedule_layer_matrix_default_vs_fixed_batch():
    sched = EasyBalanceScheduler(world_size=2)
    mat = torch.tensor([[900, 100], [100, 900]], dtype=torch.int64)

    # Default batch_id=None models independent pipelined rows (batch_id=layer_id).
    steps = sched.schedule_layer_matrix(mat, max_joint_items=2)
    assert len(steps) == 1
    assert steps[0].scheduled_pairs == ((0, 0), (1, 1))
    assert steps[0].combined_rank_loads == (1000, 1000)
    assert steps[0].imbalance_ratio == pytest.approx(1.0)

    # Explicit fixed batch_id=0 respects allow_same_batch_cross_layer=False.
    steps_same = sched.schedule_layer_matrix(mat, batch_id=0, max_joint_items=2)
    assert len(steps_same) == 2
    assert [s.scheduled_pairs for s in steps_same] == [((0, 0),), ((0, 1),)]


@pytest.mark.unit
def test_validation_errors():
    with pytest.raises(ValueError, match="world_size"):
        EasyBalanceScheduler(world_size=0)
    with pytest.raises(ValueError, match="world_size"):
        EasyBalanceScheduler(world_size=True)  # type: ignore[arg-type]

    sched = EasyBalanceScheduler(world_size=2)
    with pytest.raises(ValueError, match="max_joint_items"):
        sched.schedule([], max_joint_items=0)
    with pytest.raises(ValueError, match="Expected 2 rank loads"):
        sched.schedule([(0, 0, (1, 2, 3))])
    with pytest.raises(ValueError, match="non-negative"):
        sched.schedule([(0, 0, (10, -1))])
    with pytest.raises(ValueError, match="Duplicate"):
        sched.schedule([(0, 0, (10, 20)), (0, 0, (20, 10))])
    with pytest.raises(ValueError, match="Duplicate"):
        sched.schedule([(0, 0, (0, 0)), (0, 0, (0, 0))])
    with pytest.raises(ValueError, match="integer"):
        sched.schedule([(0, 0, (3.7, 1))])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="integer"):
        sched.schedule([(0, 0, (True, 1))])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="integer dtype"):
        sched.schedule([(0, 0, torch.tensor([3.7, 1.0], dtype=torch.float32))])
    with pytest.raises(ValueError, match="integer dtype"):
        sched.schedule_layer_matrix(torch.tensor([[1.5, 2.5]], dtype=torch.float32))
    with pytest.raises(ValueError, match="integer"):
        sched.schedule([(0.5, 0, (1, 2))])  # type: ignore[list-item]
