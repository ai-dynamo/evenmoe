# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Midhat Nashar. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the EasyBalance cross-layer microbatch scheduler."""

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
    pending = [
        PendingMicrobatch(0, 0, (1000, 0, 0, 0)),
        PendingMicrobatch(0, 1, (0, 1000, 0, 0)),
        PendingMicrobatch(0, 2, (0, 0, 1000, 0)),
        PendingMicrobatch(0, 3, (0, 0, 0, 1000)),
    ]
    steps = sched.schedule(pending, max_joint_items=4)
    assert len(steps) == 1
    assert steps[0].combined_rank_loads == (1000, 1000, 1000, 1000)
    assert steps[0].imbalance_ratio == 1.0


@pytest.mark.unit
def test_eight_rank_pair_smoothing_and_conservation():
    sched = EasyBalanceScheduler(world_size=8)
    raw = [
        (0, 0, [1000, 100, 50, 50, 50, 50, 50, 50]),
        (0, 1, [50, 50, 50, 50, 50, 50, 100, 1000]),
        (1, 0, [50, 900, 100, 50, 50, 50, 50, 50]),
        (1, 1, [50, 50, 50, 50, 50, 100, 900, 50]),
    ]
    raw_mean = sum(compute_imbalance_ratio(r[2]) for r in raw) / len(raw)
    steps = sched.schedule(raw, max_joint_items=2)
    assert len(steps) == 2
    paired_mean = sum(s.imbalance_ratio for s in steps) / len(steps)
    assert paired_mean < raw_mean * 0.65
    # Exact token-load conservation across all ranks
    total_before = [sum(row[2][r] for row in raw) for r in range(8)]
    total_after = [sum(s.combined_rank_loads[r] for s in steps) for r in range(8)]
    assert total_before == total_after
    # All items scheduled once
    seen = sorted(pair for s in steps for pair in s.scheduled_pairs)
    assert seen == [(0, 0), (0, 1), (1, 0), (1, 1)]


@pytest.mark.unit
def test_tensor_input_and_edge_cases():
    sched = EasyBalanceScheduler(world_size=2)
    assert sched.schedule([]) == []

    # All-zero load item handles cleanly without division by zero
    zero_steps = sched.schedule([(0, 0, (0, 0))])
    assert len(zero_steps) == 1
    assert zero_steps[0].imbalance_ratio == 1.0

    # Tensor matrix wrapper matches tuple input
    mat = torch.tensor([[900, 100], [100, 900]], dtype=torch.int64)
    steps = sched.schedule_layer_matrix(mat, max_joint_items=2)
    assert len(steps) == 1
    assert steps[0].combined_rank_loads == (1000, 1000)
    assert steps[0].imbalance_ratio == 1.0


@pytest.mark.unit
def test_validation_errors():
    with pytest.raises(ValueError, match="world_size"):
        EasyBalanceScheduler(world_size=0)
    sched = EasyBalanceScheduler(world_size=2)
    with pytest.raises(ValueError, match="max_joint_items"):
        sched.schedule([], max_joint_items=0)
    with pytest.raises(ValueError, match="Expected 2 rank loads"):
        sched.schedule([(0, 0, (1, 2, 3))])
    with pytest.raises(ValueError, match="non-negative"):
        sched.schedule([(0, 0, (10, -1))])
