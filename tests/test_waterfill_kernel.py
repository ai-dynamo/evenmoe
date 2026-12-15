# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""waterfill_select against a host reference, across EP sizes.

Runs on a CUDA device, or on the CPU under ``TRITON_INTERPRET=1``.
"""

from __future__ import annotations

import os

import pytest
import torch

from evenmoe.kernels.ops.waterfill import waterfill_select

pytestmark = pytest.mark.unit

if torch.cuda.is_available():
    _DEVICE = "cuda"
elif os.environ.get("TRITON_INTERPRET") == "1":
    _DEVICE = "cpu"
else:
    _DEVICE = None

_needs_kernel = pytest.mark.skipif(
    _DEVICE is None, reason="requires a CUDA device or TRITON_INTERPRET=1"
)

_U32 = 1 << 32


def _reference(
    rank_load: list[int],
    routed_load: list[int],
    topk_ids: list[list[int]],
    *,
    allow_all_ranks: bool,
    source_rank: int,
    local_preference: float,
    experts_per_rank: int,
) -> list[int]:
    """The kernel's selection, one token at a time on the host."""

    world_size, topk = len(rank_load), len(topk_ids[0])
    numer, denom = max(round(local_preference * 10), 1), 10
    total = sum(rank_load) + sum(routed_load) // topk
    target_total = (total + world_size - 1) // world_size
    weights = []
    for rank, load in enumerate(rank_load):
        weight = max(target_total - load, 0)
        weights.append(weight if rank == source_rank else weight * denom // numer)

    chosen = []
    for token, ids in enumerate(topk_ids):
        valid = [expert for expert in ids if expert >= 0]
        if not valid:
            chosen.append(-1)
            continue
        best_count, best_rank = rank_load[source_rank], source_rank
        if allow_all_ranks:
            candidates = set(range(world_size))
            order = list(range(world_size))
        else:
            order = [min(max(expert // experts_per_rank, 0), world_size - 1) for expert in valid]
            candidates = {source_rank, *order}
        for rank in order:
            if rank_load[rank] * numer < best_count * denom:
                best_count, best_rank = rank_load[rank], rank

        total_weight = sum(weights[rank] for rank in candidates)
        if total_weight <= 0:
            chosen.append(best_rank)
            continue
        seed = (token ^ (source_rank * 0x9E3779B9 % _U32)) % _U32
        seed = (seed * 1664525 + 1013904223) % _U32
        sample = seed % total_weight
        cumulative = 0
        for rank in range(world_size):
            if rank not in candidates:
                continue
            if cumulative <= sample < cumulative + weights[rank]:
                chosen.append(rank)
                break
            cumulative += weights[rank]
    return chosen


@_needs_kernel
@pytest.mark.parametrize("world_size", [4, 6, 8, 12, 24, 32, 40, 64, 72])
@pytest.mark.parametrize("allow_all_ranks", [False, True])
def test_kernel_matches_reference_for_any_ep_size(world_size, allow_all_ranks):
    experts_per_rank, topk, num_tokens = 2, 8, 200
    gen = torch.Generator().manual_seed(world_size)
    topk_ids = torch.randint(0, world_size * experts_per_rank, (num_tokens, topk), generator=gen)
    topk_ids[::7, 1:] = -1  # Some tokens route to a single expert.
    topk_ids[3] = -1  # And one token routes nowhere.
    rank_load = torch.randint(0, 64, (world_size,), generator=gen, dtype=torch.int64)
    routed_load = torch.randint(0, 64, (world_size,), generator=gen, dtype=torch.int64)
    source_rank = world_size - 1  # The highest rank exercises the last mask word.
    options = {
        "allow_all_ranks": allow_all_ranks,
        "source_rank": source_rank,
        "local_preference": 1.1,
        "experts_per_rank": experts_per_rank,
    }

    chosen = waterfill_select(
        rank_load=rank_load.to(_DEVICE),
        routed_load=routed_load.to(_DEVICE),
        topk_ids=topk_ids.to(_DEVICE),
        world_size=world_size,
        **options,
    )

    expected = _reference(rank_load.tolist(), routed_load.tolist(), topk_ids.tolist(), **options)
    assert chosen.cpu().tolist() == expected
