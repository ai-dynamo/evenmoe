# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline covariance-aware placement for a single EP node."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from evenmoe.core.l1 import PlacementPlanner
from evenmoe.core.types import PlacementPlan, PlacementPolicyConfig, PlacementRequest
from evenmoe.policies.l1.eplb.algorithms.deepseek import rebalance_experts, replicate_experts

# Absolute reduction in held-out max/mean rank load required to replace EPLB.
_MIN_GAIN = 0.002


class StaticCovPlacementPlanner(PlacementPlanner):
    """Fit a fixed placement from a history of EP-wide logical counts.

    Stack one global histogram per observation in [samples, layers, experts]
    order. The planner runs once on CPU and retains no history between calls.
    """

    name = "static_cov"

    @torch.no_grad()
    def plan(self, request: PlacementRequest) -> PlacementPlan:
        policy = PlacementPolicyConfig.from_value(request.policy)
        if policy.name != self.name:
            raise ValueError(f"StaticCovPlacementPlanner received policy {policy.name!r}.")

        topology = request.topology
        physical = topology.num_physical_experts
        capacity = topology.num_local_physical_experts
        if topology.num_nodes != 1:
            raise ValueError("static_cov requires a single node.")
        if topology.active_ranks is not None:
            active = torch.as_tensor(topology.active_ranks, device="cpu")
            if active.shape != (physical // capacity,) or not (active == 1).all():
                raise ValueError("static_cov requires all EP ranks to be active.")

        with torch.device("cpu"):
            samples = _load_samples(request.stats.logical_count)
            if physical < samples.shape[-1]:
                raise ValueError("static_cov requires at least one physical slot per expert.")
            # Cross-fit both policies on consecutive windows before refitting
            # on the full trace. Each fold gets equal weight for odd lengths.
            half = samples.shape[1] // 2
            first, second = samples[:, :half], samples[:, half:]
            base_a, cov_a = _heldout_scores(first, second, physical, capacity)
            base_b, cov_b = _heldout_scores(second, first, physical, capacity)
            base_score = (base_a + base_b) / 2
            cov_score = (cov_a + cov_b) / 2
            use_cov = cov_score + _MIN_GAIN < base_score
            baseline, base_counts = _eplb(samples, physical, capacity)
            candidate, cov_counts = _covariance_pack(samples, physical, capacity)
            placement = torch.where(use_cov[:, None], candidate, baseline)
            counts = torch.where(use_cov[:, None], cov_counts, base_counts)
            return PlacementPlan(
                physical_to_logical_map=placement,
                logical_to_all_physical_map=_inverse_map(placement, counts),
                logical_to_physical_count=counts,
                metadata={
                    "requested_policy": self.name,
                    "resolved_policy": self.name,
                    "covariance_layers": use_cov,
                    "validation_gain": base_score - cov_score,
                },
            )


def _load_samples(logical_count: Tensor | None) -> Tensor:
    if logical_count is None:
        raise ValueError("static_cov requires logical_count.")
    counts = torch.as_tensor(logical_count, device="cpu")
    if counts.ndim != 3 or counts.shape[0] < 2 or counts.numel() == 0:
        raise ValueError("static_cov needs [samples, layers, experts] with at least two samples.")
    if counts.is_complex():
        raise ValueError("static_cov requires real counts.")
    x = counts.to(torch.float64).transpose(0, 1)
    # DeepSeek EPLB casts the aggregated weights to float32.
    if (x < 0).any() or not x.sum(dim=(1, 2)).float().isfinite().all():
        raise ValueError("static_cov requires finite, nonnegative counts and totals.")
    return x.contiguous()


def _eplb(x: Tensor, physical: int, capacity: int) -> tuple[Tensor, Tensor]:
    placement, _, counts = rebalance_experts(
        weight=x.sum(dim=1),
        num_replicas=physical,
        num_groups=1,
        num_nodes=1,
        num_gpus=physical // capacity,
        enable_hierarchical=False,
    )
    return placement, counts


def _imbalance(x: Tensor, placement: Tensor, counts: Tensor, capacity: int) -> Tensor:
    """Mean max/mean rank load over nonempty windows, assuming even replica use."""
    layers, samples, _ = x.shape
    slots = (x / counts[:, None]).gather(2, placement[:, None].expand(-1, samples, -1))
    load = slots.reshape(layers, samples, -1, capacity).sum(dim=-1)
    mean = load.mean(dim=-1)
    nonempty = mean > 0
    ratios = load.amax(dim=-1) / mean.masked_fill(~nonempty, 1)
    # An entirely idle layer is balanced under either placement.
    windows = nonempty.sum(dim=1)
    return torch.where(windows > 0, ratios.sum(dim=1) / windows.clamp_min(1), 1)


def _heldout_scores(
    train: Tensor, test: Tensor, physical: int, capacity: int
) -> tuple[Tensor, Tensor]:
    baseline, base_counts = _eplb(train, physical, capacity)
    candidate, cov_counts = _covariance_pack(train, physical, capacity)
    return (
        _imbalance(test, baseline, base_counts, capacity),
        _imbalance(test, candidate, cov_counts, capacity),
    )


def _covariance_pack(x: Tensor, physical: int, capacity: int) -> tuple[Tensor, Tensor]:
    layers, samples, experts = x.shape
    ranks = physical // capacity
    mean = x.mean(dim=1)
    score = mean + x.std(dim=1, unbiased=False)
    # Allocate extra slots to bursty experts. Break priority ties by expert id.
    ids, _, replicas = replicate_experts(score, physical)
    ids = ids.sort(dim=1).values
    priority = (score / replicas).gather(1, ids)
    slots = ids.gather(1, priority.argsort(dim=1, descending=True, stable=True))

    # Shrink the covariance towards zero with a prior of 12 observations.
    # Splitting load equally among replicas gives a history for each slot.
    weight = math.sqrt(samples / (samples + 12))
    history = mean[:, None] + weight * (x - mean[:, None])
    vectors = (history / replicas[:, None]).transpose(1, 2).contiguous()

    layer = torch.arange(layers)
    load = x.new_zeros(layers, ranks, samples)
    filled = torch.zeros(layers, ranks, dtype=torch.long)
    present = torch.zeros(layers, ranks, experts, dtype=torch.bool)
    placement = torch.empty_like(slots)
    for expert in slots.unbind(dim=1):
        vector = vectors[layer, expert]
        # The only rank-dependent term in ||load + vector||² - ||load||²
        # is twice the dot product. Avoid co-locating replicas when possible.
        cost = (load * vector[:, None]).sum(dim=-1)
        free = filled < capacity
        fresh = free & ~present[layer, :, expert]
        eligible = torch.where(fresh.any(dim=1, keepdim=True), fresh, free)
        rank = cost.masked_fill(~eligible, math.inf).argmin(dim=1)
        position = rank * capacity + filled[layer, rank]
        placement[layer, position] = expert
        filled[layer, rank] += 1
        load[layer, rank] += vector
        present[layer, rank, expert] = True
    return placement, replicas


def _inverse_map(placement: Tensor, counts: Tensor) -> Tensor:
    """List physical ids in ascending order per expert, padding with -1."""
    layers, physical = placement.shape
    order = placement.argsort(dim=1, stable=True)
    logical = placement.gather(1, order)
    starts = counts.cumsum(dim=1) - counts
    replica = torch.arange(physical) - starts.gather(1, logical)
    inverse = placement.new_full((*counts.shape, int(counts.max())), -1)
    inverse[torch.arange(layers)[:, None], logical, replica] = order
    return inverse
