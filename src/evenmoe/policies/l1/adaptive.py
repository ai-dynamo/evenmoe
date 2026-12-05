# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-layer adaptive placement: re-plan a layer when its traffic drifted for good.

A recorded EPLB placement is right for the traffic it was recorded on and
wrong, layer by layer, for traffic from another domain. Which layers drift
depends on the new traffic, so it cannot be decided when the placement is
recorded. This planner decides it online, per layer, every time the framework
asks for a rebalance (a *check*), from the check's window of routed counts and
the windows before it. The planner keeps those windows, so one instance must
serve one model's rebalances in order (EvenMoE builds one per load balancer).

A layer's rank imbalance is max / mean of the routed rows per EP rank, a
logical expert's rows split evenly over its replicas. A layer is re-planned
only when one of three causal confirmations passes:

* fast path, for an abrupt drift that lasts (a domain switch): the layer's
  imbalance under the committed placement exceeds ``drift_threshold`` in this
  window and in the previous one, and a plan fitted on the previous window
  beats the committed placement on this window by ``fast_gain``. The layer is
  re-planned from this window and its history restarts there. A burst inside
  one window does not carry over into the next, so it moves nothing; a switch
  moves a layer once, from the first window entirely after it;
* slow path, for gradual drift: once more than ``recent_checks`` windows are
  in, a layer whose imbalance over everything seen exceeds ``threshold`` is
  re-planned if a plan fitted on the older windows (decaying with half-life
  ``half_life_checks`` checks) beats the committed placement on the recent
  windows by ``min_gain``. The new plan is fitted on all of them;
* covariance path, for stationary-mean burst and co-activation variance: even
  when every rank's long-run mean load is balanced, experts that fire together
  on the same forward passes or burst far above their mean create large
  per-step rank imbalance. Once more than ``recent_checks`` windows and at
  least ``cov_min_samples`` individual forward samples are collected (from the
  same check the slow path starts), any layer not already proposed by the fast
  or slow paths whose per-sample rank imbalance exceeds ``threshold`` is tested
  with window-aligned 2-fold cross-validation using burst-aware replication
  (``mean + cov_beta_std * std``) and fixed-intensity shrinkage covariance
  packing (shrinking sample deviations toward the mean by
  ``sqrt(S / (S + cov_shrinkage))`` and minimising inner products between
  packed expert load histories across nodes and ranks). Per-window median
  held-out gains keep single-window bursts from triggering moves; layers whose
  held-out per-sample gain clears ``max(min_gain, cov_min_gain)`` and
  ``cov_rel_gain`` of the excess enter the cost gate.

A re-plan costs time too, so the confirmed layers then pass a cost gate, in
rows of MoE work (one row is one token routed to one expert on one rank; MoE
time follows the busiest rank's rows):

* re-planning a layer saves its gain times the window's rows per rank for
  each of the next ``horizon_checks`` checks, and costs ``slot_cost_rows`` per
  physical slot whose expert changes;
* the layers worth more than they cost are updated together, and only if
  together they save more than ``update_cost_rows``, the fixed cost of one
  weight update. Small gains wait until they add up.

The defaults correspond to a 70 ms fixed update cost and about 20 us per moved
slot at about 0.2 us of MoE time per routed row on one rank (H20, prefill);
scale the two costs with the hardware and the expert size.

A re-planned layer is relabelled to the committed one before it is returned:
the fresh plan's nodes and ranks are matched to the committed ones that already
hold most of their experts, and within a rank an expert stays in the slot it
already occupies, so the framework moves only what changed. Kept layers keep
their committed replica lists, order included.

A layer is judged only when this window holds ``min_rows_per_slot`` routed
rows per physical slot on average; a window of a few decode steps still joins
the history but moves nothing.

Without a committed placement in ``PlacementRequest.current`` (for example the
startup placement computed from a recorded distribution), with a committed
placement of another physical width (elastic EP scaling), or while some EP
ranks are inactive, it returns the fresh EPLB plan for every layer, identical
to the base EPLB policy, and the history restarts. A request for a subset of
the layers gets the fresh EPLB plan for them and leaves the history alone.

Tunables (constructor arguments, else the environment, read at every plan):

=============================  =====================================  =======
argument                       environment                            default
=============================  =====================================  =======
``threshold``                  ``EVENMOE_ADAPTIVE_THRESHOLD``         1.05
``min_gain``                   ``EVENMOE_ADAPTIVE_MIN_GAIN``          0.03
``drift_threshold``            ``EVENMOE_ADAPTIVE_DRIFT_THRESHOLD``   1.10
``fast_gain``                  ``EVENMOE_ADAPTIVE_FAST_GAIN``         0.05
``recent_checks``              ``EVENMOE_ADAPTIVE_RECENT_CHECKS``     4
``half_life_checks``           ``EVENMOE_ADAPTIVE_HALF_LIFE_CHECKS``  8
``horizon_checks``             ``EVENMOE_ADAPTIVE_HORIZON_CHECKS``    2
``update_cost_rows``           ``EVENMOE_ADAPTIVE_UPDATE_COST_ROWS``  3.6e5
``slot_cost_rows``             ``EVENMOE_ADAPTIVE_SLOT_COST_ROWS``    100
``min_rows_per_slot``          ``EVENMOE_ADAPTIVE_MIN_ROWS_PER_SLOT`` 200
``cov_min_samples``            ``EVENMOE_ADAPTIVE_COV_MIN_SAMPLES``   14
``cov_max_samples``            ``EVENMOE_ADAPTIVE_COV_MAX_SAMPLES``   128
``cov_min_gain``               ``EVENMOE_ADAPTIVE_COV_MIN_GAIN``      0.03
``cov_rel_gain``               ``EVENMOE_ADAPTIVE_COV_REL_GAIN``      0.18
``cov_shrinkage``              ``EVENMOE_ADAPTIVE_COV_SHRINKAGE``     12.0
``cov_beta_std``               ``EVENMOE_ADAPTIVE_COV_BETA_STD``      1.0
``cov_cooldown_samples``       ``EVENMOE_ADAPTIVE_COV_COOLDOWN_SAMPLES`` 32
``cov_check_gap_samples``      ``EVENMOE_ADAPTIVE_COV_CHECK_GAP_SAMPLES`` 32
``base``                       ``EVENMOE_ADAPTIVE_BASE``              auto
=============================  =====================================  =======

``base`` is the EPLB variant of the fresh plans. ``update_cost_rows=0`` and
``slot_cost_rows=0`` turn the cost gate off. ``cov_min_samples=0`` turns the
covariance path off.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from evenmoe.core.l1 import PlacementPlanner
from evenmoe.core.types import (
    PlacementPlan,
    PlacementPolicyConfig,
    PlacementRequest,
    PlacementSnapshot,
)
from evenmoe.policies.l1.eplb.algorithms import (
    EplbAlgorithm,
    compute_algorithm,
    rebalance_experts,
)

logger = logging.getLogger(__name__)

# (argument, environment variable, default, type)
_TUNABLES: tuple[tuple[str, str, float | int, type], ...] = (
    ("threshold", "EVENMOE_ADAPTIVE_THRESHOLD", 1.05, float),
    ("min_gain", "EVENMOE_ADAPTIVE_MIN_GAIN", 0.03, float),
    ("drift_threshold", "EVENMOE_ADAPTIVE_DRIFT_THRESHOLD", 1.10, float),
    ("fast_gain", "EVENMOE_ADAPTIVE_FAST_GAIN", 0.05, float),
    ("recent_checks", "EVENMOE_ADAPTIVE_RECENT_CHECKS", 4, int),
    ("half_life_checks", "EVENMOE_ADAPTIVE_HALF_LIFE_CHECKS", 8.0, float),
    ("horizon_checks", "EVENMOE_ADAPTIVE_HORIZON_CHECKS", 2.0, float),
    ("update_cost_rows", "EVENMOE_ADAPTIVE_UPDATE_COST_ROWS", 3.6e5, float),
    ("slot_cost_rows", "EVENMOE_ADAPTIVE_SLOT_COST_ROWS", 100.0, float),
    ("min_rows_per_slot", "EVENMOE_ADAPTIVE_MIN_ROWS_PER_SLOT", 200.0, float),
    ("cov_min_samples", "EVENMOE_ADAPTIVE_COV_MIN_SAMPLES", 14, int),
    ("cov_max_samples", "EVENMOE_ADAPTIVE_COV_MAX_SAMPLES", 128, int),
    ("cov_min_gain", "EVENMOE_ADAPTIVE_COV_MIN_GAIN", 0.03, float),
    ("cov_rel_gain", "EVENMOE_ADAPTIVE_COV_REL_GAIN", 0.18, float),
    ("cov_shrinkage", "EVENMOE_ADAPTIVE_COV_SHRINKAGE", 12.0, float),
    ("cov_beta_std", "EVENMOE_ADAPTIVE_COV_BETA_STD", 1.0, float),
    ("cov_cooldown_samples", "EVENMOE_ADAPTIVE_COV_COOLDOWN_SAMPLES", 32, int),
    ("cov_check_gap_samples", "EVENMOE_ADAPTIVE_COV_CHECK_GAP_SAMPLES", 32, int),
)
# (tunable, lower bound, whether the bound itself is allowed)
_BOUNDS: tuple[tuple[str, float, bool], ...] = (
    ("threshold", 1.0, True),
    ("drift_threshold", 1.0, True),
    ("min_gain", 0.0, True),
    ("fast_gain", 0.0, True),
    ("recent_checks", 1, True),
    ("half_life_checks", 0.0, False),
    ("horizon_checks", 0.0, True),
    ("update_cost_rows", 0.0, True),
    ("slot_cost_rows", 0.0, True),
    ("min_rows_per_slot", 0.0, True),
    ("cov_min_samples", 0, True),
    ("cov_max_samples", 2, True),
    ("cov_min_gain", 0.0, True),
    ("cov_rel_gain", 0.0, True),
    ("cov_shrinkage", 0.0, True),
    ("cov_beta_std", 0.0, True),
    ("cov_cooldown_samples", 0, True),
    ("cov_check_gap_samples", 0, True),
)
# Matchings up to this size use the exact Hungarian algorithm (pure Python,
# O(n^3)); larger ones a greedy match by overlap, which costs O(n^2 log n).
_EXACT_MATCH_MAX = 16


def rank_imbalance(physical_to_logical: Tensor, count: Tensor, ep_size: int) -> Tensor:
    """Max / mean of the routed rows per EP rank, ``[layers]``.

    ``physical_to_logical`` is ``[layers, physical]``; ``count`` is
    ``[layers, logical]``. Each logical expert's rows split evenly over its
    replicas (the dynamic replica rule's expectation). Layers without rows
    return 1.
    """

    p2l = physical_to_logical.to(torch.int64)
    count = count.to(torch.float64)
    num_layers, num_physical = p2l.shape
    replicas = torch.zeros_like(count)
    replicas.scatter_add_(1, p2l, torch.ones_like(p2l, dtype=count.dtype))
    per_slot = torch.gather(count / replicas.clamp_min(1), 1, p2l)
    per_rank = per_slot.view(num_layers, ep_size, num_physical // ep_size).sum(-1)
    mean = per_rank.mean(-1)
    out = per_rank.max(-1).values / mean.clamp_min(1e-12)
    return torch.where(mean > 0, out, torch.ones_like(out))


def sample_rank_imbalance(physical_to_logical: Tensor, samples: Tensor, ep_size: int) -> Tensor:
    """Mean over samples of per-sample ``max / mean`` rank imbalance, ``[layers]``.

    ``physical_to_logical`` is ``[layers, physical]``; ``samples`` is
    ``[layers, num_samples, logical]``. Each logical expert's load splits
    evenly across its replicas. Samples with zero load return 1.
    """

    p2l = physical_to_logical.to(torch.int64)
    x = samples.to(device=p2l.device, dtype=torch.float64)
    num_layers, num_samples, num_logical = x.shape
    num_physical = p2l.shape[1]
    local = num_physical // ep_size
    replicas = torch.zeros((num_layers, num_logical), dtype=torch.float64, device=p2l.device)
    replicas.scatter_add_(1, p2l, torch.ones_like(p2l, dtype=torch.float64))
    idx = p2l.unsqueeze(1).expand(num_layers, num_samples, num_physical)
    per_slot = torch.gather(x / replicas.clamp_min(1.0).unsqueeze(1), 2, idx)
    per_rank = per_slot.view(num_layers, num_samples, ep_size, local).sum(-1)
    mean = per_rank.mean(-1)
    imb = torch.where(
        mean > 0,
        per_rank.max(-1).values / mean.clamp_min(1e-12),
        torch.ones_like(mean),
    )
    return imb.mean(dim=1)


def _cov_pack_slots_batch(
    shrunk: Tensor,
    slots: Tensor,
    replicas: Tensor,
    num_packs: int,
    capacity: int,
) -> Tensor:
    """Greedily pack replica slots into ``num_packs`` bins to minimise L2 load variance.

    ``shrunk`` is ``[batch, samples, experts]``, ``slots`` is ``[batch, slots]``
    ordered by descending priority, and ``replicas`` is ``[batch, experts]``.
    Each step picks the non-full pack with the smallest inner product against
    the slot's load history, preferring packs that do not yet hold the expert.
    """

    batch, num_samples, num_experts = shrunk.shape
    num_slots = slots.shape[1]
    ar = torch.arange(batch)
    evec = (shrunk / replicas.to(shrunk.dtype).unsqueeze(1)).transpose(1, 2).contiguous()
    svec = evec[ar.unsqueeze(1), slots]
    pack_load = torch.zeros((batch, num_packs, num_samples), dtype=shrunk.dtype)
    pack_cnt = torch.zeros((batch, num_packs), dtype=torch.int64)
    has_expert = torch.zeros((batch, num_packs, num_experts), dtype=torch.bool)
    out = torch.empty((batch, num_slots), dtype=torch.int64)
    inf = float("inf")
    for t in range(num_slots):
        expert = slots[:, t]
        vec = svec[:, t]
        dots = (pack_load * vec.unsqueeze(1)).sum(dim=-1)
        full = pack_cnt >= capacity
        dup = has_expert[ar, :, expert]
        has_fresh = ((~full) & (~dup)).any(dim=-1, keepdim=True)
        masked = dots.masked_fill(full, inf).masked_fill(has_fresh & dup, inf)
        pack = masked.argmin(dim=-1)
        pos = pack * capacity + pack_cnt[ar, pack]
        out[ar, pos] = expert
        pack_cnt[ar, pack] += 1
        pack_load[ar, pack] += vec
        has_expert[ar, pack, expert] = True
    return out


def _allocate_and_sort_slots(score: Tensor, num_physical: int) -> tuple[Tensor, Tensor]:
    """D'Hondt replica allocation and priority-sorted slot ids for ``[batch, experts]``."""

    batch, num_experts = score.shape
    replicas = torch.ones((batch, num_experts), dtype=torch.int64)
    ar = torch.arange(batch)
    for _ in range(num_physical - num_experts):
        pick = (score / replicas.to(score.dtype)).argmax(dim=-1)
        replicas[ar, pick] += 1
    slots = torch.empty((batch, num_physical), dtype=torch.int64)
    expert_ids = torch.arange(num_experts, dtype=torch.int64)
    for b in range(batch):
        s_b = torch.repeat_interleave(expert_ids, replicas[b])
        w_b = score[b, s_b] / replicas[b, s_b].to(score.dtype)
        slots[b] = s_b[torch.argsort(-w_b, stable=True)]
    return slots, replicas


def covariance_pack_layers(
    samples: Tensor,
    num_physical: int,
    ep_size: int,
    *,
    num_nodes: int = 1,
    num_groups: int | None = None,
    hierarchical: bool = False,
    beta_std: float = 1.0,
    shrinkage: float = 12.0,
) -> Tensor:
    """Burst- and covariance-aware L1 placement for ``samples`` of shape ``[layers, S, E]``.

    Allocates redundant replicas by ``mean + beta_std * std`` (D'Hondt) so
    bursty experts receive extra replicas, then packs replicas using
    fixed-intensity shrunk per-sample load vectors to balance means while
    placing co-activated experts on distinct nodes and ranks.
    """

    x = samples.to("cpu", torch.float64)
    batch, num_samples, num_experts = x.shape
    if num_physical < num_experts:
        raise ValueError(
            f"covariance_pack_layers needs num_physical ({num_physical}) >= "
            f"num_experts ({num_experts})."
        )
    if ep_size < 1 or num_physical % ep_size != 0:
        raise ValueError(
            f"covariance_pack_layers needs ep_size >= 1 dividing num_physical "
            f"({num_physical}), got {ep_size}."
        )
    local = num_physical // ep_size
    effective_nodes = num_nodes if num_nodes > 1 and ep_size % num_nodes == 0 else 1
    mu = x.mean(dim=1)
    sd = x.std(dim=1, unbiased=False)
    score = mu + beta_std * sd
    a = math.sqrt(num_samples / (num_samples + shrinkage)) if shrinkage > 0.0 else 1.0
    shrunk = mu.unsqueeze(1) + a * (x - mu.unsqueeze(1))

    if (
        hierarchical
        and effective_nodes > 1
        and num_groups is not None
        and num_groups > 1
        and num_groups % effective_nodes == 0
        and num_experts % num_groups == 0
        and num_physical % effective_nodes == 0
    ):
        # Pack expert groups onto nodes first (preserving group-limited routing),
        # then replicate and covariance-pack within each node.
        group_size = num_experts // num_groups
        groups_per_node = num_groups // effective_nodes
        per_node_experts = num_experts // effective_nodes
        per_node_physical = num_physical // effective_nodes
        ranks_per_node = ep_size // effective_nodes
        group_x = x.view(batch, num_samples, num_groups, group_size).sum(-1)
        group_mu = group_x.mean(dim=1)
        group_sd = group_x.std(dim=1, unbiased=False)
        group_score = group_mu + beta_std * group_sd
        group_shrunk = group_mu.unsqueeze(1) + a * (group_x - group_mu.unsqueeze(1))
        group_slots = torch.argsort(-group_score, dim=-1, stable=True)
        group_rc = torch.ones((batch, num_groups), dtype=torch.int64)
        node_groups = _cov_pack_slots_batch(
            group_shrunk, group_slots, group_rc, effective_nodes, groups_per_node
        )
        # Map each node's packed groups back to logical expert ids: [B, num_nodes, per_node_experts]
        offsets = torch.arange(group_size, dtype=torch.int64)
        node_experts = (
            node_groups.view(batch, effective_nodes, groups_per_node).unsqueeze(-1) * group_size
            + offsets
        ).view(batch * effective_nodes, per_node_experts)
        flat_x = x.repeat_interleave(effective_nodes, dim=0)
        node_x = torch.gather(flat_x, 2, node_experts.unsqueeze(1).expand(-1, num_samples, -1))
        node_mu = node_x.mean(dim=1)
        node_sd = node_x.std(dim=1, unbiased=False)
        node_score = node_mu + beta_std * node_sd
        node_shrunk = node_mu.unsqueeze(1) + a * (node_x - node_mu.unsqueeze(1))
        local_slots, local_rc = _allocate_and_sort_slots(node_score, per_node_physical)
        packed_local = _cov_pack_slots_batch(
            node_shrunk, local_slots, local_rc, ranks_per_node, local
        )
        global_ids = torch.gather(node_experts, 1, packed_local)
        return global_ids.view(batch, num_physical)

    slots, replicas = _allocate_and_sort_slots(score, num_physical)
    if effective_nodes <= 1:
        return _cov_pack_slots_batch(shrunk, slots, replicas, ep_size, local)

    per_node = num_physical // effective_nodes
    ranks_per_node = ep_size // effective_nodes
    node_packed = _cov_pack_slots_batch(shrunk, slots, replicas, effective_nodes, per_node)
    node_slots = node_packed.view(batch * effective_nodes, per_node)
    shrunk_n = shrunk.repeat_interleave(effective_nodes, dim=0)
    replicas_n = replicas.repeat_interleave(effective_nodes, dim=0)
    rank_packed = _cov_pack_slots_batch(shrunk_n, node_slots, replicas_n, ranks_per_node, local)
    return rank_packed.view(batch, num_physical)


def _assignment(weight: list[list[int]]) -> list[int]:
    """Maximum-weight perfect matching, rows to columns (Hungarian, O(n^3))."""

    n = len(weight)
    big = max((max(row) for row in weight), default=0)
    cost = [[big - w for w in row] for row in weight]
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], float("inf"), 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    match = [0] * n
    for j in range(1, n + 1):
        if p[j]:
            match[p[j] - 1] = j - 1
    return match


def _match(weight: list[list[int]]) -> list[int]:
    """Rows to columns, maximizing the summed weight: exact when small, greedy when large."""

    n = len(weight)
    if n <= _EXACT_MATCH_MAX:
        return _assignment(weight)
    order = sorted((-weight[i][j], i, j) for i in range(n) for j in range(n))
    match, taken = [-1] * n, [False] * n
    for _, i, j in order:
        if match[i] < 0 and not taken[j]:
            match[i], taken[j] = j, True
    return match


def _overlap(a: list[int], b: list[int]) -> int:
    """Experts two slot lists share, counting replicas."""

    left: dict[int, int] = {}
    for e in a:
        left[e] = left.get(e, 0) + 1
    hit = 0
    for e in b:
        if left.get(e, 0) > 0:
            left[e] -= 1
            hit += 1
    return hit


def relabel_to_committed(
    fresh: list[int], committed: list[int], *, ep_size: int, num_nodes: int = 1
) -> list[int]:
    """Re-express one layer's fresh placement with minimal weight movement.

    Nodes are interchangeable, ranks within a node, and slots within a rank.
    So the fresh plan's nodes are matched to the committed nodes holding most
    of their experts, then each node's rank groups to the matched node's
    ranks, and an expert already present on its new rank keeps its slot. The
    result has exactly the fresh plan's per-rank expert multisets, only on
    different nodes, ranks and slots.
    """

    num_physical = len(fresh)
    local = num_physical // ep_size
    effective_nodes = num_nodes if num_nodes > 1 and ep_size % num_nodes == 0 else 1
    ranks_per_node = ep_size // effective_nodes
    groups_new = [fresh[r * local : (r + 1) * local] for r in range(ep_size)]
    groups_old = [committed[r * local : (r + 1) * local] for r in range(ep_size)]

    def node_ranks(node: int) -> list[int]:
        return list(range(node * ranks_per_node, (node + 1) * ranks_per_node))

    def node_slots(groups: list[list[int]], node: int) -> list[int]:
        return [e for r in node_ranks(node) for e in groups[r]]

    node_target = _match(
        [
            [
                _overlap(node_slots(groups_new, a), node_slots(groups_old, b))
                for b in range(effective_nodes)
            ]
            for a in range(effective_nodes)
        ]
    )
    target = [0] * ep_size
    for node_new, node_old in enumerate(node_target):
        new_ranks, old_ranks = node_ranks(node_new), node_ranks(node_old)
        weight = [[_overlap(groups_new[a], groups_old[b]) for b in old_ranks] for a in new_ranks]
        for i, j in enumerate(_match(weight)):
            target[new_ranks[i]] = old_ranks[j]

    out = [0] * num_physical
    for new_rank, rank in enumerate(target):
        old = groups_old[rank]
        pending: dict[int, int] = {}
        for e in groups_new[new_rank]:
            pending[e] = pending.get(e, 0) + 1
        slots: list[int | None] = [None] * local
        for s, e in enumerate(old):
            if pending.get(e, 0) > 0:
                slots[s] = e
                pending[e] -= 1
        rest = [e for e, n in sorted(pending.items()) for _ in range(n)]
        it = iter(rest)
        for s in range(local):
            if slots[s] is None:
                slots[s] = next(it)
        out[rank * local : (rank + 1) * local] = slots  # type: ignore[assignment]
    return out


def maps_from_physical_to_logical(
    physical_to_logical: Tensor, num_logical: int
) -> tuple[Tensor, Tensor]:
    """``(logical_to_all_physical_map, logical_to_physical_count)`` of a placement.

    Replicas are listed in ascending physical id and padded with -1 to the
    largest replica count, the layout of the EPLB algorithms' output.
    """

    p2l = physical_to_logical.to(torch.int64).cpu()
    num_layers, num_physical = p2l.shape
    count = torch.zeros(num_layers, num_logical, dtype=torch.int64)
    count.scatter_add_(1, p2l, torch.ones_like(p2l))
    width = max(int(count.max()), 1)
    # Sort slots by (logical, physical); a slot's rank among its logical
    # expert's replicas is its position minus the expert's first position.
    phys = torch.arange(num_physical).expand(num_layers, num_physical)
    order = torch.argsort(p2l * num_physical + phys, dim=1)
    logical_sorted = torch.gather(p2l, 1, order)
    start = torch.cumsum(count, dim=1) - count
    slot_rank = torch.arange(num_physical).expand(num_layers, num_physical) - torch.gather(
        start, 1, logical_sorted
    )
    l2p = torch.full((num_layers, num_logical, width), -1, dtype=torch.int64)
    layer_idx = torch.arange(num_layers).unsqueeze(1).expand(num_layers, num_physical)
    l2p[layer_idx, logical_sorted, slot_rank] = order
    return l2p, count


@dataclass(frozen=True)
class AdaptiveTunables:
    """The adaptive planner's tunables, resolved for one plan."""

    threshold: float
    min_gain: float
    drift_threshold: float
    fast_gain: float
    recent_checks: int
    half_life_checks: float
    horizon_checks: float
    update_cost_rows: float
    slot_cost_rows: float
    min_rows_per_slot: float
    cov_min_samples: int
    cov_max_samples: int
    cov_min_gain: float
    cov_rel_gain: float
    cov_shrinkage: float
    cov_beta_std: float
    cov_cooldown_samples: int
    cov_check_gap_samples: int
    base: str


class AdaptivePlacementPlanner(PlacementPlanner):
    """Keep each layer's committed placement unless its traffic drifted for good."""

    name = "adaptive"
    logical_count = "global"
    # plan() keeps layers whose traffic still fits the committed placement.
    uses_committed_placement = True

    def __init__(
        self,
        *,
        threshold: float | None = None,
        min_gain: float | None = None,
        drift_threshold: float | None = None,
        fast_gain: float | None = None,
        recent_checks: int | None = None,
        half_life_checks: float | None = None,
        horizon_checks: float | None = None,
        update_cost_rows: float | None = None,
        slot_cost_rows: float | None = None,
        min_rows_per_slot: float | None = None,
        cov_min_samples: int | None = None,
        cov_max_samples: int | None = None,
        cov_min_gain: float | None = None,
        cov_rel_gain: float | None = None,
        cov_shrinkage: float | None = None,
        cov_beta_std: float | None = None,
        cov_cooldown_samples: int | None = None,
        cov_check_gap_samples: int | None = None,
        base: str | None = None,
    ) -> None:
        self._overrides: dict[str, float | int | None] = {
            "threshold": threshold,
            "min_gain": min_gain,
            "drift_threshold": drift_threshold,
            "fast_gain": fast_gain,
            "recent_checks": recent_checks,
            "half_life_checks": half_life_checks,
            "horizon_checks": horizon_checks,
            "update_cost_rows": update_cost_rows,
            "slot_cost_rows": slot_cost_rows,
            "min_rows_per_slot": min_rows_per_slot,
            "cov_min_samples": cov_min_samples,
            "cov_max_samples": cov_max_samples,
            "cov_min_gain": cov_min_gain,
            "cov_rel_gain": cov_rel_gain,
            "cov_shrinkage": cov_shrinkage,
            "cov_beta_std": cov_beta_std,
            "cov_cooldown_samples": cov_cooldown_samples,
            "cov_check_gap_samples": cov_check_gap_samples,
        }
        self._base = base
        self._plans_without_committed = 0
        # Routed counts seen so far, [layers, logical] each: the decayed sum of
        # the windows older than the recent ones, and the recent windows.
        self._history: Tensor | None = None
        self._recent: deque[Tensor] = deque()
        # Per-sample normalised load history for covariance/burst-aware packing:
        # (sample_seq, window_id, normalised_counts[layers, logical], active_mask[layers]).
        self._samples: deque[tuple[int, int, Tensor, Tensor]] = deque()
        self._sample_seq: int = 0
        self._window_id: int = 0
        self._cov_reset_seq: dict[int, int] = {}
        self._cov_last_check_seq: int = -(10**9)
        self._cov_last_move_seq: int = -(10**9)
        self._cov_moves: int = 0

    def tunables(self) -> AdaptiveTunables:
        """The tunables the next plan uses (constructor, else environment, else default)."""

        values: dict[str, float | int] = {}
        for name, env, default, kind in _TUNABLES:
            value = self._overrides[name]
            values[name] = kind(os.environ.get(env, default)) if value is None else kind(value)
        for name, bound, inclusive in _BOUNDS:
            value = values[name]
            if value < bound or (value == bound and not inclusive):
                rule = ">=" if inclusive else ">"
                raise ValueError(f"Adaptive placement needs {name} {rule} {bound}, got {value}.")
        if values["cov_min_samples"] > 0 and values["cov_max_samples"] < values["cov_min_samples"]:
            raise ValueError(
                f"Adaptive placement needs cov_max_samples ({values['cov_max_samples']}) >= "
                f"cov_min_samples ({values['cov_min_samples']})."
            )
        base = self._base or os.environ.get("EVENMOE_ADAPTIVE_BASE", "auto")
        if base != "auto" and base not in EplbAlgorithm.__members__:
            raise ValueError(
                f"Adaptive placement base {base!r} is not an EPLB variant; use 'auto' or one of "
                f"{sorted(EplbAlgorithm.__members__)}."
            )
        return AdaptiveTunables(base=base, **values)  # type: ignore[arg-type]

    def reset(self) -> None:
        """Forget the routed counts seen so far."""

        self._history = None
        self._recent = deque()
        self._samples = deque()
        self._sample_seq = 0
        self._window_id = 0
        self._cov_reset_seq = {}
        self._cov_last_check_seq = -(10**9)
        self._cov_last_move_seq = -(10**9)
        self._cov_moves = 0

    def plan(self, request: PlacementRequest) -> PlacementPlan:
        policy = PlacementPolicyConfig.from_value(request.policy)
        if policy.name != self.name:
            raise ValueError(f"AdaptivePlacementPlanner received policy {policy.name!r}.")
        tun = self.tunables()
        started = time.perf_counter()

        logical_count = request.stats.logical_count
        if logical_count is None:
            raise ValueError("Adaptive placement requires request.stats.logical_count.")
        if not isinstance(logical_count, Tensor):
            logical_count = torch.as_tensor(logical_count)
        if logical_count.dim() == 2:
            logical_count = logical_count.unsqueeze(0)
        if logical_count.dim() != 3:
            raise ValueError("logical_count must have shape [samples, layers, experts].")

        topology = request.topology
        ep_size = topology.num_physical_experts // topology.num_local_physical_experts
        algorithm = compute_algorithm(
            raw_algorithm=tun.base, num_groups=topology.num_groups, num_nodes=topology.num_nodes
        )
        metadata = {"requested_policy": self.name, "resolved_policy": algorithm.name}

        def fresh_plan(count: Tensor) -> Tensor:
            # EPLB plans every layer independently, so a subset of layers can be planned alone.
            p2l, _, _ = rebalance_experts(
                tokens_per_expert=count,
                num_physical_experts=topology.num_physical_experts,
                num_local_physical_experts=topology.num_local_physical_experts,
                num_groups=topology.num_groups,
                num_nodes=topology.num_nodes,
                algorithm=algorithm,
                active_ranks=topology.active_ranks,
            )
            return p2l.to("cpu", torch.int64)

        current: Mapping[int, PlacementSnapshot] | None = request.current
        num_layers, num_logical = logical_count.shape[1:]
        reason = None
        if not current or any(layer not in current for layer in range(num_layers)):
            reason = "no committed placement"  # startup
            self._plans_without_committed += 1
            if self._plans_without_committed == 2:
                logger.warning(
                    "adaptive placement: no committed placement again; the framework adapter "
                    "does not pass PlacementRequest.current, so every rebalance re-plans every "
                    "layer like plain EPLB"
                )
        elif len(current) != num_layers:
            # e.g. a one-layer request: current is keyed by model layer.
            reason = "committed placement covers other layers"
        elif any(
            current[layer].num_physical_experts != topology.num_physical_experts
            for layer in current
        ):
            reason = "committed placement has another physical width"  # elastic EP scaling
        elif topology.active_ranks is not None and not bool(
            torch.as_tensor(topology.active_ranks).all()
        ):
            # The per-layer imbalance and the relabelling assume every EP rank
            # serves; while some are inactive, defer to the base EPLB variant.
            reason = "inactive EP ranks"
        if reason is not None or current is None:  # (current is None implies a reason)
            logger.info("adaptive placement: %s, planning every layer with EPLB", reason)
            if reason != "committed placement covers other layers":
                # Every layer is re-planned from this window: its statistics restart.
                self.reset()
            p2l, l2p, count = rebalance_experts(
                tokens_per_expert=logical_count,
                num_physical_experts=topology.num_physical_experts,
                num_local_physical_experts=topology.num_local_physical_experts,
                num_groups=topology.num_groups,
                num_nodes=topology.num_nodes,
                algorithm=algorithm,
                active_ranks=topology.active_ranks,
            )
            return PlacementPlan(
                physical_to_logical_map=p2l,
                logical_to_all_physical_map=l2p,
                logical_to_physical_count=count,
                metadata={**metadata, "adaptive": reason},
            )

        committed = torch.stack(
            [
                torch.as_tensor(current[layer].physical_to_logical_map).to("cpu", torch.int64)
                for layer in range(num_layers)
            ]
        )
        window = logical_count.to(torch.float64).sum(0).cpu()
        if self._recent and (
            self._recent[0].shape != window.shape or self._recent.maxlen != tun.recent_checks
        ):
            self.reset()  # another model shape or history length
        if self._recent.maxlen != tun.recent_checks:
            self._recent = deque(self._recent, maxlen=tun.recent_checks)
        before = rank_imbalance(committed, window, ep_size)
        # Only windows with enough rows for a layer's imbalance to be more than
        # sampling noise can move the layer.
        enough = window.sum(-1) >= tun.min_rows_per_slot * topology.num_physical_experts
        gains: dict[int, float] = {}
        proposals: dict[int, Tensor] = {}

        # Fast path: a drift that lasts. Over the threshold in this window and
        # the previous one, and a plan fitted on the previous window must hold
        # up on this one; the re-plan is fitted on this window.
        previous = self._recent[-1] if self._recent else None
        fast: list[int] = []
        if previous is not None:
            lasting = (
                (before > tun.drift_threshold)
                & (rank_imbalance(committed, previous, ep_size) > tun.drift_threshold)
                & enough
            )
            fast = lasting.nonzero().flatten().tolist()
        if fast and previous is not None:
            past = fresh_plan(previous[fast].unsqueeze(0))
            gain = before[fast] - rank_imbalance(past, window[fast], ep_size)
            keep = [i for i, g in enumerate(gain.tolist()) if g >= tun.fast_gain]
            if keep:
                layers = [fast[i] for i in keep]
                index = torch.tensor(layers, device=logical_count.device)
                plans = fresh_plan(logical_count[:, index, :])
                for j, i in enumerate(keep):
                    gains[fast[i]], proposals[fast[i]] = float(gain[i]), plans[j]
        fast_layers = set(proposals)

        # Slow path: a plan fitted on the older windows must beat the committed
        # placement on the recent ones (this one included); the re-plan is
        # fitted on all of them.
        if len(self._recent) == tun.recent_checks:  # this window pushes the oldest out
            oldest = self._recent[0]
            decay = 0.5 ** (1.0 / tun.half_life_checks)
            self._history = (
                oldest.clone() if self._history is None else decay * self._history + oldest
            )
        self._recent.append(window)
        history = self._history
        if history is not None and len(self._recent) == tun.recent_checks:
            recent = torch.stack(list(self._recent)).sum(0)
            longrun = history + recent
            # A layer whose statistics just restarted has no older windows to fit on.
            over = (
                (rank_imbalance(committed, longrun, ep_size) > tun.threshold)
                & enough
                & (history.sum(-1) > 0)
            )
            slow = [layer for layer in over.nonzero().flatten().tolist() if layer not in proposals]
            if slow:
                past = fresh_plan(history[slow].unsqueeze(0))
                gain = rank_imbalance(committed[slow], recent[slow], ep_size) - rank_imbalance(
                    past, recent[slow], ep_size
                )
                keep = [i for i, g in enumerate(gain.tolist()) if g >= tun.min_gain]
                if keep:
                    plans = fresh_plan(longrun[[slow[i] for i in keep]].unsqueeze(0))
                    for j, i in enumerate(keep):
                        gains[slow[i]], proposals[slow[i]] = float(gain[i]), plans[j]

        # Record individual forward samples for the covariance/burst path.
        if self._samples.maxlen != tun.cov_max_samples:
            self._samples = deque(self._samples, maxlen=tun.cov_max_samples)
        window_start_seq = self._sample_seq
        cur_window_id = self._window_id
        self._window_id += 1
        raw_samples = logical_count.to(torch.float64).cpu()
        num_win_samples = raw_samples.shape[0]
        active_layers = window.sum(-1) > 0
        per_sample_min = (
            tun.min_rows_per_slot * topology.num_physical_experts / max(num_win_samples, 1)
            if tun.min_rows_per_slot > 0.0
            else 0.0
        )
        if bool(active_layers.any()):
            sample_layer_rows = raw_samples.sum(-1)  # [S_win, L]
            mean_active_rows = sample_layer_rows[:, active_layers].mean(-1)
            for s_idx in range(num_win_samples):
                if float(mean_active_rows[s_idx]) > 0.0 and (
                    per_sample_min == 0.0 or float(mean_active_rows[s_idx]) >= per_sample_min
                ):
                    row = raw_samples[s_idx]
                    valid_mask = sample_layer_rows[s_idx] > 0.0
                    norm_row = row / row.sum(-1, keepdim=True).clamp_min(1.0)
                    self._samples.append((self._sample_seq, cur_window_id, norm_row, valid_mask))
                    self._sample_seq += 1

        # Covariance path: burst-aware replication and covariance packing for
        # layers whose mean load looks balanced yet per-step imbalance is high.
        cov_layers: set[int] = set()
        cov_checked = False
        cooldown = tun.cov_cooldown_samples if self._cov_moves > 0 else 0
        check_gap = tun.cov_check_gap_samples if self._cov_moves > 0 else tun.cov_min_samples
        hierarchical_cov = algorithm in (
            EplbAlgorithm.deepseek_hierarchical,
            EplbAlgorithm.deepseek_vec_hierarchical,
            EplbAlgorithm.elasticity_aware_hierarchical,
        )
        can_cov = (
            tun.cov_min_samples > 0
            and ep_size > 1
            and topology.num_physical_experts >= num_logical
            and history is not None
            and len(self._recent) == tun.recent_checks
            and len(self._samples) >= tun.cov_min_samples
            and (self._sample_seq - self._cov_last_move_seq) >= cooldown
            and (self._sample_seq - self._cov_last_check_seq) >= check_gap
        )

        def cov_pack(xs: Tensor) -> Tensor:
            return covariance_pack_layers(
                xs,
                topology.num_physical_experts,
                ep_size,
                num_nodes=topology.num_nodes,
                num_groups=topology.num_groups,
                hierarchical=hierarchical_cov,
                beta_std=tun.cov_beta_std,
                shrinkage=tun.cov_shrinkage,
            )

        if can_cov:
            seqs = [seq for seq, _, _, _ in self._samples]
            wids = [wid for _, wid, _, _ in self._samples]
            all_x = torch.stack([t for _, _, t, _ in self._samples], dim=1)  # [L, S_all, E]
            all_valid = torch.stack([m for _, _, _, m in self._samples], dim=1)  # [L, S_all]
            first_seq = seqs[0]
            # Group eligible layers by their exact valid sample indices (skipping
            # pre-reset samples and zero-load steps) for batched evaluation.
            groups_by_idx: dict[tuple[int, ...], list[int]] = {}
            for layer in range(num_layers):
                if not bool(enough[layer]) or layer in proposals:
                    continue
                reset_seq = self._cov_reset_seq.get(layer, first_seq)
                valid_list = all_valid[layer].tolist()
                idxs = tuple(
                    i
                    for i, (seq, ok) in enumerate(zip(seqs, valid_list))
                    if seq >= reset_seq and ok
                )
                if len(idxs) >= tun.cov_min_samples and wids[idxs[-1]] == cur_window_id:
                    groups_by_idx.setdefault(idxs, []).append(layer)
            cov_checked = bool(groups_by_idx)
            min_cov_gain = max(tun.min_gain, tun.cov_min_gain)
            for idxs, grp in groups_by_idx.items():
                idx_t = torch.tensor(idxs, dtype=torch.int64)
                x_grp = all_x[grp][:, idx_t, :]  # [B, S, E]
                grp_wids = [wids[i] for i in idxs]
                # Split at a window boundary nearest the midpoint so a burst
                # contained in one window can never appear in both CV folds.
                num_s = len(grp_wids)
                win_starts = [0] + [i for i in range(1, num_s) if grp_wids[i] != grp_wids[i - 1]]
                if len(win_starts) < 2:
                    continue
                win_bounds = list(zip(win_starts, win_starts[1:] + [num_s]))
                mid_win = min(
                    range(1, len(win_starts)),
                    key=lambda w: (abs(2 * win_starts[w] - num_s), win_starts[w]),
                )
                mid = win_starts[mid_win]
                cur_imb = sample_rank_imbalance(committed[grp], x_grp, ep_size)
                over_idx = (cur_imb > tun.threshold).nonzero().flatten().tolist()
                if not over_idx:
                    continue
                cand_layers = [grp[i] for i in over_idx]
                x_cand = x_grp[over_idx]
                x_a = x_cand[:, :mid, :]
                x_b = x_cand[:, mid:, :]
                if x_a.shape[1] == x_b.shape[1]:
                    both = cov_pack(torch.cat([x_a, x_b], dim=0))
                    p_a, p_b = both[: len(cand_layers)], both[len(cand_layers) :]
                else:
                    p_a = cov_pack(x_a)
                    p_b = cov_pack(x_b)
                # Use per-window median cross-validation gain capped by the
                # fold mean so a single-window burst cannot inflate CV gain.
                comm_cand = committed[cand_layers]
                win_base_a = torch.stack(
                    [
                        sample_rank_imbalance(comm_cand, x_cand[:, s:e, :], ep_size)
                        for s, e in win_bounds[:mid_win]
                    ],
                    dim=1,
                )
                win_base_b = torch.stack(
                    [
                        sample_rank_imbalance(comm_cand, x_cand[:, s:e, :], ep_size)
                        for s, e in win_bounds[mid_win:]
                    ],
                    dim=1,
                )
                win_gain_ba = win_base_a - torch.stack(
                    [
                        sample_rank_imbalance(p_b, x_cand[:, s:e, :], ep_size)
                        for s, e in win_bounds[:mid_win]
                    ],
                    dim=1,
                )
                win_gain_ab = win_base_b - torch.stack(
                    [
                        sample_rank_imbalance(p_a, x_cand[:, s:e, :], ep_size)
                        for s, e in win_bounds[mid_win:]
                    ],
                    dim=1,
                )
                gain_a_on_b = torch.minimum(
                    win_gain_ab.mean(dim=1), win_gain_ab.median(dim=1).values
                )
                gain_b_on_a = torch.minimum(
                    win_gain_ba.mean(dim=1), win_gain_ba.median(dim=1).values
                )
                cur_gain = win_gain_ab[:, -1]
                base_imb = 0.5 * (win_base_a.median(dim=1).values + win_base_b.median(dim=1).values)
                cv_gain = 0.5 * (gain_a_on_b + gain_b_on_a)
                keep = [
                    i
                    for i, (g, ga, gb, gc, b) in enumerate(
                        zip(
                            cv_gain.tolist(),
                            gain_a_on_b.tolist(),
                            gain_b_on_a.tolist(),
                            cur_gain.tolist(),
                            base_imb.tolist(),
                        )
                    )
                    if ga > 0.0
                    and gb > 0.0
                    and gc > 0.0
                    and g >= min_cov_gain
                    and g >= tun.cov_rel_gain * max(b - 1.0, 1e-6)
                ]
                if keep:
                    plans = cov_pack(x_cand[keep])
                    for j, i in enumerate(keep):
                        layer = cand_layers[i]
                        gains[layer], proposals[layer] = float(cv_gain[i]), plans[j]
                        cov_layers.add(layer)

        # Cost gate: move the layers worth their slots, together, and only if
        # they save more than one weight update costs.
        rows_per_rank = window.sum(-1) / ep_size
        chosen: dict[int, Tensor] = {}
        moved_by_layer: dict[int, int] = {}
        worth_rows = 0.0
        cov_worth_rows = 0.0
        for layer, fresh in proposals.items():
            relabelled = torch.tensor(
                relabel_to_committed(
                    fresh.tolist(),
                    committed[layer].tolist(),
                    ep_size=ep_size,
                    num_nodes=topology.num_nodes,
                ),
                dtype=torch.int64,
            )
            moved_slots = int((relabelled != committed[layer]).sum())
            worth = (
                gains[layer] * float(rows_per_rank[layer]) * tun.horizon_checks
                - tun.slot_cost_rows * moved_slots
            )
            if worth > 0:
                chosen[layer], moved_by_layer[layer] = relabelled, moved_slots
                worth_rows += worth
                if layer in cov_layers:
                    cov_worth_rows += worth
        if worth_rows <= tun.update_cost_rows:
            chosen, moved_by_layer = {}, {}
        replanned = sorted(chosen)
        restarted = [layer for layer in replanned if layer in fast_layers]
        cov_replanned = [layer for layer in replanned if layer in cov_layers]
        # A layer re-planned on the fast path starts its statistics over from this window.
        for layer in restarted:
            if self._history is not None:
                self._history[layer] = 0.0
            for i in range(len(self._recent) - 1):
                self._recent[i][layer] = 0.0
            self._cov_reset_seq[layer] = window_start_seq
        if cov_replanned:
            self._cov_moves += 1
            self._cov_last_move_seq = self._sample_seq
            self._cov_last_check_seq = self._sample_seq
        elif cov_checked and cov_worth_rows <= 0.0:
            # Throttle idle covariance checks; positive-worth deferred layers
            # stay eligible to accumulate or piggyback on the next update.
            self._cov_last_check_seq = self._sample_seq

        out = committed.clone()
        for layer in replanned:
            out[layer] = chosen[layer]
        moved = sum(moved_by_layer.values())
        after = before.clone()
        if replanned:
            after[replanned] = rank_imbalance(out[replanned], window[replanned], ep_size)
        win_samples = raw_samples.permute(1, 0, 2)  # [L, S_win, E]
        sample_before = sample_rank_imbalance(committed, win_samples, ep_size)
        sample_after = sample_before.clone()
        if replanned:
            sample_after[replanned] = sample_rank_imbalance(
                out[replanned], win_samples[replanned], ep_size
            )

        # Every rank logs every check; only a check that moves something is news.
        if replanned or logger.isEnabledFor(logging.DEBUG):
            (logger.info if replanned else logger.debug)(
                "adaptive placement: %d/%d layers with enough rows, %d confirmed worth %.3g "
                "rows of MoE work (one update costs %.3g); re-planned %d (%d fast, %d slow, "
                "%d cov: %s), moved %d slots; max imbalance %.3f -> %.3f "
                "(sample %.3f -> %.3f); %.1f ms",
                int(enough.sum()),
                num_layers,
                len(proposals),
                worth_rows,
                tun.update_cost_rows,
                len(replanned),
                len(restarted),
                len(replanned) - len(restarted) - len(cov_replanned),
                len(cov_replanned),
                ",".join(map(str, replanned)),
                moved,
                float(before.max()),
                float(after.max()),
                float(sample_before.max()),
                float(sample_after.max()),
                1e3 * (time.perf_counter() - started),
            )
        l2p, count = maps_from_physical_to_logical(out, num_logical)
        if replanned != list(range(num_layers)):
            # Kept layers keep the committed replica order too (it decides which
            # replica a token's hash picks), so nothing about them changes.
            replanned_set = set(replanned)
            kept = [layer for layer in range(num_layers) if layer not in replanned_set]
            n = torch.stack(
                [
                    torch.as_tensor(current[layer].logical_to_physical_count).to("cpu", torch.int64)
                    for layer in kept
                ]
            )
            # Kept layers are part of ``out``, so l2p is already wide enough. Candidate
            # tables may be padded far beyond it (SGLang pads them to the physical
            # width): copy only what is used.
            width = l2p.shape[-1]
            live = [
                torch.as_tensor(current[layer].logical_to_physical_candidates)[..., :width].to(
                    "cpu", torch.int64
                )
                for layer in kept
            ]
            cand = torch.stack(
                [torch.nn.functional.pad(t, (0, width - t.shape[-1]), value=-1) for t in live]
            )
            l2p[kept] = cand.masked_fill(torch.arange(width) >= n.unsqueeze(-1), -1)
        device = logical_count.device
        return PlacementPlan(
            physical_to_logical_map=out.to(device),
            logical_to_all_physical_map=l2p.to(device),
            logical_to_physical_count=count.to(device),
            metadata={
                **metadata,
                "replanned_layers": tuple(replanned),
                "fast_layers": tuple(restarted),
                "cov_layers": tuple(cov_replanned),
                "proposed_layers": tuple(sorted(proposals)),
                "moved_slots": moved,
                "worth_rows": worth_rows,
                "imbalance_before": before.tolist(),
                "imbalance_after": after.tolist(),
                "sample_imbalance_before": sample_before.tolist(),
                "sample_imbalance_after": sample_after.tolist(),
            },
        )
