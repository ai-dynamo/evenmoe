# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-layer adaptive placement: re-plan only the layers whose placement drifted.

A recorded EPLB placement is right for the traffic it was recorded on and
wrong, layer by layer, for traffic from another domain. Which layers drift
depends on the new traffic, so it cannot be decided when the placement is
recorded. This planner decides it online, per layer, every time the framework
asks for a rebalance:

* for every layer it measures the window's rank imbalance (max / mean of the
  routed rows per EP rank, a logical expert's rows split evenly over its
  replicas) under the committed placement;
* only a layer whose imbalance exceeds ``threshold`` gets a fresh EPLB plan,
  and it is re-planned only if that plan lowers the imbalance by at least
  ``min_gain`` on samples it was not fitted on (fit on half of the window,
  score on the other half, both ways), so a re-plan that would only fit the
  window's noise is not made; stable layers therefore never move a byte;
* a re-planned layer is relabelled to the committed one before it is
  returned: the fresh plan's ranks are matched to the committed ranks that
  already hold most of their experts, and within a rank an expert stays in
  the slot it already occupies, so the framework moves only what changed.

Without a committed placement in ``PlacementRequest.current`` (for example
the startup placement computed from a recorded distribution), or while some EP
ranks are inactive (elastic EP), it returns the fresh EPLB plan for every
layer, identical to the base EPLB policy.

A layer is judged only when the window holds enough routed rows for its
imbalance to mean something (``min_rows_per_slot`` per physical slot on
average); a window of a few decode steps leaves every layer as it is.

Tunables (constructor arguments, else the environment, read at every plan):
``EVENMOE_ADAPTIVE_THRESHOLD``
(default 1.05), ``EVENMOE_ADAPTIVE_MIN_GAIN`` (default 0.03),
``EVENMOE_ADAPTIVE_MIN_ROWS_PER_SLOT`` (default 200) and
``EVENMOE_ADAPTIVE_BASE`` (EPLB variant for the fresh plan, default ``auto``).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping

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

_DEFAULT_THRESHOLD = 1.05
_DEFAULT_MIN_GAIN = 0.03
_DEFAULT_MIN_ROWS_PER_SLOT = 200.0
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
    ranks_per_node = ep_size // num_nodes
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
                for b in range(num_nodes)
            ]
            for a in range(num_nodes)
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


def held_out_gain(
    sub_count: Tensor,
    committed: Tensor,
    fresh_plan: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]],
    ep_size: int,
    *,
    fallback: Tensor,
) -> Tensor:
    """Imbalance a re-plan removes on samples it was not fitted on, ``[layers]``.

    A plan fitted on a window always beats the committed placement on that
    same window, if only by fitting its noise. Fit on the even samples and
    score on the odd ones, then the other way round, and average: a layer whose
    traffic really drifted gains on held-out samples too, a layer that only
    fluctuates does not. With fewer than two samples the in-window gain
    (``fallback``) is used.
    """

    if sub_count.shape[0] < 2:
        return fallback
    halves = (sub_count[0::2], sub_count[1::2])
    gains = []
    for fit, score in (halves, halves[::-1]):
        plan, _, _ = fresh_plan(fit)
        held = score.to(torch.float64).sum(0).cpu()
        gains.append(
            rank_imbalance(committed, held, ep_size)
            - rank_imbalance(plan.to("cpu", torch.int64), held, ep_size)
        )
    return (gains[0] + gains[1]) / 2


class AdaptivePlacementPlanner(PlacementPlanner):
    """Keep each layer's committed placement unless its traffic has drifted."""

    name = "adaptive"
    logical_count = "global"
    # plan() keeps layers whose traffic still fits the committed placement.
    uses_committed_placement = True

    def __init__(
        self,
        *,
        threshold: float | None = None,
        min_gain: float | None = None,
        min_rows_per_slot: float | None = None,
        base: str | None = None,
    ) -> None:
        self._threshold = threshold
        self._min_gain = min_gain
        self._min_rows_per_slot = min_rows_per_slot
        self._base = base
        self._plans_without_committed = 0
        self._warned_single_sample = False

    def _tunables(self) -> tuple[float, float, float, str]:
        threshold = self._threshold
        if threshold is None:
            threshold = float(os.environ.get("EVENMOE_ADAPTIVE_THRESHOLD", _DEFAULT_THRESHOLD))
        min_gain = self._min_gain
        if min_gain is None:
            min_gain = float(os.environ.get("EVENMOE_ADAPTIVE_MIN_GAIN", _DEFAULT_MIN_GAIN))
        min_rows = self._min_rows_per_slot
        if min_rows is None:
            min_rows = float(
                os.environ.get("EVENMOE_ADAPTIVE_MIN_ROWS_PER_SLOT", _DEFAULT_MIN_ROWS_PER_SLOT)
            )
        base = self._base or os.environ.get("EVENMOE_ADAPTIVE_BASE", "auto")
        if threshold < 1.0 or min_gain < 0.0 or min_rows < 0.0:
            raise ValueError(
                "Adaptive placement needs threshold >= 1, min_gain >= 0 and min_rows_per_slot >= 0."
            )
        if base != "auto" and base not in EplbAlgorithm.__members__:
            raise ValueError(
                f"Adaptive placement base {base!r} is not an EPLB variant; use 'auto' or one of "
                f"{sorted(EplbAlgorithm.__members__)}."
            )
        return threshold, min_gain, min_rows, base

    def plan(self, request: PlacementRequest) -> PlacementPlan:
        policy = PlacementPolicyConfig.from_value(request.policy)
        if policy.name != self.name:
            raise ValueError(f"AdaptivePlacementPlanner received policy {policy.name!r}.")
        threshold, min_gain, min_rows, base = self._tunables()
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
            raw_algorithm=base, num_groups=topology.num_groups, num_nodes=topology.num_nodes
        )
        metadata = {"requested_policy": self.name, "resolved_policy": algorithm.name}

        def fresh_plan(count: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            # EPLB plans every layer independently, so a subset of layers can be planned alone.
            return rebalance_experts(
                tokens_per_expert=count,
                num_physical_experts=topology.num_physical_experts,
                num_local_physical_experts=topology.num_local_physical_experts,
                num_groups=topology.num_groups,
                num_nodes=topology.num_nodes,
                algorithm=algorithm,
                active_ranks=topology.active_ranks,
            )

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
            p2l, l2p, count = fresh_plan(logical_count)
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
        before = rank_imbalance(committed, window, ep_size)
        after = before.clone()
        # Only layers already over the threshold, with enough rows for that to
        # be more than sampling noise, are worth a fresh plan.
        enough = window.sum(-1) >= min_rows * topology.num_physical_experts
        candidates = ((before > threshold) & enough).nonzero().flatten()
        out = committed.clone()
        replanned: list[int] = []
        moved = 0
        if candidates.numel() > 0:
            if logical_count.shape[0] < 2 and not self._warned_single_sample:
                self._warned_single_sample = True
                logger.warning(
                    "adaptive placement: a one-sample window cannot confirm a re-plan on held-out "
                    "samples, so the in-window gain decides; pass per-pass counts to keep the "
                    "noise guard"
                )
            sub = logical_count[:, candidates.to(logical_count.device), :]
            fresh, _, _ = fresh_plan(sub)
            fresh = fresh.to("cpu", torch.int64)
            after[candidates] = rank_imbalance(fresh, window[candidates], ep_size)
            gain = held_out_gain(
                sub,
                committed[candidates],
                fresh_plan,
                ep_size,
                fallback=before[candidates] - after[candidates],
            )
            for i, layer in enumerate(candidates.tolist()):
                if float(gain[i]) < min_gain:
                    continue
                relabelled = relabel_to_committed(
                    fresh[i].tolist(),
                    committed[layer].tolist(),
                    ep_size=ep_size,
                    num_nodes=topology.num_nodes,
                )
                out[layer] = torch.tensor(relabelled, dtype=torch.int64)
                moved += int((out[layer] != committed[layer]).sum())
                replanned.append(layer)

        # Every rank logs every check; only a check that moves something is news.
        if replanned or logger.isEnabledFor(logging.DEBUG):
            final = before.clone()
            final[replanned] = after[replanned]
            (logger.info if replanned else logger.debug)(
                "adaptive placement: %d/%d layers with enough rows, %d over %.3f, re-planned %d "
                "(%s), moved %d slots; max imbalance %.3f -> %.3f; %.1f ms",
                int(enough.sum()),
                num_layers,
                int(candidates.numel()),
                threshold,
                len(replanned),
                ",".join(map(str, replanned)),
                moved,
                float(before.max()),
                float(final.max()),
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
                "adaptive_threshold": threshold,
                "adaptive_min_gain": min_gain,
                "replanned_layers": tuple(replanned),
                "moved_slots": moved,
                "imbalance_before": before.tolist(),
                "imbalance_fresh": after.tolist(),
            },
        )
