# SPDX-License-Identifier: Apache-2.0

"""EasyBalance complementary microbatch pairing planner.

Standalone pure-Python planning algorithm that groups pending MoE microbatches
with complementary per-rank token loads into joint execution steps, smoothing
per-rank token pressure with zero expert weight copies and zero extra GPU
memory.

Scope & intended load sources:
  - This module implements the **planning algorithm only** (no live token
    merging or joint dispatch/combine execution). It can be used directly for
    offline routing-trace analysis, simulation, or as a planner component once
    wired to a runtime execution backend.
  - **Online / runtime use**: per-rank loads for future layers are unknown
    until earlier layers finish routing, so online pairing applies to
    concurrent microbatches ready at the **same layer** (or independent
    pipeline microbatches at different layers whose routing decisions have
    already been observed). By default, ``allow_same_batch_cross_layer=False``
    prevents merging two layers that belong to the same ``batch_id``.
  - **Offline / trace analysis**: :meth:`EasyBalanceScheduler.schedule_layer_matrix`
    evaluates complementary skew across a ``[num_layers, world_size]`` trace
    matrix (defaulting to distinct per-row ``batch_id`` values to model
    independent pipelined microbatches across layers).
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from evenmoe.core.types import TensorLike

_IMBALANCE_EPS = 1e-6


@dataclass(frozen=True)
class PendingMicrobatch:
    """One runnable MoE microbatch with its pre-observed per-rank token loads."""

    batch_id: int
    layer_id: int
    rank_loads: tuple[int, ...]


@dataclass(frozen=True)
class EasyBalanceStep:
    """One jointly scheduled step emitted by :class:`EasyBalanceScheduler`."""

    step_idx: int
    scheduled_pairs: tuple[tuple[int, int], ...]
    combined_rank_loads: tuple[int, ...]
    imbalance_ratio: float


def compute_imbalance_ratio(rank_loads: Sequence[int]) -> float:
    """Return ``max(loads) / mean(loads)`` (>= 1.0), or ``1.0`` when empty/zero."""
    if not rank_loads:
        return 1.0
    total = sum(rank_loads)
    if total <= 0:
        return 1.0
    mean_load = total / float(len(rank_loads))
    return float(max(rank_loads)) / mean_load


def _coerce_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__} ({value!r}).")
    return int(value)


def _coerce_loads(raw: Sequence[int] | TensorLike, world_size: int) -> tuple[int, ...]:
    if isinstance(raw, Tensor):
        if raw.is_floating_point() or raw.is_complex() or raw.dtype == torch.bool:
            raise ValueError(
                f"Rank load tensor must have an integer dtype, got {raw.dtype}."
            )
        vals = [int(v) for v in raw.detach().cpu().reshape(-1).tolist()]
    else:
        vals = [_coerce_int(v, "Rank load") for v in raw]
    if len(vals) != world_size:
        raise ValueError(f"Expected {world_size} rank loads, got {len(vals)}.")
    if any(v < 0 for v in vals):
        raise ValueError(f"Rank loads must be non-negative, got {vals}.")
    return tuple(vals)


def _to_item(
    entry: PendingMicrobatch | tuple[int, int, Sequence[int] | TensorLike],
    world_size: int,
) -> PendingMicrobatch:
    if isinstance(entry, PendingMicrobatch):
        batch_id = _coerce_int(entry.batch_id, "batch_id")
        layer_id = _coerce_int(entry.layer_id, "layer_id")
        loads = _coerce_loads(entry.rank_loads, world_size)
    else:
        raw_batch_id, raw_layer_id, raw_loads = entry
        batch_id = _coerce_int(raw_batch_id, "batch_id")
        layer_id = _coerce_int(raw_layer_id, "layer_id")
        loads = _coerce_loads(raw_loads, world_size)
    return PendingMicrobatch(batch_id=batch_id, layer_id=layer_id, rank_loads=loads)


class EasyBalanceScheduler:
    """Greedy complementary microbatch pairing planner.

    Objective and merge rule:
      - The goal is smoother per-rank load balance (lower ``max(load) / mean(load)``)
        rather than minimizing step count unconditionally.
      - Each step starts from the most skewed remaining anchor (breaking ties by
        largest ``max(load)``, then smallest ``batch_id`` and ``layer_id``) and
        greedily merges up to ``max_joint_items`` candidates.
      - A candidate is merged **only** when it strictly lowers the joint imbalance
        ratio (``trial_imb < cur_imb - 1e-6``). Among strictly improving candidates,
        the planner picks the lowest ``(trial_imb, max(trial), batch_id, layer_id)``.
        Already-balanced items (e.g., two ``(5, 5)`` items with ratio ``1.0``)
        therefore remain in separate steps.
      - By default (``allow_same_batch_cross_layer=False``), items with the same
        ``batch_id`` are never merged into the same step so sequential
        layer-to-layer data dependencies are preserved.
      - By default (``drop_zero_load=True``), items whose rank loads sum to zero
        are filtered out rather than emitting empty dispatch steps.
    """

    def __init__(self, world_size: int) -> None:
        ws = _coerce_int(world_size, "world_size")
        if ws <= 0:
            raise ValueError(f"world_size must be positive, got {ws}.")
        self.world_size = ws

    def schedule(
        self,
        pending: Sequence[
            PendingMicrobatch | tuple[int, int, Sequence[int] | TensorLike]
        ],
        *,
        max_joint_items: int = 2,
        allow_same_batch_cross_layer: bool = False,
        drop_zero_load: bool = True,
    ) -> list[EasyBalanceStep]:
        """Partition ``pending`` microbatches into balanced joint execution steps.

        Args:
            pending: Pending ``PendingMicrobatch`` items or
                ``(batch_id, layer_id, rank_loads)`` tuples. Every
                ``(batch_id, layer_id)`` pair must be unique.
            max_joint_items: Maximum number of items merged into a single step
                (must be >= 1; default ``2``).
            allow_same_batch_cross_layer: If ``False`` (default), forbids merging
                two items with the same ``batch_id`` into one step to respect
                sequential layer dependencies within a batch. Set ``True`` only
                for offline upper-bound trace studies.
            drop_zero_load: If ``True`` (default), filters out items whose rank
                loads sum to zero so they do not occupy empty steps. If ``False``,
                zero-load items are kept in their own steps (ratio ``1.0``).

        Returns:
            Ordered list of :class:`EasyBalanceStep` objects with full-precision
            ``imbalance_ratio`` values.
        """
        max_items = _coerce_int(max_joint_items, "max_joint_items")
        if max_items < 1:
            raise ValueError(f"max_joint_items must be >= 1, got {max_items}.")
        if not pending:
            return []

        items: list[PendingMicrobatch] = []
        seen_ids: set[tuple[int, int]] = set()
        for entry in pending:
            item = _to_item(entry, self.world_size)
            key = (item.batch_id, item.layer_id)
            if key in seen_ids:
                raise ValueError(f"Duplicate (batch_id, layer_id) pair: {key}.")
            seen_ids.add(key)
            if drop_zero_load and sum(item.rank_loads) == 0:
                continue
            items.append(item)

        if not items:
            return []

        remaining = list(range(len(items)))
        steps: list[EasyBalanceStep] = []
        step_idx = 0

        while remaining:
            # Start with the most skewed pending item (deterministic tie-break).
            best_anchor = max(
                remaining,
                key=lambda idx: (
                    compute_imbalance_ratio(items[idx].rank_loads),
                    max(items[idx].rank_loads),
                    -items[idx].batch_id,
                    -items[idx].layer_id,
                ),
            )
            remaining.remove(best_anchor)
            anchor = items[best_anchor]
            group = [anchor]
            used_batches = {anchor.batch_id}
            combined = list(anchor.rank_loads)
            cur_imb = compute_imbalance_ratio(combined)

            while remaining and len(group) < max_items:
                best_partner: int | None = None
                best_score: tuple[float, int, int, int] | None = None
                for cand_idx in remaining:
                    cand = items[cand_idx]
                    if not allow_same_batch_cross_layer and cand.batch_id in used_batches:
                        continue
                    cand_loads = cand.rank_loads
                    trial = [combined[r] + cand_loads[r] for r in range(self.world_size)]
                    trial_imb = compute_imbalance_ratio(trial)
                    if trial_imb < cur_imb - _IMBALANCE_EPS:
                        score = (trial_imb, max(trial), cand.batch_id, cand.layer_id)
                        if best_score is None or score < best_score:
                            best_score = score
                            best_partner = cand_idx
                if best_partner is None:
                    break
                remaining.remove(best_partner)
                partner = items[best_partner]
                group.append(partner)
                used_batches.add(partner.batch_id)
                for r in range(self.world_size):
                    combined[r] += partner.rank_loads[r]
                cur_imb = compute_imbalance_ratio(combined)

            steps.append(
                EasyBalanceStep(
                    step_idx=step_idx,
                    scheduled_pairs=tuple((it.batch_id, it.layer_id) for it in group),
                    combined_rank_loads=tuple(combined),
                    imbalance_ratio=cur_imb,
                )
            )
            step_idx += 1

        return steps

    def schedule_layer_matrix(
        self,
        per_layer_rank_loads: Sequence[Sequence[int]] | TensorLike,
        *,
        batch_id: int | None = None,
        max_joint_items: int = 2,
        allow_same_batch_cross_layer: bool = False,
        drop_zero_load: bool = True,
    ) -> list[EasyBalanceStep]:
        """Offline/trace-analysis wrapper for a ``[num_layers, world_size]`` matrix.

        Because layer ``i + 1`` routing depends on layer ``i`` output for a single
        batch, this helper is intended for **offline trace studies or pipelined
        independent microbatches** rather than single-batch online scheduling.

        Args:
            per_layer_rank_loads: 2D matrix of shape ``[num_layers, world_size]``
                with integer per-rank token loads.
            batch_id: If ``None`` (default), row ``i`` is assigned an independent
                ``batch_id=i`` (modeling independent pipelined microbatches at
                distinct layers). If an explicit integer ``batch_id`` is given,
                all rows share that ``batch_id`` and will not be merged unless
                ``allow_same_batch_cross_layer=True`` is explicitly set.
            max_joint_items: Maximum items per step (default ``2``).
            allow_same_batch_cross_layer: Forwarded to :meth:`schedule`.
            drop_zero_load: Forwarded to :meth:`schedule`.
        """
        if isinstance(per_layer_rank_loads, Tensor):
            if (
                per_layer_rank_loads.is_floating_point()
                or per_layer_rank_loads.is_complex()
                or per_layer_rank_loads.dtype == torch.bool
            ):
                raise ValueError(
                    "per_layer_rank_loads tensor must have an integer dtype, "
                    f"got {per_layer_rank_loads.dtype}."
                )
            rows = per_layer_rank_loads.detach().cpu().tolist()
        else:
            rows = list(per_layer_rank_loads)

        fixed_batch_id = (
            _coerce_int(batch_id, "batch_id") if batch_id is not None else None
        )
        pending = [
            PendingMicrobatch(
                batch_id=layer_idx if fixed_batch_id is None else fixed_batch_id,
                layer_id=layer_idx,
                rank_loads=_coerce_loads(row, self.world_size),
            )
            for layer_idx, row in enumerate(rows)
        ]
        return self.schedule(
            pending,
            max_joint_items=max_joint_items,
            allow_same_batch_cross_layer=allow_same_batch_cross_layer,
            drop_zero_load=drop_zero_load,
        )
