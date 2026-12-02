# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Midhat Nashar. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EasyBalance cross-layer microbatch pairing scheduler.

Pairs complementary pending microbatches across layers (for example, a microbatch
skewed toward lower EP ranks alongside one skewed toward upper EP ranks) into a
joint execution step, smoothing per-rank token pressure with zero weight copies
and zero extra GPU memory.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor

from evenmoe.core.types import TensorLike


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


def _coerce_loads(raw: Sequence[int] | TensorLike, world_size: int) -> tuple[int, ...]:
    if isinstance(raw, Tensor):
        vals = [int(v) for v in raw.detach().cpu().reshape(-1).tolist()]
    else:
        vals = [int(v) for v in raw]
    if len(vals) != world_size:
        raise ValueError(f"Expected {world_size} rank loads, got {len(vals)}.")
    if any(v < 0 for v in vals):
        raise ValueError(f"Rank loads must be non-negative, got {vals}.")
    return tuple(vals)


class EasyBalanceScheduler:
    """Greedy complementary cross-layer microbatch scheduler.

    Given pending ``(batch_id, layer_id, per_rank_loads)`` items, each step picks
    the most skewed unscheduled anchor and greedily merges up to
    ``max_joint_items`` complementary items whenever merging lowers (or ties with
    minimum max-load) the joint imbalance ratio ``max(load) / mean(load)``.
    """

    def __init__(self, world_size: int) -> None:
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}.")
        self.world_size = int(world_size)

    def schedule(
        self,
        pending: Sequence[
            PendingMicrobatch | tuple[int, int, Sequence[int] | TensorLike]
        ],
        *,
        max_joint_items: int = 2,
    ) -> list[EasyBalanceStep]:
        """Partition ``pending`` microbatches into balanced joint execution steps."""
        if max_joint_items < 1:
            raise ValueError(f"max_joint_items must be >= 1, got {max_joint_items}.")
        if not pending:
            return []

        items: list[PendingMicrobatch] = []
        for entry in pending:
            if isinstance(entry, PendingMicrobatch):
                loads = _coerce_loads(entry.rank_loads, self.world_size)
                items.append(
                    PendingMicrobatch(
                        batch_id=int(entry.batch_id),
                        layer_id=int(entry.layer_id),
                        rank_loads=loads,
                    )
                )
            else:
                batch_id, layer_id, raw_loads = entry
                loads = _coerce_loads(raw_loads, self.world_size)
                items.append(
                    PendingMicrobatch(
                        batch_id=int(batch_id),
                        layer_id=int(layer_id),
                        rank_loads=loads,
                    )
                )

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
            group = [items[best_anchor]]
            combined = list(items[best_anchor].rank_loads)
            cur_imb = compute_imbalance_ratio(combined)

            while remaining and len(group) < max_joint_items:
                best_partner: int | None = None
                best_score = (cur_imb, max(combined))
                for cand_idx in remaining:
                    cand_loads = items[cand_idx].rank_loads
                    trial = [combined[r] + cand_loads[r] for r in range(self.world_size)]
                    trial_imb = compute_imbalance_ratio(trial)
                    score = (trial_imb, max(trial))
                    if trial_imb < cur_imb - 1e-6 and score < best_score:
                        best_score = score
                        best_partner = cand_idx
                if best_partner is None:
                    break
                remaining.remove(best_partner)
                partner = items[best_partner]
                group.append(partner)
                for r in range(self.world_size):
                    combined[r] += partner.rank_loads[r]
                cur_imb = compute_imbalance_ratio(combined)

            steps.append(
                EasyBalanceStep(
                    step_idx=step_idx,
                    scheduled_pairs=tuple((it.batch_id, it.layer_id) for it in group),
                    combined_rank_loads=tuple(combined),
                    imbalance_ratio=round(cur_imb, 4),
                )
            )
            step_idx += 1

        return steps

    def schedule_layer_matrix(
        self,
        per_layer_rank_loads: Sequence[Sequence[int]] | TensorLike,
        *,
        batch_id: int = 0,
        max_joint_items: int = 2,
    ) -> list[EasyBalanceStep]:
        """Convenience wrapper for a ``[num_layers, world_size]`` load matrix."""
        if isinstance(per_layer_rank_loads, Tensor):
            rows = per_layer_rank_loads.detach().cpu().tolist()
        else:
            rows = list(per_layer_rank_loads)
        pending = [
            PendingMicrobatch(
                batch_id=batch_id,
                layer_id=layer_idx,
                rank_loads=_coerce_loads(row, self.world_size),
            )
            for layer_idx, row in enumerate(rows)
        ]
        return self.schedule(pending, max_joint_items=max_joint_items)
