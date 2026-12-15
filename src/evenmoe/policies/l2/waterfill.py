# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared-expert Waterfill L2 router.

The algorithm is a degenerate L2 case: it does not modify the routed top-k
(which already lives in physical-id space after the preceding replica router),
and only decides which EP rank receives each token's shared expert. Two
independent options shape it, set with ``WATERFILL_LOAD_VIEW`` /
``WATERFILL_CANDIDATES``:

- ``load_view``: ``global`` (default) balances against the EP-wide routed
  load plus every rank's token count, which the orchestrator gathers with one
  all-reduce per MoE layer; ``local`` uses this rank's own routed load and no
  collective. ``global`` falls back to ``local`` with a warning where the
  collective is unsafe (after LPLB, without collectives, on MegaMoE).
- ``candidates``: ``routed`` (default) keeps the shared row on the source
  rank or a rank the token's routed experts already go to; ``all`` allows
  any rank.

``local`` + ``routed`` estimates the EP-wide view from this rank alone
(routed load x W, plus this batch's rows on every rank). The uniform term
cancels in the kernel's weights, so they are W times the ``local`` + ``all``
weights; only the candidate set differs. Every path is sync-free.

Tile mode uses the GEMM block height (``tile_rows`` > 1) to place shared rows
in decode. DeepEP exchanges per-expert counts on every call, including idle
ranks. MegaMoE exchanges only in decode graphs replayed by every rank.
Other calls use local row-level Waterfill. The tile plan returns ranks in
the physical ID dtype, and the row-level paths return int64.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from evenmoe.core.l2 import TokenRouter
from evenmoe.core.policy import A2A_DEEPEP, A2A_MEGAMOE, RouterBuildContext, RoutingPolicySpec
from evenmoe.core.types import (
    PlacementSnapshot,
    RoutingDecision,
    RoutingPhase,
    RoutingPolicyConfig,
    RoutingRequest,
    RoutingStage,
)
from evenmoe.kernels import tile_waterfill
from evenmoe.kernels.ops.counting import count_routed_per_rank
from evenmoe.kernels.ops.waterfill import waterfill_select

if TYPE_CHECKING:
    from evenmoe.kernels.p2p import PeerExchange

logger = logging.getLogger(__name__)

# option -> (environment variable, allowed values, the first being the default)
_OPTIONS = {
    "load_view": ("WATERFILL_LOAD_VIEW", ("global", "local")),
    "candidates": ("WATERFILL_CANDIDATES", ("routed", "all")),
}


def waterfill_option(option: str) -> str:
    """The option's environment variable, else its default."""

    env, allowed = _OPTIONS[option]
    value = os.environ.get(env) or allowed[0]
    choice = str(value).strip().lower()
    if choice not in allowed:
        raise ValueError(f"Waterfill {option}={value!r} is not one of {', '.join(allowed)}.")
    return choice


_MAX_TILE_ROWS = 1 << 25  # the plan's cost key


def _check_tile_rows(value: object) -> int:
    if type(value) is not int or not 1 <= value <= _MAX_TILE_ROWS:
        raise ValueError(f"waterfill tile_rows must be an int in [1, {_MAX_TILE_ROWS}], got {value!r}.")
    return value


def tile_rows_option(config: RoutingPolicyConfig) -> int:
    rows = config.metadata.get("tile_rows")
    if rows is None:
        rows = os.environ.get("EVENMOE_WATERFILL_TILE_ROWS", "").strip() or "1"
    if isinstance(rows, str):
        try:
            rows = int(rows)
        except ValueError:
            raise ValueError(f"Invalid waterfill tile_rows: {rows!r}.") from None
    return _check_tile_rows(rows)


class WaterfillL2Router(TokenRouter):
    """Choose shared ranks while preserving the routed physical IDs and weights."""

    phase = RoutingPhase.SHARED_EXPERT

    def __init__(
        self,
        *,
        source_rank: int,
        local_preference: float = 1.1,
        world_size: int,
        experts_per_rank: int,
        candidates: str = "routed",
        tile_rows: int = 1,
        process_group: Any = None,
        a2a_backend: str | None = None,
    ):
        if world_size <= 0:
            raise ValueError("WaterfillL2Router.world_size must be positive.")
        if not (0 <= source_rank < world_size):
            raise ValueError(
                "WaterfillL2Router.source_rank must satisfy 0 <= source_rank < world_size."
            )
        if local_preference <= 0:
            raise ValueError("WaterfillL2Router.local_preference must be positive.")
        if experts_per_rank <= 0:
            raise ValueError("WaterfillL2Router.experts_per_rank must be positive.")
        _check_tile_rows(tile_rows)
        self.source_rank = source_rank
        self.local_preference = local_preference
        self.world_size = world_size
        self.experts_per_rank = experts_per_rank
        if candidates not in _OPTIONS["candidates"][1]:
            raise ValueError(f"WaterfillL2Router.candidates={candidates!r} is not routed or all.")
        self.candidates = candidates
        self.requires_all_stages = tile_rows > 1
        self.tile_mode = None
        if self.requires_all_stages:
            if world_size > tile_waterfill.MAX_RANKS:
                raise ValueError(f"waterfill tile mode supports at most {tile_waterfill.MAX_RANKS} EP ranks, got {world_size}.")
            self.tile_mode = _TileWaterfill(
                tile_rows, source_rank, world_size, experts_per_rank, process_group,
                decode_graphs_only=a2a_backend == A2A_MEGAMOE,
            )

    def prepare_layer(self, snapshot: PlacementSnapshot) -> None:
        """Set up the tile exchange once, collectively and outside graph capture."""

        if self.tile_mode is None:
            return
        if (snapshot.ep_size, snapshot.num_local_physical_experts) != (self.world_size, self.experts_per_rank):
            raise ValueError(
                f"waterfill tile mode was built for {self.world_size} EP ranks x {self.experts_per_rank} experts, "
                f"but the placement has {snapshot.ep_size} x {snapshot.num_local_physical_experts}."
            )
        self.tile_mode.set_up_exchange()

    def route_tokens(
        self,
        request: RoutingRequest,
        policy: RoutingPolicyConfig,
    ) -> RoutingDecision:
        topk_ids = request.routed_physical_topk_ids
        if topk_ids is None:
            raise ValueError("WaterfillL2Router requires routed_physical_topk_ids.")
        if not isinstance(topk_ids, Tensor):
            raise TypeError("WaterfillL2Router requires torch.Tensor topk_ids.")
        if self.tile_mode is not None:
            shared = self.tile_mode.plan(request, topk_ids)
            if shared is not None:
                return RoutingDecision(
                    routed_physical_topk_ids=topk_ids,
                    topk_weights=request.topk_weights,
                    shared_expert_rank=shared,
                    metadata={"policy": policy.name},
                )
            routed = active = None
        else:
            routed = request.routed_rank_load
            active = request.active_rank_token_count
            if not isinstance(routed, Tensor):
                raise ValueError("WaterfillL2Router requires routed_rank_load as a torch.Tensor.")
            if active is not None and not isinstance(active, Tensor):
                raise TypeError("WaterfillL2Router.active_rank_token_count must be a torch.Tensor or None.")

        if topk_ids.numel() == 0:
            return RoutingDecision(
                routed_physical_topk_ids=topk_ids,
                topk_weights=request.topk_weights,
                shared_expert_rank=torch.empty(
                    topk_ids.shape[0],
                    dtype=torch.int64,
                    device=topk_ids.device,
                ),
                metadata={"policy": policy.name, "empty": True},
            )

        if routed is None:
            # The tile spec requests no rank loads. Count locally only on fallback.
            placement = request.placement
            routed = count_routed_per_rank(
                topk_ids,
                world_size=self.world_size,
                experts_per_rank=self.experts_per_rank,
                physical_to_rank_map=placement.physical_to_rank_map if placement else None,
            )

        allow_all_ranks = self.candidates == "all"
        if active is not None:
            # Global view: rank_load scores, routed_load sets the fill level.
            rank_load = routed + active
            routed_load = routed
        elif allow_all_ranks:
            rank_load = routed
            routed_load = routed
        else:
            # Local view estimate: this rank's load stands in for every rank's.
            routed_load = routed.to(torch.int64) * self.world_size
            rank_load = routed_load + int(topk_ids.shape[0])

        chosen_rank = waterfill_select(
            rank_load=rank_load,
            routed_load=routed_load,
            topk_ids=topk_ids,
            allow_all_ranks=allow_all_ranks,
            source_rank=self.source_rank,
            local_preference=self.local_preference,
            world_size=self.world_size,
            experts_per_rank=self.experts_per_rank,
        )

        return RoutingDecision(
            routed_physical_topk_ids=topk_ids,
            topk_weights=request.topk_weights,
            shared_expert_rank=chosen_rank,
            metadata={
                "policy": policy.name,
                "load_view": "local" if active is None else "global",
                "allow_all_ranks": allow_all_ranks,
            },
        )


def _configure(config: RoutingPolicyConfig) -> RoutingPolicySpec:
    tile_rows = tile_rows_option(config)
    candidates = waterfill_option("candidates")
    local = replace(
        ROUTING_POLICY,
        configure=None,
        build_router=partial(_build_router, candidates=candidates),
    )
    if tile_rows > 1:
        # Every EP rank must join every exchange, so the orchestrator must call
        # it on every stage: tile mode picks decode itself.
        if config.enabled_stages is not None:
            raise ValueError("waterfill tile mode plans decode only by itself; it does not take enabled_stages.")
        return replace(
            local,
            rank_load=None,  # counts the routed physical ids itself
            requires_placement_state=True,  # the framework calls prepare_layer, which sets up P2P
            # Not every rank enters LPLB's collective; UltraEP and METRO with tile mode are untested.
            incompatible_with=frozenset({"lplb", "ultraep", "metro"}),
            max_ep_size=tile_waterfill.MAX_RANKS,
            supports_concurrent_microbatches=False,  # one P2P epoch per process
            build_router=partial(_build_router, candidates=candidates, tile_rows=tile_rows),
            fallback=local,
        )
    if waterfill_option("load_view") == "local":
        return local
    # Not every rank is guaranteed to enter LPLB's collective, so a second
    # one after it could hang.
    return replace(
        local, rank_load="global", incompatible_with=frozenset({"lplb"}), fallback=local
    )


def _build_router(
    context: RouterBuildContext, candidates: str | None = None, tile_rows: int = 1
) -> WaterfillL2Router:
    return WaterfillL2Router(
        source_rank=context.source_rank,
        world_size=context.ep_size,
        experts_per_rank=context.experts_per_rank,
        candidates=candidates or waterfill_option("candidates"),
        tile_rows=tile_rows,
        process_group=getattr(context.collectives, "device_group", None) if tile_rows > 1 else None,
        a2a_backend=context.a2a_backend,
    )


@dataclass
class _TileWaterfill:
    """One exchange shared by all layers of this router. Calls must not overlap."""

    tile_rows: int
    rank: int
    num_ranks: int
    experts_per_rank: int
    process_group: Any
    decode_graphs_only: bool
    peer_exchange: PeerExchange | None = field(default=None, init=False)
    _set_up: bool = field(default=False, init=False)
    _warned: bool = field(default=False, init=False)

    def set_up_exchange(self) -> None:
        if self._set_up or self.num_ranks == 1 or self.process_group is None:
            return
        from evenmoe.kernels.p2p import create_peer_exchange

        width = tile_waterfill.payload_width(self.num_ranks * self.experts_per_rank)
        self.peer_exchange = create_peer_exchange(self.process_group, width=width)
        if self.peer_exchange is not None:
            tile_waterfill.warm_up()
        self._set_up = True

    def exchanges(self, request: RoutingRequest) -> bool:
        # MegaMoE can skip eager TopK on idle ranks. Only captured decode runs in lockstep.
        return not self.decode_graphs_only or (
            request.stage is RoutingStage.DECODE and torch.cuda.is_current_stream_capturing()
        )

    def plan(self, request: RoutingRequest, physical: Tensor) -> Tensor | None:
        """Return shared ranks for decode or None to run local row-level Waterfill."""
        if self.peer_exchange is None:
            if self.num_ranks > 1 and not self._warned:
                logger.warning(
                    "waterfill tile mode: no NVLink P2P count exchange (%s), using local row-level Waterfill.",
                    "P2P unavailable" if self._set_up else "no EP group or prepare_layer was not called",
                )
                self._warned = True
            return None
        if not self.exchanges(request):
            return None

        # DeepEP must exchange before checking the stage. Only ranks with real
        # non-decode rows veto the plan, even if an idle rank has padding.
        decoding = request.stage is RoutingStage.DECODE
        rows, status = tile_waterfill.count_and_exchange(
            physical, self.num_ranks * self.experts_per_rank,
            0 if request.stage is RoutingStage.IDLE else request.token_count,
            self.peer_exchange, keep_local=not decoding,
        )
        if not decoding:
            return None
        return tile_waterfill.plan_and_assign(
            rows, num_local_physical=self.experts_per_rank, rank=self.rank,
            num_tokens=physical.shape[0], tile_rows=self.tile_rows, status=status,
            out_dtype=physical.dtype,
        )


ROUTING_POLICY = RoutingPolicySpec(
    "waterfill",
    WaterfillL2Router.phase,
    rank_load="local",
    supported_a2a_backends=(A2A_DEEPEP, A2A_MEGAMOE),
    configure=_configure,
    build_router=_build_router,
)
