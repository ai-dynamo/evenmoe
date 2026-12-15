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

Tile mode (``tile_rows`` > 1, from metadata or ``EVENMOE_WATERFILL_TILE_ROWS``,
set to the MoE kernel's ``BLOCK_M``): in decode, place the shared rows in whole
GEMM tiles of a plan every rank computes from the per-expert counts it
exchanges over NVLink P2P (:mod:`evenmoe.kernels.tile_waterfill`). Every other
call routes as ``local`` row-level Waterfill: other stages, no P2P, and on
MegaMoE every call outside a decode CUDA graph capture. The options above do
not apply to the tile plan (``WATERFILL_CANDIDATES`` still applies to that
local fallback). The tile plan returns ``shared_expert_rank`` in the routed
ids' dtype, the row-level paths in int64.

The framework contract: every EP rank makes every routing call (an idle rank
routes an empty batch, or its padding rows with ``token_count`` 0 or stage
``idle``); on MegaMoE every EP rank replays the same decode CUDA graph or
none does (SGLang takes ``can_run_decode_cuda_graph`` as the minimum over the
DP ranks).
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from functools import partial
from typing import Any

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
from evenmoe.kernels.ops.waterfill import waterfill_select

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


def tile_rows_option(config: RoutingPolicyConfig) -> int:
    """``tile_rows`` from the policy metadata, else ``EVENMOE_WATERFILL_TILE_ROWS``, else 1 (row-level)."""

    rows = config.metadata.get("tile_rows")
    if rows is None:
        rows = os.environ.get("EVENMOE_WATERFILL_TILE_ROWS", "").strip() or "1"
    try:
        value = int(rows) if isinstance(rows, str) else rows
    except ValueError:
        value = None
    if type(value) is not int or not 1 <= value <= _MAX_TILE_ROWS:
        raise ValueError(f"waterfill tile_rows must be an int in [1, {_MAX_TILE_ROWS}], got {rows!r}.")
    return value


_MAX_TILE_ROWS = 1 << 25  # the plan's cost key


class WaterfillL2Router(TokenRouter):
    """Shared-expert Waterfill rank selection router.

    Implements ``core.TokenRouter``. ``route_tokens`` consumes a
    ``RoutingRequest`` whose canonical fields carry per-batch state:

    - ``request.routed_rank_load``: per-rank routed expert assignment count.
    - ``request.active_rank_token_count``: per-rank active token count
      (set only in dynamic mode; ``None`` signals static mode).
    The constructor receives the stable contiguous physical layout geometry;
    per-request tensors remain in ``RoutingRequest``.

    Tile mode counts physical IDs itself. Its row-level fallback uses the
    placement's physical-to-rank map when available.
    """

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
        if not 1 <= tile_rows <= _MAX_TILE_ROWS:
            raise ValueError(f"WaterfillL2Router.tile_rows must lie in [1, {_MAX_TILE_ROWS}].")
        self.source_rank = source_rank
        self.local_preference = local_preference
        self.world_size = world_size
        self.experts_per_rank = experts_per_rank
        if candidates not in _OPTIONS["candidates"][1]:
            raise ValueError(f"WaterfillL2Router.candidates={candidates!r} is not routed or all.")
        self.candidates = candidates
        self.tile_mode = (
            _TileWaterfill(
                tile_rows,
                source_rank,
                world_size,
                experts_per_rank,
                process_group,
                decode_graphs_only=a2a_backend == A2A_MEGAMOE,
            )
            if tile_rows > 1
            else None
        )
        self.requires_all_stages = self.tile_mode is not None

    def prepare_layer(self, snapshot: PlacementSnapshot) -> None:
        """Tile mode: set up the P2P exchange once (a collective, outside graph capture)."""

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
        if self.tile_mode is not None:
            ready = self.tile_mode.ready()
            exchanges = ready and self.tile_mode.exchanges(request)
            decision = self.tile_mode.route(request, policy) if exchanges else None
            if decision is not None:
                return decision
            # One rank, no P2P, a call that does not exchange, or not decode: local row-level Waterfill.
            request = self.tile_mode.as_local_request(request, warn=not ready and self.world_size > 1)
        topk_ids = request.routed_physical_topk_ids
        if topk_ids is None:
            raise ValueError("WaterfillL2Router requires routed_physical_topk_ids.")
        if not isinstance(topk_ids, Tensor):
            raise TypeError("WaterfillL2Router requires torch.Tensor topk_ids.")
        routed = request.routed_rank_load
        if routed is None or not isinstance(routed, Tensor):
            raise ValueError("WaterfillL2Router requires routed_rank_load as a torch.Tensor.")

        active = request.active_rank_token_count
        if active is not None and not isinstance(active, Tensor):
            raise TypeError(
                "WaterfillL2Router.active_rank_token_count must be a torch.Tensor or None."
            )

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
    # TODO: read load_view / candidates from ``config`` once a deployment can pass them.
    local = replace(
        ROUTING_POLICY,
        configure=None,
        build_router=partial(_build_router, candidates=waterfill_option("candidates")),
    )
    if tile_rows > 1:
        # Every EP rank must join every exchange, so the orchestrator must call
        # it on every stage: tile mode picks decode itself.
        if config.enabled_stages is not None:
            raise ValueError("waterfill tile mode plans decode only by itself; it does not take enabled_stages.")
        return replace(
            ROUTING_POLICY,
            configure=None,
            rank_load=None,  # counts the routed physical ids itself
            requires_placement_state=True,  # the framework calls prepare_layer, which sets up P2P
            supported_a2a_backends=(A2A_DEEPEP, A2A_MEGAMOE),
            # Not every rank enters LPLB's collective; UltraEP and METRO with tile mode are untested.
            incompatible_with=frozenset({"lplb", "ultraep", "metro"}),
            max_ep_size=_tile_max_ranks(),
            supports_concurrent_microbatches=False,  # one P2P epoch per process
            build_router=partial(_build_router, tile_rows=tile_rows),
            fallback=local,
        )
    if waterfill_option("load_view") == "local":
        return local
    # Not every rank is guaranteed to enter LPLB's collective, so a second
    # one after it could hang.
    return replace(
        local, rank_load="global", incompatible_with=frozenset({"lplb"}), fallback=local
    )


def _tile_max_ranks() -> int:
    from evenmoe.kernels.tile_waterfill import MAX_RANKS

    return MAX_RANKS


def _build_router(
    context: RouterBuildContext, candidates: str | None = None, tile_rows: int = 1
) -> WaterfillL2Router:
    return WaterfillL2Router(
        source_rank=context.source_rank,
        world_size=context.ep_size,
        experts_per_rank=context.experts_per_rank,
        candidates=candidates or waterfill_option("candidates"),
        tile_rows=tile_rows,
        process_group=getattr(context.collectives, "device_group", None),
        a2a_backend=context.a2a_backend,
    )


class _TileWaterfill:
    """Tile mode of :class:`WaterfillL2Router`."""

    def __init__(
        self,
        tile_rows: int,
        rank: int,
        num_ranks: int,
        experts_per_rank: int,
        process_group: Any,
        *,
        decode_graphs_only: bool = False,
    ):
        from evenmoe.kernels.tile_waterfill import MAX_RANKS, payload_width

        if num_ranks > MAX_RANKS:
            raise ValueError(f"waterfill tile mode supports at most {MAX_RANKS} EP ranks, got {num_ranks}.")
        self.tile_rows = tile_rows
        self.rank = rank
        self.num_ranks = num_ranks
        self.experts_per_rank = experts_per_rank
        self.width = payload_width(num_ranks * experts_per_rank)
        self._process_group = process_group
        # MegaMoE: an idle rank skips TopK in eager forwards, so only exchange
        # in calls captured into decode CUDA graphs, which every rank replays.
        self.decode_graphs_only = decode_graphs_only
        self._set_up = False
        self._warned = False
        self.peer_exchange: Any = None  # NVLink P2P buffers; None = local row-level Waterfill

    def set_up_exchange(self) -> None:
        if self._set_up or self.num_ranks == 1 or self._process_group is None:
            return
        from evenmoe.kernels.p2p import create_peer_exchange
        from evenmoe.kernels.tile_waterfill import warm_up

        self.peer_exchange = create_peer_exchange(self._process_group, width=self.width)
        if self.peer_exchange is not None:
            warm_up()
        self._set_up = True

    def ready(self) -> bool:
        """Whether the counts can be exchanged (NVLink P2P is set up; never with one rank)."""

        return self.peer_exchange is not None

    def as_local_request(self, request: RoutingRequest, *, warn: bool) -> RoutingRequest:
        """The request for local row-level Waterfill: this rank's routed load, no global view."""

        from evenmoe.kernels.ops.counting import count_routed_per_rank

        if warn and not self._warned:
            self._warned = True
            logger.warning(
                "waterfill tile mode: no NVLink P2P count exchange (%s), so it routes as local "
                "row-level Waterfill.",
                "P2P is unavailable" if self._set_up else "no EP process group, or prepare_layer was not called",
            )
        physical = request.routed_physical_topk_ids
        if not isinstance(physical, Tensor):
            raise TypeError("waterfill tile mode requires routed_physical_topk_ids as a torch.Tensor.")
        placement = request.placement
        if physical.shape[0] == 0:  # the row-level path returns before reading the load
            return replace(request, routed_rank_load=physical.new_zeros(self.num_ranks, dtype=torch.int64), active_rank_token_count=None)
        routed = count_routed_per_rank(
            physical,
            world_size=self.num_ranks,
            experts_per_rank=self.experts_per_rank,
            physical_to_rank_map=None if placement is None else placement.physical_to_rank_map,
        )
        return replace(request, routed_rank_load=routed, active_rank_token_count=None)

    def exchanges(self, request: RoutingRequest) -> bool:
        """Whether this call joins the exchange (every rank must decide alike).

        With ``decode_graphs_only``, only a call captured into a decode CUDA
        graph does: every rank replays the same graph, so the exchange stays in
        step, and no other call advances the exchange's epoch.
        """

        if not self.decode_graphs_only:
            return True
        return request.stage is RoutingStage.DECODE and torch.cuda.is_current_stream_capturing()

    def route(self, request: RoutingRequest, policy: RoutingPolicyConfig) -> RoutingDecision | None:
        """The tile plan, or None when this rank is not decoding.

        Every rank exchanges on every exchanging call, whatever its stage, so
        the exchange stays in step. A rank with rows that is not decoding flags
        its row, which keeps every rank's rows local for that call (always
        valid); it then routes as local row-level Waterfill (None). An idle
        rank (no rows, or stage ``idle`` with padding rows) does not veto the plan.
        """

        from evenmoe.kernels.tile_waterfill import count_and_exchange, plan_and_assign

        physical = request.routed_physical_topk_ids
        if not isinstance(physical, Tensor):
            raise TypeError("waterfill tile mode requires routed_physical_topk_ids as a torch.Tensor.")
        decoding = request.stage is RoutingStage.DECODE
        rows, status = count_and_exchange(
            physical,
            self.num_ranks * self.experts_per_rank,
            0 if request.stage is RoutingStage.IDLE else request.token_count,
            self.peer_exchange,
            keep_local=not decoding,
        )
        if not decoding:
            return None
        shared_rank = plan_and_assign(
            rows.view(self.num_ranks, -1),
            num_local_physical=self.experts_per_rank,
            rank=self.rank,
            num_tokens=physical.shape[0],
            tile_rows=self.tile_rows,
            status=status,
            out_dtype=physical.dtype,
        )
        return RoutingDecision(
            routed_physical_topk_ids=physical,
            topk_weights=request.topk_weights,
            shared_expert_rank=shared_rank,
            metadata={"policy": policy.name},
        )


ROUTING_POLICY = RoutingPolicySpec(
    "waterfill",
    WaterfillL2Router.phase,
    rank_load="local",
    supported_a2a_backends=(A2A_DEEPEP, A2A_MEGAMOE),
    configure=_configure,
    build_router=_build_router,
)
