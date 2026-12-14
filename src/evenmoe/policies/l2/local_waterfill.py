# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-collective per-step local waterfill L2 physical-replica router.

For compute/token-bound batches (prefill and large mixed batches), each EP rank
counts its own local logical-expert histogram and runs a fast 2-pass
coordinate-descent waterfill across replicated experts to equalize its outgoing
load across target GPUs, then remaps logical TopK IDs in-place via deterministic
inverse-CDF sampling.

Properties:
- **Zero collectives**: requires no cross-rank all-reduce or synchronization.
- **CUDA-graph & overlap safe**: fixed-capacity per-layer tables updated in-place
  on L1 placement commits; zero per-call tensor allocations on the hot path.
- **Decode-safe**: batches below ``min_tokens`` fall back cleanly to uniform
  dynamic replica routing so small memory-bound batches incur no solver overhead.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import torch
from torch import Tensor

from evenmoe.core.l2 import TokenRouter
from evenmoe.core.policy import A2A_MEGAMOE, RouterBuildContext, RoutingPolicySpec
from evenmoe.core.types import (
    PlacementSnapshot,
    RoutingDecision,
    RoutingPhase,
    RoutingPolicyConfig,
    RoutingRequest,
)
from evenmoe.kernels.ops.local_waterfill import (
    MAX_K,
    LocalWaterfillTables,
    _local_waterfill_module,
    build_local_waterfill_tables,
    cuda_kernel_available,
    local_waterfill_route_inplace,
    normalize_num_token_non_padded_cuda,
    update_local_waterfill_tables_inplace,
)
from evenmoe.kernels.ops.p2p_tile_waterfill import (
    DEFAULT_TILE_M_LARGE,
    DEFAULT_TILE_M_SMALL,
    DEFAULT_TILE_M_THRESHOLD,
    DEFAULT_WF_SWEEPS,
    P2pTileWaterfillTables,
    build_p2p_tile_waterfill_tables,
    p2p_tile_waterfill_route_inplace,
    update_p2p_tile_waterfill_tables_inplace,
)
from evenmoe.kernels.ops.p2p_tile_waterfill import (
    MAX_LOGICAL as P2P_MAX_LOGICAL,
)
from evenmoe.kernels.ops.p2p_tile_waterfill import (
    MAX_RANKS as P2P_MAX_RANKS,
)
from evenmoe.kernels.ops.p2p_tile_waterfill import (
    SCRATCH_INTS as P2P_SCRATCH_INTS,
)
from evenmoe.kernels.ops.p2p_tile_waterfill import (
    payload_width as p2p_payload_width,
)
from evenmoe.kernels.ops.p2p_tile_waterfill import (
    warmup as p2p_warmup,
)
from evenmoe.kernels.p2p import PeerExchange, create_peer_exchange
from evenmoe.policies.l2.replica import route_dynamic_replicas

logger = logging.getLogger(__name__)

DEFAULT_MIN_TOKENS = 2049
DEFAULT_PASSES = 1
DEFAULT_LOCAL_BIAS = 0.25
DEFAULT_LOCAL_AFFINITY = 0.0
DEFAULT_COLLAPSE_MAX_K = 0


class LocalWaterfillL2Router(TokenRouter):
    """Per-step zero-collective waterfill replica router."""

    phase = RoutingPhase.PHYSICAL_ROUTING

    def __init__(
        self,
        *,
        num_gpus: int,
        min_tokens: int = DEFAULT_MIN_TOKENS,
        passes: int = DEFAULT_PASSES,
        local_bias: float = DEFAULT_LOCAL_BIAS,
        local_affinity: float = DEFAULT_LOCAL_AFFINITY,
        collapse_max_k: int = DEFAULT_COLLAPSE_MAX_K,
        source_rank: int = -1,
        rank_seed: int = 0,
        process_group: object | None = None,
        p2p_tile_wf: bool = False,
        tile_m_override: int = 0,
        tile_m_small: int = DEFAULT_TILE_M_SMALL,
        tile_m_large: int = DEFAULT_TILE_M_LARGE,
        tile_m_threshold: int = DEFAULT_TILE_M_THRESHOLD,
        wf_sweeps: int = DEFAULT_WF_SWEEPS,
        p2p_allow_cudagraph: bool = False,
    ) -> None:
        if num_gpus <= 0:
            raise ValueError(f"num_gpus must be positive; got {num_gpus}.")
        self.num_gpus = num_gpus
        self.min_tokens = int(os.environ.get("EVENMOE_LOCAL_WF_MIN_TOKENS", min_tokens))
        if self.min_tokens < 0:
            raise ValueError(f"min_tokens must be >= 0; got {self.min_tokens}.")
        self.passes = int(os.environ.get("EVENMOE_LOCAL_WF_PASSES", passes))
        self.local_bias = float(os.environ.get("EVENMOE_LOCAL_WF_LOCAL_BIAS", local_bias))
        if not math.isfinite(self.local_bias):
            raise ValueError(f"local_bias must be finite; got {self.local_bias}.")
        self.local_affinity = float(
            os.environ.get("EVENMOE_LOCAL_WF_AFFINITY", local_affinity)
        )
        if not math.isfinite(self.local_affinity):
            raise ValueError(f"local_affinity must be finite; got {self.local_affinity}.")
        self.collapse_max_k = int(
            os.environ.get("EVENMOE_LOCAL_WF_COLLAPSE_MAX_K", collapse_max_k)
        )
        if self.collapse_max_k < 0:
            raise ValueError(f"collapse_max_k must be >= 0; got {self.collapse_max_k}.")
        self.source_rank = int(source_rank)
        self.rank_seed = int(rank_seed)
        self._process_group = process_group
        self.p2p_tile_wf = bool(p2p_tile_wf)
        self.tile_m_override = int(
            os.environ.get("EVENMOE_P2P_TILE_M", tile_m_override)
        )
        self.tile_m_small = int(
            os.environ.get("EVENMOE_P2P_TILE_M_SMALL", tile_m_small)
        )
        self.tile_m_large = int(
            os.environ.get("EVENMOE_P2P_TILE_M_LARGE", tile_m_large)
        )
        self.tile_m_threshold = int(
            os.environ.get("EVENMOE_P2P_TILE_M_THRESHOLD", tile_m_threshold)
        )
        self.wf_sweeps = int(os.environ.get("EVENMOE_P2P_WF_SWEEPS", wf_sweeps))
        self.p2p_allow_cudagraph = (
            os.environ.get("EVENMOE_P2P_ALLOW_CUDAGRAPH", "0") == "1"
            if not p2p_allow_cudagraph
            else True
        )
        self._log_stats = os.environ.get("EVENMOE_LOCAL_WF_LOG_STATS", "0") == "1"
        self._wf_active_calls = 0
        self._wf_fallback_calls = 0
        self._tables: dict[int, LocalWaterfillTables] = {}
        self._p2p_tables: dict[int, P2pTileWaterfillTables] = {}
        self._p2p_init_attempted = False
        self._peer_exchange: PeerExchange | None = None
        self._p2p_status: Tensor | None = None
        self._p2p_warmed = False
        self._p2p_top_k: int = 1
        self._p2p_empty_ids: dict[tuple[torch.device, int], Tensor] = {}
        self._p2p_scratch: dict[tuple[torch.device, int], Tensor] = {}
        self._p2p_graph_scratch: list[Tensor] = []
        self._scratch: dict[tuple[torch.device, int, int], tuple[Tensor, Tensor]] = {}
        self._ro_scratch: dict[tuple[torch.device, int], tuple[Tensor, Tensor]] = {}
        self._graph_scratch: list[tuple[Tensor, Tensor]] = []
        self._lut_fn_i32: Any = None
        self._lut_fn_i64: Any = None

    def _get_scratch(
        self,
        device: torch.device,
        num_logical: int,
        *,
        read_only: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if device.type != "cuda":
            counts = torch.zeros(num_logical + 1, dtype=torch.int32, device=device)
            cdf = torch.ones((num_logical, MAX_K), dtype=torch.float32, device=device)
            return counts, cdf
        if read_only:
            # Static CDF / uniform paths (passes <= 0) never mutate counts or cdf.
            rkey = (device, num_logical)
            pair = self._ro_scratch.get(rkey)
            if pair is None:
                counts = torch.zeros(num_logical + 1, dtype=torch.int32, device=device)
                cdf = torch.ones((num_logical, MAX_K), dtype=torch.float32, device=device)
                pair = (counts, cdf)
                if torch.cuda.is_current_stream_capturing():
                    self._graph_scratch.append(pair)
                else:
                    self._ro_scratch[rkey] = pair
            return pair
        if torch.cuda.is_current_stream_capturing():
            # Allocate dedicated scratch per captured positive-pass graph so two
            # graphs captured on the same stream never alias mutable histograms
            # or CTA completion counters when replayed concurrently on separate streams.
            counts = torch.zeros(num_logical + 1, dtype=torch.int32, device=device)
            cdf = torch.ones((num_logical, MAX_K), dtype=torch.float32, device=device)
            pair = (counts, cdf)
            self._graph_scratch.append(pair)
            return pair
        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        key = (device, num_logical, stream_id)
        pair = self._scratch.get(key)
        if pair is None:
            # Last entry counts[num_logical] holds the fused CTA completion counter.
            counts = torch.zeros(num_logical + 1, dtype=torch.int32, device=device)
            cdf = torch.ones((num_logical, MAX_K), dtype=torch.float32, device=device)
            pair = (counts, cdf)
            self._scratch[key] = pair
        return pair

    def _ensure_p2p(
        self,
        *,
        num_logical: int,
        num_ranks: int,
        device: torch.device,
    ) -> None:
        if self._p2p_init_attempted:
            return
        if not self.p2p_tile_wf or self._process_group is None:
            self._p2p_init_attempted = True
            return
        if (
            device.type != "cuda"
            or num_ranks <= 1
            or num_ranks > P2P_MAX_RANKS
            or num_logical <= 0
            or num_logical > P2P_MAX_LOGICAL
            or not cuda_kernel_available()
        ):
            self._p2p_init_attempted = True
            return
        if torch.cuda.is_current_stream_capturing():
            return
        self._p2p_init_attempted = True
        width = p2p_payload_width(num_logical)
        self._peer_exchange = create_peer_exchange(self._process_group, width=width)
        if self._peer_exchange is not None:
            self._p2p_status = torch.zeros(1, dtype=torch.int32, device=device)
            if not self._p2p_warmed:
                self._p2p_warmed = True
                p2p_warmup(torch.int32)
                p2p_warmup(torch.int64)
            logger.info(
                "EvenMoE Auto L2 P2P Tile-Waterfill active: rank=%d/%d E=%d width=%d "
                "tile_m=(override=%d, small=%d, large=%d, thr=%d) sweeps=%d",
                self._peer_exchange.rank,
                self._peer_exchange.world_size,
                num_logical,
                width,
                self.tile_m_override,
                self.tile_m_small,
                self.tile_m_large,
                self.tile_m_threshold,
                self.wf_sweeps,
            )

    def _prepare_p2p_layer(
        self,
        layer_id: int,
        physical_to_logical_map: Tensor,
        *,
        num_logical: int,
        num_ranks: int,
        device: torch.device,
        source_rank: int,
    ) -> None:
        if (
            not self.p2p_tile_wf
            or device.type != "cuda"
            or num_ranks <= 1
            or num_ranks > P2P_MAX_RANKS
            or num_logical <= 0
            or num_logical > P2P_MAX_LOGICAL
        ):
            return
        self._ensure_p2p(num_logical=num_logical, num_ranks=num_ranks, device=device)
        if self._peer_exchange is None:
            return
        eff_rank = source_rank if source_rank >= 0 else self._peer_exchange.rank
        existing = self._p2p_tables.get(layer_id)
        if (
            existing is not None
            and existing.num_logical == num_logical
            and existing.num_ranks == num_ranks
            and existing.single_phy.device == device
        ):
            update_p2p_tile_waterfill_tables_inplace(
                existing,
                physical_to_logical_map,
                source_rank=eff_rank,
            )
            return
        self._p2p_tables[layer_id] = build_p2p_tile_waterfill_tables(
            physical_to_logical_map,
            num_logical=num_logical,
            num_ranks=num_ranks,
            source_rank=eff_rank,
            device=device,
        )

    def p2p_active_for_layer(self, layer_id: int) -> bool:
        """True when all EP ranks will run the lockstep P2P tile-waterfill kernel.

        Depends ONLY on rank-invariant state (symmetric-memory rendezvous,
        committed layer placement ``num_partial_rep``, and CUDA graph capture
        mode), so every EP rank always makes the exact same enter/skip decision.

        - Decode CUDA graphs (stream capturing) bypass P2P unless explicitly
          enabled via ``p2p_allow_cudagraph`` so small memory-bound decode
          batches keep the zero-collective fast path without paying per-layer
          NVLink P2P exchange latency.
        - Layers with zero cross-GPU partial replicas (every expert is either
          single-GPU or full-rank replicated across all EP ranks) bypass P2P
          and hit the zero-collective fused LUT fast path.
        """
        if self._peer_exchange is None:
            return False
        tbl = self._p2p_tables.get(layer_id)
        if tbl is None:
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return self.p2p_allow_cudagraph
        return tbl.num_partial_rep > 0

    def _get_p2p_scratch(self, device: torch.device) -> Tensor:
        if torch.cuda.is_current_stream_capturing():
            cap_buf = torch.zeros(P2P_SCRATCH_INTS, dtype=torch.int32, device=device)
            self._p2p_graph_scratch.append(cap_buf)
            return cap_buf
        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        key = (device, stream_id)
        existing = self._p2p_scratch.get(key)
        if existing is None:
            existing = torch.zeros(P2P_SCRATCH_INTS, dtype=torch.int32, device=device)
            self._p2p_scratch[key] = existing
        return existing

    def route_inplace_empty(
        self,
        layer_id: int,
        device: torch.device,
        *,
        top_k: int | None = None,
    ) -> None:
        """Participate in a lockstep P2P epoch when this DP rank has 0 tokens."""
        if not self.p2p_active_for_layer(layer_id):
            return
        tbl = self._p2p_tables[layer_id]
        eff_k = max(1, int(self._p2p_top_k if top_k is None else top_k))
        ekey = (device, eff_k)
        empty_ids = self._p2p_empty_ids.get(ekey)
        if empty_ids is None:
            empty_ids = torch.empty((0, eff_k), dtype=torch.int32, device=device)
            self._p2p_empty_ids[ekey] = empty_ids
        p2p_tile_waterfill_route_inplace(
            empty_ids,
            tbl,
            exchange=self._peer_exchange,
            status=self._p2p_status,
            scratch=self._get_p2p_scratch(device),
            num_token_non_padded=None,
            tile_m_override=self.tile_m_override,
            tile_m_small=self.tile_m_small,
            tile_m_large=self.tile_m_large,
            tile_m_threshold=self.tile_m_threshold,
            wf_sweeps=self.wf_sweeps,
            mask_padded=False,
        )

    def prepare_layer_map(
        self,
        layer_id: int,
        physical_to_logical_map: Tensor,
        *,
        num_logical: int,
        num_ranks: int | None = None,
        device: torch.device | str | None = None,
        my_rank: int | None = None,
    ) -> LocalWaterfillTables:
        """Build or update in-place the waterfill tables for ``layer_id``."""
        ranks = self.num_gpus if num_ranks is None else num_ranks
        if my_rank is not None and my_rank >= 0:
            self.source_rank = int(my_rank)
        eff_rank = self.source_rank if my_rank is None else int(my_rank)
        target_device = (
            physical_to_logical_map.device if device is None else torch.device(device)
        )
        existing = self._tables.get(layer_id)
        if (
            existing is not None
            and existing.num_logical == num_logical
            and existing.num_ranks == ranks
            and existing.single_rank.device == target_device
        ):
            update_local_waterfill_tables_inplace(
                existing,
                physical_to_logical_map,
                my_rank=eff_rank,
                local_affinity=self.local_affinity,
                collapse_max_k=self.collapse_max_k,
            )
            self._prepare_p2p_layer(
                layer_id,
                physical_to_logical_map,
                num_logical=num_logical,
                num_ranks=ranks,
                device=target_device,
                source_rank=eff_rank,
            )
            return existing
        tables = build_local_waterfill_tables(
            physical_to_logical_map,
            num_logical=num_logical,
            num_ranks=ranks,
            device=target_device,
            my_rank=eff_rank,
            local_affinity=self.local_affinity,
            collapse_max_k=self.collapse_max_k,
        )
        self._tables[layer_id] = tables
        if target_device.type == "cuda" and not torch.cuda.is_current_stream_capturing():
            self._get_scratch(target_device, num_logical, read_only=True)
        self._prepare_p2p_layer(
            layer_id,
            physical_to_logical_map,
            num_logical=num_logical,
            num_ranks=ranks,
            device=target_device,
            source_rank=eff_rank,
        )
        return tables

    def prepare_layer(self, placement: PlacementSnapshot) -> None:
        """Refresh ``placement.layer_id`` tables in-place on placement commit."""
        self.prepare_layer_map(
            placement.layer_id,
            placement.physical_to_logical_map,
            num_logical=placement.num_logical_experts,
            num_ranks=placement.ep_size,
        )

    def has_replicated_layer(self, layer_id: int) -> bool:
        tables = self._tables.get(layer_id)
        return tables is not None and tables.has_replicated

    def route_inplace(
        self,
        layer_id: int,
        logical_topk_ids: Tensor,
        *,
        rank_seed: int | None = None,
        passes: int | None = None,
        my_rank: int = -1,
        local_bias: float | None = None,
        num_token_non_padded: Tensor | None = None,
    ) -> Tensor:
        """Remap ``logical_topk_ids`` in-place using pre-prepared layer tables."""
        tables = self._tables.get(layer_id)
        if tables is None:
            raise RuntimeError(f"Layer {layer_id} was not prepared for LocalWaterfillL2Router.")

        # Lockstep single-node NVLink P2P Tile-Aware Local-First Waterfill fast path.
        if (
            self.p2p_active_for_layer(layer_id)
            and logical_topk_ids.is_cuda
            and logical_topk_ids.ndim == 2
            and logical_topk_ids.dtype in (torch.int32, torch.int64)
            and cuda_kernel_available()
        ):
            if logical_topk_ids.shape[1] > 0:
                self._p2p_top_k = int(logical_topk_ids.shape[1])
            p2p_tbl = self._p2p_tables[layer_id]
            return p2p_tile_waterfill_route_inplace(
                logical_topk_ids,
                p2p_tbl,
                exchange=self._peer_exchange,
                status=self._p2p_status,
                scratch=self._get_p2p_scratch(logical_topk_ids.device),
                num_token_non_padded=num_token_non_padded,
                tile_m_override=self.tile_m_override,
                tile_m_small=self.tile_m_small,
                tile_m_large=self.tile_m_large,
                tile_m_threshold=self.tile_m_threshold,
                wf_sweeps=self.wf_sweeps,
                mask_padded=(num_token_non_padded is not None),
            )

        eff_passes = self.passes if passes is None else passes
        use_static_cdf = eff_passes < 0 or (
            eff_passes == 0 and (tables.local_affinity > 0.0 or tables.collapse_max_k >= 2)
        )
        is_capturing = logical_topk_ids.is_cuda and torch.cuda.is_current_stream_capturing()
        # Capture-stable rule: during CUDA graph capture, route through the general
        # in-place rank_cands/rank_cdf kernel (passes=-1) so a later placement commit
        # that flips all_single_rank_target True->False remains 100% faithful on replay.
        use_lut = use_static_cdf and tables.all_single_rank_target and (not is_capturing)
        # Ultra-fast zero-scratch LUT dispatch on eager CUDA (avoids current_stream()
        # lookup and 18-arg tvm_ffi marshalling on every layer).
        if (
            use_lut
            and not self._log_stats
            and logical_topk_ids.is_cuda
            and logical_topk_ids.is_contiguous()
            and logical_topk_ids.dtype in (torch.int32, torch.int64)
            and cuda_kernel_available()
        ):
            if self._lut_fn_i32 is None:
                mod = _local_waterfill_module()
                self._lut_fn_i32 = mod.lut_remap_inplace_i32
                self._lut_fn_i64 = mod.lut_remap_inplace_i64
            lut_fn = self._lut_fn_i32 if logical_topk_ids.dtype == torch.int32 else self._lut_fn_i64
            assert lut_fn is not None
            top_k = int(logical_topk_ids.shape[-1]) if logical_topk_ids.ndim >= 2 else 1
            num_tokens = int(logical_topk_ids.shape[0]) if logical_topk_ids.ndim >= 1 else 0
            np_buf = normalize_num_token_non_padded_cuda(
                num_token_non_padded, device=logical_topk_ids.device, num_tokens=num_tokens
            )
            lut_fn(logical_topk_ids.reshape(-1), tables.rank_lut, np_buf, top_k)
            return logical_topk_ids

        counts, cdf = (
            (None, None)
            if use_lut
            else self._get_scratch(
                logical_topk_ids.device,
                tables.num_logical,
                read_only=(eff_passes <= 0),
            )
        )
        seed = (self.rank_seed if rank_seed is None else rank_seed) ^ (layer_id * 1000003)
        if self._log_stats:
            if eff_passes > 0:
                self._wf_active_calls += 1
            else:
                self._wf_fallback_calls += 1
            tot_calls = self._wf_active_calls + self._wf_fallback_calls
            if tot_calls % 40000 == 0:
                logger.info(
                    "[EvenMoE LocalWF stats] rank=%d passes=%d min_tokens=%d local_bias=%.3f "
                    "local_affinity=%.3f wf_active_calls=%d wf_fallback_calls=%d",
                    my_rank,
                    self.passes,
                    self.min_tokens,
                    self.local_bias,
                    self.local_affinity,
                    self._wf_active_calls,
                    self._wf_fallback_calls,
                )
        return local_waterfill_route_inplace(
            logical_topk_ids,
            tables,
            counts_scratch=counts,
            cdf_scratch=cdf,
            passes=eff_passes,
            rank_seed=seed,
            my_rank=my_rank,
            local_bias=self.local_bias if local_bias is None else local_bias,
            num_token_non_padded=num_token_non_padded,
        )

    def route_tokens(
        self,
        request: RoutingRequest,
        policy: RoutingPolicyConfig,
    ) -> RoutingDecision:
        placement = request.placement
        if placement is None:
            raise ValueError("LocalWaterfillL2Router requires a committed placement.")

        topk_ids = request.logical_topk_ids
        num_tokens = int(topk_ids.shape[0]) if topk_ids.ndim >= 1 else 0
        tables = self._tables.get(request.layer_id)
        if tables is None:
            tables = self.prepare_layer_map(
                request.layer_id,
                placement.physical_to_logical_map,
                num_logical=placement.num_logical_experts,
                num_ranks=placement.ep_size,
            )

        p2p_active = self.p2p_active_for_layer(request.layer_id)
        if not p2p_active and (num_tokens < self.min_tokens or not tables.has_replicated):
            routed = route_dynamic_replicas(
                topk_ids,
                placement.logical_to_physical_candidates,
                placement.logical_to_physical_count,
            )
            return RoutingDecision(
                routed_physical_topk_ids=routed,
                topk_weights=request.topk_weights,
                metadata={"policy": policy.name, "mode": "dynamic_fallback"},
            )

        out = topk_ids.clone().contiguous()
        token_count = (
            request.token_count if isinstance(request.token_count, Tensor) else None
        )
        self.route_inplace(
            request.layer_id,
            out,
            my_rank=self.source_rank,
            num_token_non_padded=token_count,
        )
        return RoutingDecision(
            routed_physical_topk_ids=out,
            topk_weights=request.topk_weights,
            metadata={
                "policy": policy.name,
                "mode": "p2p_tile_waterfill" if p2p_active else "local_waterfill",
            },
        )


def _build_router(context: RouterBuildContext) -> LocalWaterfillL2Router:
    a2a_backend = context.options.get("a2a_backend")
    is_megamoe = a2a_backend == A2A_MEGAMOE
    rank_invariant = a2a_backend == "none"
    collectives = context.options.get("ep_collectives")
    p2p_env = os.environ.get("EVENMOE_AUTO_P2P_TILE_WF", "0")
    use_p2p = is_megamoe and (p2p_env == "1")
    return LocalWaterfillL2Router(
        num_gpus=context.ep_size,
        min_tokens=1 if is_megamoe else DEFAULT_MIN_TOKENS,
        passes=0 if is_megamoe else DEFAULT_PASSES,
        local_affinity=(
            0.0
            if rank_invariant
            else (1.0 if is_megamoe else DEFAULT_LOCAL_AFFINITY)
        ),
        source_rank=-1 if rank_invariant else context.source_rank,
        rank_seed=0 if rank_invariant else context.source_rank * 2654435761,
        process_group=getattr(collectives, "device_group", None),
        p2p_tile_wf=use_p2p,
    )


ROUTING_POLICY = RoutingPolicySpec(
    "local_waterfill",
    LocalWaterfillL2Router.phase,
    logical_count=None,
    requires_placement_state=True,
    supports_concurrent_microbatches=True,
    graph_stability="stable",
    requires_redundancy=True,
    build_router=_build_router,
)
