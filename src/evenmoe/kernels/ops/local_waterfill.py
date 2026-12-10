# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-collective per-step local waterfill replica routing operators."""

from __future__ import annotations

import logging
import math
import pathlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from evenmoe.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

MAX_LOGICAL = 1024
MAX_RANKS = 64
MAX_REPLICATED = 256
MAX_K = 8
MAX_SLOTS = 16

_HERE = pathlib.Path(__file__).parent.resolve()
_EMPTY_I32_CACHE: dict[torch.device, Tensor] = {}


def _empty_i32_on(device: torch.device) -> Tensor:
    buf = _EMPTY_I32_CACHE.get(device)
    if buf is None:
        buf = torch.empty((0,), dtype=torch.int32, device=device)
        _EMPTY_I32_CACHE[device] = buf
    return buf


@cache_once
def _local_waterfill_module() -> Module:
    return load_jit(
        "local_waterfill",
        cuda_files=["local_waterfill.cuh"],
        cuda_wrappers=[
            ("route_inplace_i32", "local_waterfill_route_inplace_i32"),
            ("route_inplace_i64", "local_waterfill_route_inplace_i64"),
            ("lut_remap_inplace_i32", "local_waterfill_lut_remap_inplace_i32"),
            ("lut_remap_inplace_i64", "local_waterfill_lut_remap_inplace_i64"),
        ],
        source_root=_HERE,
    )


_CUDA_KERNEL_AVAILABLE: bool | None = None


def cuda_kernel_available() -> bool:
    """Return True when the tvm-ffi CUDA local-waterfill kernel can be built."""
    global _CUDA_KERNEL_AVAILABLE
    if _CUDA_KERNEL_AVAILABLE is None:
        try:
            import tvm_ffi  # noqa: F401
        except ImportError:
            _CUDA_KERNEL_AVAILABLE = False
        else:
            _CUDA_KERNEL_AVAILABLE = bool(torch.cuda.is_available())
    return _CUDA_KERNEL_AVAILABLE


@dataclass
class LocalWaterfillTables:
    """Compact per-layer lookup tables derived from one committed placement.

    Multiple copies of a logical expert on the *same* GPU collapse to a single
    physical slot on that GPU so waterfill never double-counts a rank's load.
    Fixed-capacity buffers are updated in-place on placement commits so CUDA
    graphs remain valid.
    """

    num_logical: int
    num_ranks: int
    capacity: int
    single_rank: Tensor   # [E] int32 (-1 if >=2 unique holding GPUs, else owning GPU)
    rep_e: Tensor         # [capacity] int32
    rep_k: Tensor         # [capacity] int32
    rep_gpus: Tensor      # [capacity, MAX_K] int32
    rep_init_share: Tensor  # [capacity, MAX_K] float32 (multiplicity share m_j / M)
    rep_count: Tensor     # [1] int32 (live replicated count <= capacity)
    cands: Tensor         # [E, MAX_K] int32 (first physical slot per unique GPU)
    all_cands: Tensor     # [E, MAX_SLOTS] int32 (all physical slots grouped by unique GPU)
    gpu_slot_packed: Tensor  # [E, MAX_K] int32 ((offset << 8) | count per unique GPU)
    total_slots: Tensor   # [E] int32 (total packed physical slots <= MAX_SLOTS)
    num_valid: Tensor     # [E] int32 (number of unique holding GPUs, clamped to MAX_K)
    has_replicated: bool
    rank_cands: Tensor    # [E, MAX_K] int32 (rank-specific affinity candidates)
    rank_num_valid: Tensor  # [E] int32 (number of non-zero affinity candidates for my_rank)
    rank_cdf: Tensor      # [E, MAX_K] float32 (exact multiplicity-preserving affinity CDF)
    rank_lut: Tensor      # [E] int32 (contiguous 1-to-1 LUT when all_single_rank_target is True)
    all_single_flag: Tensor  # [1] int32 device flag (1 if all_single_rank_target else 0)
    all_single_rank_target: bool = False
    my_rank: int = -1
    local_affinity: float = 0.0
    collapse_max_k: int = 0


def _compute_table_arrays(
    physical_to_logical_map: Tensor,
    num_logical: int,
    num_ranks: int,
    capacity: int,
    my_rank: int = -1,
    local_affinity: float = 0.0,
    collapse_max_k: int = 0,
) -> tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, bool,
    Tensor, Tensor, Tensor, Tensor, bool,
]:
    p2l = physical_to_logical_map.reshape(-1).to(dtype=torch.int64, device="cpu").tolist()
    num_physical = len(p2l)
    if num_logical <= 0:
        raise ValueError(f"num_logical must be positive; got {num_logical}.")
    if num_ranks <= 0 or num_physical % num_ranks != 0:
        raise ValueError(
            f"num_physical_experts={num_physical} must be divisible by num_ranks={num_ranks}."
        )
    if capacity <= 0 or capacity > MAX_REPLICATED:
        raise ValueError(
            f"capacity={capacity} must lie in [1, {MAX_REPLICATED}]."
        )
    if not math.isfinite(float(local_affinity)):
        raise ValueError(f"local_affinity must be finite; got {local_affinity}.")
    if int(collapse_max_k) < 0:
        raise ValueError(f"collapse_max_k must be >= 0; got {collapse_max_k}.")
    experts_per_rank = num_physical // num_ranks

    # Group all physical slots by unique holding GPU per logical expert so waterfill
    # solves over unique GPUs while splitting each GPU's quota evenly across any
    # same-GPU duplicate physical slots.
    gpu_to_phys: list[dict[int, list[int]]] = [{} for _ in range(num_logical)]
    for phy_id, log_id in enumerate(p2l):
        if log_id < 0 or log_id >= num_logical:
            raise ValueError(
                f"physical_to_logical_map[{phy_id}]={log_id} is outside [0, {num_logical})."
            )
        g = phy_id // experts_per_rank
        gpu_to_phys[log_id].setdefault(g, []).append(phy_id)

    single_rank = torch.full((num_logical,), -1, dtype=torch.int32)
    cands = torch.full((num_logical, MAX_K), -1, dtype=torch.int32)
    all_cands = torch.full((num_logical, MAX_SLOTS), -1, dtype=torch.int32)
    gpu_slot_packed = torch.zeros((num_logical, MAX_K), dtype=torch.int32)
    total_slots = torch.ones((num_logical,), dtype=torch.int32)
    num_valid = torch.ones((num_logical,), dtype=torch.int32)
    rep_e = torch.zeros((capacity,), dtype=torch.int32)
    rep_k = torch.zeros((capacity,), dtype=torch.int32)
    rep_gpus = torch.zeros((capacity, MAX_K), dtype=torch.int32)
    rep_init_share = torch.zeros((capacity, MAX_K), dtype=torch.float32)
    rank_cands = torch.full((num_logical, MAX_K), -1, dtype=torch.int32)
    rank_num_valid = torch.ones((num_logical,), dtype=torch.int32)
    rank_cdf = torch.ones((num_logical, MAX_K), dtype=torch.float32)

    aff = max(0.0, min(1.0, float(local_affinity)))
    use_aff = aff > 0.0 and 0 <= my_rank < num_ranks

    rep_entries: list[tuple[int, int, list[int], list[float]]] = []
    for e in range(num_logical):
        items = list(gpu_to_phys[e].items())
        if not items:
            raise ValueError(
                f"Logical expert {e} has no physical slots in physical_to_logical_map."
            )
        if len(items) > MAX_K:
            raise ValueError(
                f"Logical expert {e} spans {len(items)} unique GPUs, exceeding MAX_K={MAX_K}."
            )
        k = len(items)
        num_valid[e] = k
        off = 0
        mults: list[int] = []
        gpus_k: list[int] = []
        slots0_k: list[int] = []
        for j in range(k):
            g_j, slots = items[j]
            cands[e, j] = slots[0]
            gpus_k.append(g_j)
            slots0_k.append(slots[0])
            # Reserve at least 1 slot for each remaining unique GPU.
            # Coalesce same-GPU duplicate slots onto slots[0] (identical weights on the
            # same GPU) while preserving exact per-GPU multiplicity weight in all_cands
            # so grouped-GEMM avoids redundant HBM weight reads and TILE_M padding.
            max_take = max(1, MAX_SLOTS - off - (k - 1 - j))
            take = min(len(slots), max_take)
            mults.append(len(slots))
            gpu_slot_packed[e, j] = (off << 8) | take
            for s_idx in range(take):
                all_cands[e, off + s_idx] = slots[0]
            off += take
        total_slots[e] = off

        # Build exact multiplicity-preserving local-GPU affinity routing CDF for my_rank:
        #   target total share on GPU g_j across R ranks: T_j = R * (m_j / M)
        #   holding GPU g_j keeps alpha_j = u_j + aff * (min(1, T_j) - u_j) locally
        #   remaining supply S_rem = R - sum(alpha) distributes with p_rem(j) = (T_j - alpha_j) / S_rem
        #   => sum_{r=0..R-1} prob(r -> g_j) == T_j identically for all aff in [0, 1].
        if k == 1:
            rank_cands[e, 0] = slots0_k[0]
            rank_num_valid[e] = 1
            rank_cdf[e, 0] = 1.0
        elif k == num_ranks and use_aff and aff >= 1.0:
            # Every rank holds a local copy of this expert: with full local affinity,
            # route 100% locally regardless of any same-GPU duplicate slots.
            local_slot = slots0_k[0]
            for j, g_j in enumerate(gpus_k):
                if g_j == my_rank:
                    local_slot = slots0_k[j]
                    break
            rank_cands[e, 0] = local_slot
            rank_num_valid[e] = 1
            rank_cdf[e, 0] = 1.0
        elif collapse_max_k >= 2 and k <= collapse_max_k:
            # Collapse low-multiplicity standby replicas onto the single primary slot
            # (lowest within-GPU slot index) so standby copies remain idle (M_e=0)
            # in steady state, avoiding redundant HBM weight loads and partial tiles.
            primary_slot = min(slots0_k, key=lambda s: (s % experts_per_rank, s))
            rank_cands[e, 0] = primary_slot
            rank_num_valid[e] = 1
            rank_cdf[e, 0] = 1.0
        else:
            tot_m = float(sum(mults))
            u = [m / tot_m for m in mults]
            if not use_aff:
                probs = u
            else:
                t_share = [num_ranks * uj for uj in u]
                alpha = [u[j] + aff * (min(1.0, t_share[j]) - u[j]) for j in range(k)]
                s_rem = float(num_ranks) - sum(alpha)
                if s_rem > 1e-9:
                    p_rem = [max(0.0, t_share[j] - alpha[j]) / s_rem for j in range(k)]
                else:
                    p_rem = u
                hold_idx = -1
                for j, g_j in enumerate(gpus_k):
                    if g_j == my_rank:
                        hold_idx = j
                        break
                if hold_idx >= 0:
                    a_h = alpha[hold_idx]
                    probs = [
                        (a_h if j == hold_idx else 0.0) + (1.0 - a_h) * p_rem[j]
                        for j in range(k)
                    ]
                else:
                    probs = p_rem
            nz = [(slots0_k[j], probs[j]) for j in range(k) if probs[j] > 1e-7]
            if not nz:
                nz = [(slots0_k[0], 1.0)]
            s_nz = sum(p for _, p in nz)
            rank_num_valid[e] = len(nz)
            acc = 0.0
            for j, (phy_slot, p_val) in enumerate(nz):
                rank_cands[e, j] = phy_slot
                acc += p_val / s_nz
                rank_cdf[e, j] = 1.0 if j == len(nz) - 1 else acc

        if k == 1:
            single_rank[e] = items[0][0]
        else:
            tot_m_f = float(sum(mults))
            shares = [m_j / tot_m_f for m_j in mults]
            rep_entries.append((k, e, gpus_k, shares))

    # Order replicated experts ascending by replica count k so k=2 pairs balance
    # first and high-degree k>=3 experts act as global equalizers last, achieving
    # >90% convergence in a single coordinate-descent pass.
    rep_entries.sort(key=lambda t: (t[0], t[1]))
    if len(rep_entries) > capacity:
        raise ValueError(
            f"Placement has {len(rep_entries)} replicated logical experts across unique GPUs, "
            f"exceeding capacity={capacity}."
        )
    m = 0
    for k, e, gpus, shares in rep_entries:
        rep_e[m] = e
        rep_k[m] = k
        for j in range(k):
            rep_gpus[m, j] = gpus[j]
            rep_init_share[m, j] = shares[j]
        m += 1

    rep_count = torch.tensor([m], dtype=torch.int32)
    rank_lut = rank_cands[:, 0].contiguous()
    all_single_rank_target = bool((rank_num_valid <= 1).all().item())
    return (
        single_rank,
        rep_e,
        rep_k,
        rep_gpus,
        rep_init_share,
        rep_count,
        cands,
        all_cands,
        gpu_slot_packed,
        total_slots,
        num_valid,
        m > 0,
        rank_cands,
        rank_num_valid,
        rank_cdf,
        rank_lut,
        all_single_rank_target,
    )


def build_local_waterfill_tables(
    physical_to_logical_map: Tensor,
    *,
    num_logical: int,
    num_ranks: int,
    capacity: int | None = None,
    device: torch.device | str | None = None,
    my_rank: int = -1,
    local_affinity: float = 0.0,
    collapse_max_k: int = 0,
) -> LocalWaterfillTables:
    """Build per-layer waterfill tables on ``device`` from a ``[P]`` map."""
    target_device = physical_to_logical_map.device if device is None else torch.device(device)
    num_physical = int(physical_to_logical_map.numel())
    default_cap = max(1, min(MAX_REPLICATED, num_logical, max(num_physical - num_logical, 1)))
    cap = default_cap if capacity is None else int(capacity)
    if cap <= 0 or cap > MAX_REPLICATED:
        raise ValueError(f"capacity={cap} must lie in [1, {MAX_REPLICATED}].")
    (
        sr, re, rk, rg, ris, rc, cands, all_cands, packed, tot_s, nv, has_rep,
        rcands, rnv, rcdf, rlut, all_single,
    ) = _compute_table_arrays(
        physical_to_logical_map,
        num_logical,
        num_ranks,
        cap,
        my_rank=my_rank,
        local_affinity=local_affinity,
        collapse_max_k=collapse_max_k,
    )
    return LocalWaterfillTables(
        num_logical=num_logical,
        num_ranks=num_ranks,
        capacity=cap,
        single_rank=sr.to(target_device, non_blocking=True),
        rep_e=re.to(target_device, non_blocking=True),
        rep_k=rk.to(target_device, non_blocking=True),
        rep_gpus=rg.to(target_device, non_blocking=True),
        rep_init_share=ris.to(target_device, non_blocking=True),
        rep_count=rc.to(target_device, non_blocking=True),
        cands=cands.to(target_device, non_blocking=True),
        all_cands=all_cands.to(target_device, non_blocking=True),
        gpu_slot_packed=packed.to(target_device, non_blocking=True),
        total_slots=tot_s.to(target_device, non_blocking=True),
        num_valid=nv.to(target_device, non_blocking=True),
        has_replicated=has_rep,
        rank_cands=rcands.to(target_device, non_blocking=True),
        rank_num_valid=rnv.to(target_device, non_blocking=True),
        rank_cdf=rcdf.to(target_device, non_blocking=True),
        rank_lut=rlut.to(target_device, non_blocking=True),
        all_single_flag=torch.tensor(
            [1 if all_single else 0], dtype=torch.int32, device=target_device
        ),
        all_single_rank_target=all_single,
        my_rank=my_rank,
        local_affinity=float(local_affinity),
        collapse_max_k=int(collapse_max_k),
    )


def update_local_waterfill_tables_inplace(
    tables: LocalWaterfillTables,
    physical_to_logical_map: Tensor,
    *,
    my_rank: int | None = None,
    local_affinity: float | None = None,
    collapse_max_k: int | None = None,
) -> None:
    """Rewrite existing table tensors in-place after an L1 placement commit."""
    eff_rank = tables.my_rank if my_rank is None else int(my_rank)
    eff_aff = tables.local_affinity if local_affinity is None else float(local_affinity)
    eff_collapse = tables.collapse_max_k if collapse_max_k is None else int(collapse_max_k)
    (
        sr, re, rk, rg, ris, rc, cands, all_cands, packed, tot_s, nv, has_rep,
        rcands, rnv, rcdf, rlut, all_single,
    ) = _compute_table_arrays(
        physical_to_logical_map,
        tables.num_logical,
        tables.num_ranks,
        tables.capacity,
        my_rank=eff_rank,
        local_affinity=eff_aff,
        collapse_max_k=eff_collapse,
    )
    tables.single_rank.copy_(sr, non_blocking=True)
    tables.rep_e.copy_(re, non_blocking=True)
    tables.rep_k.copy_(rk, non_blocking=True)
    tables.rep_gpus.copy_(rg, non_blocking=True)
    tables.rep_init_share.copy_(ris, non_blocking=True)
    tables.rep_count.copy_(rc, non_blocking=True)
    tables.cands.copy_(cands, non_blocking=True)
    tables.all_cands.copy_(all_cands, non_blocking=True)
    tables.gpu_slot_packed.copy_(packed, non_blocking=True)
    tables.total_slots.copy_(tot_s, non_blocking=True)
    tables.num_valid.copy_(nv, non_blocking=True)
    tables.has_replicated = has_rep
    tables.rank_cands.copy_(rcands, non_blocking=True)
    tables.rank_num_valid.copy_(rnv, non_blocking=True)
    tables.rank_cdf.copy_(rcdf, non_blocking=True)
    tables.rank_lut.copy_(rlut, non_blocking=True)
    tables.all_single_flag.fill_(1 if all_single else 0)
    tables.all_single_rank_target = all_single
    tables.my_rank = eff_rank
    tables.local_affinity = eff_aff
    tables.collapse_max_k = eff_collapse


_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_I32_MAX = (1 << 31) - 1


def normalize_num_token_non_padded_cuda(
    num_token_non_padded: Tensor | None,
    *,
    device: torch.device,
    num_tokens: int,
) -> Tensor:
    """Validate and normalize ``num_token_non_padded`` to a 0- or 1-element CUDA int32 tensor.

    Preserves zero-sync CUDA-graph safety for persistent CUDA int32 scalars and
    clamps wider integer dtypes (e.g. int64) in their original dtype before
    narrowing so values like ``2**32`` never wrap to zero.
    """
    if num_token_non_padded is None:
        return _empty_i32_on(device)
    if not isinstance(num_token_non_padded, Tensor):
        raise ValueError(  # noqa: TRY004
            f"num_token_non_padded must be a Tensor or None; got {type(num_token_non_padded).__name__}."
        )
    if num_token_non_padded.dtype not in _INTEGER_DTYPES:
        raise ValueError(
            f"num_token_non_padded must have an integer dtype; got {num_token_non_padded.dtype}."
        )
    if num_token_non_padded.numel() != 1:
        raise ValueError(
            f"num_token_non_padded must contain exactly 1 element; got numel={num_token_non_padded.numel()}."
        )
    if (
        num_token_non_padded.is_cuda
        and num_token_non_padded.device == device
        and num_token_non_padded.dtype == torch.int32
    ):
        return num_token_non_padded.reshape(1)
    if torch.cuda.is_current_stream_capturing():
        raise ValueError(
            "During CUDA graph capture, num_token_non_padded must be a persistent 1-element "
            f"int32 tensor on {device}; got device={num_token_non_padded.device}, "
            f"dtype={num_token_non_padded.dtype}."
        )
    hi = min(max(int(num_tokens), 0), _I32_MAX, int(torch.iinfo(num_token_non_padded.dtype).max))
    clamped = num_token_non_padded.reshape(1).clamp(min=0, max=hi)
    return clamped.to(device=device, dtype=torch.int32)


def _local_waterfill_reference_inplace(
    topk_ids: Tensor,
    tables: LocalWaterfillTables,
    *,
    passes: int = 2,
    rank_seed: int = 0,
    my_rank: int = -1,
    local_bias: float = 0.0,
    num_token_non_padded: Tensor | None = None,
) -> Tensor:
    """Exact CPU / PyTorch reference implementation matching the CUDA kernel."""
    flat = topk_ids.reshape(-1)
    n = flat.numel()
    pad_mask = None
    if num_token_non_padded is not None:
        if not isinstance(num_token_non_padded, Tensor):
            raise ValueError(
                f"num_token_non_padded must be a Tensor or None; got {type(num_token_non_padded).__name__}."
            )
        if num_token_non_padded.dtype not in _INTEGER_DTYPES:
            raise ValueError(
                f"num_token_non_padded must have an integer dtype; got {num_token_non_padded.dtype}."
            )
        if num_token_non_padded.numel() != 1:
            raise ValueError(
                f"num_token_non_padded must contain exactly 1 element; got numel={num_token_non_padded.numel()}."
            )
    if n == 0:
        return topk_ids
    e_num = tables.num_logical
    r_num = tables.num_ranks

    if num_token_non_padded is not None:
        top_k = int(topk_ids.shape[-1]) if topk_ids.ndim >= 2 else 1
        np_val = int(num_token_non_padded.reshape(-1)[0].item())
        lim = max(0, min(n, np_val * top_k))
        pos = torch.arange(n, device=topk_ids.device, dtype=torch.int64)
        pad_mask = pos >= lim

    valid = (flat >= 0) & (flat < e_num)
    if pad_mask is not None:
        valid = valid & (~pad_mask)
    if passes <= 0:
        idx_u32 = torch.arange(n, device=topk_ids.device, dtype=torch.int64)
        h = ((idx_u32 ^ (int(rank_seed) & 0xFFFFFFFF)) * 2654435761) & 0xFFFFFFFF
        h = ((h ^ (h >> 16)) * 2246822519) & 0xFFFFFFFF
        safe_e = torch.where(valid, flat.to(torch.int64), torch.zeros_like(flat, dtype=torch.int64))
        if passes < 0 or tables.local_affinity > 0.0 or tables.collapse_max_k >= 2:
            if tables.all_single_rank_target:
                phy = tables.rank_lut[safe_e].to(topk_ids.dtype)
            else:
                u = (h & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)
                nv = tables.rank_num_valid[safe_e].to(torch.int64)
                row_cdf = tables.rank_cdf[safe_e]
                pick = torch.zeros(n, dtype=torch.int64, device=topk_ids.device)
                for j in range(MAX_K - 1):
                    pick = torch.where(
                        (j + 1 < nv) & (u >= row_cdf[:, j]),
                        torch.full_like(pick, j + 1),
                        pick,
                    )
                phy = tables.rank_cands[safe_e, pick].to(topk_ids.dtype)
        else:
            tot = tables.total_slots[safe_e].to(torch.int64)
            slot = torch.where(tot > 1, (h * tot) >> 32, torch.zeros_like(tot))
            phy = tables.all_cands[safe_e, slot].to(topk_ids.dtype)
        out_flat = torch.where(valid, phy, flat)
        if pad_mask is not None:
            out_flat = torch.where(pad_mask, torch.full_like(out_flat, -1), out_flat)
        flat.copy_(out_flat)
        return topk_ids

    counts = torch.zeros(e_num, dtype=torch.float32, device="cpu")
    if valid.any():
        counts.copy_(
            torch.bincount(flat[valid].to(dtype=torch.int64, device="cpu"), minlength=e_num).float()
        )

    sr = tables.single_rank.cpu().tolist()
    m = int(tables.rep_count.cpu().item())
    re = tables.rep_e.cpu().tolist()[:m]
    rk = tables.rep_k.cpu().tolist()[:m]
    rg = tables.rep_gpus.cpu().tolist()[:m]
    ris = tables.rep_init_share.cpu().tolist()[:m]
    cnt_list = counts.tolist()

    rank_load = [0.0] * r_num
    for e in range(e_num):
        r = sr[e]
        if 0 <= r < r_num:
            rank_load[r] += cnt_list[e]

    allocs: list[list[float]] = []
    for i in range(m):
        k = rk[i]
        c = cnt_list[re[i]]
        a = [c * ris[i][j] for j in range(k)]
        allocs.append(a)
        for j in range(k):
            g = rg[i][j]
            if 0 <= g < r_num:
                rank_load[g] += a[j]

    if local_bias != 0.0 and 0 <= my_rank < r_num:
        rank_load[my_rank] -= float(local_bias) * (sum(rank_load) / r_num)

    cdf = torch.ones((e_num, MAX_K), dtype=torch.float32, device="cpu")
    for p in range(passes):
        last = p == passes - 1
        for i in range(m):
            e = re[i]
            k = rk[i]
            c = cnt_list[e]
            if k <= 1:
                continue
            gs = rg[i][:k]
            cur = []
            for j, g in enumerate(gs):
                b = rank_load[g] - allocs[i][j]
                rank_load[g] = b
                cur.append(b)
            lam = (sum(cur) + c) / k
            for _ in range(k):
                act = [v for v in cur if v < lam]
                if not act:
                    break
                nl = (sum(act) + c) / len(act)
                if abs(nl - lam) < 1e-5:
                    lam = nl
                    break
                lam = nl
            al = [max(0.0, lam - v) for v in cur]
            s = sum(al)
            if s > 1e-6:
                scale = c / s
                acc = 0.0
                for j, g in enumerate(gs):
                    a = al[j] * scale
                    allocs[i][j] = a
                    rank_load[g] = cur[j] + a
                    if last:
                        acc += al[j] / s
                        cdf[e, j] = 1.0 if j == k - 1 else acc
            else:
                u = c / k
                for j, g in enumerate(gs):
                    allocs[i][j] = u
                    rank_load[g] = cur[j] + u
                    if last:
                        cdf[e, j] = 1.0 if j == k - 1 else (j + 1) / k

    cdf_dev = cdf.to(topk_ids.device)
    idx_u32 = torch.arange(n, device=topk_ids.device, dtype=torch.int64)
    h = ((idx_u32 ^ (int(rank_seed) & 0xFFFFFFFF)) * 2654435761) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 2246822519) & 0xFFFFFFFF
    u = (h & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)

    safe_e = torch.where(valid, flat.to(torch.int64), torch.zeros_like(flat, dtype=torch.int64))
    nv = tables.num_valid[safe_e].to(torch.int64)
    row_cdf = cdf_dev[safe_e]  # [N, MAX_K]
    pick = torch.zeros(n, dtype=torch.int64, device=topk_ids.device)
    for j in range(MAX_K - 1):
        pick = torch.where((j + 1 < nv) & (u >= row_cdf[:, j]), torch.full_like(pick, j + 1), pick)
    phy = tables.cands[safe_e, pick].to(topk_ids.dtype)
    out_flat = torch.where(valid, phy, flat)
    if pad_mask is not None:
        out_flat = torch.where(pad_mask, torch.full_like(out_flat, -1), out_flat)
    flat.copy_(out_flat)
    return topk_ids


def local_waterfill_route_inplace(
    topk_ids: Tensor,
    tables: LocalWaterfillTables,
    *,
    counts_scratch: Tensor | None = None,
    cdf_scratch: Tensor | None = None,
    passes: int = 2,
    rank_seed: int = 0,
    my_rank: int = -1,
    local_bias: float = 0.0,
    num_token_non_padded: Tensor | None = None,
    use_cuda_kernel: bool = True,
) -> Tensor:
    """Remap ``topk_ids`` in-place from logical to physical expert IDs."""
    if not topk_ids.is_contiguous():
        raise ValueError("local_waterfill_route_inplace requires a contiguous topk_ids tensor.")
    if not math.isfinite(float(local_bias)):
        raise ValueError(f"local_bias must be finite; got {local_bias}.")
    if (
        use_cuda_kernel
        and topk_ids.is_cuda
        and topk_ids.dtype in (torch.int32, torch.int64)
        and tables.num_logical <= MAX_LOGICAL
        and tables.num_ranks <= MAX_RANKS
        and tables.capacity <= MAX_REPLICATED
        and cuda_kernel_available()
    ):
        mod = _local_waterfill_module()
        flat = topk_ids.reshape(-1)
        top_k = int(topk_ids.shape[-1]) if topk_ids.ndim >= 2 else 1
        num_tokens = int(topk_ids.shape[0]) if topk_ids.ndim >= 1 else 0
        np_buf = normalize_num_token_non_padded_cuda(
            num_token_non_padded, device=topk_ids.device, num_tokens=num_tokens
        )
        use_static_cdf = passes < 0 or (
            passes == 0 and (tables.local_affinity > 0.0 or tables.collapse_max_k >= 2)
        )
        is_capturing = torch.cuda.is_current_stream_capturing()
        use_lut = (
            use_static_cdf
            and tables.all_single_rank_target
            and (not is_capturing)
        )
        if use_lut:
            lut_fn = (
                mod.lut_remap_inplace_i32
                if topk_ids.dtype == torch.int32
                else mod.lut_remap_inplace_i64
            )
            lut_fn(flat, tables.rank_lut, np_buf, top_k)
            return topk_ids
        if counts_scratch is None or cdf_scratch is None:
            raise ValueError(
                "counts_scratch and cdf_scratch are required when not on the 1-to-1 LUT path."
            )
        if counts_scratch.numel() != tables.num_logical + 1:
            raise ValueError(
                f"counts_scratch must have {tables.num_logical + 1} elements; got {counts_scratch.numel()}."
            )
        fn = mod.route_inplace_i32 if topk_ids.dtype == torch.int32 else mod.route_inplace_i64
        eff_passes = -1 if use_static_cdf else int(passes)
        fn(
            flat,
            counts_scratch,
            tables.single_rank,
            tables.rep_e,
            tables.rep_k,
            tables.rep_gpus,
            tables.rep_init_share,
            tables.rep_count,
            tables.rank_cands if use_static_cdf else tables.cands,
            tables.all_cands,
            tables.total_slots,
            tables.rank_num_valid if use_static_cdf else tables.num_valid,
            tables.rank_cdf if use_static_cdf else cdf_scratch,
            tables.rank_lut,
            tables.all_single_flag,
            np_buf,
            top_k,
            int(tables.num_ranks),
            eff_passes,
            int(rank_seed),
            int(my_rank),
            float(local_bias),
        )
        return topk_ids

    return _local_waterfill_reference_inplace(
        topk_ids,
        tables,
        passes=passes,
        rank_seed=rank_seed,
        my_rank=my_rank,
        local_bias=local_bias,
        num_token_non_padded=num_token_non_padded,
    )
