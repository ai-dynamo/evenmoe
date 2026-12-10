# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-place NVLink P2P tile-aware local-first waterfill L2 routing operator."""

from __future__ import annotations

import functools
import pathlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from evenmoe.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from evenmoe.kernels.p2p import PeerExchange

_HERE = pathlib.Path(__file__).parent.resolve()

MAX_LOGICAL = 512
MAX_RANKS = 16
MAX_REP = 256
MAX_REP_SLOTS = 512
SCRATCH_INTS = MAX_LOGICAL + MAX_LOGICAL + MAX_REP_SLOTS + MAX_REP + 4

# Default MegaMoE BLOCK_M switchover (matches SM100 fp8xfp4 BM=64 vs BM=240).
DEFAULT_TILE_M_SMALL = 64
DEFAULT_TILE_M_LARGE = 240
DEFAULT_TILE_M_THRESHOLD = 16384
DEFAULT_WF_SWEEPS = 1

_EMPTY_I32: dict[torch.device, Tensor] = {}
_EMPTY_I64: dict[torch.device, Tensor] = {}


def payload_width(num_logical: int) -> int:
    """Padded int32 payload width (1 expert per int32, aligned to int4)."""
    return ((int(num_logical) + 3) // 4) * 4


def _empty_i32(device: torch.device) -> Tensor:
    buf = _EMPTY_I32.get(device)
    if buf is None:
        buf = torch.empty((0,), dtype=torch.int32, device=device)
        _EMPTY_I32[device] = buf
    return buf


def _empty_i64(device: torch.device) -> Tensor:
    buf = _EMPTY_I64.get(device)
    if buf is None:
        buf = torch.empty((0,), dtype=torch.int64, device=device)
        _EMPTY_I64[device] = buf
    return buf


@functools.cache
def _pdl(device_index: int) -> int:
    return int(torch.cuda.get_device_capability(device_index)[0] >= 9)


@cache_once
def _p2p_tile_waterfill_module(id_dtype: torch.dtype) -> Module:
    args = make_cpp_args(id_dtype)
    return load_jit(
        "p2p_tile_waterfill_v2",
        *args,
        cuda_files=["p2p_tile_waterfill.cuh"],
        cuda_wrappers=[
            ("route_inplace", f"p2p_tile_waterfill_route_inplace<{args}>"),
        ],
        source_root=_HERE,
    )


def warmup(id_dtype: torch.dtype = torch.int32) -> None:
    _p2p_tile_waterfill_module(id_dtype)


@dataclass
class P2pTileWaterfillTables:
    """Fixed-capacity per-layer device metadata updated in-place on L1 commits."""

    num_logical: int
    num_local_physical: int
    num_ranks: int
    source_rank: int
    single_phy: Tensor    # [E] int32
    fallback_phy: Tensor  # [E] int32
    rep_e: Tensor         # [MAX_REP] int32
    rep_off: Tensor       # [MAX_REP + 1] int32
    rep_phy: Tensor       # [MAX_REP_SLOTS] int32
    rep_gpu: Tensor       # [MAX_REP_SLOTS] int32
    meta: Tensor          # [2] int32: [num_rep, total_slots]
    num_rep: int
    total_slots: int
    num_partial_rep: int = 0


def _compute_p2p_arrays(
    physical_to_logical_map: Tensor,
    *,
    num_logical: int,
    num_ranks: int,
    source_rank: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int]:
    p2l = physical_to_logical_map.reshape(-1).to(device="cpu", dtype=torch.int64).tolist()
    num_physical = len(p2l)
    if num_logical <= 0 or num_logical > MAX_LOGICAL:
        raise ValueError(f"num_logical={num_logical} out of supported range [1, {MAX_LOGICAL}].")
    if num_ranks <= 0 or num_ranks > MAX_RANKS or num_physical % num_ranks != 0:
        raise ValueError(
            f"Invalid num_ranks={num_ranks} for num_physical={num_physical}."
        )
    num_local = num_physical // num_ranks

    # Deduplicate same-GPU physical copies: two slots on the same GPU never reduce
    # GPU load and only waste a GEMM tile / weight fetch.
    per_log_gpu_phy: list[dict[int, int]] = [{} for _ in range(num_logical)]
    for phy_id, log_id in enumerate(p2l):
        if 0 <= log_id < num_logical:
            g = phy_id // num_local
            if g not in per_log_gpu_phy[log_id]:
                per_log_gpu_phy[log_id][g] = phy_id

    single_phy = [0] * num_logical
    fallback_phy = [0] * num_logical
    rep_e = [0] * MAX_REP
    rep_off = [0] * (MAX_REP + 1)
    rep_phy = [0] * MAX_REP_SLOTS
    rep_gpu = [0] * MAX_REP_SLOTS

    num_rep = 0
    total_slots = 0
    num_partial_rep = 0
    for e in range(num_logical):
        gmap = per_log_gpu_phy[e]
        if not gmap:
            continue
        gpus_sorted = sorted(gmap.keys())
        fallback_phy[e] = (
            gmap[source_rank] if source_rank in gmap else gmap[gpus_sorted[0]]
        )
        if len(gpus_sorted) == 1:
            single_phy[e] = gmap[gpus_sorted[0]]
        elif num_rep < MAX_REP and total_slots + len(gpus_sorted) <= MAX_REP_SLOTS:
            single_phy[e] = -(num_rep + 1)
            rep_e[num_rep] = e
            for g in gpus_sorted:
                rep_gpu[total_slots] = g
                rep_phy[total_slots] = gmap[g]
                total_slots += 1
            num_rep += 1
            if len(gpus_sorted) < num_ranks:
                num_partial_rep += 1
            rep_off[num_rep] = total_slots
        else:
            single_phy[e] = fallback_phy[e]

    for idx in range(num_rep + 1, MAX_REP + 1):
        rep_off[idx] = total_slots

    return (
        torch.tensor(single_phy, dtype=torch.int32),
        torch.tensor(fallback_phy, dtype=torch.int32),
        torch.tensor(rep_e, dtype=torch.int32),
        torch.tensor(rep_off, dtype=torch.int32),
        torch.tensor(rep_phy, dtype=torch.int32),
        torch.tensor(rep_gpu, dtype=torch.int32),
        torch.tensor([num_rep, total_slots], dtype=torch.int32),
        num_rep,
        total_slots,
        num_partial_rep,
    )


def build_p2p_tile_waterfill_tables(
    physical_to_logical_map: Tensor,
    *,
    num_logical: int,
    num_ranks: int,
    source_rank: int,
    device: torch.device | str | None = None,
) -> P2pTileWaterfillTables:
    target = physical_to_logical_map.device if device is None else torch.device(device)
    sp, fp, re_, ro, rp, rg, meta, num_rep, total_slots, num_partial_rep = _compute_p2p_arrays(
        physical_to_logical_map,
        num_logical=num_logical,
        num_ranks=num_ranks,
        source_rank=source_rank,
    )
    num_local = physical_to_logical_map.numel() // num_ranks
    return P2pTileWaterfillTables(
        num_logical=num_logical,
        num_local_physical=num_local,
        num_ranks=num_ranks,
        source_rank=source_rank,
        single_phy=sp.to(device=target),
        fallback_phy=fp.to(device=target),
        rep_e=re_.to(device=target),
        rep_off=ro.to(device=target),
        rep_phy=rp.to(device=target),
        rep_gpu=rg.to(device=target),
        meta=meta.to(device=target),
        num_rep=num_rep,
        total_slots=total_slots,
        num_partial_rep=num_partial_rep,
    )


def update_p2p_tile_waterfill_tables_inplace(
    tables: P2pTileWaterfillTables,
    physical_to_logical_map: Tensor,
    *,
    source_rank: int | None = None,
) -> None:
    eff_rank = tables.source_rank if source_rank is None else int(source_rank)
    sp, fp, re_, ro, rp, rg, meta, num_rep, total_slots, num_partial_rep = _compute_p2p_arrays(
        physical_to_logical_map,
        num_logical=tables.num_logical,
        num_ranks=tables.num_ranks,
        source_rank=eff_rank,
    )
    tables.single_phy.copy_(sp)
    tables.fallback_phy.copy_(fp)
    tables.rep_e.copy_(re_)
    tables.rep_off.copy_(ro)
    tables.rep_phy.copy_(rp)
    tables.rep_gpu.copy_(rg)
    tables.meta.copy_(meta)
    tables.num_rep = num_rep
    tables.total_slots = total_slots
    tables.num_partial_rep = num_partial_rep
    tables.source_rank = eff_rank


def p2p_tile_waterfill_route_inplace(
    topk_ids: Tensor,
    tables: P2pTileWaterfillTables,
    *,
    exchange: PeerExchange | None,
    status: Tensor | None = None,
    scratch: Tensor | None = None,
    num_token_non_padded: Tensor | None = None,
    tile_m_override: int = 0,
    tile_m_small: int = DEFAULT_TILE_M_SMALL,
    tile_m_large: int = DEFAULT_TILE_M_LARGE,
    tile_m_threshold: int = DEFAULT_TILE_M_THRESHOLD,
    wf_sweeps: int = DEFAULT_WF_SWEEPS,
    mask_padded: bool = False,
    skip_exchange: bool = False,
) -> Tensor:
    """In-place NVLink P2P tile-aligned local-first waterfill routing."""
    if not topk_ids.is_cuda:
        raise RuntimeError("p2p_tile_waterfill_route_inplace requires a CUDA tensor.")
    device = topk_ids.device
    ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    if ids.ndim != 2:
        raise ValueError(f"Expected 2-D topk_ids [num_tokens, top_k]; got {tuple(ids.shape)}.")

    if num_token_non_padded is not None:
        nv_buf = (
            num_token_non_padded.reshape(-1)[:1]
            if num_token_non_padded.dtype == torch.int32 and num_token_non_padded.device == device
            else num_token_non_padded.reshape(-1)[:1].to(device=device, dtype=torch.int32)
        )
    else:
        nv_buf = _empty_i32(device)

    if exchange is not None and not skip_exchange:
        peer_buffers = exchange.peer_buffers
        state = exchange.state
        timeout_ns = exchange.timeout_ns
    else:
        peer_buffers = _empty_i64(device)
        state = _empty_i32(device)
        timeout_ns = 1

    st_buf = _empty_i32(device) if status is None else status
    scr_buf = _empty_i32(device) if scratch is None else scratch
    device_index = device.index if device.index is not None else 0
    _p2p_tile_waterfill_module(ids.dtype).route_inplace(
        ids,
        nv_buf,
        tables.single_phy,
        tables.fallback_phy,
        tables.rep_e,
        tables.rep_off,
        tables.rep_phy,
        tables.rep_gpu,
        tables.meta,
        peer_buffers,
        state,
        st_buf,
        scr_buf,
        int(tables.num_logical),
        int(tables.num_local_physical),
        int(tables.num_ranks),
        int(tables.source_rank),
        int(tile_m_override),
        int(tile_m_small),
        int(tile_m_large),
        int(tile_m_threshold),
        int(wf_sweeps),
        int(bool(mask_padded)),
        int(bool(skip_exchange)),
        int(timeout_ns),
        _pdl(device_index),
    )
    if ids is not topk_ids:
        topk_ids.copy_(ids)
    return topk_ids


def p2p_tile_waterfill_reference_cpu(
    per_rank_topk_ids: list[Tensor],
    physical_to_logical_map: Tensor,
    *,
    num_logical: int,
    num_ranks: int,
    tile_m: int = 64,
    wf_sweeps: int = 2,
    per_rank_non_padded: list[int | None] | None = None,
    mask_padded: bool = False,
) -> tuple[list[Tensor], list[int], list[int]]:
    """Exact CPU reference matching the CUDA P2P tile-aligned local-first algorithm.

    Returns ``(remapped_per_rank, gpu_tiles, gpu_tokens)`` so unit tests can
    verify exact conservation, zero tile spillover, and local-first optimality
    even without multi-GPU hardware.
    """
    p2l = physical_to_logical_map.reshape(-1).to(device="cpu", dtype=torch.int64).tolist()
    num_physical = len(p2l)
    num_local = num_physical // num_ranks
    per_log_gpu_phy: list[dict[int, int]] = [{} for _ in range(num_logical)]
    for phy_id, log_id in enumerate(p2l):
        if 0 <= log_id < num_logical:
            g = phy_id // num_local
            if g not in per_log_gpu_phy[log_id]:
                per_log_gpu_phy[log_id][g] = phy_id

    # Stage 1: Per-rank local counts.
    local_counts = [[0] * num_logical for _ in range(num_ranks)]
    active_rows: list[int] = []
    for r in range(num_ranks):
        ids = per_rank_topk_ids[r].to(device="cpu", dtype=torch.int64)
        nv = ids.shape[0]
        if per_rank_non_padded is not None:
            nv_arg = per_rank_non_padded[r]
            if nv_arg is not None:
                nv = max(0, min(nv, int(nv_arg)))
        active_rows.append(nv)
        for v in ids[:nv].reshape(-1).tolist():
            if 0 <= v < num_logical:
                local_counts[r][v] += 1

    # Stage 2: Global counts & base GPU loads.
    global_cnt = [sum(local_counts[r][e] for r in range(num_ranks)) for e in range(num_logical)]
    tiles = [0] * num_ranks
    toks = [0] * num_ranks
    reps: list[tuple[int, int, list[int]]] = []
    for e in range(num_logical):
        gmap = per_log_gpu_phy[e]
        gs = sorted(gmap.keys())
        c = global_cnt[e]
        if len(gs) == 1:
            g = gs[0]
            if c > 0:
                toks[g] += c
                if tile_m > 1:
                    tiles[g] += (c + tile_m - 1) // tile_m
        elif len(gs) > 1:
            reps.append((e, c, gs))

    # Stage 3: Constrained-first tile-aligned waterfill.
    eff_tm = max(1, int(tile_m))
    reps.sort(key=lambda item: (0 if len(item[2]) < num_ranks else 1, -item[1]))
    alloc: dict[int, dict[int, int]] = {}
    for e, c, gs in reps:
        a = {g: 0 for g in gs}
        if c > 0:
            q, rem = divmod(c, eff_tm)
            for _ in range(q):
                bg = min(gs, key=lambda g: (tiles[g], toks[g], g))
                a[bg] += eff_tm
                tiles[bg] += 1
                toks[bg] += eff_tm
            if rem > 0:
                bg = min(gs, key=lambda g: (tiles[g], toks[g], g))
                a[bg] += rem
                tiles[bg] += 1
                toks[bg] += rem
        alloc[e] = a

    for _ in range(max(0, min(4, wf_sweeps))):
        if max(tiles) - min(tiles) <= 1:
            break
        any_imp = False
        for e, c, gs in reps:
            if c <= 0 or len(gs) <= 1:
                continue
            a = alloc[e]
            if c <= eff_tm:
                sg = next((g for g in gs if a[g] > 0), None)
                if sg is None:
                    continue
                dg = min((g for g in gs if g != sg), key=lambda g: (tiles[g], toks[g], g))
                old_mtl, new_mtl = max(tiles[sg], tiles[dg]), max(tiles[sg] - 1, tiles[dg] + 1)
                old_mtk, new_mtk = max(toks[sg], toks[dg]), max(toks[sg] - c, toks[dg] + c)
                if new_mtl < old_mtl or (new_mtl == old_mtl and new_mtk < old_mtk):
                    a[sg] -= c
                    tiles[sg] -= 1
                    toks[sg] -= c
                    a[dg] += c
                    tiles[dg] += 1
                    toks[dg] += c
                    any_imp = True
            else:
                donors = [g for g in gs if a[g] >= eff_tm]
                if not donors:
                    continue
                sg = max(donors, key=lambda g: (tiles[g], toks[g], g))
                dg = min(gs, key=lambda g: (tiles[g], toks[g], g))
                if sg == dg:
                    continue
                delta = min((tiles[sg] - tiles[dg]) >> 1, a[sg] // eff_tm)
                if delta == 0 and tiles[sg] == tiles[dg] + 1 and toks[dg] + eff_tm < toks[sg]:
                    delta = 1
                if delta > 0:
                    dt = delta * eff_tm
                    a[sg] -= dt
                    tiles[sg] -= delta
                    toks[sg] -= dt
                    a[dg] += dt
                    tiles[dg] += delta
                    toks[dg] += dt
                    any_imp = True
        if not any_imp:
            break

    # Pass 3 & Stage 4: Local-First Exact-Quota Slicing + Remap.
    outputs: list[Tensor] = []
    for rank in range(num_ranks):
        ids_in = per_rank_topk_ids[rank].clone()
        ids_cpu = ids_in.to(device="cpu", dtype=torch.int64)
        nv = active_rows[rank]
        # Precompute per-expert local quota lists for this rank.
        quota_list: dict[int, list[tuple[int, int]]] = {}
        for e, _c, gs in reps:
            a = alloc[e]
            my_c = local_counts[rank][e]
            if my_c <= 0:
                continue
            my_sur_start = 0
            my_loc = 0
            my_sur = 0
            for r in range(num_ranks):
                cr = local_counts[r][e]
                qr = a.get(r, 0)
                loc_r = min(cr, qr)
                sur_r = cr - loc_r
                if r < rank:
                    my_sur_start += sur_r
                elif r == rank:
                    my_loc = loc_r
                    my_sur = sur_r
            my_sur_end = my_sur_start + my_sur
            def_acc = 0
            acc = 0
            q_entries: list[tuple[int, int]] = []
            for idx_g, g in enumerate(gs):
                qg = a[g]
                cg = local_counts[g][e]
                def_s = qg - min(cg, qg)
                send_s = 0
                if def_s > 0 and my_sur > 0:
                    lo = max(my_sur_start, def_acc)
                    hi = min(my_sur_end, def_acc + def_s)
                    if hi > lo:
                        send_s += hi - lo
                def_acc += def_s
                if g == rank:
                    send_s += my_loc
                acc += send_s
                end_v = my_c if idx_g == len(gs) - 1 else acc
                q_entries.append((end_v, per_log_gpu_phy[e][g]))
            quota_list[e] = q_entries

        cursors = [0] * num_logical
        flat = ids_cpu[:nv].reshape(-1).tolist()
        mapped: list[int] = []
        for l in flat:
            if l < 0 or l >= num_logical:
                mapped.append(l)
            elif l not in quota_list:
                gmap = per_log_gpu_phy[l]
                gs = sorted(gmap.keys())
                mapped.append(gmap[gs[0]] if gs else l)
            else:
                pos = cursors[l]
                cursors[l] = pos + 1
                chosen = quota_list[l][-1][1]
                for end_v, phy_id in quota_list[l]:
                    if pos < end_v:
                        chosen = phy_id
                        break
                mapped.append(chosen)
        out_cpu = ids_cpu.clone()
        if nv > 0:
            out_cpu[:nv] = torch.tensor(mapped, dtype=torch.int64).reshape(nv, ids_cpu.shape[1])
        if mask_padded and nv < ids_cpu.shape[0]:
            out_cpu[nv:] = -1
        outputs.append(out_cpu.to(device=ids_in.device, dtype=ids_in.dtype))

    return outputs, tiles, toks
