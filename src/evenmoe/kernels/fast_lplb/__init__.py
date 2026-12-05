# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fast fused P2P LPLB kernel (exact water-filling LP & tile-aligned LP)."""

from __future__ import annotations

import functools
import pathlib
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


def payload_width(num_logical: int) -> int:
    # Two 11-bit counts packed per int32 (with 10-bit epoch tag), rounded to int4 (4 int32s)
    return ((((int(num_logical) + 1) // 2) + 3) // 4) * 4


@functools.cache
def _pdl(device_index: int) -> int:
    return int(torch.cuda.get_device_capability(device_index)[0] >= 9)


@cache_once
def _fast_lplb_module(id_dtype: torch.dtype) -> Module:
    args = make_cpp_args(id_dtype)
    return load_jit(
        "fast_lplb_fused_v2",
        *args,
        cuda_files=["fast_lplb.cuh"],
        cuda_wrappers=[("fast_lplb_route", f"fast_lplb_route<{args}>")],
        source_root=_HERE,
    )


def warmup(id_dtype: torch.dtype = torch.int32) -> None:
    _fast_lplb_module(id_dtype)


def fast_lplb_route(
    logical_ids: Tensor,
    *,
    single_phy: Tensor,
    fallback_phy: Tensor,
    rep_e: Tensor,
    rep_off: Tensor,
    rep_phy: Tensor,
    rep_gpu: Tensor,
    num_logical: int,
    num_local_physical: int,
    num_rep: int,
    total_slots: int,
    num_ranks: int,
    rank: int,
    tile_m: int = 1,
    wf_sweeps: int = 24,
    token_count: Tensor | int | None = None,
    exchange: PeerExchange | None = None,
    status: Tensor | None = None,
    skip_exchange: bool = False,
) -> Tensor:
    device = logical_ids.device
    ids = (
        logical_ids.contiguous()
        if logical_ids.numel()
        else torch.empty_like(logical_ids, memory_format=torch.contiguous_format)
    )
    out = torch.empty_like(ids)
    if ids.shape[0] == 0 and (exchange is None or skip_exchange):
        return out

    if isinstance(token_count, Tensor):
        nv_tensor = token_count.reshape(-1)[:1].to(device=device, dtype=torch.int32)
        nv_value = 0
    else:
        nv_tensor = torch.empty(0, dtype=torch.int32, device=device)
        nv_value = ids.shape[0] if token_count is None else int(token_count)

    none32 = torch.empty(0, dtype=torch.int32, device=device)
    none64 = torch.empty(0, dtype=torch.int64, device=device)
    if exchange is not None and not skip_exchange:
        peer_buffers = exchange.peer_buffers
        state = exchange.state
        timeout_ns = exchange.timeout_ns
    else:
        peer_buffers = none64
        state = none32
        timeout_ns = 1

    st_buf = none32 if status is None else status
    device_index = device.index if device.index is not None else 0
    _fast_lplb_module(ids.dtype).fast_lplb_route(
        ids,
        out,
        nv_tensor,
        single_phy,
        fallback_phy,
        rep_e,
        rep_off,
        rep_phy,
        rep_gpu,
        peer_buffers,
        state,
        st_buf,
        int(nv_value),
        int(num_logical),
        int(num_local_physical),
        int(num_rep),
        int(total_slots),
        int(num_ranks),
        int(rank),
        int(tile_m),
        int(wf_sweeps),
        int(bool(skip_exchange)),
        int(timeout_ns),
        _pdl(device_index),
    )
    return out
