# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tile Waterfill counts, exchanges and assigns shared rows in one CTA."""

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

MAX_RANKS = 32  # one warp lane per rank in the plan


def payload_width(num_physical: int) -> int:
    """Words of one count row: P counts, nv and the keep-local flag, rounded up to 4."""
    return (int(num_physical) + 2 + 3) // 4 * 4


@functools.cache
def _pdl(device_index: int) -> int:
    return int(torch.cuda.get_device_capability(device_index)[0] >= 9)


@cache_once
def _module(dtype: torch.dtype) -> Module:
    args = make_cpp_args(dtype)
    return load_jit(
        "tile_waterfill",
        *args,
        cuda_files=["tile_waterfill.cuh"],
        cuda_wrappers=[("route", f"tile_waterfill<{args}>")],
        source_root=_HERE,
    )


def warm_up() -> None:
    """Compile both ID types before graph capture."""
    for dtype in (torch.int32, torch.int64):
        _module(dtype)


def route(
    physical_ids: Tensor,
    num_physical: int,
    token_count: Tensor | int | None,
    exchange: PeerExchange,
    tile_rows: int,
    *,
    keep_local: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return shared ranks, exchanged counts and exchange status.

    Non-decode ranks set keep_local, send zero expert counts and get an
    empty rank tensor. Their valid token count still vetoes the plan if
    positive. A missing or empty token count means all rows are valid.
    """
    device = physical_ids.device
    ids = (
        physical_ids.contiguous()
        if physical_ids.numel()
        else torch.empty_like(physical_ids, memory_format=torch.contiguous_format)
    )
    if isinstance(token_count, Tensor) and token_count.numel() == 0:
        token_count = None
    if isinstance(token_count, Tensor):
        nv_tensor, nv_value = token_count.reshape(-1)[:1].to(device=device, dtype=torch.int32), 0
    else:
        nv_tensor = torch.empty(0, dtype=torch.int32, device=device)
        nv_value = ids.shape[0] if token_count is None else int(token_count)

    out = torch.empty((exchange.world_size, payload_width(num_physical)), dtype=torch.int32, device=device)
    status = torch.empty(1, dtype=torch.int32, device=device)
    shared = torch.empty(0 if keep_local else ids.shape[0], dtype=ids.dtype, device=device)
    _module(ids.dtype).route(
        ids, nv_tensor, out, exchange.peer_buffers, exchange.state, status, shared,
        nv_value, int(keep_local), num_physical, tile_rows, exchange.rank,
        exchange.buffer_words, exchange.timeout_ns, _pdl(device.index),
    )
    return shared, out, status
