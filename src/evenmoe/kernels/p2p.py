# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocate one symmetric receive buffer per EP rank for tile Waterfill.

The kernel packs each value with a 16-bit epoch and alternates between two
halves of the buffer. Each half has one row per source rank. All ranks must
enter the exchange in the same order, with no overlapping calls.

A timeout, an overwritten slot or a value >= 0xFFFF keeps rows local for
that call. Only missed calls count toward disabling the exchange.
"""

from __future__ import annotations

import hashlib
import logging
import socket
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_MS = 2000.0
# What a missing or unusable symmetric-memory backend raises across torch versions.
_SETUP_ERRORS = (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError)


@dataclass
class PeerExchange:
    """One rank's view: ``peer_buffers[p]`` is rank ``p``'s receive buffer (device address)."""

    rank: int
    world_size: int
    peer_buffers: Tensor
    buffer_words: int
    state: Tensor  # int32 [2]: epoch of the last call, consecutive failed calls
    timeout_ns: int
    _keepalive: tuple[Any, ...] = field(default=(), repr=False)


def _host_key() -> int:
    key = socket.gethostname()
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as handle:
            key += "/" + handle.read().strip()
    except OSError:
        pass
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little", signed=True)


def _all_ranks_ready(error: str, group: Any, device: torch.device) -> bool:
    import torch.distributed as dist

    ready = torch.tensor([not error], dtype=torch.int32, device=device)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
    if ready.item():
        return True
    logger.info("P2P peer exchange disabled: %s", error or "a peer cannot use it")
    return False


def create_peer_exchange(group: Any, *, width: int, timeout_ms: float = DEFAULT_TIMEOUT_MS) -> PeerExchange | None:
    """Set up P2P before graph capture, returning None on all ranks if unavailable."""

    import torch.distributed as dist

    if int(width) <= 0 or not float(timeout_ms) > 0:
        raise ValueError(f"create_peer_exchange needs width > 0 and timeout_ms > 0, got {width} and {timeout_ms}.")
    if not (dist.is_available() and dist.is_initialized()):
        return None
    if group is None:
        group = dist.group.WORLD
    rank, world_size = dist.get_rank(group), dist.get_world_size(group)
    device = torch.device("cuda", torch.cuda.current_device())
    collective_device = device if "nccl" in str(dist.get_backend(group)).lower() else torch.device("cpu")
    host = torch.tensor([_host_key()], dtype=torch.int64, device=collective_device)
    hosts = host.new_empty((world_size,))
    dist.all_gather_into_tensor(hosts, host, group=group)
    if (hosts != hosts[0]).any():
        logger.info("P2P peer exchange disabled: the EP group spans more than one host")
        return None

    words = 2 * world_size * int(width)
    error = ""
    try:
        import torch.distributed._symmetric_memory as symm_mem

        buffer = symm_mem.empty(words, dtype=torch.int32, device=device)
    except _SETUP_ERRORS as exc:
        error = f"symmetric memory unavailable ({exc})"
    # Rendezvous is collective. All ranks must have a buffer before entering.
    if not _all_ranks_ready(error, group, collective_device):
        return None

    try:
        _enable_symm_mem(symm_mem, group)
        handle = symm_mem.rendezvous(buffer, group)
        if len(handle.buffer_ptrs) != world_size or not all(handle.buffer_ptrs):
            error = "symmetric-memory rendezvous returned unusable peer pointers"
    except _SETUP_ERRORS as exc:
        error = f"symmetric-memory rendezvous failed ({exc})"
    # Clear stale epochs before the final collective lets peers start writing.
    if not error:
        buffer.zero_()
        torch.cuda.synchronize(device)
    if not _all_ranks_ready(error, group, collective_device):
        return None

    return PeerExchange(
        rank=rank,
        world_size=world_size,
        peer_buffers=torch.tensor([int(p) for p in handle.buffer_ptrs], dtype=torch.int64, device=device),
        buffer_words=words,
        state=torch.zeros(2, dtype=torch.int32, device=device),
        timeout_ns=int(float(timeout_ms) * 1e6),
        _keepalive=(buffer, handle),
    )


def _enable_symm_mem(symm_mem: Any, group: Any) -> None:
    """Older torch needs symmetric memory enabled per group; newer torch deprecates it as a no-op."""

    enable = getattr(symm_mem, "enable_symm_mem_for_group", None)
    group_name = getattr(group, "group_name", None)
    if enable is None or group_name is None:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        try:
            enable(group_name)
        except _SETUP_ERRORS as exc:
            logger.debug("enable_symm_mem_for_group(%s): %s", group_name, exc)
