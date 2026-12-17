# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU reference for tile Waterfill and a single-device P2P test harness."""

from bisect import bisect_right
from itertools import accumulate
from typing import NamedTuple

import torch

from evenmoe.core.types import PlacementSnapshot
from evenmoe.kernels.p2p import PeerExchange
from evenmoe.kernels.tile_waterfill import payload_width

R, PER, K = 8, 32, 8
P = R * PER
TILES = (1, 8, 16, 24, 32, 64, 128)
COST_LIMIT = 1 << 25


def snapshot(ranks, device):
    p = ranks * PER
    p2l = torch.randperm(p, generator=torch.Generator().manual_seed(3))
    inv = torch.argsort(p2l).to(torch.int32)
    return PlacementSnapshot(
        layer_id=0, num_logical_experts=p, num_physical_experts=p, ep_size=ranks, num_local_physical_experts=PER,
        physical_to_logical_map=p2l.to(device), logical_to_physical_candidates=inv[:, None].to(torch.int64).to(device),
        logical_to_physical_count=torch.ones(p, dtype=torch.int64, device=device), default_physical_for_logical=inv.to(device),
    )


def batch(seed, n, experts=P):
    g = torch.Generator().manual_seed(seed)
    if n == 0:
        return torch.zeros(0, K, dtype=torch.int64)
    hot = torch.rand(experts, generator=g) ** 3
    return torch.stack([torch.multinomial(hot, K, generator=g) for _ in range(n)])


def count_rows(physical_ids, num_physical, token_count, keep_local=False):
    """Payload row ``[W]`` int32: rows of the first ``nv`` tokens per physical expert, nv, the keep-local flag."""

    ids = physical_ids.detach().cpu().to(torch.int64)
    ids = ids if ids.dim() == 2 else ids.reshape(-1, 1)
    if isinstance(token_count, torch.Tensor):
        token_count = token_count.flatten()[0] if token_count.numel() else None
    nv = len(ids) if token_count is None else max(0, min(int(token_count), len(ids)))
    out = torch.zeros(payload_width(num_physical), dtype=torch.int32)
    if not keep_local:
        flat = ids[:nv].reshape(-1)
        flat = flat[(flat >= 0) & (flat < num_physical)]
        out[:num_physical] = torch.bincount(flat, minlength=num_physical).to(torch.int32)
    out[num_physical] = nv
    out[num_physical + 1] = int(bool(keep_local))
    return out


class Plan(NamedTuple):
    quota: list[int]
    tokens: list[int]
    routed_tiles: list[int]
    local: bool


def plan(gathered, tile, num_physical=P, *, status=0):
    """Award shared tiles in order of capacity, cost and destination rank."""
    g = gathered.cpu().long()
    ranks = len(g)
    tokens = g[:, num_physical].tolist()
    veto = any(n and flag for n, flag in zip(tokens, g[:, num_physical + 1].tolist()))
    loads = g[:, :num_physical].sum(0).reshape(ranks, -1)
    tiles = ((loads + tile - 1) // tile).sum(1).tolist()
    rows = loads.sum(1).tolist()
    routed_tiles = tiles.copy()
    max_tiles, max_rows = max(tiles), max(rows)
    total = sum(tokens)
    cost = [4 * tile * t + 6 * n for t, n in zip(tiles, rows)]
    step = 10 * tile
    if status or veto or min(tokens) < 0 or max(cost) + (total // tile + 1) * step >= COST_LIMIT:
        return Plan(tokens.copy(), tokens, routed_tiles, True)

    quota = [0] * ranks
    for start in range(0, total, tile):
        take = min(tile, total - start)

        def priority(r, take=take):
            capacity = 2 if tiles[r] >= max_tiles else int(rows[r] + take > max_rows)
            return capacity, cost[r], r

        r = min(range(ranks), key=priority)
        quota[r] += take
        cost[r] += step
        tiles[r] += 1
        rows[r] += take
    return Plan(quota, tokens, routed_tiles, False)


def assign(plan, rank, num_tokens):
    """Interleave rows by source, cut at quota boundaries and mark padding with -1."""
    out = torch.full((num_tokens,), -1, dtype=torch.int64)
    valid = min(plan.tokens[rank], num_tokens)
    if plan.local:
        out[:valid] = rank
        return out
    ends = list(accumulate(plan.quota))
    for i in range(valid):
        position = sum(min(n, i) for n in plan.tokens) + sum(n > i for n in plan.tokens[:rank])
        out[i] = bisect_right(ends, position)
    return out


def local_peer_exchanges(num_ranks, width, device="cuda", timeout_ms=2000.0):
    """Single-process stand-in for an EP group: every rank's receive buffer on one device."""

    words = 2 * num_ranks * width
    buffers = torch.zeros(num_ranks, words, dtype=torch.int32, device=device)
    pointers = [int(buffers[r].data_ptr()) for r in range(num_ranks)]
    return [
        PeerExchange(
            rank=r, world_size=num_ranks, peer_buffers=torch.tensor(pointers, dtype=torch.int64, device=device),
            buffer_words=words, state=torch.zeros(2, dtype=torch.int32, device=device),
            timeout_ns=int(timeout_ms * 1e6), _keepalive=(buffers,),
        )
        for r in range(num_ranks)
    ]
