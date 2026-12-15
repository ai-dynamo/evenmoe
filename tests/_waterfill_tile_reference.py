# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host mirror of Waterfill's tile-mode kernels (csrc/tile_waterfill.cuh), bit-exact, for the tests."""

import torch

from evenmoe.core.types import PlacementSnapshot
from evenmoe.kernels.p2p import PeerExchange
from evenmoe.kernels.tile_waterfill import payload_width

R, PER, K = 8, 32, 8
P = R * PER
TILES = (1, 8, 16, 24, 32, 64, 128)
COST_LIMIT = 1 << 25
ROW_WEIGHT4 = 6  # 4 * rho, rho = 1.5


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
    if token_count is None:
        nv = ids.shape[0]
    elif isinstance(token_count, torch.Tensor):
        nv = int(token_count.reshape(-1)[0]) if token_count.numel() else ids.shape[0]
    else:
        nv = int(token_count)
    nv = max(0, min(nv, ids.shape[0]))
    flat = ids[:nv].reshape(-1)
    flat = flat[(flat >= 0) & (flat < num_physical)]
    out = torch.zeros(payload_width(num_physical), dtype=torch.int32)
    out[:num_physical] = torch.bincount(flat, minlength=num_physical).to(torch.int32)
    out[num_physical] = nv
    out[num_physical + 1] = int(bool(keep_local))
    return out


def plan(gathered, *, num_physical, num_local_physical, tile, status=0):
    """Plan ``[5, R]`` int32: quota, nv, routed tiles, routed rows, keep-local (every rank computes the same)."""

    g = gathered.detach().cpu().to(torch.int64)
    ranks, per = g.shape[0], int(num_local_physical)
    assert num_physical == ranks * per
    nv = g[:, num_physical].tolist()
    flagged = any(n > 0 and f != 0 for n, f in zip(nv, g[:, num_physical + 1].tolist()))
    totals = g[:, :num_physical].sum(0).reshape(ranks, per)
    tiles = (-(-totals // tile)).sum(1).tolist()
    rows = totals.sum(1).tolist()
    routed_tiles, routed_rows = list(tiles), list(rows)
    max_tiles, max_rows = max(tiles), max(rows)
    num_full, rem = divmod(sum(nv), tile)
    wt, wr = 4 * tile, ROW_WEIGHT4
    inc = wt + tile * wr
    cost = [wt * tiles[r] + wr * rows[r] for r in range(ranks)]
    local = status != 0 or flagged or any(c + (num_full + 1) * inc >= COST_LIMIT or n < 0 for c, n in zip(cost, nv))
    if local:
        quota = list(nv)
    else:
        quota = [0] * ranks
        for q in [tile] * num_full + ([rem] if rem else []):

            def key(r, q=q):
                cls = 0 if tiles[r] + 1 <= max_tiles and rows[r] + q <= max_rows else 1 if tiles[r] + 1 <= max_tiles else 2
                return (cls, cost[r], r)

            r = min(range(ranks), key=key)
            quota[r] += q
            cost[r] += inc
            tiles[r] += 1
            rows[r] += q
    return torch.tensor([quota, nv, routed_tiles, routed_rows, [int(local)] * ranks], dtype=torch.int32)


def assign(plan_tensor, rank, num_tokens):
    """Destination rank of each of this rank's ``num_tokens`` shared rows (-1 past nv).

    All shared rows of all ranks, interleaved round-robin by source rank, cut
    into the quotas in rank order; every row stays local if the plan says so
    (a failed exchange, a keep-local flag, a cost overflow).
    """

    p = plan_tensor.detach().cpu().to(torch.int64)
    local_only = bool(p[4, 0])
    quota, nv = p[0].tolist(), p[1].tolist()
    out = torch.full((num_tokens,), -1, dtype=torch.int64)
    quota_end = torch.tensor([0, *torch.tensor(quota).cumsum(0).tolist()])
    for i in range(min(nv[rank], num_tokens)):
        position = sum(min(n, i) for n in nv) + sum(1 for t in range(rank) if nv[t] > i)
        out[i] = rank if local_only else int(torch.searchsorted(quota_end, position, right=True)) - 1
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
