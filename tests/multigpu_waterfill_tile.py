# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU check of Waterfill's tile mode over real NVLink P2P (not collected by pytest).

    torchrun --nproc-per-node 8 tests/multigpu_waterfill_tile.py

Checks the fused kernel, the SGLang adapter with mixed stages, and CUDA
graph replay on DeepEP and MegaMoE. Deliberate timeouts exercise recovery.
"""

import os
import time
from types import SimpleNamespace

import _waterfill_tile_reference as ref
import torch
import torch.distributed as dist
from _waterfill_tile_reference import PER, TILES, K, snapshot

from evenmoe import MoELoadBalancer
from evenmoe.adapters.sglang.routing import to_routing_request, to_sglang_routing_output
from evenmoe.core.routing_pipeline import RoutingPipeline
from evenmoe.core.types import RoutingPolicyConfig
from evenmoe.kernels.p2p import create_peer_exchange
from evenmoe.kernels.tile_waterfill import payload_width, route

RSF = 2.5


def batch(seed, n, experts, device):
    return ref.batch(seed, n, experts).to(device=device, dtype=torch.int32)


def all_gather_rows(row):
    out = [torch.empty_like(row) for _ in range(dist.get_world_size())]
    dist.all_gather(out, row)
    return torch.stack(out)


def nv_for(step, rank, ranks):
    if step % 3 == 0 and rank == ranks - 1:
        return 0  # an idle rank
    return (7 * step + 13 * rank) % 97 + (1 if step % 2 else 40)


def expected(rows, me, tile, size):
    plan = ref.plan(rows.cpu(), num_physical=len(rows) * PER, num_local_physical=PER, tile=tile)
    return ref.assign(plan, me, size)


def capture(run):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    dist.barrier()
    return graph, result


def check_kernel(me, ranks, dev, group):
    p = ranks * PER
    ex = create_peer_exchange(group, width=payload_width(p))
    assert ex is not None, "P2P exchange unavailable"
    for tile in TILES:
        for step in range(6):
            n = nv_for(step, me, ranks)
            x = batch(1000 * tile + 10 * step + me, n + 3, p, dev)
            shared, rows, status = route(x, p, n, ex, tile)
            want = all_gather_rows(ref.count_rows(x, p, n).to(dev))
            assert status.item() == 0 and torch.equal(rows, want)
            assert torch.equal(shared.cpu(), expected(want, me, tile, len(x)))

    # A single delayed peer should fail one call, then recover.
    ex.timeout_ns = 50_000_000
    x = batch(5, 20, p, dev)
    torch.cuda.synchronize()
    dist.barrier()
    if me == ranks - 1:
        time.sleep(0.3)
    shared, _, status = route(x, p, 20, ex, 16)
    torch.cuda.synchronize()
    if me != ranks - 1:
        assert status.item() != 0 and shared.tolist() == [me] * 20
    dist.barrier()
    _, rows, status = route(x, p, 20, ex, 16)
    assert status.item() == 0
    assert torch.equal(rows, all_gather_rows(ref.count_rows(x, p, 20).to(dev)))


def check_policy(me, ranks, dev, group, backend):
    p = ranks * PER
    snap = snapshot(ranks, dev)
    inv = snap.default_physical_for_logical

    def balancer(tile):
        policy = RoutingPolicyConfig("waterfill", metadata={"tile_rows": tile})
        lb = MoELoadBalancer.from_algorithm(
            RoutingPipeline.from_value(["static", policy]), ep_size=ranks, source_rank=me,
            experts_per_rank=PER, collectives=SimpleNamespace(device_group=group), a2a_backend=backend,
        )
        lb.on_placement_committed(snap)
        assert lb._routing_policies["waterfill"].peer_exchange is not None
        return lb

    def run(lb, x, weights, n, stage="decode", override=False):
        req = to_routing_request(
            layer_id=0, logical_topk_ids=x, topk_weights=weights, placement=snap, token_count=n,
            routed_scaling_factor=RSF, stage=stage, policies=("static", "waterfill") if override else (),
        )
        dec = lb.route_tokens(req)
        out = to_sglang_routing_output(dec, num_routed_experts=p, world_size=ranks, routed_scaling_factor=RSF)
        return dec.shared_expert_rank, out.topk_ids

    def check(result, x, n, tile, stage="decode"):
        shared, ids = result
        assert ids.shape == (len(x), K + 1)
        assert torch.equal(ids[:n, K], shared[:n] * (PER + 1) + PER)
        row = ref.count_rows(inv[x.long().clamp(min=0)], p, n, keep_local=stage != "decode")
        want = expected(all_gather_rows(row.to(dev)), me, tile, len(x))
        if stage == "decode":
            assert torch.equal(shared.cpu(), want)
        else:
            assert bool(((shared[:n] >= 0) & (shared[:n] < ranks)).all())

    if backend == "deepep":
        for tile in TILES[1:]:
            lb = balancer(tile)
            for step in range(6):
                n = nv_for(step, me, ranks)
                stage = "prefill" if step == 5 and me == 1 else "decode"
                x = batch(500 * tile + 10 * step + me, n + (2 if step < 4 else 0), p, dev)
                count = torch.tensor([n], dtype=torch.int32, device=dev)
                result = run(lb, x, torch.rand(len(x), K, device=dev), count, stage, override=step >= 4)
                check(result, x, n, tile, stage)

    lb = balancer(64)
    exchange = lb._routing_policies["waterfill"].peer_exchange
    if backend == "megamoe":
        # Eager TopK can be skipped on an idle rank.
        for stage in ("decode", "prefill", "mixed"):
            if me != ranks - 1:
                x = batch(123 + me, 5, p, dev)
                run(lb, x, torch.rand(5, K, device=dev), 5, stage)
        assert exchange.state.tolist() == [0, 0]
        exchange.timeout_ns = 50_000_000

    x = torch.full((96, K), -1, dtype=torch.int32, device=dev)
    weights = torch.rand(96, K, device=dev)
    count = torch.zeros(1, dtype=torch.int32, device=dev)
    graph, result = capture(lambda: run(lb, x, weights, count))
    for step in range(10):
        n = nv_for(step, me, ranks) % len(x)
        x.copy_(batch(41 * step + me, len(x), p, dev))
        x[n:] = -1
        count.fill_(n)
        graph.replay()
        torch.cuda.synchronize()
        check(result, x, n, 64)
        if backend == "megamoe" and step == 3:
            run(lb, x, weights, n, "prefill")

    if backend == "megamoe":
        assert exchange.state.tolist() == [10, 0], "only replays advance the exchange"
        # One eager rank misses the first replay. Peers time out and eventually stop.
        for step in range(20):
            dist.barrier()
            if step == 0 and me == 2 % ranks:
                run(lb, x, weights, n)
            else:
                graph.replay()
                torch.cuda.synchronize()
                if step == 0:
                    assert result[0][:n].tolist() == [me] * n
        assert exchange.state[1].item() == 8


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    me, ranks = dist.get_rank(), dist.get_world_size()
    args = (me, ranks, torch.device("cuda", torch.cuda.current_device()), dist.group.WORLD)
    try:
        check_kernel(*args)
        for backend in ("deepep", "megamoe"):
            check_policy(*args, backend)
        dist.barrier()
        if me == 0:
            print(f"PASS: fused kernel, DeepEP and MegaMoE ({ranks} ranks, tiles {TILES})")
    finally:
        dist.destroy_process_group()
