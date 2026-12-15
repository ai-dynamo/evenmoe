# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU check of Waterfill's tile mode over real NVLink P2P (not collected by pytest).

    torchrun --nproc-per-node 8 tests/multigpu_waterfill_tile.py

A) K1's P2P exchange against ``dist.all_gather`` of the host-mirror payloads and
   K2 against the host mirror, eager and CUDA-graph replay, tiles 1..128, idle
   ranks; a late peer makes the others keep every row local and the next call
   is back in step.
B) The whole policy (``static+waterfill`` with ``tile_rows``, through
   ``MoELoadBalancer.from_algorithm``) and the SGLang adapter over the P2P
   exchange, one balancer per swept tile; CUDA-graph replay.
C) On MegaMoE: eager calls (any stage, some ranks skipping them) never touch
   the exchange, a captured decode graph replayed by every rank gives the tile
   plan, and a rank that runs eagerly while the others replay costs them
   timed-out calls with rows kept local, then local routing, never a hang.

Prints one PASS/FAIL line per section on rank 0 and exits non-zero on a failure.
"""

import os
import sys
import time
import traceback

import _waterfill_tile_reference as ref
import torch
import torch.distributed as dist

from evenmoe import MoELoadBalancer
from evenmoe.adapters.sglang.routing import to_routing_request, to_sglang_routing_output
from evenmoe.core.routing_pipeline import RoutingPipeline
from evenmoe.core.types import PlacementSnapshot, RoutingPolicyConfig
from evenmoe.kernels.p2p import create_peer_exchange
from evenmoe.kernels.tile_waterfill import count_and_exchange, payload_width, plan_and_assign

K, PER = 8, 32
TILES = (1, 8, 16, 24, 32, 64, 128)
RSF = 2.5


def log(*args):
    if dist.get_rank() == 0:
        print(*args, flush=True)


class WithGroup:
    """The framework's collectives: tile mode sets up P2P over ``device_group``."""

    def __init__(self, group):
        self.device_group = group
        self.rank, self.world_size = dist.get_rank(group), dist.get_world_size(group)

    def all_reduce_sum(self, x):
        dist.all_reduce(x, group=self.device_group)
        return x


def batch(seed, n, experts, device):
    if n == 0:
        return torch.zeros(0, K, dtype=torch.int32, device=device)
    g = torch.Generator().manual_seed(seed)
    hot = torch.rand(experts, generator=g) ** 3
    return torch.stack([torch.multinomial(hot, K, generator=g) for _ in range(n)]).to(torch.int32).to(device)


def all_gather_rows(row):
    out = [torch.empty_like(row) for _ in range(dist.get_world_size())]
    dist.all_gather(out, row)
    return torch.stack(out)


def nv_for(step, rank, ranks):
    if step % 3 == 0 and rank == ranks - 1:
        return 0  # an idle rank
    return (7 * step + 13 * rank) % 97 + (1 if step % 2 else 40)


def check_k2(gathered, status, want, me, p, n, tile):
    shared = plan_and_assign(gathered, num_local_physical=PER, rank=me, num_tokens=n, tile_rows=tile, status=status)
    want_plan = ref.plan(want.cpu(), num_physical=p, num_local_physical=PER, tile=tile)
    assert torch.equal(shared.cpu(), ref.assign(want_plan, me, n))
    received = torch.bincount(shared[shared >= 0].to(torch.int64), minlength=dist.get_world_size())
    dist.all_reduce(received)
    assert received.cpu().tolist() == want_plan[0].tolist(), "the ranks' splits must add up to the same quotas"


def section_a(me, ranks, dev, group):
    p = ranks * PER
    width = payload_width(p)
    ex = create_peer_exchange(group, width=width)
    assert ex is not None, "P2P exchange unavailable"
    checked = 0
    for tile in TILES:
        for step in range(6):
            n = nv_for(step, me, ranks)
            x = batch(1000 * tile + 10 * step + me, n + 3, p, dev)  # 3 rows past nv
            rows, status = count_and_exchange(x, p, n, ex)
            want = all_gather_rows(ref.count_rows(x, p, n).to(dev))
            assert int(status.item()) == 0 and torch.equal(rows, want)
            check_k2(rows, status, want, me, p, x.shape[0], tile)
            checked += 1
    # CUDA graph: K1 + K2 captured once, replayed with new inputs.
    x_buf = torch.zeros(160, K, dtype=torch.int32, device=dev)
    nv_buf = torch.zeros(1, dtype=torch.int32, device=dev)

    def run():
        rows, status = count_and_exchange(x_buf, p, nv_buf, ex)
        return rows, status, plan_and_assign(rows, num_local_physical=PER, rank=me, num_tokens=160, tile_rows=24, status=status)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_rows, g_status, g_shared = run()
    dist.barrier()
    for step in range(10):
        n = nv_for(step, me, ranks) % 150
        x = batch(77 * step + me, 160, p, dev)
        x[n:] = -1
        x_buf.copy_(x)
        nv_buf.fill_(n)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        want = all_gather_rows(ref.count_rows(x, p, n).to(dev))
        assert int(g_status.item()) == 0 and torch.equal(g_rows, want)
        assert torch.equal(g_shared.cpu(), ref.assign(ref.plan(want.cpu(), num_physical=p, num_local_physical=PER, tile=24), me, 160))
        checked += 1
    # Late peer: rank 3 arrives ~300 ms late with a 50 ms timeout.
    late = create_peer_exchange(group, width=width, timeout_ms=50)
    x = batch(5, 20, p, dev)
    for _ in range(2):  # compile and settle first
        count_and_exchange(x, p, 20, late)
        torch.cuda.synchronize()
        dist.barrier()
    if me == 3 % ranks:
        time.sleep(0.3)
    rows, status = count_and_exchange(x, p, 20, late)
    shared = plan_and_assign(rows, num_local_physical=PER, rank=me, num_tokens=20, tile_rows=16, status=status)
    torch.cuda.synchronize()
    if me != 3 % ranks:
        assert int(status.item()) != 0, "a late peer must fail the waiting ranks' call"
        assert shared.tolist() == [me] * 20, "a failed call keeps every row local"
    dist.barrier()
    rows, status = count_and_exchange(x, p, 20, late)
    torch.cuda.synchronize()
    want = all_gather_rows(ref.count_rows(x, p, 20).to(dev))
    assert int(status.item()) == 0 and torch.equal(rows, want), "the next call is back in step"
    return checked


def snapshot(ranks, device):
    p = ranks * PER
    p2l = torch.randperm(p, generator=torch.Generator().manual_seed(3))
    inv = torch.argsort(p2l).to(torch.int32)
    return PlacementSnapshot(
        layer_id=0, num_logical_experts=p, num_physical_experts=p, ep_size=ranks, num_local_physical_experts=PER,
        physical_to_logical_map=p2l.to(device), logical_to_physical_candidates=inv[:, None].to(torch.int64).to(device),
        logical_to_physical_count=torch.ones(p, dtype=torch.int64, device=device), default_physical_for_logical=inv.to(device),
    )


def section_b(me, ranks, dev, group):
    p = ranks * PER
    snap = snapshot(ranks, dev)
    inv = snap.default_physical_for_logical.cpu().to(torch.int64)

    def balancer(tile):
        config = RoutingPolicyConfig("waterfill", metadata={"tile_rows": tile})
        coll = WithGroup(group)
        lb = MoELoadBalancer.from_algorithm(
            RoutingPipeline.from_value(["static", config]), ep_size=ranks, source_rank=me, experts_per_rank=PER, collectives=coll
        )
        lb.on_placement_committed(snap)
        return lb

    checked = 0
    for tile in TILES[1:]:  # tile_rows=1 is row-level Waterfill
        lb = balancer(tile)
        assert lb._routing_policies["waterfill"].tile_mode.peer_exchange is not None, "P2P inside one node"
        for step in range(4):
            n = nv_for(step, me, ranks)
            x = batch(500 * tile + 10 * step + me, n + 2, p, dev)
            w = torch.rand(x.shape[0], K, device=dev)
            row = ref.count_rows(inv[x.cpu().to(torch.int64)], p, n)
            want = ref.assign(ref.plan(all_gather_rows(row.to(dev)).cpu(), num_physical=p, num_local_physical=PER, tile=tile), me, x.shape[0])
            req = to_routing_request(
                layer_id=0, logical_topk_ids=x, topk_weights=w, placement=snap,
                token_count=torch.tensor([n], dtype=torch.int32, device=dev), routed_scaling_factor=RSF, stage="decode",
            )
            dec = lb.route_tokens(req)
            assert torch.equal(dec.shared_expert_rank.cpu().to(torch.int64), want)
            out = to_sglang_routing_output(dec, num_routed_experts=p, world_size=ranks, routed_scaling_factor=RSF)
            assert torch.equal(out.topk_ids[:n, K].cpu().to(torch.int64), want[:n] * (PER + 1) + PER)
            checked += 1
    # Ranks in different stages: every rank still exchanges; a call with a
    # prefilling rank keeps the decoding ranks' rows local.
    lb = balancer(64)
    for step in range(6):
        n = nv_for(step, me, ranks)
        stage = "prefill" if step % 2 and me == 1 else "decode"
        x = batch(900 + 10 * step + me, n, p, dev)
        req = to_routing_request(
            layer_id=0, logical_topk_ids=x, topk_weights=torch.rand(n, K, device=dev), placement=snap,
            token_count=torch.tensor([n], dtype=torch.int32, device=dev), routed_scaling_factor=RSF, stage=stage,
            policies=("static", "waterfill") if step >= 2 else (),
        )
        dec = lb.route_tokens(req)
        shared = dec.shared_expert_rank.cpu().to(torch.int64)
        out = to_sglang_routing_output(dec, num_routed_experts=p, world_size=ranks, routed_scaling_factor=RSF)
        assert out.topk_ids.shape == (n, K + 1)
        assert torch.equal(out.topk_ids[:, K].cpu().to(torch.int64), shared * (PER + 1) + PER)
        row = ref.count_rows(inv[x.cpu().to(torch.int64)], p, n, keep_local=stage != "decode")
        want = ref.assign(ref.plan(all_gather_rows(row.to(dev)).cpu(), num_physical=p, num_local_physical=PER, tile=64), me, n)
        if stage == "decode":
            assert torch.equal(shared, want)
            if step % 2:
                assert shared.tolist() == [me] * n, "a prefilling rank keeps the decoding ranks' rows local"
        else:
            assert shared.shape == (n,) and bool(((shared >= 0) & (shared < ranks)).all())  # local row-level Waterfill
        checked += 1
    # CUDA graph of the whole policy + adapter, replayed with new inputs.
    lb = balancer(16)
    x_buf = torch.full((96, K), -1, dtype=torch.int32, device=dev)
    w_buf = torch.rand(96, K, device=dev)
    nv_buf = torch.zeros(1, dtype=torch.int32, device=dev)

    def run():
        req = to_routing_request(
            layer_id=0, logical_topk_ids=x_buf, topk_weights=w_buf, placement=snap, token_count=nv_buf,
            routed_scaling_factor=RSF, stage="decode",
        )
        dec = lb.route_tokens(req)
        return dec, to_sglang_routing_output(dec, num_routed_experts=p, world_size=ranks, routed_scaling_factor=RSF)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_dec, g_out = run()
    dist.barrier()
    for step in range(10):
        n = nv_for(step, me, ranks) % 90
        x = batch(31 * step + me, 96, p, dev)
        x[n:] = -1
        x_buf.copy_(x)
        nv_buf.fill_(n)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        row = ref.count_rows(inv[x.cpu().to(torch.int64).clamp(min=0)].masked_fill(x.cpu() < 0, -1), p, n)
        want = ref.assign(ref.plan(all_gather_rows(row.to(dev)).cpu(), num_physical=p, num_local_physical=PER, tile=16), me, 96)
        assert torch.equal(g_dec.shared_expert_rank.cpu().to(torch.int64), want)
        assert torch.equal(g_out.topk_ids[:n, K].cpu().to(torch.int64), want[:n] * (PER + 1) + PER)
        checked += 1
    return checked


def section_c(me, ranks, dev, group):
    p = ranks * PER
    snap = snapshot(ranks, dev)
    inv = snap.default_physical_for_logical.cpu().to(torch.int64)
    coll = WithGroup(group)
    lb = MoELoadBalancer.from_algorithm(
        RoutingPipeline.from_value(["static", RoutingPolicyConfig("waterfill", metadata={"tile_rows": 64})]),
        ep_size=ranks, source_rank=me, experts_per_rank=PER, collectives=coll, a2a_backend="megamoe",
    )
    lb.on_placement_committed(snap)
    tile_mode = lb._routing_policies["waterfill"].tile_mode
    assert tile_mode.decode_graphs_only and tile_mode.peer_exchange is not None
    tile_mode.peer_exchange = create_peer_exchange(group, width=tile_mode.width, timeout_ms=50)
    state = tile_mode.peer_exchange.state

    def request(x, w, nv, stage):
        return to_routing_request(
            layer_id=0, logical_topk_ids=x, topk_weights=w, placement=snap, token_count=nv, routed_scaling_factor=RSF, stage=stage
        )

    checked = 0
    # Eager: every stage, the last rank idle (skips TopK, so makes no call) on odd steps.
    for step in range(6):
        if step % 2 and me == ranks - 1:
            continue
        n = nv_for(step, me, ranks) + 1
        x = batch(700 + 10 * step + me, n, p, dev)
        stage = ("decode", "prefill", "mixed")[step % 3]
        shared = lb.route_tokens(request(x, torch.rand(n, K, device=dev), n, stage)).shared_expert_rank
        assert shared.shape == (n,) and bool(((shared >= 0) & (shared < ranks)).all())  # local row-level Waterfill
        checked += 1
    torch.cuda.synchronize()
    assert state.tolist() == [0, 0], "an eager call must not touch the exchange"
    # A decode graph, captured after an eager warm-up (as SGLang does) and replayed by every rank.
    x_buf = torch.full((96, K), -1, dtype=torch.int32, device=dev)
    w_buf = torch.rand(96, K, device=dev)
    nv_buf = torch.zeros(1, dtype=torch.int32, device=dev)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lb.route_tokens(request(x_buf, w_buf, nv_buf, "decode"))
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_shared = lb.route_tokens(request(x_buf, w_buf, nv_buf, "decode")).shared_expert_rank
    torch.cuda.synchronize()
    assert state.tolist() == [0, 0], "capture runs nothing"
    dist.barrier()

    def replay(step, eager_rank=None):
        n = nv_for(step, me, ranks) % 90
        x = batch(41 * step + me, 96, p, dev)
        x[n:] = -1
        torch.cuda.synchronize()
        dist.barrier()
        if me == eager_rank:  # this rank runs the step eagerly: no exchange
            shared = lb.route_tokens(request(x[:n].contiguous(), w_buf[:n], n, "decode")).shared_expert_rank
        else:
            x_buf.copy_(x)
            nv_buf.fill_(n)
            graph.replay()
            shared = g_shared
        torch.cuda.synchronize()
        return n, x, shared

    for step in range(8):
        n, x, shared = replay(step)
        if step == 3:  # an eager prefill on every rank between replays
            y = batch(55 + me, 5, p, dev)
            lb.route_tokens(request(y, torch.rand(5, K, device=dev), 5, "prefill"))
        row = ref.count_rows(inv[x.cpu().to(torch.int64).clamp(min=0)].masked_fill(x.cpu() < 0, -1), p, n)
        want = ref.assign(ref.plan(all_gather_rows(row.to(dev)).cpu(), num_physical=p, num_local_physical=PER, tile=64), me, 96)
        assert torch.equal(shared.cpu().to(torch.int64), want)
        checked += 1
    torch.cuda.synchronize()
    assert state.tolist() == [8, 0], "one exchange per replay, none for eager calls"
    # Rank 2 runs one step eagerly while the others replay; then every rank replays again. The others
    # time out from then on and stop after 8 calls; rank 2, one epoch behind, reads their previous
    # messages (valid, stale counts) until they stop, then times out 8 times and stops too.
    eager = 2 % ranks
    for step in range(20):
        n, _, shared = replay(100 + step, eager if step == 0 else None)
        if step == 0 and me != eager:
            assert shared[:n].tolist() == [me] * n, "a timed-out call keeps every row local"
        assert bool(((shared[:n] >= 0) & (shared[:n] < ranks)).all())
        checked += 1
    torch.cuda.synchronize()
    assert int(state[1].item()) >= 8, "the counters stay out of step, so the exchange stops"
    return checked


def main():
    dist.init_process_group("nccl")
    me, ranks = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", me)))
    dev = torch.device("cuda", torch.cuda.current_device())
    failed = False
    for name, section in (("A exchange", section_a), ("B policy", section_b), ("C MegaMoE decode graphs", section_c)):
        try:
            checked = section(me, ranks, dev, dist.group.WORLD)
            ok = torch.tensor([1], device=dev)
        except Exception:  # noqa: BLE001 -- report every rank's failure; the others may hang in a collective
            print(f"rank {me}: {name} failed:\n{traceback.format_exc()}", flush=True)
            checked, ok = 0, torch.tensor([0], device=dev)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        failed |= not bool(ok.item())
        log(f"{name}: {'PASS' if ok.item() else 'FAIL'} ({checked} cases per rank, {ranks} ranks, tiles {TILES})")
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
