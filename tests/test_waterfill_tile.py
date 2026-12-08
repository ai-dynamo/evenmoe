# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Waterfill's tile mode: the plan's and the split's properties, kernels against the host mirror, policy end to end.

Single-GPU P2P tests emulate an EP group in one process (every rank's receive
buffer on one device, each rank's launch on its own stream). The multi-GPU
test is ``tests/multigpu_waterfill_tile.py`` (torchrun).
"""

from dataclasses import replace

import _waterfill_tile_reference as ref
import pytest
import torch

from evenmoe import MoELoadBalancer, RoutingRequest
from evenmoe.core.routing_pipeline import RoutingPipeline
from evenmoe.core.types import PlacementSnapshot, RoutingPolicyConfig, RoutingStage
from evenmoe.policies.l2.waterfill import ROUTING_POLICY, WaterfillL2Router

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")

R, PER, K = 8, 32, 8
P = R * PER
TILES = (1, 8, 16, 24, 32, 64, 128)
NV = [8, 16, 3, 32, 0, 12, 64, 5]  # rank 4 idle, several partial tiles


def _batch(seed, n, experts=P):
    g = torch.Generator().manual_seed(seed)
    if n == 0:
        return torch.zeros(0, K, dtype=torch.int64)
    hot = torch.rand(experts, generator=g) ** 3
    return torch.stack([torch.multinomial(hot, K, generator=g) for _ in range(n)])


def _gathered(batches, nv, experts=P):
    return torch.stack([ref.count_rows(x, experts, n) for x, n in zip(batches, nv)])


def _plan(gathered, tile, **kw):
    return ref.plan(gathered, num_physical=P, num_local_physical=PER, tile=tile, **kw)


# ------------------------------------------------------------ the plan (CPU)


@pytest.mark.parametrize("tile", TILES)
def test_plan_is_whole_tiles_within_the_routed_maximum(tile):
    gathered = _gathered([_batch(100 + r, n) for r, n in enumerate(NV)], NV)
    plan = _plan(gathered, tile)
    quota, routed_tiles, routed_rows = plan[0].tolist(), plan[2].tolist(), plan[3].tolist()
    assert sum(quota) == sum(NV)
    assert sum(q % tile != 0 for q in quota) <= 1  # at most one partial tile
    # While a rank has room below the routed maximum, no rank is pushed above it.
    shared_tiles = [-(-q // tile) for q in quota]
    if sum(shared_tiles) <= sum(max(routed_tiles) - t for t in routed_tiles) - R:
        assert all(t + s <= max(routed_tiles) for t, s in zip(routed_tiles, shared_tiles))
    assert len(routed_rows) == R


@pytest.mark.parametrize("tile", TILES)
def test_assignment_is_the_proportional_split_and_exact(tile):
    plan = _plan(_gathered([_batch(7 + r, n) for r, n in enumerate(NV)], NV), tile)
    quota = plan[0].tolist()
    # Independent restatement: interleave all rows round-robin by source, cut into the quotas in rank order.
    order = [(s, j) for j in range(max(NV)) for s in range(R) if j < NV[s]]
    bounds = [sum(quota[:r]) for r in range(R + 1)]
    want = {key: next(r for r in range(R) if bounds[r] <= pos < bounds[r + 1]) for pos, key in enumerate(order)}
    received, pairs = [0] * R, torch.zeros(R, R, dtype=torch.int64)
    for s in range(R):
        dest = ref.assign(plan, s, NV[s] + 3)  # 3 padding rows
        assert dest[NV[s]:].tolist() == [-1] * 3
        for j, d in enumerate(dest[: NV[s]].tolist()):
            assert d == want[(s, j)]
            received[d] += 1
            pairs[s, d] += 1
    assert received == quota and pairs.sum(1).tolist() == NV


def test_failed_exchange_keeps_rows_local():
    plan = _plan(_gathered([_batch(r, n) for r, n in enumerate(NV)], NV), 64, status=1)
    assert plan[0].tolist() == NV and ref.assign(plan, 2, NV[2]).tolist() == [2] * NV[2]


def test_a_rank_outside_the_enabled_stages_keeps_every_rank_local_unless_it_is_idle():
    batches = [_batch(r, n) for r, n in enumerate(NV)]
    flagged = torch.stack([ref.count_rows(x, P, n, keep_local=r == 2) for r, (x, n) in enumerate(zip(batches, NV))])
    plan = _plan(flagged, 64)
    assert plan[0].tolist() == NV and ref.assign(plan, 5, NV[5]).tolist() == [5] * NV[5]
    idle_flag = torch.stack([ref.count_rows(x, P, n, keep_local=n == 0) for x, n in zip(batches, NV)])  # rank 4 is idle
    assert torch.equal(_plan(idle_flag, 64)[0], _plan(_gathered(batches, NV), 64)[0])


# --------------------------------------------------- spec, knobs, composition


def _without_builders(spec):
    """``spec`` with its router builders (fresh ``partial`` objects) blanked, for ``==``."""

    fallback = spec.fallback and replace(spec.fallback, build_router=None)
    return replace(spec, build_router=None, fallback=fallback)


@pytest.mark.parametrize("load_view", ["global", "local"])
@pytest.mark.parametrize("candidates", ["routed", "all"])
def test_tile_rows_one_is_todays_waterfill(monkeypatch, load_view, candidates):
    monkeypatch.delenv("EVENMOE_WATERFILL_TILE_ROWS", raising=False)
    monkeypatch.setenv("WATERFILL_LOAD_VIEW", load_view)
    monkeypatch.setenv("WATERFILL_CANDIDATES", candidates)
    default = ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill"))
    one = ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill", metadata={"tile_rows": 1}))
    assert _without_builders(one) == _without_builders(default)
    assert default.rank_load == load_view
    caps = RoutingPipeline.from_value("waterfill").capabilities
    assert caps.supported_a2a_backends == ("deepep", "megamoe") and caps.supports_concurrent_microbatches
    lb = MoELoadBalancer.from_algorithm("waterfill", ep_size=R, source_rank=0, experts_per_rank=PER)
    router = lb._routing_policies["waterfill"]
    assert router.tile_mode is None and router.candidates == candidates


@cuda
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("candidates", ["routed", "all"])
def test_tile_rows_one_routes_exactly_like_the_row_kernel(dynamic, candidates):
    g = torch.Generator().manual_seed(5)
    for trial in range(10):
        n = int(torch.randint(1, 200, (1,), generator=g))
        ids = torch.randint(-1, P, (n, K), generator=g).cuda()
        routed = torch.bincount(ids[ids >= 0] // PER, minlength=R).to(torch.int64)
        active = torch.randint(0, 64, (R,), generator=g).cuda() if dynamic else None
        geometry = {"source_rank": trial % R, "world_size": R, "experts_per_rank": PER, "candidates": candidates}
        req = RoutingRequest(
            layer_id=0,
            logical_topk_ids=ids,
            topk_weights=torch.rand(n, K, generator=g).cuda(),
            routed_physical_topk_ids=ids,
            routed_rank_load=routed,
            active_rank_token_count=active,
        )
        policy = RoutingPolicyConfig("waterfill")
        dec = WaterfillL2Router(**geometry, tile_rows=1).route_tokens(req, policy)
        want = WaterfillL2Router(**geometry).route_tokens(req, policy)
        assert torch.equal(dec.shared_expert_rank, want.shared_expert_rank)


def _waterfill_spec(algorithm):
    return next(step.spec for step in RoutingPipeline.from_value(algorithm).steps if step.spec.name == "waterfill")


def test_tile_mode_capabilities_knobs_and_composition(monkeypatch):
    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "24")
    spec = ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill"))
    assert spec.rank_load is None
    assert spec.requires_placement_state  # so the framework calls prepare_layer
    assert RoutingPipeline.from_value("static+waterfill").capabilities.requires_placement_state
    assert spec.supported_a2a_backends == ("deepep", "megamoe") and not spec.supports_concurrent_microbatches
    assert _waterfill_spec("static+waterfill").rank_load is None
    for algorithm in ("lplb+waterfill", "ultraep+waterfill"):  # fall back to local row-level Waterfill
        assert _waterfill_spec(algorithm).rank_load == "local"
    collectives = object()  # never called: tile mode exchanges over P2P on collectives.device_group
    lb = MoELoadBalancer.from_algorithm(
        "waterfill", ep_size=R, source_rank=1, experts_per_rank=PER, collectives=collectives, a2a_backend="deepep"
    )
    assert lb._routing_policies["waterfill"].tile_mode.tile_rows == 24
    assert ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill", metadata={"tile_rows": 1})).rank_load == "global"


def test_tile_mode_without_collectives_routes_as_local_row_level_waterfill(monkeypatch):
    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "64")
    lb = MoELoadBalancer.from_algorithm("waterfill", ep_size=R, source_rank=1, experts_per_rank=PER, collectives=None)
    tile_mode = lb._routing_policies["waterfill"].tile_mode
    tile_mode.set_up_exchange()  # no EP process group: nothing to set up
    assert not tile_mode.ready()


@pytest.mark.parametrize("a2a_backend", ["deepep", "megamoe", None])
def test_tile_mode_on_megamoe_exchanges_only_in_decode_graph_capture(monkeypatch, a2a_backend):
    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "64")
    lb = MoELoadBalancer.from_algorithm(
        "waterfill", ep_size=R, source_rank=1, experts_per_rank=PER, collectives=object(), a2a_backend=a2a_backend
    )
    tile_mode = lb._routing_policies["waterfill"].tile_mode
    assert tile_mode is not None and tile_mode.decode_graphs_only == (a2a_backend == "megamoe")
    x = _batch(7, 4)
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    for capture in (False, True):
        capturing[0] = capture
        for stage in (None, *RoutingStage):
            req = RoutingRequest(layer_id=0, logical_topk_ids=x, topk_weights=torch.rand(4, K), stage=stage)
            want = a2a_backend != "megamoe" or (capture and stage is RoutingStage.DECODE)
            assert tile_mode.exchanges(req) == want


def test_tile_mode_config_errors(monkeypatch):
    tiled = {"tile_rows": 64}
    # The row-level options do not apply to tile mode.
    monkeypatch.setenv("WATERFILL_LOAD_VIEW", "local")
    monkeypatch.setenv("WATERFILL_CANDIDATES", "all")
    assert ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill", metadata=tiled)).rank_load is None
    monkeypatch.delenv("WATERFILL_LOAD_VIEW")
    monkeypatch.delenv("WATERFILL_CANDIDATES")
    with pytest.raises(ValueError, match="enabled_stages"):  # it picks decode itself
        ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill", enabled_stages=frozenset({"decode"}), metadata=tiled))
    for bad in (0, -8, "x", 2.5, True):
        with pytest.raises(ValueError):
            ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill", metadata={"tile_rows": bad}))
    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "x")
    with pytest.raises(ValueError, match="tile_rows"):
        ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill"))


# ------------------------------------------------------------- CUDA kernels


@cuda
@pytest.mark.parametrize("tile", TILES)
def test_kernels_match_the_host_mirror(tile):
    from evenmoe.kernels.tile_waterfill import count_and_exchange, plan_and_assign

    for n, id_dtype in ((0, torch.int32), (37, torch.int64), (1100, torch.int32)):
        ids = torch.randint(-1, P + 3, (n, K), generator=torch.Generator().manual_seed(n)).to(id_dtype)  # padding, out of range
        for token_count in (None, max(n - 3, 0), torch.tensor([max(n - 5, 0)], dtype=torch.int32)):
            tc = token_count.cuda() if isinstance(token_count, torch.Tensor) else token_count
            for keep_local in (False, True):
                row, status = count_and_exchange(ids.cuda(), P, tc, keep_local=keep_local)
                assert status is None and torch.equal(row.cpu(), ref.count_rows(ids, P, token_count, keep_local))
    for seed, ranks in ((0, 8), (1, 8), (2, 4)):  # seed 0: all ranks idle but one
        per = PER if ranks == 8 else 16
        g = torch.Generator().manual_seed(seed)
        nv = [0] * (ranks - 1) + [37] if seed == 0 else torch.randint(0, 200, (ranks,), generator=g).tolist()
        gathered = _gathered([_batch(seed * 31 + r, nv[r], ranks * per) for r in range(ranks)], nv, ranks * per)
        for flag in (0, 1):
            status = torch.tensor([flag], dtype=torch.int32, device="cuda")
            want = ref.plan(gathered, num_physical=ranks * per, num_local_physical=per, tile=tile, status=flag)
            for rank in range(ranks):
                shared = plan_and_assign(gathered.cuda(), num_local_physical=per, rank=rank, num_tokens=nv[rank] + 2, tile_rows=tile, status=status)
                assert torch.equal(shared.cpu(), ref.assign(want, rank, nv[rank] + 2))
                if flag:  # a failed exchange leaves the peers' rows unset: K2 must not read them
                    junk = gathered.clone()
                    junk[torch.arange(ranks) != rank] = torch.iinfo(torch.int32).max
                    shared = plan_and_assign(junk.cuda(), num_local_physical=per, rank=rank, num_tokens=nv[rank] + 2, tile_rows=tile, status=status)
                    assert torch.equal(shared.cpu(), ref.assign(want, rank, nv[rank] + 2))
        for flagged in (0, ranks - 1):  # rank 0 is idle with seed 0: its flag does not count
            gathered_f = gathered.clone()
            gathered_f[flagged, ranks * per + 1] = 1
            want = ref.plan(gathered_f, num_physical=ranks * per, num_local_physical=per, tile=tile)
            for rank in range(ranks):
                shared = plan_and_assign(gathered_f.cuda(), num_local_physical=per, rank=rank, num_tokens=nv[rank] + 2, tile_rows=tile)
                assert torch.equal(shared.cpu(), ref.assign(want, rank, nv[rank] + 2))


@cuda
@pytest.mark.parametrize("tile", TILES)
def test_p2p_emulated_group_gives_the_quotas_on_every_rank(tile):
    from evenmoe.kernels.tile_waterfill import count_and_exchange, payload_width, plan_and_assign

    exchanges = ref.local_peer_exchanges(R, payload_width(P))
    streams = [torch.cuda.Stream() for _ in range(R)]
    for it in range(3):
        xs = [_batch(10 * it + r, NV[r]).to(torch.int32).cuda() for r in range(R)]
        flags = [it == 2 and r == 2 for r in range(R)]  # call 2: rank 2 is outside the enabled stages
        outs = [None] * R
        torch.cuda.synchronize()
        for r in range(R):
            with torch.cuda.stream(streams[r]):
                outs[r] = count_and_exchange(xs[r], P, NV[r], exchanges[r], keep_local=flags[r])
        torch.cuda.synchronize()
        want = torch.stack([ref.count_rows(x.cpu(), P, n, f) for x, n, f in zip(xs, NV, flags)])
        received = torch.zeros(R, dtype=torch.int64)
        for r in range(R):
            rows, status = outs[r]
            assert torch.equal(rows.cpu(), want) and int(status.item()) == 0
            shared = plan_and_assign(rows, num_local_physical=PER, rank=r, num_tokens=NV[r], tile_rows=tile, status=status)
            received += torch.bincount(shared.cpu(), minlength=R)
        assert received.tolist() == _plan(want, tile)[0].tolist()  # every rank's split adds up to the same quotas
        if it == 2:
            assert received.tolist() == NV  # kept local


@cuda
def test_a_rank_that_keeps_skipping_calls_cannot_stall_the_others():
    from evenmoe.kernels.tile_waterfill import count_and_exchange, payload_width

    exchanges = ref.local_peer_exchanges(R, payload_width(P), timeout_ms=5.0)
    x = _batch(1, 4).to(torch.int32).cuda()
    for call in range(9):  # rank 0 never calls
        statuses = []
        for r in range(1, R):
            _, status = count_and_exchange(x, P, 4, exchanges[r])
            statuses.append(int(status.item()))
        if call < 8:
            assert all(st & 1 for st in statuses)  # timed out, rows kept local
        else:
            assert statuses == [8] * (R - 1)  # stopped exchanging: no more waiting


@cuda
def test_an_overflowing_rank_still_waits_for_its_peers():
    """Without host syncs, a rank that overflows on every call must not run ahead and overwrite slots."""
    from evenmoe.kernels.tile_waterfill import count_and_exchange, payload_width

    exchanges = ref.local_peer_exchanges(R, payload_width(P))
    streams = [torch.cuda.Stream() for _ in range(R)]
    big = _batch(7, 0xFFFF).to(torch.int32).cuda()
    small = _batch(8, 4).to(torch.int32).cuda()
    statuses = {r: [] for r in range(R)}
    torch.cuda.synchronize()
    for r in range(R):  # rank 0 enqueues all its calls before any peer
        with torch.cuda.stream(streams[r]):
            for _ in range(6):
                x, nv = (big, 0xFFFF) if r == 0 else (small, 4)
                statuses[r].append(count_and_exchange(x, P, nv, exchanges[r])[1])
    torch.cuda.synchronize()
    assert all(int(s.item()) == 4 for r in range(R) for s in statuses[r])  # overflow only, never out of step
    assert all(ex.state.tolist() == [6, 0] for ex in exchanges)


@cuda
def test_the_exchange_epoch_wraps_around():
    from evenmoe.kernels.tile_waterfill import count_and_exchange, payload_width

    exchanges = ref.local_peer_exchanges(R, payload_width(P))
    buffers = exchanges[0]._keepalive[0].view(R, 2, -1)  # [rank, parity, words]
    for parity, last in ((0, 0xFFFC), (1, 0xFFFD)):  # what calls 0xFFFC and 0xFFFD left behind
        buffers[:, parity] = (last << 16) - (1 << 32)  # the tag word as int32
    for ex in exchanges:
        ex.state[0] = 0xFFFD
    streams = [torch.cuda.Stream() for _ in range(R)]
    x = _batch(9, 4).to(torch.int32).cuda()
    for call in range(5):  # epochs 0xFFFE, 0xFFFF, 0, 1, 2
        outs = [None] * R
        for r in range(R):
            with torch.cuda.stream(streams[r]):
                outs[r] = count_and_exchange(x, P, 4, exchanges[r])
        torch.cuda.synchronize()
        assert [int(status.item()) for _, status in outs] == [0] * R
        assert all(int(ex.state[0].item()) == (0xFFFE + call) & 0xFFFF for ex in exchanges)


@cuda
def test_an_overflowing_batch_keeps_its_call_local_without_stopping_the_exchange():
    from evenmoe.kernels.tile_waterfill import count_and_exchange, payload_width

    exchanges = ref.local_peer_exchanges(R, payload_width(P))
    streams = [torch.cuda.Stream() for _ in range(R)]
    big = _batch(7, 0xFFFF).to(torch.int32).cuda()  # rank 0's row count does not fit 16 bits
    small = _batch(8, 4).to(torch.int32).cuda()
    for call in range(10):  # more than the 8 failures that would stop a missed-call exchange
        last = call == 9  # then a batch that fits goes through again
        outs = [None] * R
        torch.cuda.synchronize()
        for r in range(R):
            x, nv = (big, 0xFFFF) if r == 0 and not last else (small, 4)
            with torch.cuda.stream(streams[r]):
                outs[r] = count_and_exchange(x, P, nv, exchanges[r])
        torch.cuda.synchronize()
        assert [int(status.item()) for _, status in outs] == [0 if last else 4] * R
        assert all(int(ex.state[1].item()) == 0 for ex in exchanges)


def _snapshot(device):
    p2l = torch.randperm(P, generator=torch.Generator().manual_seed(3))
    inv = torch.argsort(p2l).to(torch.int32)
    return PlacementSnapshot(
        layer_id=0, num_logical_experts=P, num_physical_experts=P, ep_size=R, num_local_physical_experts=PER,
        physical_to_logical_map=p2l.to(device), logical_to_physical_candidates=inv[:, None].to(torch.int64).to(device),
        logical_to_physical_count=torch.ones(P, dtype=torch.int64, device=device), default_physical_for_logical=inv.to(device),
    )


@cuda
def test_policy_through_the_orchestrator_and_the_adapter_including_an_idle_rank(monkeypatch):
    import evenmoe.kernels.tile_waterfill as twf
    from evenmoe.adapters.sglang.routing import to_routing_request, to_sglang_routing_output

    dev, tile = torch.device("cuda"), 24
    snap = _snapshot(dev)
    inv = snap.default_physical_for_logical.cpu().to(torch.int64)
    logical = [_batch(11 + r, n) for r, n in enumerate(NV)]
    full = _gathered([inv[x] for x in logical], NV)
    config = RoutingPolicyConfig("waterfill", metadata={"tile_rows": tile})
    # K1's exchange is covered by the P2P tests here and by tests/multigpu_waterfill_tile.py;
    # this one checks what the policy feeds K1 and does with its result.
    count_and_exchange = twf.count_and_exchange
    for s in range(R):  # rank 4 routes an empty batch and still joins the exchange
        lb = MoELoadBalancer.from_algorithm(RoutingPipeline.from_value(["static", config]), ep_size=R, source_rank=s, experts_per_rank=PER, collectives=object())
        tile_mode = lb._routing_policies["waterfill"].tile_mode
        tile_mode.peer_exchange = object()  # stands in for prepare_layer's P2P set-up

        def exchange(physical, num_physical, token_count, peer_exchange, *, keep_local, s=s, tile_mode=tile_mode):
            assert peer_exchange is tile_mode.peer_exchange and not keep_local
            row, _ = count_and_exchange(physical, num_physical, token_count)
            assert torch.equal(row.cpu(), full[s])
            return full.to(dev), torch.zeros(1, dtype=torch.int32, device=dev)

        monkeypatch.setattr(twf, "count_and_exchange", exchange)
        x = torch.cat([logical[s], torch.full((2, K), -1, dtype=torch.int64)]).to(torch.int32).to(dev)  # 2 padded rows
        req = to_routing_request(
            layer_id=0, logical_topk_ids=x, topk_weights=torch.rand(x.shape[0], K, device=dev), placement=snap,
            token_count=torch.tensor([NV[s]], dtype=torch.int32, device=dev), routed_scaling_factor=2.5, stage="decode",
        )
        dec = lb.route_tokens(req)
        want = ref.assign(_plan(full, tile), s, x.shape[0])
        assert torch.equal(dec.shared_expert_rank.cpu().to(torch.int64), want)
        out = to_sglang_routing_output(dec, num_routed_experts=P, world_size=R, routed_scaling_factor=2.5)
        assert torch.equal(out.topk_ids[: NV[s], K].cpu().to(torch.int64), want[: NV[s]] * (PER + 1) + PER)


@cuda
def test_tile_mode_plans_decode_only_but_every_rank_still_exchanges(monkeypatch):
    import evenmoe.kernels.tile_waterfill as twf

    dev = torch.device("cuda")
    snap = _snapshot(dev)
    gated = RoutingPolicyConfig("waterfill", metadata={"tile_rows": 64})
    count_and_exchange, calls = twf.count_and_exchange, []

    def exchange(physical, num_physical, token_count, peer_exchange, *, keep_local):
        calls.append(keep_local)
        row, _ = count_and_exchange(physical, num_physical, token_count, keep_local=keep_local)
        return row.view(1, -1).repeat(R, 1), torch.zeros(1, dtype=torch.int32, device=dev)

    monkeypatch.setattr(twf, "count_and_exchange", exchange)
    s = 3
    x = _batch(50, 20).to(torch.int32).to(dev)
    lb = MoELoadBalancer.from_algorithm(RoutingPipeline.from_value(["static", gated]), ep_size=R, source_rank=s, experts_per_rank=PER, collectives=object())
    lb._routing_policies["waterfill"].tile_mode.peer_exchange = object()
    monkeypatch.setenv("WATERFILL_LOAD_VIEW", "local")
    row_lb = MoELoadBalancer.from_algorithm("static+waterfill", ep_size=R, source_rank=s, experts_per_rank=PER)
    monkeypatch.delenv("WATERFILL_LOAD_VIEW")
    for stage in (None, *RoutingStage):
        req = RoutingRequest(layer_id=0, logical_topk_ids=x, topk_weights=torch.rand(20, K, device=dev), placement=snap, stage=stage)
        dec = lb.route_tokens(req)
        assert "waterfill" in dec.metadata["executed_policies"]  # called on every stage
        if stage is RoutingStage.DECODE:  # every rank flags nothing: the tile plan
            assert calls[-1] is False and dec.shared_expert_rank.shape == (20,)
        else:  # this rank keeps every rank's rows out of the plan and routes as local row-level Waterfill
            assert calls[-1] is True
            assert torch.equal(dec.shared_expert_rank, row_lb.route_tokens(req).shared_expert_rank)
    assert len(calls) == 1 + len(RoutingStage)


@cuda
def test_without_p2p_tile_mode_routes_as_local_row_level_waterfill(monkeypatch):
    dev = torch.device("cuda")
    snap = _snapshot(dev)
    tiled = RoutingPolicyConfig("waterfill", metadata={"tile_rows": 64})
    for s in (0, 3):
        x = _batch(40 + s, 20).to(torch.int32).to(dev)
        req = RoutingRequest(layer_id=0, logical_topk_ids=x, topk_weights=torch.rand(20, K, device=dev), placement=snap)
        tile_lb = MoELoadBalancer.from_algorithm(RoutingPipeline.from_value(["static", tiled]), ep_size=R, source_rank=s, experts_per_rank=PER, collectives=object())
        assert tile_lb._routing_policies["waterfill"].tile_mode.peer_exchange is None  # no process group: no P2P
        monkeypatch.setenv("WATERFILL_LOAD_VIEW", "local")
        row_lb = MoELoadBalancer.from_algorithm("static+waterfill", ep_size=R, source_rank=s, experts_per_rank=PER)
        monkeypatch.delenv("WATERFILL_LOAD_VIEW")
        got, want = tile_lb.route_tokens(req), row_lb.route_tokens(req)
        assert torch.equal(got.shared_expert_rank, want.shared_expert_rank)
