# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Waterfill's tile mode: the plan's and the split's properties, kernels against the host mirror, policy end to end.

Single-GPU P2P tests emulate an EP group in one process (every rank's receive
buffer on one device, each rank's launch on its own stream). The multi-GPU
test is ``tests/multigpu_waterfill_tile.py`` (torchrun).
"""

from dataclasses import replace
from unittest.mock import Mock

import _waterfill_tile_reference as ref
import pytest
import torch
from _waterfill_tile_reference import PER, TILES, K, P, R
from _waterfill_tile_reference import batch as _batch

from evenmoe import MoELoadBalancer, RoutingRequest
from evenmoe.core.routing_pipeline import RoutingPipeline
from evenmoe.core.types import RoutingPolicyConfig, RoutingStage
from evenmoe.kernels import tile_waterfill as twf
from evenmoe.kernels.tile_waterfill import payload_width, route
from evenmoe.policies.l2.waterfill import ROUTING_POLICY, WaterfillL2Router

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")

NV = [8, 16, 3, 32, 0, 12, 64, 5]  # rank 4 idle, several partial tiles


def _gathered(seed=0):
    return torch.stack([ref.count_rows(_batch(seed + r, n), P, n) for r, n in enumerate(NV)])


# ------------------------------------------------------------ the plan (CPU)


@pytest.mark.parametrize("tile", TILES)
def test_plan_is_whole_tiles_within_the_routed_maximum(tile):
    plan = ref.plan(_gathered(100), tile)
    quota, routed_tiles = plan.quota, plan.routed_tiles
    assert sum(quota) == sum(NV)
    assert sum(q % tile != 0 for q in quota) <= 1  # at most one partial tile
    # While a rank has room below the routed maximum, no rank is pushed above it.
    shared_tiles = [-(-q // tile) for q in quota]
    if sum(shared_tiles) <= sum(max(routed_tiles) - t for t in routed_tiles) - R:
        assert all(t + s <= max(routed_tiles) for t, s in zip(routed_tiles, shared_tiles))


@pytest.mark.parametrize("tile", TILES)
def test_assignment_is_the_proportional_split_and_exact(tile):
    plan = ref.plan(_gathered(7), tile)
    # Independently enumerate the round-robin order, then cut it into quotas.
    order = [(s, i) for i in range(max(NV)) for s, n in enumerate(NV) if i < n]
    destinations = [r for r, quota in enumerate(plan.quota) for _ in range(quota)]
    expected = [[-1] * (n + 3) for n in NV]
    for (src, i), dest in zip(order, destinations, strict=True):
        expected[src][i] = dest
    for rank, rows in enumerate(expected):
        assert ref.assign(plan, rank, len(rows)).tolist() == rows


def test_failed_exchange_keeps_rows_local():
    plan = ref.plan(_gathered(), 64, status=1)
    assert plan.quota == NV and ref.assign(plan, 2, NV[2]).tolist() == [2] * NV[2]


def test_only_nonempty_ranks_can_veto_the_plan():
    counts = _gathered()
    baseline = ref.plan(counts, 64)
    counts[4, P + 1] = 1  # idle
    assert ref.plan(counts, 64) == baseline
    counts[2, P + 1] = 1  # prefill
    plan = ref.plan(counts, 64)
    assert plan.quota == NV and ref.assign(plan, 5, NV[5]).tolist() == [5] * NV[5]


# --------------------------------------------------- spec, knobs, composition


def _balancer(tile_rows, *, rank=0, **kwargs):
    policy = RoutingPolicyConfig("waterfill", metadata={"tile_rows": tile_rows})
    pipeline = RoutingPipeline.from_value(["static", policy])
    return MoELoadBalancer.from_algorithm(
        pipeline, ep_size=R, source_rank=rank, experts_per_rank=PER, **kwargs
    )


def _request(ids, **kwargs):
    return RoutingRequest(
        layer_id=0, logical_topk_ids=ids, topk_weights=torch.ones_like(ids, dtype=torch.float32),
        **kwargs,
    )


@pytest.mark.parametrize("metadata", [{}, {"tile_rows": 1}])
@pytest.mark.parametrize("load_view", ["global", "local"])
@pytest.mark.parametrize("candidates", ["routed", "all"])
def test_row_mode_preserves_waterfill_options(monkeypatch, metadata, load_view, candidates):
    monkeypatch.delenv("EVENMOE_WATERFILL_TILE_ROWS", raising=False)
    monkeypatch.setenv("WATERFILL_LOAD_VIEW", load_view)
    monkeypatch.setenv("WATERFILL_CANDIDATES", candidates)
    config = RoutingPolicyConfig("waterfill", metadata=metadata)
    pipeline = RoutingPipeline.from_value(["static", config])
    assert pipeline.spec_for("waterfill").rank_load == load_view
    assert pipeline.capabilities.supported_a2a_backends == ROUTING_POLICY.supported_a2a_backends
    assert pipeline.capabilities.supports_concurrent_microbatches
    lb = MoELoadBalancer.from_algorithm(pipeline, ep_size=R, source_rank=0, experts_per_rank=PER)
    router = lb._routing_policies["waterfill"]
    assert router.tile_rows == 1 and router.candidates == candidates


def test_tile_mode_capabilities_knobs_and_composition(monkeypatch):
    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "24")
    pipeline = RoutingPipeline.from_value("static+waterfill")
    spec = pipeline.spec_for("waterfill")
    assert spec.rank_load is None
    assert spec.requires_placement_state and pipeline.capabilities.requires_placement_state
    assert spec.supported_a2a_backends == ("deepep", "megamoe")
    assert not spec.supports_concurrent_microbatches
    for algorithm in ("lplb+waterfill", "ultraep+waterfill", "metro+waterfill"):
        assert RoutingPipeline.from_value(algorithm).spec_for("waterfill").rank_load == "local"
    lb = MoELoadBalancer.from_algorithm(
        pipeline, ep_size=R, source_rank=1, experts_per_rank=PER, collectives=object(), a2a_backend="deepep"
    )
    assert lb._routing_policies["waterfill"].tile_rows == 24
    assert ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill", metadata={"tile_rows": 1})).rank_load == "global"


def test_tile_mode_without_collectives_uses_the_placement_rank_map(monkeypatch):
    monkeypatch.setenv("WATERFILL_CANDIDATES", "all")
    lb = _balancer(64)
    snap = replace(ref.snapshot(R, "cpu"), physical_to_rank_map=list(range(R)) * PER)
    lb.on_placement_committed(snap)
    assert lb._routing_policies["waterfill"].peer_exchange is None

    select = Mock(return_value=torch.zeros(3, dtype=torch.int64))
    monkeypatch.setattr("evenmoe.policies.l2.waterfill.waterfill_select", select)
    decision = lb.route_tokens(_request(_batch(7, 3), placement=snap, stage=RoutingStage.DECODE))
    ranks = decision.routed_physical_topk_ids.flatten() % R
    assert torch.equal(select.call_args.kwargs["routed_load"], torch.bincount(ranks, minlength=R))


@pytest.mark.parametrize("backend", ["deepep", "megamoe", None])
@pytest.mark.parametrize("n", [0, 1, 4])
def test_exchange_participation_by_stage(monkeypatch, backend, n):
    router = WaterfillL2Router(
        source_rank=1, world_size=R, experts_per_rank=PER, tile_rows=64, a2a_backend=backend,
    )
    router.peer_exchange = object()
    x = _batch(7, n)
    calls = []

    def record(ids, p, count, exchange, tile, *, keep_local):
        assert ids.shape == x.shape  # Older TVM-FFI rejects zero-width views.
        calls.append((count, keep_local))
        return x, None, None

    monkeypatch.setattr(twf, "route", record)
    for capture in (False, True):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda capture=capture: capture)
        for stage in (None, *RoutingStage):
            calls.clear()
            req = _request(x, stage=stage, token_count=n)
            decoding = stage is RoutingStage.DECODE
            exchange = backend != "megamoe" or (capture and decoding)
            assert (router._route_tiles(req, x) is x) == (exchange and decoding)
            count = 0 if stage is RoutingStage.IDLE else n
            assert calls == ([(count, not decoding)] if exchange else [])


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
    for bad in (0, -8, "x", 2.5, True, (1 << 25) + 1):
        with pytest.raises(ValueError):
            ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill", metadata={"tile_rows": bad}))
        with pytest.raises(ValueError, match="tile_rows"):
            WaterfillL2Router(source_rank=0, world_size=R, experts_per_rank=PER, tile_rows=bad)
    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "x")
    with pytest.raises(ValueError, match="tile_rows"):
        ROUTING_POLICY.resolve(RoutingPolicyConfig("waterfill"))


def _stage_filtered_request(stage):
    # A per-call override need not repeat the tile size used to build the router.
    gated = RoutingPolicyConfig("waterfill", enabled_stages=frozenset({RoutingStage.DECODE}))
    x = _batch(7, 0 if stage is RoutingStage.IDLE else 1)
    return _request(x, placement=ref.snapshot(R, "cpu"), stage=stage, policies=("static", gated))


@pytest.mark.parametrize("stage", [RoutingStage.DECODE, RoutingStage.PREFILL, RoutingStage.IDLE])
def test_tile_mode_rejects_per_call_stage_filters_before_running_or_skipping(monkeypatch, stage):
    lb = _balancer(64, collectives=object(), a2a_backend="deepep")
    route = Mock()
    monkeypatch.setattr(lb._routing_policies["waterfill"], "route_tokens", route)
    with pytest.raises(ValueError, match="enabled_stages"):
        lb.route_tokens(_stage_filtered_request(stage))
    route.assert_not_called()


def test_row_level_waterfill_still_accepts_per_call_stage_filters():
    decision = _balancer(1).route_tokens(_stage_filtered_request(RoutingStage.PREFILL))
    assert decision.metadata["skipped_policies"] == ("waterfill",)


def test_tile_mode_rejects_more_than_32_ranks_before_building(monkeypatch):
    from evenmoe.core.policy import ExpertDeploymentConfig

    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "64")
    pipeline = RoutingPipeline.from_value("static+waterfill")
    assert pipeline.is_applicable(ExpertDeploymentConfig(routes_shared_expert=True, ep_size=32)) is None
    assert "at most 32" in pipeline.is_applicable(ExpertDeploymentConfig(routes_shared_expert=True, ep_size=33))
    monkeypatch.delenv("EVENMOE_WATERFILL_TILE_ROWS")
    assert RoutingPipeline.from_value("static+waterfill").is_applicable(ExpertDeploymentConfig(routes_shared_expert=True, ep_size=33)) is None


@pytest.mark.parametrize("tile", [1, 64])
def test_only_row_mode_requests_rank_load(tile):
    lb = _balancer(tile)
    lb._rank_load_counter = Mock(return_value=torch.zeros(R, dtype=torch.int64))
    lb.route_tokens(_request(_batch(3, 0), placement=ref.snapshot(R, "cpu")))
    assert lb._rank_load_counter.call_count == (1 if tile == 1 else 0)


def test_create_peer_exchange_checks_its_arguments_and_needs_an_initialized_group():
    from evenmoe.kernels.p2p import _host_key, create_peer_exchange

    for width, timeout in ((0, 1.0), (4, 0.0), (4, -1.0)):
        with pytest.raises(ValueError):
            create_peer_exchange(None, width=width, timeout_ms=timeout)
    assert create_peer_exchange(None, width=4) is None  # no torch.distributed: no P2P
    assert _host_key() == _host_key() and isinstance(_host_key(), int)


@cuda
def test_single_rank_tile_mode_routes_as_row_level_waterfill_without_warning(monkeypatch, caplog):
    monkeypatch.setenv("EVENMOE_WATERFILL_TILE_ROWS", "64")
    lb = MoELoadBalancer.from_algorithm("waterfill", ep_size=1, source_rank=0, experts_per_rank=PER)
    router = lb._routing_policies["waterfill"]
    router.prepare_layer(ref.snapshot(1, "cpu"))
    assert router.peer_exchange is None
    x = _batch(5, 6, PER).cuda()
    req = _request(x, routed_physical_topk_ids=x, stage=RoutingStage.DECODE)
    with caplog.at_level("WARNING"):
        dec = router.route_tokens(req, RoutingPolicyConfig("waterfill"))
    assert dec.shared_expert_rank.tolist() == [0] * 6 and "no NVLink P2P" not in caplog.text


# ------------------------------------------------------------- CUDA kernels


@cuda
@pytest.mark.parametrize("experts", [P, P + 1, P + 2, P + 3, 12282])
def test_count_matches_the_host_mirror(experts):
    # A one-rank exchange exercises the real payload, including every padding width.
    (ex,) = ref.local_peer_exchanges(1, payload_width(experts))
    for n, dtype in ((0, torch.int32), (37, torch.int64), (1100, torch.int32)):
        ids = torch.randint(-1, experts + 3, (n, K), generator=torch.Generator().manual_seed(n), dtype=dtype)
        for count in (None, max(n - 3, 0), torch.tensor([max(n - 5, 0)]), torch.empty(0)):
            for keep in (False, True):
                _, rows, status = route(ids.cuda(), experts, count, ex, 64, keep_local=keep)
                assert status.item() == 0
                assert torch.equal(rows[0].cpu(), ref.count_rows(ids, experts, count, keep))


@cuda
def test_count_rejects_payload_above_shared_memory_limit():
    experts = 12283  # round_up(12283 + 2, 4) * 4 leaves no space for static shared memory
    (ex,) = ref.local_peer_exchanges(1, payload_width(experts))
    with pytest.raises(Exception, match="shared memory"):
        route(_batch(1, 1).cuda(), experts, 1, ex, 64)


def _exchange_all(exchanges, streams, inputs, *, experts=P, tile=64, flags=None, nv=None):
    outputs = []
    torch.cuda.synchronize()
    for r, (ex, stream, x) in enumerate(zip(exchanges, streams, inputs, strict=True)):
        with torch.cuda.stream(stream):
            outputs.append(route(x, experts, len(x) if nv is None else nv[r], ex, tile,
                                 keep_local=flags is not None and flags[r]))
    torch.cuda.synchronize()
    return outputs


@cuda
@pytest.mark.parametrize("tile", [*TILES, 1 << 24])  # final case overflows the 25-bit cost key
@pytest.mark.parametrize("ranks,per", [(4, 16), (8, PER), (32, 4)])
def test_fused_route_matches_host_plan(tile, ranks, per):
    p = ranks * per
    exchanges = ref.local_peer_exchanges(ranks, payload_width(p))
    streams = [torch.cuda.Stream() for _ in exchanges]
    # One active source, skewed loads, then a prefill veto. Include padding after nv.
    for step in range(3):
        nv = [0] * (ranks - 1) + [37] if step == 0 else [(7 * r) % 23 for r in range(ranks)]
        dtype = torch.int32 if step else torch.int64
        xs = [_batch(31 * step + r, n + 2, p).to(device="cuda", dtype=dtype) for r, n in enumerate(nv)]
        flags = [r == (1 if step == 2 else 0) for r in range(ranks)]
        outs = _exchange_all(exchanges, streams, xs, experts=p, tile=tile, nv=nv, flags=flags)
        want = torch.stack([ref.count_rows(x, p, n, f) for x, n, f in zip(xs, nv, flags)])
        plan = ref.plan(want, tile, num_physical=p)
        for rank, (shared, rows, status) in enumerate(outs):
            assert status.item() == 0 and torch.equal(rows.cpu(), want)
            if flags[rank]:
                assert shared.numel() == 0
            else:
                assert shared.dtype == dtype
                assert torch.equal(shared.cpu(), ref.assign(plan, rank, nv[rank] + 2))


@cuda
def test_kernel_rejects_more_than_32_ranks():
    exchanges = ref.local_peer_exchanges(33, payload_width(33 * PER))
    with pytest.raises(Exception, match="ranks"):
        route(_batch(1, 4).cuda(), 33 * PER, 4, exchanges[0], 64)


@cuda
@pytest.mark.parametrize("reason", [1, 2], ids=["timeout", "overwritten"])
def test_missing_peer_keeps_rows_local_and_stops_after_eight_misses(reason):
    ex = ref.local_peer_exchanges(R, payload_width(P), timeout_ms=5.0)[0]
    if reason == 2:
        ex._keepalive[0][0] = 0x7000 << 16  # every peer slot has a future epoch
    x = _batch(2, 4).int().cuda()
    for call in range(9):
        shared, _, status = route(x, P, 3, ex, 64)
        assert shared.tolist() == [0, 0, 0, -1]
        assert status.item() == (reason if call < 8 else 8)
    assert ex.state.tolist() == [8, 8]


@cuda
def test_overflow_waits_for_peers_and_recovers_without_tripping_the_breaker():
    exchanges = ref.local_peer_exchanges(R, payload_width(P))
    streams = [torch.cuda.Stream() for _ in exchanges]
    big = torch.zeros((0xFFFF, 1), dtype=torch.int32, device="cuda")
    small = _batch(8, 4).int().cuda()
    # Queue all of rank 0's calls first. Returning early on overflow would
    # let it overwrite peer slots before the other ranks can read them.
    results = []
    torch.cuda.synchronize()
    for rank, ex in enumerate(exchanges):
        with torch.cuda.stream(streams[rank]):
            batches = [big if rank == 0 else small] * 9 + [small]
            results.append([route(x, P, len(x), ex, 64) for x in batches])
    torch.cuda.synchronize()
    for rank, calls in enumerate(results):
        assert [status.item() for _, _, status in calls] == [4] * 9 + [0]
        assert all((shared == rank).all() for shared, _, _ in calls[:-1])
        assert exchanges[rank].state.tolist() == [10, 0]


@cuda
def test_the_exchange_epoch_wraps_around():
    exchanges = ref.local_peer_exchanges(R, payload_width(P))
    buffers = exchanges[0]._keepalive[0].view(R, 2, -1)  # [rank, parity, words]
    for parity, last in ((0, 0xFFFC), (1, 0xFFFD)):  # what calls 0xFFFC and 0xFFFD left behind
        buffers[:, parity] = (last << 16) - (1 << 32)  # the tag word as int32
    for ex in exchanges:
        ex.state[0] = 0xFFFD
    streams = [torch.cuda.Stream() for _ in range(R)]
    x = _batch(9, 4).to(torch.int32).cuda()
    for call in range(5):  # epochs 0xFFFE, 0xFFFF, 0, 1, 2
        outs = _exchange_all(exchanges, streams, [x] * R)
        assert [int(status.item()) for _, _, status in outs] == [0] * R
        assert all(int(ex.state[0].item()) == (0xFFFE + call) & 0xFFFF for ex in exchanges)


@cuda
@pytest.mark.parametrize("with_peers", [True, False])
def test_fallback_matches_local_row_waterfill(monkeypatch, with_peers):
    monkeypatch.setenv("WATERFILL_LOAD_VIEW", "local")
    row = _balancer(1, rank=3)
    tile = _balancer(64, rank=3)
    if with_peers:
        tile._routing_policies["waterfill"].peer_exchange = object()
        monkeypatch.setattr(twf, "route", lambda *args, **kwargs: (None, None, None))
    x = _batch(50, 20).cuda()
    snap = ref.snapshot(R, "cuda")
    for stage in (None, *RoutingStage):
        if with_peers and stage is RoutingStage.DECODE:
            continue
        req = _request(x, placement=snap, stage=stage)
        assert torch.equal(tile.route_tokens(req).shared_expert_rank, row.route_tokens(req).shared_expert_rank)
