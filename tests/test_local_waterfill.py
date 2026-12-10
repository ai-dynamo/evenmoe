# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from evenmoe.core.types import PlacementSnapshot, RoutingPolicyConfig, RoutingRequest
from evenmoe.kernels.ops.local_waterfill import build_local_waterfill_tables
from evenmoe.policies.l2.local_waterfill import LocalWaterfillL2Router

pytestmark = pytest.mark.unit


def _make_snapshot(p2l: list[int], num_logical: int, ep_size: int) -> PlacementSnapshot:
    num_physical = len(p2l)
    cands = torch.full((num_logical, 4), -1, dtype=torch.int64)
    cnts = torch.zeros(num_logical, dtype=torch.int64)
    for p, e in enumerate(p2l):
        k = int(cnts[e].item())
        cands[e, k] = p
        cnts[e] = k + 1
    return PlacementSnapshot(
        layer_id=0,
        num_logical_experts=num_logical,
        num_physical_experts=num_physical,
        ep_size=ep_size,
        num_local_physical_experts=num_physical // ep_size,
        physical_to_logical_map=torch.tensor(p2l, dtype=torch.int64),
        logical_to_physical_candidates=cands,
        logical_to_physical_count=cnts,
        default_physical_for_logical=cands[:, 0].contiguous(),
    )


def test_local_waterfill_balances_skewed_batch_and_preserves_padding():
    # 4 GPUs, 8 logical experts, 12 physical slots (3 per GPU):
    # GPU 0: [0, 1, 2], GPU 1: [2, 3, 4], GPU 2: [4, 5, 6], GPU 3: [6, 7, 0]
    p2l = [0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 0]
    snap = _make_snapshot(p2l, num_logical=8, ep_size=4)
    router = LocalWaterfillL2Router(num_gpus=4, min_tokens=16, passes=3)
    router.prepare_layer(snap)

    # Skew single-copy expert 1 (only on GPU 0) heavily; replicated experts 0 & 2
    # can shift mass off GPU 0 onto GPUs 1 & 3!
    rows = []
    rows.extend([[1, 0]] * 300)  # GPU 0 heavy on e=1, e=0 shared with GPU 3
    rows.extend([[2, 3]] * 300)  # e=2 shared GPU 0 & 1
    rows.extend([[4, 5]] * 200)
    rows.extend([[6, 7]] * 200)
    rows.extend([[-1, -1]] * 16)  # padded rows must remain -1
    topk_ids = torch.tensor(rows, dtype=torch.int64)
    weights = torch.full_like(topk_ids, 0.5, dtype=torch.float32)

    dec = router.route_tokens(
        RoutingRequest(
            layer_id=0,
            logical_topk_ids=topk_ids,
            topk_weights=weights,
            placement=snap,
        ),
        RoutingPolicyConfig(name="local_waterfill"),
    )
    assert dec.metadata["mode"] == "local_waterfill"
    phy = dec.routed_physical_topk_ids
    assert (phy[-16:] == -1).all()
    valid_phy = phy[:-16].reshape(-1)
    # Every valid physical slot maps back to the exact original logical expert!
    p2l_t = torch.tensor(p2l, dtype=torch.int64)
    assert torch.equal(p2l_t[valid_phy], topk_ids[:-16].reshape(-1))

    gpu_loads = torch.bincount(valid_phy // 3, minlength=4).float()
    wf_imb = float(gpu_loads.max() / gpu_loads.mean())
    # Uniform split puts 300(e1)+150(e0)+150(e2)=600 on GPU 0 vs mean 500 -> imb=1.20.
    # Waterfill pushes e0->GPU3 and e2->GPU1, cutting GPU 0 down to ~300-480 (imb <= 1.05)!
    assert wf_imb < 1.08, f"Expected waterfill imbalance < 1.08, got {wf_imb:.4f} ({gpu_loads.tolist()})"


def test_local_waterfill_deduplicates_same_gpu_replicas():
    # Expert 0 has TWO copies on GPU 0 and ONE copy on GPU 1:
    # GPU 0: [0, 0, 1], GPU 1: [0, 2, 3]
    p2l = [0, 0, 1, 0, 2, 3]
    tables = build_local_waterfill_tables(
        torch.tensor(p2l, dtype=torch.int64), num_logical=4, num_ranks=2
    )
    # Expert 0 must collapse to exactly 2 unique holding GPUs (0 and 1), not 3!
    assert int(tables.num_valid[0].item()) == 2
    assert int(tables.rep_count.item()) == 1
    assert int(tables.rep_k[0].item()) == 2
    assert sorted(tables.rep_gpus[0, :2].tolist()) == [0, 1]


def test_local_waterfill_falls_back_to_dynamic_below_min_tokens():
    p2l = [0, 1, 0, 1]
    snap = _make_snapshot(p2l, num_logical=2, ep_size=2)
    router = LocalWaterfillL2Router(num_gpus=2, min_tokens=256)
    dec = router.route_tokens(
        RoutingRequest(
            layer_id=0,
            logical_topk_ids=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
            topk_weights=torch.full((2, 2), 0.5),
            placement=snap,
        ),
        RoutingPolicyConfig(name="local_waterfill"),
    )
    assert dec.metadata["mode"] == "dynamic_fallback"


def test_megamoe_auto_configures_lut_fast_path():
    from evenmoe import A2A_MEGAMOE, ExpertDeploymentConfig, MoELoadBalancer

    mlb = MoELoadBalancer.from_algorithm(
        "auto",
        ep_size=4,
        source_rank=2,
        experts_per_rank=5,
        deployment=ExpertDeploymentConfig(
            num_redundant_experts=4,
            ep_size=4,
            num_logical_experts=16,
            a2a_backend=A2A_MEGAMOE,
        ),
    )
    router = mlb._routing_policies["local_waterfill"]
    assert isinstance(router, LocalWaterfillL2Router)
    assert router.passes == 0
    assert router.local_affinity == 1.0
    assert router.min_tokens == 1


def test_all_single_rank_target_lut_with_same_gpu_duplicate_and_full_rank():
    # 4 GPUs, 8 logical experts, 12 physical slots (3 per GPU):
    # Expert 0 has k=4 (one on every GPU -> 100% local); remaining experts k=1;
    # GPU 0 has 1 leftover slot filled by same-GPU duplicate of expert 1 (its coldest k=1).
    p2l = [
        0, 1, 1,  # GPU 0: e0 + e1 (dup on same GPU -> slot 2 idle!)
        0, 2, 3,  # GPU 1
        0, 4, 5,  # GPU 2
        0, 6, 7,  # GPU 3
    ]
    p2l_t = torch.tensor(p2l, dtype=torch.int64)
    snap = _make_snapshot(p2l, num_logical=8, ep_size=4)
    for my_rank in range(4):
        tables = build_local_waterfill_tables(
            p2l_t, num_logical=8, num_ranks=4, my_rank=my_rank, local_affinity=1.0
        )
        assert tables.all_single_rank_target is True
        # Expert 0 routes 100% locally to my_rank's slot (my_rank * 3)
        assert int(tables.rank_lut[0].item()) == my_rank * 3
        # Expert 1 routes exclusively to slot 1 (same-GPU duplicate slot 2 receives 0!)
        assert int(tables.rank_lut[1].item()) == 1

        router = LocalWaterfillL2Router(
            num_gpus=4, min_tokens=1, passes=0, local_affinity=1.0, source_rank=my_rank
        )
        router.prepare_layer(snap)
        topk_ids = torch.tensor([[0, 1], [2, 7], [-1, -1]], dtype=torch.int64)
        dec = router.route_tokens(
            RoutingRequest(
                layer_id=0,
                logical_topk_ids=topk_ids,
                topk_weights=torch.full((3, 2), 0.5),
                placement=snap,
            ),
            RoutingPolicyConfig(name="local_waterfill"),
        )
        phy = dec.routed_physical_topk_ids
        assert dec.metadata["mode"] == "local_waterfill"
        assert int(phy[0, 0].item()) == my_rank * 3
        assert int(phy[0, 1].item()) == 1
        assert (phy[2] == -1).all()
        assert torch.equal(p2l_t[phy[:2].reshape(-1)], topk_ids[:2].reshape(-1))


def test_local_waterfill_tables_reject_missing_logical_expert():
    # Logical expert 3 never appears in p2l -> must raise ValueError, not alias.
    p2l = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)
    with pytest.raises(ValueError, match="no physical slots"):
        build_local_waterfill_tables(p2l, num_logical=4, num_ranks=2)


def test_local_waterfill_tables_reject_unique_gpus_above_max_k():
    # Expert 0 placed on 9 unique GPUs (> MAX_K=8) -> must raise ValueError, not truncate.
    from evenmoe.kernels.ops.local_waterfill import MAX_K

    num_ranks = MAX_K + 1
    p2l = []
    for r in range(num_ranks):
        p2l.extend([0, r + 1])
    with pytest.raises(ValueError, match="MAX_K"):
        build_local_waterfill_tables(
            torch.tensor(p2l, dtype=torch.int64),
            num_logical=num_ranks + 1,
            num_ranks=num_ranks,
        )


def test_local_waterfill_scratch_is_isolated_across_cpu_calls():
    router = LocalWaterfillL2Router(num_gpus=2, min_tokens=1, passes=1)
    c1, cdf1 = router._get_scratch(torch.device("cpu"), 8)
    c2, cdf2 = router._get_scratch(torch.device("cpu"), 8)
    assert c1.data_ptr() != c2.data_ptr()
    assert cdf1.data_ptr() != cdf2.data_ptr()


def test_local_waterfill_strict_input_validation():
    from evenmoe.kernels.ops.local_waterfill import MAX_REPLICATED

    with pytest.raises(ValueError, match="outside"):
        build_local_waterfill_tables(
            torch.tensor([0, 1, 2, -1], dtype=torch.int64), num_logical=4, num_ranks=2
        )
    with pytest.raises(ValueError, match="outside"):
        build_local_waterfill_tables(
            torch.tensor([0, 1, 2, 4], dtype=torch.int64), num_logical=4, num_ranks=2
        )
    with pytest.raises(ValueError, match="capacity"):
        build_local_waterfill_tables(
            torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            num_logical=4,
            num_ranks=2,
            capacity=0,
        )
    with pytest.raises(ValueError, match="capacity"):
        build_local_waterfill_tables(
            torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            num_logical=4,
            num_ranks=2,
            capacity=MAX_REPLICATED + 1,
        )
    # Two experts replicated across 2 GPUs with capacity=1 must raise rather than silently pin.
    with pytest.raises(ValueError, match="exceeding capacity"):
        build_local_waterfill_tables(
            torch.tensor([0, 1, 2, 0, 1, 3], dtype=torch.int64),
            num_logical=4,
            num_ranks=2,
            capacity=1,
        )
    with pytest.raises(ValueError, match="finite"):
        LocalWaterfillL2Router(num_gpus=2, local_affinity=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        LocalWaterfillL2Router(num_gpus=2, local_bias=float("inf"))


def test_local_waterfill_fused_non_padded_masking():
    # Placement: EP=2, E=4, P=6 (expert 0 on both GPUs, experts 1..3 unique -> all_single_rank_target=True with aff=1.0)
    p2l = torch.tensor([0, 1, 2, 0, 3, 3], dtype=torch.int64)
    router = LocalWaterfillL2Router(
        num_gpus=2, min_tokens=1, passes=0, local_affinity=1.0, source_rank=1
    )
    router.prepare_layer_map(0, p2l, num_logical=4, num_ranks=2, my_rank=1)
    assert router._tables[0].all_single_rank_target is True

    topk_ids = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]], dtype=torch.int32)
    non_padded = torch.tensor([2], dtype=torch.int32)
    router.route_inplace(0, topk_ids, passes=0, my_rank=1, num_token_non_padded=non_padded)
    assert topk_ids[0].tolist() == [3, 1]  # expert 0 routes locally to rank 1 (slot 3)
    assert topk_ids[1].tolist() == [2, 4]  # expert 3 coalesces onto slot 4
    assert topk_ids[2].tolist() == [-1, -1]
    assert topk_ids[3].tolist() == [-1, -1]

    # Overflowing int64 (2**32) must clamp to full batch rather than wrap to 0.
    topk_overflow = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    router.route_inplace(
        0, topk_overflow, passes=0, my_rank=1, num_token_non_padded=torch.tensor([1 << 32], dtype=torch.int64)
    )
    assert topk_overflow[0].tolist() == [3, 1]
    assert topk_overflow[1].tolist() == [2, 4]

    # Negative count masks all rows cleanly.
    topk_neg = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    router.route_inplace(
        0, topk_neg, passes=0, my_rank=1, num_token_non_padded=torch.tensor([-3], dtype=torch.int32)
    )
    assert topk_neg.tolist() == [[-1, -1], [-1, -1]]

    # Empty, multi-element, and float num_token_non_padded must raise ValueError.
    for bad in (
        torch.empty(0, dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([1.0], dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="num_token_non_padded"):
            router.route_inplace(0, topk_overflow.clone(), passes=0, my_rank=1, num_token_non_padded=bad)
