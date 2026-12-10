# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for opt-in P2P tile-aware local-first waterfill L2."""

from __future__ import annotations

import torch

from evenmoe.core.policy import A2A_MEGAMOE, RouterBuildContext
from evenmoe.kernels.ops.p2p_tile_waterfill import (
    build_p2p_tile_waterfill_tables,
    p2p_tile_waterfill_reference_cpu,
    payload_width,
    update_p2p_tile_waterfill_tables_inplace,
)
from evenmoe.policies.l2.local_waterfill import _build_router


def test_payload_width_alignment():
    assert payload_width(1) == 4
    assert payload_width(256) == 256
    assert payload_width(384) == 384
    assert payload_width(385) == 388


def test_p2p_tile_waterfill_conservation_zero_spillover_and_local_first():
    # EP=8, E=32, P=40 (slots_per_gpu=5):
    #   expert 0: full-rank replica on all 8 GPUs (k=8)
    #   expert 1: k=2 replica on GPUs 0 and 1
    #   experts 2..31: k=1 across GPUs
    num_ranks = 8
    num_logical = 32
    slots_per_gpu = 5
    g_slots: list[list[int]] = [[0] for _ in range(num_ranks)]
    g_slots[0].append(1)
    g_slots[1].append(1)
    cur_e = 2
    for g in range(num_ranks):
        while len(g_slots[g]) < slots_per_gpu:
            g_slots[g].append(cur_e)
            cur_e += 1
    assert cur_e == num_logical
    p2l = torch.tensor([e for g in range(num_ranks) for e in g_slots[g]], dtype=torch.int64)

    gen = torch.Generator().manual_seed(123)
    # Heterogeneous per-rank token counts including one idle rank (rank 3 = 0 active rows)
    per_rank_ids: list[torch.Tensor] = []
    per_rank_nv: list[int | None] = []
    for r in range(num_ranks):
        n_tok = 0 if r == 3 else 400 + 80 * r
        ids = torch.randint(0, num_logical, (max(n_tok, 16), 4), generator=gen, dtype=torch.int32)
        # Make expert 0 and expert 1 hot with strong per-rank skew
        if n_tok > 0:
            ids[: n_tok // 2, 0] = 0
            ids[: n_tok // 4, 1] = 1
        per_rank_ids.append(ids)
        per_rank_nv.append(n_tok)

    for tile_m in (64, 240):
        outputs, gpu_tiles, gpu_toks = p2p_tile_waterfill_reference_cpu(
            per_rank_ids,
            p2l,
            num_logical=num_logical,
            num_ranks=num_ranks,
            tile_m=tile_m,
            wf_sweeps=2,
            per_rank_non_padded=per_rank_nv,
            mask_padded=True,
        )

        # 1. Exact global token conservation & padded row masking
        logical_global = [0] * num_logical
        per_rank_e0 = [0] * num_ranks
        per_rank_e0_local = [0] * num_ranks
        phy_global = [0] * (num_ranks * slots_per_gpu)
        for r in range(num_ranks):
            nv = per_rank_nv[r]
            assert nv is not None
            # Padded tail must be masked to -1
            if nv < outputs[r].shape[0]:
                assert bool((outputs[r][nv:] == -1).all())
            in_flat = per_rank_ids[r][:nv].reshape(-1).tolist()
            out_flat = outputs[r][:nv].reshape(-1).tolist()
            for l_id, p_id in zip(in_flat, out_flat, strict=True):
                assert int(p2l[p_id].item()) == l_id
                logical_global[l_id] += 1
                phy_global[p_id] += 1
                if l_id == 0:
                    per_rank_e0[r] += 1
                    if p_id // slots_per_gpu == r:
                        per_rank_e0_local[r] += 1

        # 2. Exact match with solver's gpu_toks and gpu_tiles
        obs_toks = [0] * num_ranks
        obs_tiles = [0] * num_ranks
        for phy_id, cnt in enumerate(phy_global):
            if cnt > 0:
                g = phy_id // slots_per_gpu
                obs_toks[g] += cnt
                obs_tiles[g] += (cnt + tile_m - 1) // tile_m
        assert obs_toks == gpu_toks
        assert obs_tiles == gpu_tiles

        # 3. Zero tile spillover for EVERY replicated expert!
        for rep_e in (0, 1):
            slots_e = [p for p, e in enumerate(p2l.tolist()) if e == rep_e]
            tiles_used = sum((phy_global[p] + tile_m - 1) // tile_m for p in slots_e if phy_global[p] > 0)
            min_possible = (logical_global[rep_e] + tile_m - 1) // tile_m
            assert tiles_used == min_possible

        # 4. Local-first optimality on expert 0: every rank r keeps exact min(c_{r,0}, q_r) locally!
        for r in range(num_ranks):
            phy_r0 = r * slots_per_gpu  # slot 0 on each GPU holds expert 0
            q_r = phy_global[phy_r0]
            assert per_rank_e0_local[r] == min(per_rank_e0[r], q_r)


def test_p2p_tables_fixed_capacity_inplace_update():
    # Verify tensor storage addresses remain identical across online L1 commits (CUDA-graph safe).
    p2l_a = torch.tensor([0, 1, 2, 0, 3, 4], dtype=torch.int64)  # EP=2, E=5, P=6 (expert 0 rep)
    p2l_b = torch.tensor([0, 1, 2, 1, 3, 4], dtype=torch.int64)  # expert 1 rep instead
    p2l_c = torch.tensor([0, 0, 1, 2, 3, 4], dtype=torch.int64)  # same-GPU dup -> 0 cross-rank reps

    tbl = build_p2p_tile_waterfill_tables(p2l_a, num_logical=5, num_ranks=2, source_rank=1)
    ptrs = (
        tbl.single_phy.data_ptr(),
        tbl.fallback_phy.data_ptr(),
        tbl.rep_e.data_ptr(),
        tbl.rep_off.data_ptr(),
        tbl.rep_phy.data_ptr(),
        tbl.rep_gpu.data_ptr(),
        tbl.meta.data_ptr(),
    )
    assert tbl.num_rep == 1
    assert tbl.total_slots == 2
    assert tbl.meta.tolist() == [1, 2]
    assert int(tbl.fallback_phy[0].item()) == 3  # rank 1 local replica

    update_p2p_tile_waterfill_tables_inplace(tbl, p2l_b)
    assert (
        tbl.single_phy.data_ptr(),
        tbl.fallback_phy.data_ptr(),
        tbl.rep_e.data_ptr(),
        tbl.rep_off.data_ptr(),
        tbl.rep_phy.data_ptr(),
        tbl.rep_gpu.data_ptr(),
        tbl.meta.data_ptr(),
    ) == ptrs
    assert tbl.num_rep == 1
    assert int(tbl.rep_e[0].item()) == 1
    assert int(tbl.fallback_phy[1].item()) == 3

    update_p2p_tile_waterfill_tables_inplace(tbl, p2l_c)
    assert tbl.num_rep == 0
    assert tbl.total_slots == 0
    assert tbl.meta.tolist() == [0, 0]


def test_local_waterfill_p2p_opt_in_default_off(monkeypatch):
    ctx_megamoe = RouterBuildContext(
        ep_size=8,
        source_rank=0,
        experts_per_rank=5,
        options={"a2a_backend": A2A_MEGAMOE},
    )
    ctx_other = RouterBuildContext(
        ep_size=8,
        source_rank=0,
        experts_per_rank=5,
        options={"a2a_backend": "deepep"},
    )

    monkeypatch.delenv("EVENMOE_AUTO_P2P_TILE_WF", raising=False)
    r_default = _build_router(ctx_megamoe)
    assert r_default.p2p_tile_wf is False
    assert r_default.p2p_allow_cudagraph is False

    monkeypatch.setenv("EVENMOE_AUTO_P2P_TILE_WF", "1")
    r_optin = _build_router(ctx_megamoe)
    assert r_optin.p2p_tile_wf is True
    assert r_optin.p2p_allow_cudagraph is False

    r_other = _build_router(ctx_other)
    assert r_other.p2p_tile_wf is False

    monkeypatch.setenv("EVENMOE_AUTO_P2P_TILE_WF", "0")
    r_off = _build_router(ctx_megamoe)
    assert r_off.p2p_tile_wf is False


def test_p2p_num_partial_rep_gating():
    # EP=4, E=8, P=12 (3 slots/GPU):
    # Layout A: expert 0 full-rank (4 distinct GPUs), expert 1 same-GPU dup, rest single-GPU
    # -> num_rep=1, num_partial_rep=0 (zero cross-GPU partial replicas).
    p2l_full_only = torch.tensor(
        [0, 1, 1, 0, 2, 3, 0, 4, 5, 0, 6, 7], dtype=torch.int64
    )
    tbl = build_p2p_tile_waterfill_tables(
        p2l_full_only, num_logical=8, num_ranks=4, source_rank=0
    )
    assert tbl.num_rep == 1
    assert tbl.num_partial_rep == 0

    # Layout B: expert 1 replicated on GPUs 0 and 1 (2 distinct GPUs < 4) -> num_partial_rep=1.
    p2l_partial = torch.tensor(
        [0, 1, 2, 1, 3, 4, 5, 6, 7, 0, 2, 3], dtype=torch.int64
    )
    update_p2p_tile_waterfill_tables_inplace(tbl, p2l_partial)
    assert tbl.num_rep == 4
    assert tbl.num_partial_rep == 4

    # Updating back to full-only resets num_partial_rep to 0 in-place.
    update_p2p_tile_waterfill_tables_inplace(tbl, p2l_full_only)
    assert tbl.num_rep == 1
    assert tbl.num_partial_rep == 0
