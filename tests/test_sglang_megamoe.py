# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from evenmoe.adapters.sglang import megamoe
from evenmoe.adapters.sglang.sm90_nvfp4 import _preload_weight_layout, _quantize_experts
from evenmoe.core.policy import A2A_MEGAMOE
from evenmoe.core.types import RoutingStage
from evenmoe.policies.registry import builtin_registry


@pytest.mark.unit
def test_plugin_is_opt_in(monkeypatch):
    monkeypatch.delenv("EVENMOE_SGLANG_MEGAMOE", raising=False)
    megamoe.register()


@pytest.mark.unit
def test_backend_capabilities_are_local_to_the_plugin():
    native = builtin_registry()
    plugin = megamoe._registry()
    for name in ("metro", "ultraep"):
        assert A2A_MEGAMOE not in native.physical_routers[name].supported_a2a_backends
        assert A2A_MEGAMOE in plugin.physical_routers[name].supported_a2a_backends


@pytest.mark.unit
def test_routing_stage_distinguishes_mixed_and_idle_ranks():
    decode = SimpleNamespace(is_extend=lambda: False, is_decode_or_idle=lambda: True)
    extend = SimpleNamespace(is_extend=lambda: True)
    batch = SimpleNamespace(is_extend_in_batch=True, forward_mode=decode, global_forward_mode=None)
    assert megamoe._stage(batch) is RoutingStage.MIXED
    batch.forward_mode = extend
    assert megamoe._stage(batch) is RoutingStage.PREFILL
    batch.is_extend_in_batch = False
    batch.global_forward_mode = decode
    assert megamoe._stage(batch) is RoutingStage.DECODE


@pytest.mark.unit
def test_fp8_to_nvfp4_e2m1_order_and_e4m3_scales():
    # Two sets of E2M1 codes with a per-block scale of 64.
    row = torch.tensor(
        [0, 32, 64, 96, 128, 192, 256, 384, -32, -64, -96, -128, -192, -256, -384, 0]
    )
    values = row.repeat(128, 8).to(torch.float8_e4m3fn)
    weights = torch.stack((values, torch.zeros_like(values, dtype=torch.float32).to(values.dtype)))
    packed, local_scales, global_scales = _quantize_experts(weights, torch.ones(2, 1, 1))
    expected = torch.tensor([0x10, 0x32, 0x54, 0x76, 0xA9, 0xCB, 0xED, 0x0F], dtype=torch.uint8)
    torch.testing.assert_close(packed[0, 0, :8], expected)
    torch.testing.assert_close(
        local_scales[0].view(torch.float8_e4m3fn).float(), torch.full((128, 8), 64.0)
    )
    torch.testing.assert_close(global_scales[0], torch.tensor(1.0))
    assert not packed[1].any() and not local_scales[1].any()


@pytest.mark.unit
@pytest.mark.parametrize("cache_miss", [False, True])
def test_weight_preload_restores_flashinfer_jit(monkeypatch, cache_miss):
    class MissingJITCacheError(Exception):
        pass

    def load(arch):
        assert arch == "90"
        assert os.environ["FLASHINFER_DISABLE_JIT"] == "1"
        if cache_miss:
            raise MissingJITCacheError

    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setitem(
        sys.modules, "flashinfer.fused_moe.core", SimpleNamespace(get_cutlass_fused_moe_module=load)
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.jit.core",
        SimpleNamespace(MissingJITCacheError=MissingJITCacheError),
    )
    _preload_weight_layout.cache_clear()
    try:
        _preload_weight_layout()
        assert "FLASHINFER_DISABLE_JIT" not in os.environ
    finally:
        _preload_weight_layout.cache_clear()
