# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load block-FP8 experts for the FlashInfer SM90 NVFP4 CuTe DSL runner."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from typing import Any

import torch

_FP8_BLOCK = 128
_NVFP4_BLOCK = 16
_FP4_MAX = 6.0
_MAX_BLOCK_SCALE = 64.0


@cache
def _preload_weight_layout() -> None:
    from flashinfer.fused_moe.core import get_cutlass_fused_moe_module
    from flashinfer.jit.core import MissingJITCacheError

    # FlashInfer 0.7.4 selects its generic prebuilt SM90 layout module in
    # no-JIT mode. Its cached loader reuses the module for later interleaves.
    # Restore the setting before the model compiles its other operators.
    key = "FLASHINFER_DISABLE_JIT"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        get_cutlass_fused_moe_module("90")
    except MissingJITCacheError:
        # Let normal weight preparation build the module when no cache exists.
        pass
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


def _quantize_experts(
    weights: torch.Tensor, block_scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    experts, rows, columns = weights.shape
    expected_scale_shape = (
        experts,
        (rows + _FP8_BLOCK - 1) // _FP8_BLOCK,
        columns // _FP8_BLOCK,
    )
    if (
        weights.dtype != torch.float8_e4m3fn
        or block_scales.dtype != torch.float32
        or rows % _FP8_BLOCK
        or columns % _FP8_BLOCK
        or block_scales.shape != expected_scale_shape
    ):
        raise ValueError("SM90 NVFP4 conversion requires aligned 128x128 block-FP8 weights")

    packed = weights.new_empty((experts, rows, columns // 2), dtype=torch.uint8)
    scales = weights.new_empty((experts, rows, columns // _NVFP4_BLOCK), dtype=torch.uint8)
    global_scales = weights.new_empty((experts,), dtype=torch.float32)
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=weights.device)

    # Bound scratch memory to one expert, even for large per-rank expert counts.
    for expert in range(experts):
        blocks = (
            weights[expert]
            .float()
            .view(rows // _FP8_BLOCK, _FP8_BLOCK, columns // _FP8_BLOCK, _FP8_BLOCK)
        )
        values = (blocks * block_scales[expert, :, None, :, None]).view(rows, -1, _NVFP4_BLOCK)
        maxima = values.abs().amax(dim=-1)
        outer = (maxima.amax() / (_FP4_MAX * _MAX_BLOCK_SCALE)).clamp_min(1e-30)
        inner = (maxima / (outer * _FP4_MAX)).to(torch.float8_e4m3fn)
        denominator = (inner.float() * outer).clamp_min(1e-30)
        normalized = values / denominator.unsqueeze(-1)
        codes = torch.bucketize(normalized.abs(), boundaries).to(torch.uint8)
        codes |= (normalized < 0).to(torch.uint8) << 3
        # Canonical E2M1 packs the even K element in the low nibble.
        codes = codes.view(rows, columns)
        packed[expert].copy_(codes[..., ::2] | (codes[..., 1::2] << 4))
        scales[expert].copy_(inner.view(torch.uint8))
        global_scales[expert].copy_(outer)
    return packed, scales, global_scales


@dataclass
class Nvfp4Experts:
    packed: Any
    layer: Any = None

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        # The MoE EP API presents the payloads transposed. Expose contiguous
        # storage views to the mover, along with both scale tensors per leg.
        return tuple(
            tensor
            for payload, scales, _, decode in self.packed
            for tensor in (payload.transpose(1, 2), scales, decode)
        )

    @classmethod
    def from_block_fp8(cls, experts: Any) -> Nvfp4Experts:
        try:
            from flashinfer.moe_ep import Nvfp4WeightPack, preprocess_sm90_pull_nvfp4_mega_weights
        except ImportError as exc:
            raise RuntimeError("SM90 NVFP4 MegaMoE requires FlashInfer 0.7.4") from exc

        _preload_weight_layout()
        w1, scale1, global1 = _quantize_experts(
            experts.w13_weight.data, experts.w13_weight_scale_inv.data
        )
        w2, scale2, global2 = _quantize_experts(
            experts.w2_weight.data, experts.w2_weight_scale_inv.data
        )
        packed = preprocess_sm90_pull_nvfp4_mega_weights(
            Nvfp4WeightPack(
                w13=w1,
                w2=w2,
                w13_scale=scale1,
                w2_scale=scale2,
                w13_global_scale=global1,
                w2_global_scale=global2,
            ),
            hidden_size=w1.shape[2] * 2,
            intermediate_size=w2.shape[2] * 2,
        )
        return cls(packed)

    def run(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        *,
        group: Any,
        capacity: int,
        num_experts: int,
        intermediate: int,
        clamp: float | None,
        routed_scale: float,
    ) -> torch.Tensor:
        from flashinfer.moe_ep import (
            BootstrapConfig,
            FleetParams,
            MegaConfig,
            MoEEpLayer,
            MoEEpTensors,
            Sm90_Fp8_Nvfp4_Bf16_PullCutedsl_MegaMoeConfig,
        )

        if self.layer is None:
            kernel = Sm90_Fp8_Nvfp4_Bf16_PullCutedsl_MegaMoeConfig(
                intermediate_size=intermediate,
                top_k=ids.shape[1],
                gate_up_clamp=clamp,
                nvfp4_kperm=self.packed.nvfp4_kperm,
            )
            self.layer = MoEEpLayer(
                BootstrapConfig(world_size=group.size(), rank=group.rank(), process_group=group),
                FleetParams(
                    num_experts=num_experts,
                    max_tokens_per_rank=capacity,
                    token_hidden_size=hidden.shape[1],
                ),
                weights=None,  # Already prepared, and owned by the plugin's layer.
                backend=MegaConfig(megakernel=kernel, transformed_weights=self.packed),
            )

        return self.layer(
            MoEEpTensors(
                hidden_states=hidden.contiguous(),
                topk_ids=ids.to(torch.int64).contiguous(),
                topk_weights=(scores.float() * routed_scale).contiguous(),
            )
        )
