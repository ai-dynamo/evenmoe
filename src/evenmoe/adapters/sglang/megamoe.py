# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in SGLang plugin for single-node, eager DeepSeek-V3 SM90 MegaMoE."""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from functools import cached_property
from typing import Any

import torch
import torch.distributed as dist

from evenmoe import (
    MoELoadBalancer,
    PlacementPolicyConfig,
    PlacementRequest,
    PlacementStats,
    PlacementTopology,
    RoutingPipeline,
    RoutingRequest,
    RoutingStage,
)
from evenmoe.adapters.sglang import to_placement_snapshot, to_sglang_routing_output
from evenmoe.adapters.sglang.routing import _SGLangCollectives
from evenmoe.adapters.sglang.sm90_nvfp4 import Nvfp4Experts
from evenmoe.core.policy import A2A_MEGAMOE
from evenmoe.kernels.ops.counting import count_logical_experts
from evenmoe.policies.l1.ultraep import RefreshGate
from evenmoe.policies.registry import builtin_registry

logger = logging.getLogger(__name__)
_MODULE = "sglang.srt.layers.moe.mega_moe."


def _registry():
    registry = builtin_registry()
    routers = dict(registry.physical_routers)
    for name in ("metro", "ultraep"):
        spec = routers[name]
        routers[name] = replace(
            spec, supported_a2a_backends=(*spec.supported_a2a_backends, A2A_MEGAMOE)
        )
    return replace(registry, physical_routers=routers)


def _stage(batch: Any) -> RoutingStage:
    if batch is None:
        return RoutingStage.PREFILL
    if batch.is_extend_in_batch:
        return RoutingStage.PREFILL if batch.forward_mode.is_extend() else RoutingStage.MIXED
    mode = batch.global_forward_mode or batch.forward_mode
    return RoutingStage.DECODE if mode.is_decode_or_idle() else RoutingStage.PREFILL


def _complete_snapshot(metadata: Any, layer_id: int):
    snapshot = to_placement_snapshot(metadata, layer_id)
    physical_to_logical = snapshot.physical_to_logical_map
    candidates: list[list[int]] = [[] for _ in range(snapshot.num_logical_experts)]
    for expert, logical in enumerate(physical_to_logical.tolist()):
        if not 0 <= logical < len(candidates):
            raise ValueError(f"Invalid logical expert {logical} in physical slot {expert}")
        candidates[logical].append(expert)
    counts = [len(row) for row in candidates]
    if min(counts) == 0:
        raise ValueError("The initial placement must contain every logical expert")
    width = max(counts)
    default = snapshot.default_physical_for_logical
    if default is None:
        default = physical_to_logical.new_tensor([row[0] for row in candidates])
    return replace(
        snapshot,
        logical_to_physical_candidates=physical_to_logical.new_tensor(
            [row + [-1] * (width - len(row)) for row in candidates]
        ),
        logical_to_physical_count=physical_to_logical.new_tensor(counts),
        default_physical_for_logical=default,
    )


class _Runner:
    def __init__(self, backend: str, policy: str) -> None:
        self.backend = backend
        self.policy = "+".join(part.strip().lower() for part in policy.split("+"))
        self.registry = _registry()
        self.ultraep = "ultraep" in self.policy.split("+")
        self.temp_buffers: dict[tuple[Any, ...], list[torch.Tensor]] = {}

    @cached_property
    def pipeline(self) -> RoutingPipeline:
        pipeline = RoutingPipeline.from_value(self.policy, registry=self.registry)
        if not pipeline.capabilities.supports_a2a_backend(A2A_MEGAMOE):
            raise ValueError(f"EvenMoE policy {self.policy!r} does not support MegaMoE")
        return pipeline

    def prepare_weights(self, original, experts):
        if getattr(experts, "_evenmoe_nvfp4_weights", None) is not None:
            return
        weights = Nvfp4Experts.from_block_fp8(experts)
        experts._evenmoe_nvfp4_weights = weights
        experts._mega_moe_weights_built = True
        # Only the plugin's SM90 runner consumes routed weights in this mode.
        for param in (
            experts.w13_weight,
            experts.w2_weight,
            experts.w13_weight_scale_inv,
            experts.w2_weight_scale_inv,
        ):
            param.data = param.data.new_empty(0)

    def experts_ready(self, original, experts):
        return getattr(experts, "_evenmoe_nvfp4_weights", None) is not None or original(experts)

    def should_use(self, original, moe, hidden_states):
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        if not get_moe_a2a_backend().is_megamoe():
            return original(moe, hidden_states)
        if self.backend not in ("fp8", "nvfp4"):
            raise ValueError("EVENMOE_SGLANG_MEGAMOE must be fp8 or nvfp4")
        if not original(moe, hidden_states):
            raise RuntimeError(
                "EvenMoE MegaMoE requires prepared SM90 experts and a sufficient per-rank"
                " token budget. Check the checkpoint, DeepGEMM build and MegaMoE capacity."
            )
        return True

    def move(self, experts, previous, new, *, rank: int, ep_size: int) -> None:
        from sglang.srt.eplb.expert_location_updater import (
            create_temp_buffers,
            update_expert_weights_single_layer,
        )

        if previous == new:
            return
        local = len(previous) // ep_size
        nvfp4 = getattr(experts, "_evenmoe_nvfp4_weights", None)
        tensors = (
            nvfp4.tensors
            if nvfp4 is not None
            else (*experts.mega_l1_weights, *experts.mega_l2_weights)
        )
        if any(t.shape[0] != experts.num_local_experts or not t.is_contiguous() for t in tensors):
            raise ValueError("UltraEP needs contiguous, per-expert MegaMoE weights and scales")
        # Send the underlying bytes. NCCL need not interpret FP8 or packed FP4,
        # and excluding the last shared slot keeps its weight on its home rank.
        rows = [t.view(experts.num_local_experts, -1).view(torch.uint8)[:local] for t in tensors]
        key = tuple((t.shape, t.device) for t in rows)
        if key not in self.temp_buffers:
            # The framework mover uses sparse WORLD P2P. Bootstrap WORLD with
            # every rank before the first sparse transfer.
            dist.all_reduce(torch.zeros(1, device=rows[0].device))
            self.temp_buffers[key] = create_temp_buffers(rows)
        missing: list[int] = []
        update_expert_weights_single_layer(
            routed_experts_weights=rows,
            temp_buffers=self.temp_buffers[key],
            old_physical_to_logical_map=previous,
            new_physical_to_logical_map=new,
            num_local_physical_experts=local,
            num_gpu_per_node=ep_size,
            rank=rank,
            world_size=ep_size,
            missing_logical_experts_info=missing,
        )
        if missing:
            raise RuntimeError(f"UltraEP could not move logical experts {missing}")

    def forward(self, original, moe, hidden_states, forward_batch, input_ids_global, num_tokens):
        from sglang.srt.environ import envs
        from sglang.srt.layers.moe.mega_moe import run_mega_routed_experts
        from sglang.srt.layers.moe.topk import select_experts
        from sglang.srt.model_executor.runner import get_is_capture_mode
        from sglang.srt.runtime_context import get_context

        if get_is_capture_mode():
            raise RuntimeError("Use --disable-cuda-graph and --disable-prefill-cuda-graph")
        layer = getattr(moe, "_evenmoe_mega_layer", None)
        if layer is None:
            layer = moe._evenmoe_mega_layer = _Layer(self, moe, get_context())
        token_count, _ = moe.topk.routing_inputs()
        if num_tokens:
            selection = select_experts(
                hidden_states,
                moe.gate(hidden_states, forward_batch=forward_batch),
                layer.topk_config,
                layer_id=moe.layer_id,
                num_token_non_padded=token_count,
                defer_expert_recording=True,
            )
            ids, scores = selection.topk_ids, selection.topk_weights
        else:
            ids = hidden_states.new_empty((0, layer.routed_topk), dtype=torch.int32)
            scores = hidden_states.new_empty((0, layer.routed_topk), dtype=torch.float32)
        stage = _stage(forward_batch)
        if self.ultraep and stage is not RoutingStage.DECODE and forward_batch is not None:
            layer.refresh(moe.experts, ids, forward_batch)
        route_scale = (
            1.0 if moe.routed_scaling_factor_fused_in_topk else float(moe.routed_scaling_factor)
        )
        decision = layer.balancer.route_tokens(
            RoutingRequest(
                layer_id=moe.layer_id,
                logical_topk_ids=ids,
                topk_weights=scores,
                placement=layer.placement,
                stage=stage,
                token_count=token_count,
                routed_scaling_factor=route_scale,
            )
        )
        routed = to_sglang_routing_output(
            decision,
            num_routed_experts=layer.placement.num_physical_experts,
            world_size=layer.ep_size,
            routed_scaling_factor=route_scale,
        )
        clamp = moe.experts.moe_runner_config.swiglu_limit
        if self.backend == "nvfp4":
            return moe.experts._evenmoe_nvfp4_weights.run(
                hidden_states,
                routed.topk_ids,
                routed.topk_weights,
                group=layer.group,
                capacity=envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
                num_experts=moe.experts.num_experts,
                intermediate=moe.config.moe_intermediate_size,
                clamp=clamp,
                routed_scale=route_scale,
            )
        return run_mega_routed_experts(
            moe.experts,
            hidden_states,
            routed.topk_ids,
            routed.topk_weights,
            hidden_size=moe.config.hidden_size,
            intermediate_size=moe.config.moe_intermediate_size,
            top_k=layer.routed_topk + layer.shared,
            num_tokens=num_tokens,
            activation_clamp=clamp,
            routed_scaling_factor=route_scale,
        )


class _Layer:
    def __init__(self, runner: _Runner, moe: Any, context: Any) -> None:
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled

        if (
            moe.config.model_type != "deepseek_v3"
            or getattr(moe, "is_hash", False)
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (9, 0)
        ):
            raise ValueError(
                "The EvenMoE plugin supports DeepSeek-V3 block-FP8 checkpoints on SM90"
            )
        parallel = context.parallel
        group = parallel.moe_ep_group
        self.ep_size = group.world_size
        self.group = group.device_group
        self.rank = group.rank_in_group
        if (
            not is_dp_attention_enabled()
            or parallel.attn_dp_size != self.ep_size
            or dist.get_world_size() != self.ep_size
        ):
            raise ValueError("Use single-node TP=EP=attention-DP with one source rank per GPU")
        if runner.backend == "nvfp4" and self.ep_size not in (4, 8):
            raise ValueError("FlashInfer SM90 NVFP4 MegaMoE requires EP4 or EP8")
        config = context.config_bag("exec").moe
        if config.enable_eplb or config.moe_load_balancer_algorithm:
            raise ValueError(
                "Load a fixed initial layout and select routing via the EvenMoE plugin"
            )
        self.runner = runner
        self.placement = _complete_snapshot(get_global_expert_location_metadata(), moe.layer_id)
        self.shared = moe.num_fused_shared_experts
        self.routed_topk = moe.config.num_experts_per_tok
        expected_shared = int(runner.pipeline.capabilities.routes_shared_expert)
        if self.shared != expected_shared or moe.mega_shared_l1_weights is not None:
            raise ValueError(
                "Enable one routed shared slot for Waterfill, or disable shared fusion"
            )
        if (
            self.placement.num_physical_experts + self.shared * self.ep_size
            != moe.experts.num_experts
        ):
            raise ValueError("MegaMoE expert storage does not match the committed layout")
        self.topk_config = replace(
            moe.topk.topk_config,
            top_k=self.routed_topk,
            shared_experts=SharedExpertsConfig(fusion_disabled=True),
            fused_gate_packed_ids=False,
        )
        self.balancer = MoELoadBalancer.from_algorithm(
            runner.policy,
            ep_size=self.ep_size,
            source_rank=self.rank,
            experts_per_rank=self.placement.num_local_physical_experts,
            placement_policy="ultraep" if runner.ultraep else None,
            collectives=_SGLangCollectives(context),
            a2a_backend=A2A_MEGAMOE,
            registry=runner.registry,
        )
        self.balancer.on_placement_committed(self.placement)
        self.refresh_gate = RefreshGate(8)
        self.previous_map = self.placement.physical_to_logical_map.tolist()
        if self.rank == 0 and moe.layer_id == moe.config.first_k_dense_replace:
            logger.info("EvenMoE MegaMoE active: %s/%s", runner.backend, runner.policy)

    def refresh(self, experts: Any, ids: torch.Tensor, batch: Any) -> None:
        previous = self.placement
        layer_id = previous.layer_id
        if not self.refresh_gate.is_due(layer_id):
            return
        token_counts = batch.original_global_num_tokens_cpu
        if token_counts is None:
            token_counts = batch.global_num_tokens_cpu
        if token_counts is None:
            raise RuntimeError("UltraEP needs the global attention-DP token counts")
        if not self.refresh_gate.should_refresh(layer_id, representative=sum(token_counts) >= 512):
            return
        request = PlacementRequest(
            stats=PlacementStats(),
            topology=PlacementTopology(
                num_physical_experts=previous.num_physical_experts,
                num_local_physical_experts=previous.num_local_physical_experts,
                num_groups=self.ep_size,
                num_nodes=1,
            ),
            policy=PlacementPolicyConfig(
                "ultraep", metadata={"rank": self.rank, "num_nvl_ranks": self.ep_size}
            ),
        )
        local_counts = count_logical_experts(ids, previous.num_logical_experts, dtype=torch.int32)
        plan = self.balancer.plan_layer_placement(request, local_counts)
        mapping = plan.physical_to_logical_map[0]
        candidates = plan.logical_to_all_physical_map[0]
        new_map = mapping.tolist()
        self.runner.move(experts, self.previous_map, new_map, rank=self.rank, ep_size=self.ep_size)
        self.previous_map = new_map
        self.placement = replace(
            previous,
            physical_to_logical_map=mapping,
            logical_to_physical_candidates=candidates,
            logical_to_physical_count=plan.logical_to_physical_count[0],
            default_physical_for_logical=candidates[:, 0],
            metadata={"rank_quota_prefix": plan.metadata["rank_quota_prefix"][0]},
        )
        self.balancer.on_placement_committed(self.placement)


def register() -> None:
    """The SGLang entry point is inert until explicitly enabled."""
    backend = os.environ.get("EVENMOE_SGLANG_MEGAMOE")
    if backend is None:
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    policy = os.environ.get("EVENMOE_SGLANG_MEGAMOE_POLICY", "static")
    runner = _Runner(backend, policy)
    if backend == "nvfp4":
        HookRegistry.register(
            _MODULE + "is_mega_moe_experts_ready", runner.experts_ready, HookType.AROUND
        )
        HookRegistry.register(
            "sglang.srt.layers.moe.mega_moe_sm90.build_sm90_mega_moe_experts_weights",
            runner.prepare_weights,
            HookType.AROUND,
        )
    HookRegistry.register(_MODULE + "should_use_mega_moe", runner.should_use, HookType.AROUND)
    HookRegistry.register(_MODULE + "_run_mega_routed", runner.forward, HookType.AROUND)
