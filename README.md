# EvenMoE

> **Experimental.** This is an early release. Interfaces and behavior may change between versions.

A framework-independent library for expert placement and token routing in Mixture-of-Experts inference aiming to solve the MoE load imbalance issue and improve the MoE model serving efficiency. EvenMoE brings placement and routing policies behind a unified Python API, with adapters for different inference backend.

![EvenMoE — Expert placement. Balanced routing.](assets/banner-nvidia-green.png)

[Architecture](#architecture) · [Supported Models](#supported-models) · [Algorithms and Integrations](#supported-algorithms-and-integrations) · [Performance](#performance) · [Quick Start](#quick-start) · [Guidance](#guidance) · [Roadmap](#roadmap)

## Architecture

EvenMoE balances work at two levels:

- **L1 — Expert placement:** chooses which logical experts occupy physical expert slots across GPUs, including redundant replicas.
- **L2 — Token routing:** selects a physical replica for each logical routing expert selected by TopK and, when enabled, a destination GPU for shared-expert computation.

![EvenMoE architecture: framework adapters connect SGLang and vLLM to L1 expert placement and L2 token routing; the framework commits placement before routing uses it.](assets/architecture.png)

The architecture separates framework-independent policy logic from framework-specific execution. Policies consume standardized request objects and return standardized placement or routing results, while adapters convert each serving framework’s native tensors and metadata into these common representations. The serving framework remains responsible for model execution, communication-group management, rebalance scheduling, and committing updated expert placements. EvenMoE is responsible for computing the placement and routing decisions used by the framework. GPU-accelerated policies rely on the packaged CUDA and Triton kernels for efficient execution.

## Supported Models

EvenMoE is validated on the following MoE model families for SGLang serving:

| Family | Models |
|:---|:---|
| DeepSeek | DeepSeek-V3, DeepSeek-V3.2, DeepSeek-V4-Flash, DeepSeek-V4.1-Flash |
| GLM | GLM-5.2, GLM-5.3 |
| Qwen | Qwen3-235B-A22B, Qwen3.5-397B-A17B |
| Moonshot | Kimi-K2.5 |

Shared-expert routing (Waterfill) applies to models with a shared expert (DeepSeek, GLM, Kimi). Qwen MoE models have no shared expert and use EPLB / LPLB / UltraEP only.

## Supported Algorithms and Integrations

✅ Supported &nbsp;&nbsp; 🚧 On-going &nbsp;&nbsp; ❌ Not supported

Support below refers to EvenMoE's `main`-branch adapters; serving requires the corresponding framework-side hooks. Branch-specific launch instructions are provided in [Guidance](#guidance).

| Level | Algorithm | SGLang | vLLM |
|:---|:---|:---:|:---:|
| **L1 · Expert placement** | EPLB | ✅ | ✅ |
| | UltraEP | ✅ | ✅ |
| **L2 · Token routing** | Static (deterministic replica rule) | ✅ | ✅ |
| | LPLB | ✅ | ✅ |
| | METRO | ✅ | ✅¹ |
| | Waterfill | ✅ | ✅ |
| | Waterfill, tile mode (`tile_rows` > 1) | ✅² | ❌ |
| | UltraEP | ✅ | ✅ |
| | LPLB + Waterfill | ✅ | ✅ |
| | UltraEP + Waterfill | ✅ | ✅ |

Compose L2 policies with `+`, for example `lplb+waterfill` or `ultraep+waterfill`, subject to the framework support above.

### Waterfill options

Two environment variables shape row-level Waterfill. Set them in the serving framework's environment; the defaults need no setting.

- `WATERFILL_LOAD_VIEW`: `global` (default) balances against every rank's load, gathered with one all-reduce per MoE layer; `local` uses this rank's own load and no collective. `global` falls back to `local` with a warning after LPLB, without a collectives adapter, and on MegaMoE.
- `WATERFILL_CANDIDATES`: `routed` (default) sends a token's shared expert only to its own rank or a rank its routed experts already go to; `all` allows any rank.

Prefill change versus EPLB, 8 × H20, SGLang TP8/EP8 + DeepEP, three rounds (same-domain GSM8K / MMLU; cross-domain GSM8K / MMLU):

| Load view + candidates | DeepSeek-V3 | GLM-5.3 |
|:---|:---|:---|
| `global` + `routed` (default) | +0.31% / +0.06%; +4.32% / +3.89% | +1.16% / +0.80%; +4.37% / +4.49% |
| `global` + `all` | +0.25% / −0.08%; +4.32% / +3.89% | +1.14% / +0.71%; +4.34% / +4.48% |
| `local` + `routed` | −0.28% / −0.25%; +4.01% / +3.27% | −0.08% / −0.04%; +3.79% / +3.60% |
| `local` + `all` | −0.57% / −0.60%; +4.03% / +3.30% | −0.50% / −0.34%; +3.93% / +3.67% |

Row-level Waterfill slows decode in every tested combination (GLM-5.3 TPOT +5% to +12% over EPLB at concurrency 8 and 64), so enable it on prefill instances only.

¹ METRO acts on decode steps and needs the vLLM integration's METRO decode-routing fixes. In vLLM it helps only at small decode batches: on DeepSeek-V3 EP8 (H20) with 64 redundant experts it lowered TPOT by 4.4% at 1 request per rank and raised it from 16 requests per rank. These measurements predate bounded repair. See [vLLM](#vllm).

² Decode only, with DeepEP or MegaMoE; see [Waterfill tile mode](#waterfill-tile-mode-decode).

## Performance

SGLang prefill throughput with **DeepSeek-V3 (FP8)** on **one node with 8 × NVIDIA Hopper GPUs** (TP8 / DP8 / EP8, DeepEP). Every EvenMoE arm allocates **32 redundant expert replicas** (`--ep-num-redundant-experts 32`); the baseline uses none. Values are median input throughput in **K tokens/s**; percentages show the change from the baseline on the same dataset.

Placement is recorded once per dataset. **Same-domain** serves the dataset its placement was recorded from; **cross-domain** serves the other dataset. UltraEP is online-adaptive, so it has no same/cross split (both columns repeat its value).

| Algorithm | Same-domain GSM8K | Same-domain MMLU | Cross-domain GSM8K | Cross-domain MMLU |
|:---|---:|---:|---:|---:|
| Baseline | 18.0K | 18.9K | 18.0K | 18.9K |
| EPLB | 20.5K (+13.9%) | 20.6K (+9.1%) | 18.6K (+3.6%) | 19.4K (+2.8%) |
| EPLB + LPLB | 20.6K (+14.8%) | 20.6K (+8.9%) | 18.7K (+4.2%) | 19.5K (+3.4%) |
| EPLB + Waterfill | 20.7K (+14.9%) | 20.7K (+9.8%) | 19.5K (+8.7%) | 20.3K (+7.3%) |
| EPLB + LPLB + Waterfill | 20.7K (+14.9%) | 20.6K (+8.9%) | 19.6K (+8.9%) | 20.2K (+6.9%) |
| UltraEP | 20.8K (+15.6%) | 20.7K (+9.9%) | 20.8K (+15.6%) | 20.7K (+9.9%) |
| UltraEP + Waterfill | 20.9K (+16.6%) | 21.0K (+11.2%) | 20.9K (+16.6%) | 21.0K (+11.2%) |

Each workload used 1,000 prompts with ~1K-token inputs, concurrency 256, and `max_tokens=1` (prefill-only); values are the median of three measured rounds.

The Waterfill rows were measured with `local` + `all`, the default at the time; see [Waterfill options](#waterfill-options) for the current default.

## Quick Start

GPU kernels additionally require a compatible NVIDIA GPU and CUDA toolchain.

| Dependency | Required version |
|:---|:---|
| Python | ≥ 3.11 |
| PyTorch (`torch`) | ≥ 2.5 |
| Triton (`triton`) | ≥ 3.0 |
| TVM FFI (`apache-tvm-ffi`) | ≥ 0.1.0 |
| NVIDIA MathDX (`nvidia-mathdx`) | 25.6.0 (exact) |

```bash
git clone https://github.com/ai-dynamo/evenmoe.git
cd evenmoe
python -m pip install -e .
```

If the serving environment already provides compatible dependencies, install with `python -m pip install -e . --no-deps`.

The UltraEP placement and routing kernels are compiled on first use through TVM FFI, so the runtime environment needs `nvcc` from a CUDA toolkit that matches the installed PyTorch (SM90 and SM100 are tested). No separate build step or build-time flag is required.

Generate an expert placement from per-expert token counts:

```python
import torch

from evenmoe import MoELoadBalancer
from evenmoe.adapters.sglang import to_placement_request

request = to_placement_request(
    torch.tensor([[20, 3, 9, 4], [5, 16, 2, 7]]),
    num_physical_experts=8,
    num_local_physical_experts=4,
    num_groups=1,
    num_nodes=1,
    algorithm="auto",
)

plan = MoELoadBalancer().plan_placement(request)
print(plan.physical_to_logical_map)
```

The returned plan assigns eight physical slots per layer to four logical experts. The serving framework loads or moves the weights and commits the placement before using it for L2 routing.

### Offline covariance-aware placement

Use `static_cov` to fit a fixed L1 map on CPU for a single node with all EP ranks active.
Collect raw logical expert counts across the EP group for each time window. Stack at
least two consecutive windows as `[windows, layers, logical_experts]`. A single sum
over time loses information about which experts are busy together. For separate
prefill and decode workers, fit each map from its own representative windows.

```python
import json
from pathlib import Path

import torch

from evenmoe import MoELoadBalancer
from evenmoe.adapters.sglang import to_placement_request

# Four windows, one layer, four experts. Experts 0 and 2 are busy together.
counts = torch.tensor([[[8, 0, 8, 0]], [[0, 8, 0, 8]]] * 2)
request = to_placement_request(
    counts,
    num_physical_experts=4,
    num_local_physical_experts=2,
    num_nodes=1,
    algorithm="static_cov",
)
plan = MoELoadBalancer().plan_placement(request)
mapping = {"physical_to_logical_map": plan.physical_to_logical_map.tolist()}
Path("placement.json").write_text(json.dumps(mapping))
```

The example puts experts 0 and 3 on one rank and 1 and 2 on the other.
For SGLang, load a map matching the model and EP layout with
`--init-expert-location placement.json` and leave periodic EPLB disabled.
The example uses zero redundant experts. If you add physical slots, match the
server's replica budget. The load estimate assumes equal traffic per replica.

The planner compares DeepSeek EPLB against a candidate that prioritizes experts
by mean plus standard deviation and spreads correlated loads across ranks.
It fits both on the first half of the windows, scores them on the second half,
then swaps halves. The score averages the busiest rank's load divided by the
mean rank load over nonempty windows, giving each half equal weight. A layer
uses the covariance candidate only when it reduces this score by more than
0.002. Both maps are refitted on all windows for the final selection.
Inspect `plan.metadata["covariance_layers"]` and `plan.metadata["validation_gain"]`
for the per-layer selection mask and absolute score reduction. Refit if the
workload changes.

## Guidance

Install EvenMoE and DeepEP into the serving framework's Python environment. The examples below target the linked integration branches, not stock framework releases. Replace the model path with a compatible MoE checkpoint that fits the available GPU memory.

### SGLang

Use the [SGLang `sglang-moe-lb-waterfill-dev`](https://github.com/xutizhou/sglang-moe-lb-waterfill-dev) fork (its `main` branch) with EvenMoE installed as shown in Quick Start. Server arguments expose L1 placement (`--eplb-algorithm` / `--init-expert-location`) and L2 routing (`--moe-load-balancer-algorithm`) as separate selectors; see [Supported Algorithms](#supported-algorithms-and-integrations) for what SGLang supports.

Start **EPLB + LPLB + Waterfill** on one node with eight GPUs (Waterfill requires a shared-expert model):

```bash
python -m sglang.launch_server \
  --model-path /path/to/moe-checkpoint \
  --tp 8 --dp 8 --ep 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --deepep-mode auto \
  --enable-eplb \
  --eplb-algorithm auto \
  --ep-num-redundant-experts 32 \
  --init-expert-location /path/to/logical_count.pt \
  --moe-load-balancer-algorithm lplb+waterfill
```

Keep the launch flags and change the two selectors to switch algorithms:

| Algorithm | `--eplb-algorithm` | `--moe-load-balancer-algorithm` |
|:---|:---|:---|
| EPLB with SGLang's default replica routing | `auto` | *(omit)* |
| Static EPLB (deterministic replica rule) | `auto` | `static` |
| EPLB + LPLB | `auto` | `lplb` |
| EPLB + Waterfill | `auto` | `waterfill` |
| EPLB + LPLB + Waterfill | `auto` | `lplb+waterfill` |
| UltraEP | `auto` | `ultraep` |
| UltraEP + Waterfill | `auto` | `ultraep+waterfill` |
| METRO on a fixed placement (drop `--enable-eplb`) | *(omit)* | `metro` |

LPLB requires redundant replicas (`--ep-num-redundant-experts > 0`) and a recorded placement passed via `--init-expert-location` (produced once with `--enable-eplb`). [METRO](https://arxiv.org/abs/2512.09277) assigns each decode step's active replicated experts to ranks so every rank reads as few distinct expert weights as possible, and routes prefill and mixed steps with the static replica rule. It has been validated only on a fixed placement: keep `--ep-num-redundant-experts` and `--init-expert-location`, drop `--enable-eplb`, select `metro`, and retain DeepEP. On up to 32 EP ranks, METRO follows the greedy with at most 32 repair moves that shift experts off the busiest rank; a move never raises the busiest rank's count. Waterfill requires a shared-expert model. To run Waterfill without periodic EPLB, drop `--enable-eplb`/`--eplb-algorithm`, select `waterfill`, and retain DeepEP.

#### Waterfill tile mode (decode)

Tile-aware Waterfill balances shared-expert computation by GEMM tile
count during decode. Set `EVENMOE_WATERFILL_TILE_ROWS` to the kernel's
`BLOCK_M` (e.g. `64` for DeepGEMM on SM90). The default `1` keeps
row-level Waterfill.

Supported on single-node SGLang deployments with NVLink P2P,
DeepEP or MegaMoE (decode CUDA graphs), and up to 32 EP ranks.
Requires SM80+ and no overlapping microbatches.
Use `--moe-load-balancer-algorithm waterfill` for tile mode.
Combinations with LPLB, UltraEP or METRO fall back to local row-level Waterfill.

#### MegaMoE on Hopper

Install EvenMoE in the serving environment of the [SGLang SM90 MegaMoE integration](https://github.com/xutizhou/sglang-moe-lb-waterfill-dev/pull/7). Use a DeepGEMM build with SM90 FP8 MegaMoE and a fixed expert placement. This example starts DeepSeek-V3 on one NVLink-connected H20 node.

```bash
SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=1024 \
python -m sglang.launch_server \
  --model-path /path/to/DeepSeek-V3 --trust-remote-code \
  --tp 8 --ep 8 --attn-dp-size 8 --attention-backend flashinfer \
  --moe-a2a-backend megamoe --moe-load-balancer-algorithm metro \
  --ep-num-redundant-experts 32 --init-expert-location /path/to/placement.json \
  --chunked-prefill-size 8192 --max-running-requests 128 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled
```

| Algorithm | Fixed-placement MegaMoE support |
|---|---|
| EPLB (L1) | Reuse a placement planned before serving and load it with `--init-expert-location`. |
| `static`, `dynamic`, `dynamic_random` | Reuse the existing replica routers. |
| `lplb` | Reuse the existing router and its EP logical-count collective. Supply redundant replicas. |
| `waterfill` and supported combinations | Reuse the shared-expert router in local-load mode. The model needs a shared expert. |
| `metro`, `metro+waterfill` | Enabled by this integration. METRO uses redundant replicas in decode and the static rule in prefill and mixed steps. |
| `ultraep`, `ultraep+waterfill` | Enabled with fixed UltraEP quotas. Supply per-rank counts as `logical_count` of shape `[EP, layers, logical experts]` with `logical_count_layout: "rank_layer_expert"` in the initial placement JSON. SGLang plans placement and quotas once at startup. |

Leave `--enable-eplb` unset for this integration. Use `--moe-load-balancer-algorithm` to select a policy. SGLang loads the experts into its native SM90 FP8 layout and passes EvenMoE's physical expert IDs and weights to MegaMoE.

For DeepSeek-V4.1-Flash-1017 text serving, use the fork's pinned `sglang-kernel` and default V4 attention backend. Add `--language-model-only`, supply a V4.1 placement, and set `SGLANG_DSV4_FP4_DEQUANT=1` to convert the checkpoint's FP4 expert weights to FP8 at load time.

### vLLM

Use [vLLM `feat/vllm_mlb`](https://github.com/yunyang1999/vllm/tree/feat/vllm_mlb) with EvenMoE `main`. Install the fork as you would upstream vLLM, then EvenMoE into the same environment:

```bash
git clone https://github.com/ai-dynamo/evenmoe.git
python -m pip install -e ./evenmoe --no-deps
```

Start **EPLB + LPLB** on one node with eight GPUs (TP2 / DP4 / EP8):

```bash
VLLM_EVENMOE_L1_ALGORITHM=deepseek_hierarchical \
VLLM_EVENMOE_L2_ALGORITHM=lplb \
vllm serve /path/to/moe-checkpoint \
  --tensor-parallel-size 2 \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --all2all-backend deepep_high_throughput \
  --enable-eplb \
  --eplb-config '{"policy":"evenmoe","use_async":false,"num_redundant_experts":32}' \
  --max-num-batched-tokens 4096 \
  --enforce-eager \
  --numa-bind
```

Keep the launch flags and change the environment variables to select an algorithm:

| Algorithm | `VLLM_EVENMOE_L1_ALGORITHM` | `VLLM_EVENMOE_L2_ALGORITHM` |
|:---|:---|:---|
| EPLB with vLLM's native uniform replica routing | `deepseek_hierarchical` | Empty (`""`) |
| Static EPLB (deterministic replica rule) | `deepseek_hierarchical` | `static` |
| EPLB + LPLB | `deepseek_hierarchical` | `lplb` |
| EPLB + Waterfill | `deepseek_hierarchical` | `waterfill` |
| EPLB + LPLB + Waterfill | `deepseek_hierarchical` | `lplb+waterfill` |
| UltraEP | `ultraep` | `ultraep` |
| UltraEP + Waterfill | `ultraep` | `ultraep+waterfill` |
| UltraEP placement with static routing | `ultraep` | `static` |
| METRO on a fixed placement | `deepseek_hierarchical` | `metro` |

Waterfill requires a supported shared-expert model and an evenly divisible physical-expert layout; the branch enables shared-expert fusion when Waterfill is selected. LPLB, METRO and UltraEP require redundant experts. METRO acts on decode steps, so decode with `deepep_low_latency`, and set `EVENMOE_FRESH_COUNTS=1` so every layer routes on the current step's expert counts rather than the previous step's. It has been validated only on a fixed placement: load one with `"init_placement_path"` and set a `"step_interval"` that is never reached. Unlike in SGLang, the per-layer count, all-reduce and route before dispatch are not overlapped with the shared-expert GEMM, so METRO pays off only at small decode batches. Keep `use_async` set to `false` and `--enforce-eager`. `--numa-bind` pins each engine to its GPU's CPU socket and is recommended on two-socket nodes. For a periodic re-fit (`"step_interval"` below 1000) also set `"window_size"` to the same value.

Start **UltraEP** on the same topology, refreshing every 8 representative prefill batches:

```bash
VLLM_EVENMOE_L1_ALGORITHM=ultraep \
VLLM_EVENMOE_L2_ALGORITHM=ultraep \
EVENMOE_ULTRAEP_REFRESH_INTERVAL=8 \
vllm serve /path/to/moe-checkpoint \
  --tensor-parallel-size 2 \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --all2all-backend deepep_high_throughput \
  --enable-eplb \
  --eplb-config '{"policy":"evenmoe","use_async":false,"num_redundant_experts":32}' \
  --max-num-batched-tokens 4096 \
  --enforce-eager \
  --numa-bind
```

UltraEP re-solves placement and replica quotas every `EVENMOE_ULTRAEP_REFRESH_INTERVAL` representative prefill batches (default 64), moving only the replica slots that changed. `EVENMOE_ULTRAEP_MOVER` selects the weight transfer: `direct` (default, pairwise send/recv), `symm` (one-sided puts through torch symmetric memory, for an EP group inside one NVLink domain), or `auto`. `EVENMOE_ULTRAEP_LAGGED_APPLY=1` applies each refresh on the layer's next forward, trading one step of staleness for the per-layer device sync; off by default. The kernels compile on first use on Hopper and Blackwell.

## Roadmap

- [x] Extend prefill-phase algorithm support to DeepSeek-V4, GLM, and Qwen models (see [Supported Models](#supported-models)).
- [x] Add decode-phase support with the METRO algorithm.
- [ ] Add more prefill-phase algorithms, including MoonEP.
- [ ] Support MCore training.
- [ ] Integrate with TensorRT-LLM (TRT-LLM).

## Contributing

Bug reports, algorithm ideas, and integration improvements are welcome through [Issues](https://github.com/ai-dynamo/evenmoe/issues) and pull requests.

## Acknowledgments

We thank DeepSeek for [EPLB](https://github.com/deepseek-ai/EPLB) and [LPLB](https://github.com/deepseek-ai/LPLB), RedNote for [UltraEP](https://github.com/Dots-Infra/UltraEP), and the [SGLang](https://github.com/sgl-project/sglang) and [vLLM](https://github.com/vllm-project/vllm) teams for their inference frameworks. We appreciate these teams and their communities for sharing the algorithms, code, and infrastructure that make this work possible.

## License

Licensed under [Apache-2.0](https://github.com/ai-dynamo/evenmoe/blob/main/LICENSE). See [Third-Party Notices](https://github.com/ai-dynamo/evenmoe/blob/main/THIRD_PARTY_NOTICES.md) for components adapted from DeepSeek, SGLang, and UltraEP.

The UltraEP kernels under `src/evenmoe/kernels/ultraep/` are adapted from [UltraEP](https://github.com/Dots-Infra/UltraEP). The upstream code stays under the MIT license in [LICENSE.ultraep](https://github.com/ai-dynamo/evenmoe/blob/main/src/evenmoe/kernels/ultraep/LICENSE.ultraep), and NVIDIA's modifications are under Apache-2.0. Each adapted file carries both notices in its header.

## Notice and Disclaimer

Installation retrieves NVIDIA MathDX through the declared `nvidia-mathdx` pip dependency.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
