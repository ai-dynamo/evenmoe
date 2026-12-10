// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Zero-collective per-step local waterfill L2 physical-replica routing kernels.
//
// Two lightweight kernels run on the active CUDA stream with zero host syncs
// and zero cross-rank collectives:
//   1. count_and_waterfill_solve_kernel: grid-wide shared-memory histogram of
//      logical expert IDs; the last finishing CTA immediately runs register-
//      resident coordinate-descent waterfill over replicated logical experts
//      (closed-form fast path for k=2, ballot/warp-shuffle active-set waterfill
//      for k>2), writes per-expert CDFs, and zeroes the counts scratch buffer
//      in parallel on Warps 1..7 before exit.
//   2. inplace_cdf_remap_kernel: deterministic hash + inverse-CDF in-place
//      remap of logical TopK IDs to canonical per-GPU physical expert IDs
//      (preserving negative/padded sentinel entries unchanged).

#include <evenmoe_jit/tensor.h>
#include <evenmoe_jit/utils.h>
#include <evenmoe_jit/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kMaxLogical = 1024;
constexpr int kMaxRanks = 64;
constexpr int kMaxReplicated = 256;
constexpr int kMaxK = 8;
constexpr int kMaxSlots = 16;

__device__ __forceinline__ void accum_rank8(
    int r, float v,
    float& r0, float& r1, float& r2, float& r3,
    float& r4, float& r5, float& r6, float& r7) {
  switch (r) {
    case 0: r0 += v; break;
    case 1: r1 += v; break;
    case 2: r2 += v; break;
    case 3: r3 += v; break;
    case 4: r4 += v; break;
    case 5: r5 += v; break;
    case 6: r6 += v; break;
    case 7: r7 += v; break;
    default: break;
  }
}

template <typename IndexT>
__global__ void count_and_waterfill_solve_kernel(
    const IndexT* __restrict__ topk_ids,
    int32_t* __restrict__ counts,             // [E + 1] counts[0..E-1] + CTA done flag at counts[E]
    const int32_t* __restrict__ single_rank,  // [E] -1 if replicated else 0..R-1
    const int32_t* __restrict__ rep_e,        // [cap]
    const int32_t* __restrict__ rep_k,        // [cap]
    const int32_t* __restrict__ rep_gpus,     // [cap, kMaxK] unique holding GPUs
    const float* __restrict__ rep_init_share, // [cap, kMaxK] multiplicity share m_j / M
    const int32_t* __restrict__ rep_count,    // [1] live M <= cap
    float* __restrict__ out_cdf,              // [E, kMaxK]
    const int32_t* __restrict__ non_padded_tokens,  // nullptr or [1] device scalar
    int64_t N,
    int64_t top_k,
    int E,
    int R,
    int passes,
    int my_rank,
    float local_bias) {
  __shared__ int32_t shist[kMaxLogical];
  __shared__ int s_is_last;

  for (int i = threadIdx.x; i < E; i += blockDim.x) {
    shist[i] = 0;
  }
  __syncthreads();

  int64_t valid_n = N;
  if (non_padded_tokens != nullptr) {
    const int64_t lim = static_cast<int64_t>(__ldg(non_padded_tokens)) * top_k;
    if (lim < valid_n) valid_n = (lim > 0) ? lim : 0;
  }

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if constexpr (sizeof(IndexT) == 4) {
    if ((reinterpret_cast<uintptr_t>(topk_ids) & 15u) == 0u) {
      const int64_t n4 = valid_n >> 2;
      const int4* __restrict__ vec = reinterpret_cast<const int4*>(topk_ids);
      for (int64_t i = tid; i < n4; i += stride) {
        const int4 v = __ldg(&vec[i]);
        if (v.x >= 0 && v.x < E) atomicAdd(&shist[v.x], 1);
        if (v.y >= 0 && v.y < E) atomicAdd(&shist[v.y], 1);
        if (v.z >= 0 && v.z < E) atomicAdd(&shist[v.z], 1);
        if (v.w >= 0 && v.w < E) atomicAdd(&shist[v.w], 1);
      }
      const int64_t tail = n4 << 2;
      for (int64_t i = tail + tid; i < valid_n; i += stride) {
        const int32_t raw = static_cast<int32_t>(__ldg(&topk_ids[i]));
        if (raw >= 0 && raw < E) atomicAdd(&shist[raw], 1);
      }
    } else {
      for (int64_t i = tid; i < valid_n; i += stride) {
        const IndexT raw = __ldg(&topk_ids[i]);
        if (raw >= 0 && raw < E) atomicAdd(&shist[static_cast<int>(raw)], 1);
      }
    }
  } else {
    for (int64_t i = tid; i < valid_n; i += stride) {
      const IndexT raw = __ldg(&topk_ids[i]);
      if (raw >= 0 && raw < E) atomicAdd(&shist[static_cast<int>(raw)], 1);
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < E; i += blockDim.x) {
    const int32_t v = shist[i];
    if (v > 0) {
      atomicAdd(&counts[i], v);
    }
  }
  __threadfence();
  __syncthreads();

  if (threadIdx.x == 0) {
    const int32_t finished = atomicAdd(&counts[E], 1) + 1;
    s_is_last = (finished == static_cast<int32_t>(gridDim.x)) ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last CTA runs the waterfill solve while Counts[0..E-1] is hot in L2.
  __shared__ float s_rank[kMaxRanks];
  __shared__ float s_warp_rank[8][8];
  __shared__ float s_cnt[kMaxReplicated];
  __shared__ int32_t s_re[kMaxReplicated];
  __shared__ int32_t s_rk[kMaxReplicated];
  __shared__ int32_t s_rg[kMaxReplicated * kMaxK];
  __shared__ float s_al[kMaxReplicated * kMaxK];

  const int M = rep_count[0];
  constexpr uint32_t kFullMask = 0xFFFFFFFFu;

  if (R <= 8) {
    // Pure register-resident accumulation for EP <= 8 (zero local spill, zero smem atomics).
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
      const int r = __ldg(&single_rank[e]);
      if (r >= 0 && r < R) {
        const int32_t c = __ldcg(&counts[e]);
        if (c > 0) accum_rank8(r, static_cast<float>(c), r0, r1, r2, r3, r4, r5, r6, r7);
      }
    }
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
      const int e = __ldg(&rep_e[i]);
      const int k = __ldg(&rep_k[i]);
      const float c = static_cast<float>(__ldcg(&counts[e]));
      s_re[i] = e;
      s_rk[i] = k;
      s_cnt[i] = c;
      for (int j = 0; j < k; ++j) {
        const int g = __ldg(&rep_gpus[i * kMaxK + j]);
        const float u = c * __ldg(&rep_init_share[i * kMaxK + j]);
        s_rg[i * kMaxK + j] = g;
        s_al[i * kMaxK + j] = u;
        if (u > 0.0f && g >= 0 && g < R) {
          accum_rank8(g, u, r0, r1, r2, r3, r4, r5, r6, r7);
        }
      }
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    float vals[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float v = vals[r];
      v += __shfl_xor_sync(kFullMask, v, 16);
      v += __shfl_xor_sync(kFullMask, v, 8);
      v += __shfl_xor_sync(kFullMask, v, 4);
      v += __shfl_xor_sync(kFullMask, v, 2);
      v += __shfl_xor_sync(kFullMask, v, 1);
      if (lane_id == 0) s_warp_rank[warp_id][r] = v;
    }
    __syncthreads();
    if (threadIdx.x < R) {
      float acc = 0.0f;
      for (int w = 0; w < num_warps; ++w) acc += s_warp_rank[w][threadIdx.x];
      s_rank[threadIdx.x] = acc;
    }
    __syncthreads();
  } else {
    if (threadIdx.x < R) {
      s_rank[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int e = threadIdx.x; e < E; e += blockDim.x) {
      const int r = __ldg(&single_rank[e]);
      const int32_t c = __ldcg(&counts[e]);
      if (r >= 0 && r < R && c > 0) {
        atomicAdd(&s_rank[r], static_cast<float>(c));
      }
    }

    for (int i = threadIdx.x; i < M; i += blockDim.x) {
      const int e = __ldg(&rep_e[i]);
      const int k = __ldg(&rep_k[i]);
      const float c = static_cast<float>(__ldcg(&counts[e]));
      s_re[i] = e;
      s_rk[i] = k;
      s_cnt[i] = c;
      for (int j = 0; j < k; ++j) {
        const int g = __ldg(&rep_gpus[i * kMaxK + j]);
        const float u = c * __ldg(&rep_init_share[i * kMaxK + j]);
        s_rg[i * kMaxK + j] = g;
        s_al[i * kMaxK + j] = u;
        if (u > 0.0f && g >= 0 && g < R) {
          atomicAdd(&s_rank[g], u);
        }
      }
    }
    __syncthreads();
  }

  if (M <= 0) {
    for (int e = threadIdx.x; e <= E; e += blockDim.x) {
      __stcg(&counts[e], 0);
    }
    return;
  }

  if (R <= 32) {
    // Overlap global counts + done-flag zeroing on Warps 1..7 with Warp-0 solve.
    if (threadIdx.x >= 32) {
      for (int e = threadIdx.x - 32; e <= E; e += (blockDim.x - 32)) {
        __stcg(&counts[e], 0);
      }
      return;
    }
    const int lane = threadIdx.x;
    float my_load = (lane < R) ? s_rank[lane] : 0.0f;

    if (local_bias != 0.0f && my_rank >= 0 && my_rank < R) {
      float tot_load = my_load;
      tot_load += __shfl_xor_sync(kFullMask, tot_load, 16);
      tot_load += __shfl_xor_sync(kFullMask, tot_load, 8);
      tot_load += __shfl_xor_sync(kFullMask, tot_load, 4);
      tot_load += __shfl_xor_sync(kFullMask, tot_load, 2);
      tot_load += __shfl_xor_sync(kFullMask, tot_load, 1);
      if (lane == my_rank) {
        my_load -= local_bias * __fdividef(tot_load, static_cast<float>(R));
      }
    }

    for (int p = 0; p < passes; ++p) {
      const bool last = (p == passes - 1);
      for (int i = 0; i < M; ++i) {
        const int k = s_rk[i];
        const float c = s_cnt[i];
        const int base_idx = i * kMaxK;
        if (c <= 1e-6f) {
          if (last && lane < k) {
            const int e = s_re[i];
            out_cdf[e * kMaxK + lane] =
                (lane == k - 1) ? 1.0f : __fdividef(static_cast<float>(lane + 1), static_cast<float>(k));
          }
          continue;
        }
        if (k == 2) {
          const int g0 = s_rg[base_idx];
          const int g1 = s_rg[base_idx + 1];
          const float b0 = __shfl_sync(kFullMask, my_load, g0) - s_al[base_idx];
          const float b1 = __shfl_sync(kFullMask, my_load, g1) - s_al[base_idx + 1];
          const float a0 = fminf(fmaxf(0.5f * (b1 - b0 + c), 0.0f), c);
          const float a1 = c - a0;
          if (lane == 0) {
            if (!last) {
              s_al[base_idx] = a0;
              s_al[base_idx + 1] = a1;
            } else {
              const int e = s_re[i];
              out_cdf[e * kMaxK] = __fdividef(a0, c);
              out_cdf[e * kMaxK + 1] = 1.0f;
            }
          }
          if (lane == g0) my_load = b0 + a0;
          if (lane == g1) my_load = b1 + a1;
        } else if (k > 2) {
          const int g = (lane < k) ? s_rg[base_idx + lane] : 0;
          const float cur_g = __shfl_sync(kFullMask, my_load, g);
          const float b = (lane < k) ? (cur_g - s_al[base_idx + lane]) : 0.0f;

          // Butterfly sum across lanes 0..7 (k <= kMaxK = 8), then broadcast lane 0
          // to ALL 32 lanes so every warp-level loop condition is strictly warp-uniform.
          float sum_cur = b;
          sum_cur += __shfl_xor_sync(kFullMask, sum_cur, 4);
          sum_cur += __shfl_xor_sync(kFullMask, sum_cur, 2);
          sum_cur += __shfl_xor_sync(kFullMask, sum_cur, 1);
          sum_cur = __shfl_sync(kFullMask, sum_cur, 0);

          float lam = __fdividef(sum_cur + c, static_cast<float>(k));
          const uint32_t full_k_mask = (1u << k) - 1u;
          int prev_na = -1;
          for (int it = 0; it < k; ++it) {
            const bool active = (lane < k) && (b < lam);
            const uint32_t act_mask = __ballot_sync(kFullMask, active);
            if (it == 0 && act_mask == full_k_mask) break;
            const int na = __popc(act_mask);
            if (na == 0 || na == prev_na) break;
            prev_na = na;
            float sa = active ? b : 0.0f;
            sa += __shfl_xor_sync(kFullMask, sa, 4);
            sa += __shfl_xor_sync(kFullMask, sa, 2);
            sa += __shfl_xor_sync(kFullMask, sa, 1);
            sa = __shfl_sync(kFullMask, sa, 0);
            const float nl = __fdividef(sa + c, static_cast<float>(na));
            if (fabsf(nl - lam) < 1e-5f) {
              lam = nl;
              break;
            }
            lam = nl;
          }

          const float d = (lane < k) ? fmaxf(lam - b, 0.0f) : 0.0f;
          float sum_al = d;
          sum_al += __shfl_xor_sync(kFullMask, sum_al, 4);
          sum_al += __shfl_xor_sync(kFullMask, sum_al, 2);
          sum_al += __shfl_xor_sync(kFullMask, sum_al, 1);
          sum_al = __shfl_sync(kFullMask, sum_al, 0);

          float a = 0.0f;
          float prob = 0.0f;
          if (sum_al > 1e-6f) {
            const float inv_s = __fdividef(1.0f, sum_al);
            prob = d * inv_s;
            a = prob * c;
          } else {
            prob = __fdividef(1.0f, static_cast<float>(k));
            a = c * prob;
          }

          if (lane < R) {
            s_rank[lane] = my_load;
          }
          __syncwarp(kFullMask);
          if (lane < k) {
            if (!last) s_al[base_idx + lane] = a;
            s_rank[g] = b + a;
          }
          __syncwarp(kFullMask);
          if (lane < R) {
            my_load = s_rank[lane];
          }

          if (last) {
            float pfx = (lane < k) ? prob : 0.0f;
            float t = __shfl_up_sync(kFullMask, pfx, 1);
            if (lane >= 1) pfx += t;
            t = __shfl_up_sync(kFullMask, pfx, 2);
            if (lane >= 2) pfx += t;
            t = __shfl_up_sync(kFullMask, pfx, 4);
            if (lane >= 4) pfx += t;
            if (lane < k) {
              const int e = s_re[i];
              out_cdf[e * kMaxK + lane] = (lane == k - 1) ? 1.0f : pfx;
            }
          }
        }
      }
    }
    return;
  }

  for (int e = threadIdx.x; e <= E; e += blockDim.x) {
    __stcg(&counts[e], 0);
  }

  if (threadIdx.x == 0) {
    if (local_bias != 0.0f && my_rank >= 0 && my_rank < R) {
      float tot_load = 0.0f;
      for (int r = 0; r < R; ++r) tot_load += s_rank[r];
      s_rank[my_rank] -= local_bias * (tot_load / static_cast<float>(R));
    }
    for (int p = 0; p < passes; ++p) {
      const bool last = (p == passes - 1);
      for (int i = 0; i < M; ++i) {
        const int k = s_rk[i];
        const float c = s_cnt[i];
        const int base_idx = i * kMaxK;
        if (k == 2) {
          const int g0 = s_rg[base_idx];
          const int g1 = s_rg[base_idx + 1];
          const float b0 = s_rank[g0] - s_al[base_idx];
          const float b1 = s_rank[g1] - s_al[base_idx + 1];
          const float a0 = fminf(fmaxf(0.5f * (b1 - b0 + c), 0.0f), c);
          const float a1 = c - a0;
          s_al[base_idx] = a0;
          s_al[base_idx + 1] = a1;
          s_rank[g0] = b0 + a0;
          s_rank[g1] = b1 + a1;
          if (last) {
            const int e = s_re[i];
            out_cdf[e * kMaxK] = (c > 1e-6f) ? (a0 / c) : 0.5f;
            out_cdf[e * kMaxK + 1] = 1.0f;
          }
        } else if (k > 2) {
          float sum_cur = 0.0f;
          for (int j = 0; j < k; ++j) {
            const int g = s_rg[base_idx + j];
            const float b = s_rank[g] - s_al[base_idx + j];
            s_rank[g] = b;
            s_al[base_idx + j] = b;
            sum_cur += b;
          }
          float lam = (sum_cur + c) / static_cast<float>(k);
          for (int it = 0; it < k; ++it) {
            float sa = 0.0f;
            int na = 0;
            for (int j = 0; j < k; ++j) {
              const float b = s_al[base_idx + j];
              if (b < lam) {
                sa += b;
                na += 1;
              }
            }
            if (na == 0) break;
            const float nl = (sa + c) / static_cast<float>(na);
            if (fabsf(nl - lam) < 1e-5f) {
              lam = nl;
              break;
            }
            lam = nl;
          }
          float sum_al = 0.0f;
          for (int j = 0; j < k; ++j) {
            const float d = lam - s_al[base_idx + j];
            if (d > 0.0f) sum_al += d;
          }
          const int e = s_re[i];
          if (sum_al > 1e-6f) {
            const float inv_s = 1.0f / sum_al;
            const float scale = c * inv_s;
            float acc = 0.0f;
            for (int j = 0; j < k; ++j) {
              const int g = s_rg[base_idx + j];
              const float b = s_al[base_idx + j];
              const float d = fmaxf(lam - b, 0.0f);
              const float a = d * scale;
              s_al[base_idx + j] = a;
              s_rank[g] = b + a;
              if (last) {
                acc += d * inv_s;
                out_cdf[e * kMaxK + j] = (j == k - 1) ? 1.0f : acc;
              }
            }
          } else {
            const float u = c / static_cast<float>(k);
            const float inv_k = 1.0f / static_cast<float>(k);
            for (int j = 0; j < k; ++j) {
              const int g = s_rg[base_idx + j];
              const float b = s_al[base_idx + j];
              s_al[base_idx + j] = u;
              s_rank[g] = b + u;
              if (last) {
                out_cdf[e * kMaxK + j] =
                    (j == k - 1) ? 1.0f : static_cast<float>(j + 1) * inv_k;
              }
            }
          }
        }
      }
    }
  }
}

__device__ __forceinline__ int32_t remap_uniform_one(
    int32_t raw,
    uint32_t pos,
    const int32_t* __restrict__ all_cands,
    const int32_t* __restrict__ total_slots,
    int E,
    uint32_t rank_seed) {
  if (raw < 0 || raw >= E) return raw;
  const int32_t tot = __ldg(&total_slots[raw]);
  int32_t slot = 0;
  if (tot > 1) {
    uint32_t h = (pos ^ rank_seed) * 2654435761u;
    h = (h ^ (h >> 16)) * 2246822519u;
    slot = static_cast<int32_t>((static_cast<uint64_t>(h) * static_cast<uint32_t>(tot)) >> 32);
  }
  return __ldg(&all_cands[raw * kMaxSlots + slot]);
}

template <typename IndexT>
__global__ void inplace_uniform_remap_kernel(
    IndexT* __restrict__ topk_ids,
    const int32_t* __restrict__ all_cands,    // [E, kMaxSlots]
    const int32_t* __restrict__ total_slots,  // [E]
    const int32_t* __restrict__ non_padded_tokens,
    int64_t N,
    int64_t top_k,
    int E,
    uint32_t rank_seed) {
  int64_t valid_n = N;
  if (non_padded_tokens != nullptr) {
    const int64_t lim = static_cast<int64_t>(__ldg(non_padded_tokens)) * top_k;
    if (lim < valid_n) valid_n = (lim > 0) ? lim : 0;
  }
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if constexpr (sizeof(IndexT) == 4) {
    if ((reinterpret_cast<uintptr_t>(topk_ids) & 15u) == 0u) {
      const int64_t n4 = N >> 2;
      int4* __restrict__ vec = reinterpret_cast<int4*>(topk_ids);
      for (int64_t i = tid; i < n4; i += stride) {
        const int64_t base64 = i << 2;
        if (base64 + 4 <= valid_n) {
          int4 v = vec[i];
          const uint32_t base = static_cast<uint32_t>(base64);
          v.x = remap_uniform_one(v.x, base + 0u, all_cands, total_slots, E, rank_seed);
          v.y = remap_uniform_one(v.y, base + 1u, all_cands, total_slots, E, rank_seed);
          v.z = remap_uniform_one(v.z, base + 2u, all_cands, total_slots, E, rank_seed);
          v.w = remap_uniform_one(v.w, base + 3u, all_cands, total_slots, E, rank_seed);
          vec[i] = v;
        } else if (base64 >= valid_n) {
          vec[i] = make_int4(-1, -1, -1, -1);
        } else {
          int4 v = vec[i];
          const uint32_t base = static_cast<uint32_t>(base64);
          v.x = (base64 + 0 < valid_n) ? remap_uniform_one(v.x, base + 0u, all_cands, total_slots, E, rank_seed) : -1;
          v.y = (base64 + 1 < valid_n) ? remap_uniform_one(v.y, base + 1u, all_cands, total_slots, E, rank_seed) : -1;
          v.z = (base64 + 2 < valid_n) ? remap_uniform_one(v.z, base + 2u, all_cands, total_slots, E, rank_seed) : -1;
          v.w = (base64 + 3 < valid_n) ? remap_uniform_one(v.w, base + 3u, all_cands, total_slots, E, rank_seed) : -1;
          vec[i] = v;
        }
      }
      const int64_t tail = n4 << 2;
      for (int64_t i = tail + tid; i < N; i += stride) {
        topk_ids[i] = (i < valid_n)
            ? static_cast<IndexT>(remap_uniform_one(
                  static_cast<int32_t>(topk_ids[i]), static_cast<uint32_t>(i),
                  all_cands, total_slots, E, rank_seed))
            : static_cast<IndexT>(-1);
      }
      return;
    }
  }
  for (int64_t i = tid; i < N; i += stride) {
    if (i >= valid_n) {
      topk_ids[i] = static_cast<IndexT>(-1);
      continue;
    }
    const IndexT raw = topk_ids[i];
    if (raw < 0 || raw >= E) continue;
    topk_ids[i] = static_cast<IndexT>(remap_uniform_one(
        static_cast<int32_t>(raw), static_cast<uint32_t>(i),
        all_cands, total_slots, E, rank_seed));
  }
}

__device__ __forceinline__ int32_t remap_cdf_one(
    int32_t raw,
    uint32_t pos,
    const int32_t* __restrict__ cands,
    const int32_t* __restrict__ num_valid,
    const float* __restrict__ cdf,
    int E,
    uint32_t rank_seed) {
  if (raw < 0 || raw >= E) return raw;
  const int32_t nv = __ldg(&num_valid[raw]);
  int32_t pick = 0;
  if (nv > 1) {
    uint32_t h = (pos ^ rank_seed) * 2654435761u;
    h = (h ^ (h >> 16)) * 2246822519u;
    const float u = static_cast<float>(h & 0xFFFFFFu) * (1.0f / 16777216.0f);
    if (nv == 2) {
      pick = (u >= __ldg(&cdf[raw * kMaxK])) ? 1 : 0;
    } else {
      const float* row = cdf + raw * kMaxK;
#pragma unroll
      for (int j = 0; j < kMaxK - 1; ++j) {
        if (j + 1 < nv && u >= __ldg(&row[j])) pick = j + 1;
      }
    }
  }
  return __ldg(&cands[raw * kMaxK + pick]);
}

template <typename IndexT>
__global__ void inplace_lut_remap_kernel(
    IndexT* __restrict__ topk_ids,
    const int32_t* __restrict__ lut,  // [E] contiguous 1-to-1 physical slot LUT
    const int32_t* __restrict__ non_padded_tokens,
    int64_t N,
    int64_t top_k,
    int E) {
  int64_t valid_n = N;
  if (non_padded_tokens != nullptr) {
    const int64_t lim = static_cast<int64_t>(__ldg(non_padded_tokens)) * top_k;
    if (lim < valid_n) valid_n = (lim > 0) ? lim : 0;
  }
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if constexpr (sizeof(IndexT) == 4) {
    if ((reinterpret_cast<uintptr_t>(topk_ids) & 15u) == 0u) {
      const int64_t n4 = N >> 2;
      int4* __restrict__ vec = reinterpret_cast<int4*>(topk_ids);
      for (int64_t i = tid; i < n4; i += stride) {
        const int64_t base64 = i << 2;
        if (base64 + 4 <= valid_n) {
          int4 v = vec[i];
          if (v.x >= 0 && v.x < E) v.x = __ldg(&lut[v.x]);
          if (v.y >= 0 && v.y < E) v.y = __ldg(&lut[v.y]);
          if (v.z >= 0 && v.z < E) v.z = __ldg(&lut[v.z]);
          if (v.w >= 0 && v.w < E) v.w = __ldg(&lut[v.w]);
          vec[i] = v;
        } else if (base64 >= valid_n) {
          vec[i] = make_int4(-1, -1, -1, -1);
        } else {
          int4 v = vec[i];
          v.x = (base64 + 0 < valid_n) ? ((v.x >= 0 && v.x < E) ? __ldg(&lut[v.x]) : v.x) : -1;
          v.y = (base64 + 1 < valid_n) ? ((v.y >= 0 && v.y < E) ? __ldg(&lut[v.y]) : v.y) : -1;
          v.z = (base64 + 2 < valid_n) ? ((v.z >= 0 && v.z < E) ? __ldg(&lut[v.z]) : v.z) : -1;
          v.w = (base64 + 3 < valid_n) ? ((v.w >= 0 && v.w < E) ? __ldg(&lut[v.w]) : v.w) : -1;
          vec[i] = v;
        }
      }
      const int64_t tail = n4 << 2;
      for (int64_t i = tail + tid; i < N; i += stride) {
        if (i >= valid_n) {
          topk_ids[i] = static_cast<IndexT>(-1);
        } else {
          const int32_t raw = static_cast<int32_t>(topk_ids[i]);
          if (raw >= 0 && raw < E) topk_ids[i] = static_cast<IndexT>(__ldg(&lut[raw]));
        }
      }
      return;
    }
  }
  for (int64_t i = tid; i < N; i += stride) {
    if (i >= valid_n) {
      topk_ids[i] = static_cast<IndexT>(-1);
      continue;
    }
    const IndexT raw = topk_ids[i];
    if (raw >= 0 && raw < E) topk_ids[i] = static_cast<IndexT>(__ldg(&lut[static_cast<int32_t>(raw)]));
  }
}

template <typename IndexT>
__global__ void inplace_cdf_remap_kernel(
    IndexT* __restrict__ topk_ids,
    const int32_t* __restrict__ cands,     // [E, kMaxK] canonical slot per unique GPU
    const int32_t* __restrict__ num_valid, // [E]
    const float* __restrict__ cdf,         // [E, kMaxK]
    const int32_t* __restrict__ lut,       // [E] contiguous 1-to-1 LUT (optional fast path)
    const int32_t* __restrict__ all_single_flag, // [1] device flag: !=0 selects LUT fast path
    const int32_t* __restrict__ non_padded_tokens,
    int64_t N,
    int64_t top_k,
    int E,
    uint32_t rank_seed) {
  int64_t valid_n = N;
  if (non_padded_tokens != nullptr) {
    const int64_t lim = static_cast<int64_t>(__ldg(non_padded_tokens)) * top_k;
    if (lim < valid_n) valid_n = (lim > 0) ? lim : 0;
  }
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if (lut != nullptr && all_single_flag != nullptr && __ldg(all_single_flag) != 0) {
    // Capture-stable 1-to-1 LUT fast path (1.5 KB L1-resident table, 1 load/elem).
    // If a live L1 commit updates all_single_flag to 0 in-place, captured CUDA graphs
    // seamlessly fall through to the general multi-rank CDF path below on replay.
    if constexpr (sizeof(IndexT) == 4) {
      if ((reinterpret_cast<uintptr_t>(topk_ids) & 15u) == 0u) {
        const int64_t n4 = N >> 2;
        int4* __restrict__ vec = reinterpret_cast<int4*>(topk_ids);
        for (int64_t i = tid; i < n4; i += stride) {
          const int64_t base64 = i << 2;
          if (base64 + 4 <= valid_n) {
            int4 v = vec[i];
            if (v.x >= 0 && v.x < E) v.x = __ldg(&lut[v.x]);
            if (v.y >= 0 && v.y < E) v.y = __ldg(&lut[v.y]);
            if (v.z >= 0 && v.z < E) v.z = __ldg(&lut[v.z]);
            if (v.w >= 0 && v.w < E) v.w = __ldg(&lut[v.w]);
            vec[i] = v;
          } else if (base64 >= valid_n) {
            vec[i] = make_int4(-1, -1, -1, -1);
          } else {
            int4 v = vec[i];
            v.x = (base64 + 0 < valid_n) ? ((v.x >= 0 && v.x < E) ? __ldg(&lut[v.x]) : v.x) : -1;
            v.y = (base64 + 1 < valid_n) ? ((v.y >= 0 && v.y < E) ? __ldg(&lut[v.y]) : v.y) : -1;
            v.z = (base64 + 2 < valid_n) ? ((v.z >= 0 && v.z < E) ? __ldg(&lut[v.z]) : v.z) : -1;
            v.w = (base64 + 3 < valid_n) ? ((v.w >= 0 && v.w < E) ? __ldg(&lut[v.w]) : v.w) : -1;
            vec[i] = v;
          }
        }
        const int64_t tail = n4 << 2;
        for (int64_t i = tail + tid; i < N; i += stride) {
          if (i >= valid_n) {
            topk_ids[i] = static_cast<IndexT>(-1);
          } else {
            const int32_t raw = static_cast<int32_t>(topk_ids[i]);
            if (raw >= 0 && raw < E) topk_ids[i] = static_cast<IndexT>(__ldg(&lut[raw]));
          }
        }
        return;
      }
    }
    for (int64_t i = tid; i < N; i += stride) {
      if (i >= valid_n) {
        topk_ids[i] = static_cast<IndexT>(-1);
        continue;
      }
      const IndexT raw = topk_ids[i];
      if (raw >= 0 && raw < E) topk_ids[i] = static_cast<IndexT>(__ldg(&lut[static_cast<int32_t>(raw)]));
    }
    return;
  }
  if constexpr (sizeof(IndexT) == 4) {
    if ((reinterpret_cast<uintptr_t>(topk_ids) & 15u) == 0u) {
      const int64_t n4 = N >> 2;
      int4* __restrict__ vec = reinterpret_cast<int4*>(topk_ids);
      for (int64_t i = tid; i < n4; i += stride) {
        const int64_t base64 = i << 2;
        if (base64 + 4 <= valid_n) {
          int4 v = vec[i];
          const uint32_t base = static_cast<uint32_t>(base64);
          v.x = remap_cdf_one(v.x, base + 0u, cands, num_valid, cdf, E, rank_seed);
          v.y = remap_cdf_one(v.y, base + 1u, cands, num_valid, cdf, E, rank_seed);
          v.z = remap_cdf_one(v.z, base + 2u, cands, num_valid, cdf, E, rank_seed);
          v.w = remap_cdf_one(v.w, base + 3u, cands, num_valid, cdf, E, rank_seed);
          vec[i] = v;
        } else if (base64 >= valid_n) {
          vec[i] = make_int4(-1, -1, -1, -1);
        } else {
          int4 v = vec[i];
          const uint32_t base = static_cast<uint32_t>(base64);
          v.x = (base64 + 0 < valid_n) ? remap_cdf_one(v.x, base + 0u, cands, num_valid, cdf, E, rank_seed) : -1;
          v.y = (base64 + 1 < valid_n) ? remap_cdf_one(v.y, base + 1u, cands, num_valid, cdf, E, rank_seed) : -1;
          v.z = (base64 + 2 < valid_n) ? remap_cdf_one(v.z, base + 2u, cands, num_valid, cdf, E, rank_seed) : -1;
          v.w = (base64 + 3 < valid_n) ? remap_cdf_one(v.w, base + 3u, cands, num_valid, cdf, E, rank_seed) : -1;
          vec[i] = v;
        }
      }
      const int64_t tail = n4 << 2;
      for (int64_t i = tail + tid; i < N; i += stride) {
        topk_ids[i] = (i < valid_n)
            ? static_cast<IndexT>(remap_cdf_one(
                  static_cast<int32_t>(topk_ids[i]), static_cast<uint32_t>(i),
                  cands, num_valid, cdf, E, rank_seed))
            : static_cast<IndexT>(-1);
      }
      return;
    }
  }
  for (int64_t i = tid; i < N; i += stride) {
    if (i >= valid_n) {
      topk_ids[i] = static_cast<IndexT>(-1);
      continue;
    }
    const IndexT raw = topk_ids[i];
    if (raw < 0 || raw >= E) continue;
    topk_ids[i] = static_cast<IndexT>(remap_cdf_one(
        static_cast<int32_t>(raw), static_cast<uint32_t>(i),
        cands, num_valid, cdf, E, rank_seed));
  }
}

template <typename IndexT>
void local_waterfill_lut_remap_inplace_impl(
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView lut,
    tvm::ffi::TensorView non_padded_tokens,
    int64_t top_k) {
  using namespace host;

  SymbolicSize N{"num_topk_entries"};
  SymbolicSize E{"num_logical"};
  SymbolicSize NP{"non_padded_len"};
  SymbolicDevice device_;

  TensorMatcher({N}).template with_dtype<IndexT>().template with_device<kDLCUDA>(device_).verify(topk_ids);
  TensorMatcher({E}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(lut);
  TensorMatcher({NP}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(non_padded_tokens);

  const int64_t e64 = E.unwrap();
  const int64_t np64 = NP.unwrap();
  RuntimeCheck(e64 > 0 && e64 <= kMaxLogical, "num_logical out of bounds: ", e64);
  RuntimeCheck(np64 <= 1, "non_padded_tokens must have 0 or 1 element, got ", np64);
  RuntimeCheck(top_k >= 1, "top_k must be >= 1, got ", top_k);

  const int64_t n = N.unwrap();
  if (n <= 0) return;
  const int e = static_cast<int>(e64);
  const DLDevice device = device_.unwrap();
  const int32_t* np_ptr = (np64 == 1)
      ? static_cast<const int32_t*>(non_padded_tokens.data_ptr())
      : nullptr;

  const int64_t vec_elems = (sizeof(IndexT) == 4) ? ((n + 3) >> 2) : n;
  const int remap_blocks = static_cast<int>(std::min<int64_t>((vec_elems + 127) / 128, 148));
  LaunchKernel(remap_blocks, 128, device)(
      inplace_lut_remap_kernel<IndexT>,
      static_cast<IndexT*>(topk_ids.data_ptr()),
      static_cast<const int32_t*>(lut.data_ptr()),
      np_ptr,
      n,
      top_k,
      e);
}

template <typename IndexT>
void local_waterfill_route_inplace_impl(
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView single_rank,
    tvm::ffi::TensorView rep_e,
    tvm::ffi::TensorView rep_k,
    tvm::ffi::TensorView rep_gpus,
    tvm::ffi::TensorView rep_init_share,
    tvm::ffi::TensorView rep_count,
    tvm::ffi::TensorView cands,
    tvm::ffi::TensorView all_cands,
    tvm::ffi::TensorView total_slots,
    tvm::ffi::TensorView num_valid,
    tvm::ffi::TensorView out_cdf,
    tvm::ffi::TensorView rank_lut,
    tvm::ffi::TensorView all_single_flag,
    tvm::ffi::TensorView non_padded_tokens,
    int64_t top_k,
    int64_t num_ranks,
    int64_t passes,
    int64_t rank_seed,
    int64_t my_rank,
    double local_bias) {
  using namespace host;

  SymbolicSize N{"num_topk_entries"};
  SymbolicSize E{"num_logical"};
  SymbolicSize EP1{"num_logical_plus_one"};
  SymbolicSize CAP{"rep_capacity"};
  SymbolicSize NP{"non_padded_len"};
  SymbolicDevice device_;

  TensorMatcher({N}).template with_dtype<IndexT>().template with_device<kDLCUDA>(device_).verify(topk_ids);
  TensorMatcher({EP1}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(counts);
  TensorMatcher({E}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(single_rank).verify(total_slots).verify(num_valid).verify(rank_lut);
  TensorMatcher({CAP}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(rep_e).verify(rep_k);
  TensorMatcher({CAP, kMaxK}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(rep_gpus);
  TensorMatcher({CAP, kMaxK}).with_dtype<float>().with_device<kDLCUDA>(device_).verify(rep_init_share);
  TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(rep_count).verify(all_single_flag);
  TensorMatcher({E, kMaxK}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(cands);
  TensorMatcher({E, kMaxSlots}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(all_cands);
  TensorMatcher({E, kMaxK}).with_dtype<float>().with_device<kDLCUDA>(device_).verify(out_cdf);
  TensorMatcher({NP}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(non_padded_tokens);

  const int64_t e64 = E.unwrap();
  const int64_t ep1 = EP1.unwrap();
  const int64_t cap64 = CAP.unwrap();
  const int64_t np64 = NP.unwrap();
  RuntimeCheck(e64 > 0 && e64 <= kMaxLogical, "num_logical out of bounds: ", e64);
  RuntimeCheck(
      ep1 == e64 + 1,
      "counts buffer must have E + 1 elements: got ", ep1, " expected ", e64 + 1);
  RuntimeCheck(
      cap64 > 0 && cap64 <= kMaxReplicated,
      "rep_capacity out of bounds: ", cap64);
  RuntimeCheck(
      num_ranks > 0 && num_ranks <= kMaxRanks,
      "num_ranks out of bounds: ", num_ranks);
  RuntimeCheck(np64 <= 1, "non_padded_tokens must have 0 or 1 element, got ", np64);
  RuntimeCheck(top_k >= 1, "top_k must be >= 1, got ", top_k);

  const int64_t n = N.unwrap();
  if (n <= 0) return;
  const int e = static_cast<int>(e64);
  const DLDevice device = device_.unwrap();
  const int32_t* np_ptr = (np64 == 1)
      ? static_cast<const int32_t*>(non_padded_tokens.data_ptr())
      : nullptr;

  const int64_t vec_elems = (sizeof(IndexT) == 4) ? ((n + 3) >> 2) : n;
  const int remap_blocks = static_cast<int>(std::min<int64_t>((vec_elems + 127) / 128, 148));
  if (passes <= -2) {
    LaunchKernel(remap_blocks, 128, device)(
        inplace_lut_remap_kernel<IndexT>,
        static_cast<IndexT*>(topk_ids.data_ptr()),
        static_cast<const int32_t*>(single_rank.data_ptr()),
        np_ptr,
        n,
        top_k,
        e);
    return;
  }
  if (passes < 0) {
    LaunchKernel(remap_blocks, 128, device)(
        inplace_cdf_remap_kernel<IndexT>,
        static_cast<IndexT*>(topk_ids.data_ptr()),
        static_cast<const int32_t*>(cands.data_ptr()),
        static_cast<const int32_t*>(num_valid.data_ptr()),
        static_cast<const float*>(out_cdf.data_ptr()),
        static_cast<const int32_t*>(rank_lut.data_ptr()),
        static_cast<const int32_t*>(all_single_flag.data_ptr()),
        np_ptr,
        n,
        top_k,
        e,
        static_cast<uint32_t>(rank_seed));
    return;
  }
  if (passes == 0) {
    LaunchKernel(remap_blocks, 128, device)(
        inplace_uniform_remap_kernel<IndexT>,
        static_cast<IndexT*>(topk_ids.data_ptr()),
        static_cast<const int32_t*>(all_cands.data_ptr()),
        static_cast<const int32_t*>(total_slots.data_ptr()),
        np_ptr,
        n,
        top_k,
        e,
        static_cast<uint32_t>(rank_seed));
    return;
  }

  const int count_blocks = static_cast<int>(std::min<int64_t>((vec_elems + 255) / 256, 64));
  LaunchKernel(count_blocks, 256, device)(
      count_and_waterfill_solve_kernel<IndexT>,
      static_cast<const IndexT*>(topk_ids.data_ptr()),
      static_cast<int32_t*>(counts.data_ptr()),
      static_cast<const int32_t*>(single_rank.data_ptr()),
      static_cast<const int32_t*>(rep_e.data_ptr()),
      static_cast<const int32_t*>(rep_k.data_ptr()),
      static_cast<const int32_t*>(rep_gpus.data_ptr()),
      static_cast<const float*>(rep_init_share.data_ptr()),
      static_cast<const int32_t*>(rep_count.data_ptr()),
      static_cast<float*>(out_cdf.data_ptr()),
      np_ptr,
      n,
      top_k,
      e,
      static_cast<int>(num_ranks),
      static_cast<int>(passes),
      static_cast<int>(my_rank),
      static_cast<float>(local_bias));

  LaunchKernel(remap_blocks, 128, device)(
      inplace_cdf_remap_kernel<IndexT>,
      static_cast<IndexT*>(topk_ids.data_ptr()),
      static_cast<const int32_t*>(cands.data_ptr()),
      static_cast<const int32_t*>(num_valid.data_ptr()),
      static_cast<const float*>(out_cdf.data_ptr()),
      static_cast<const int32_t*>(nullptr),
      static_cast<const int32_t*>(nullptr),
      np_ptr,
      n,
      top_k,
      e,
      static_cast<uint32_t>(rank_seed));
}

void local_waterfill_lut_remap_inplace_i32(
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView lut,
    tvm::ffi::TensorView non_padded_tokens,
    int64_t top_k) {
  local_waterfill_lut_remap_inplace_impl<int32_t>(topk_ids, lut, non_padded_tokens, top_k);
}

void local_waterfill_lut_remap_inplace_i64(
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView lut,
    tvm::ffi::TensorView non_padded_tokens,
    int64_t top_k) {
  local_waterfill_lut_remap_inplace_impl<int64_t>(topk_ids, lut, non_padded_tokens, top_k);
}

void local_waterfill_route_inplace_i32(
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView single_rank,
    tvm::ffi::TensorView rep_e,
    tvm::ffi::TensorView rep_k,
    tvm::ffi::TensorView rep_gpus,
    tvm::ffi::TensorView rep_init_share,
    tvm::ffi::TensorView rep_count,
    tvm::ffi::TensorView cands,
    tvm::ffi::TensorView all_cands,
    tvm::ffi::TensorView total_slots,
    tvm::ffi::TensorView num_valid,
    tvm::ffi::TensorView out_cdf,
    tvm::ffi::TensorView rank_lut,
    tvm::ffi::TensorView all_single_flag,
    tvm::ffi::TensorView non_padded_tokens,
    int64_t top_k,
    int64_t num_ranks,
    int64_t passes,
    int64_t rank_seed,
    int64_t my_rank,
    double local_bias) {
  local_waterfill_route_inplace_impl<int32_t>(
      topk_ids, counts, single_rank, rep_e, rep_k, rep_gpus, rep_init_share, rep_count,
      cands, all_cands, total_slots, num_valid, out_cdf, rank_lut, all_single_flag,
      non_padded_tokens, top_k, num_ranks, passes, rank_seed, my_rank, local_bias);
}

void local_waterfill_route_inplace_i64(
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView single_rank,
    tvm::ffi::TensorView rep_e,
    tvm::ffi::TensorView rep_k,
    tvm::ffi::TensorView rep_gpus,
    tvm::ffi::TensorView rep_init_share,
    tvm::ffi::TensorView rep_count,
    tvm::ffi::TensorView cands,
    tvm::ffi::TensorView all_cands,
    tvm::ffi::TensorView total_slots,
    tvm::ffi::TensorView num_valid,
    tvm::ffi::TensorView out_cdf,
    tvm::ffi::TensorView rank_lut,
    tvm::ffi::TensorView all_single_flag,
    tvm::ffi::TensorView non_padded_tokens,
    int64_t top_k,
    int64_t num_ranks,
    int64_t passes,
    int64_t rank_seed,
    int64_t my_rank,
    double local_bias) {
  local_waterfill_route_inplace_impl<int64_t>(
      topk_ids, counts, single_rank, rep_e, rep_k, rep_gpus, rep_init_share, rep_count,
      cands, all_cands, total_slots, num_valid, out_cdf, rank_lut, all_single_flag,
      non_padded_tokens, top_k, num_ranks, passes, rank_seed, my_rank, local_bias);
}

}  // namespace
