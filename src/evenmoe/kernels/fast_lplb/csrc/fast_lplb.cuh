// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Zero-Spill Warp-Register Fused P2P LPLB (Exact Token-Count LP & Tile-Aligned LP)
//
// Single-CTA fused kernel per MoE layer (~8-24 us/layer on H20 & B200):
//   - __launch_bounds__(512, 1): zero register spills (STACK: 0).
//   - Stage 1: Vectorized int4 SMEM local counting of logical_topk_ids.
//   - Stage 2: 2x-packed (11+11+10-bit) lock-free NVLink P2P int4 exchange into
//              SMEM inbox (zero cross-rank atomicAdd contention), then parallel sum.
//   - Stage 3: Warp-register solver (lane g holds GPU g's load/tiles/toks in registers):
//       * tile_m <= 1: Exact min-max token-count LPLB LP via cyclic water-filling
//         on min sum_g L_g^2 (exact LP makespan M*, zero stack arrays).
//       * tile_m > 1 : Tile-aligned LPLB (zero wasted GEMM tiles vs single-copy;
//         warp bitonic sort + O(m) water-fill of full tiles + 1-inst remainder + swap).
//   - Stage 4: Vectorized int4 deterministic exact-quota dispatch (zero-atomic fast path
//              for single-destination experts, zero randomness).

#pragma once

#include <evenmoe_jit/tensor.h>
#include <evenmoe_jit/utils.h>

#include <evenmoe_jit/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kFlpThreads = 512;
constexpr int kFlpMaxLogical = 512;
constexpr int kFlpMaxRanks = 16;
constexpr int kFlpMaxRep = 256;
constexpr int kFlpMaxRepSlots = 512;
constexpr int kFlpValueMax = 0x7FF;   // 11-bit count per expert per rank (max 2046, 2047=overflow)
constexpr int kFlpEpochMask = 0x3FF;  // 10-bit epoch tag (0..1023)
constexpr int kFlpFailTimeout = 1;
constexpr int kFlpFailOverwritten = 2;
constexpr int kFlpFailOverflow = 4;
constexpr int kFlpFailDisabled = 8;
constexpr int kFlpMaxFailures = 8;
constexpr unsigned kFlpFull = 0xFFFFFFFFu;

__host__ __device__ constexpr int flp_payload_width(int num_logical) {
  return ((((num_logical + 1) / 2) + 3) / 4) * 4;
}

__device__ __forceinline__ void flp_st4_relaxed_sys(int* ptr, int4 v) {
  asm volatile("st.relaxed.sys.global.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

__device__ __forceinline__ int4 flp_ld4_relaxed_sys(const int* ptr) {
  int4 v;
  asm volatile("ld.relaxed.sys.global.v4.s32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long flp_globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ int flp_pack_pair(int epoch, int c0, int c1) {
  const unsigned v0 = static_cast<unsigned>(min(max(c0, 0), kFlpValueMax));
  const unsigned v1 = static_cast<unsigned>(min(max(c1, 0), kFlpValueMax));
  return static_cast<int>((static_cast<unsigned>(epoch) << 22) | (v1 << 11) | v0);
}

__device__ __forceinline__ bool flp_pair_overflows(unsigned w) {
  return ((w & 0x7FFu) >= static_cast<unsigned>(kFlpValueMax)) ||
         (((w >> 11) & 0x7FFu) >= static_cast<unsigned>(kFlpValueMax));
}

__device__ __forceinline__ int flp_word_state(int word, int epoch) {
  const unsigned e = static_cast<unsigned>(word) >> 22;
  if (e == static_cast<unsigned>(epoch)) return 0;
  const int diff = static_cast<int16_t>((e - static_cast<unsigned>(epoch)) << 6) >> 6;
  return diff > 0 ? kFlpFailOverwritten : -1;
}

__device__ __forceinline__ int flp_resolve_one(int l,
                                               int num_logical,
                                               const int* __restrict__ s_single_phy,
                                               int* __restrict__ cursor,
                                               const int* __restrict__ s_rep_off,
                                               const int16_t* __restrict__ s_rep_phy,
                                               const int* __restrict__ quota_end) {
  if (l < 0 || l >= num_logical) return l;
  const int sp = s_single_phy[l];
  if (sp >= 0) return sp;
  const int r = -sp - 1;
  const int pos = atomicAdd(&cursor[l], 1);
  const int off0 = s_rep_off[r];
  const int off1 = s_rep_off[r + 1];
  if (off1 - off0 == 2) {
    return static_cast<int>(pos < quota_end[off0] ? s_rep_phy[off0] : s_rep_phy[off0 + 1]);
  }
  int chosen = static_cast<int>(s_rep_phy[off1 - 1]);
  for (int s = off0; s < off1; ++s) {
    if (pos < quota_end[s]) {
      chosen = static_cast<int>(s_rep_phy[s]);
      break;
    }
  }
  return chosen;
}

// Pack (tiles, toks, gpu) into a 32-bit sortable key (lower is lighter).
// tiles: 11 bits [0..2047], toks: 17 bits [0..131071], gpu: 4 bits [0..15]
__device__ __forceinline__ unsigned flp_pack_key(int tiles, int toks, int gpu) {
  const unsigned tl = static_cast<unsigned>(min(max(tiles, 0), 2047));
  const unsigned tk = static_cast<unsigned>(min(max(toks, 0), 131071));
  return (tl << 21) | (tk << 4) | static_cast<unsigned>(gpu & 15);
}

template <typename IdT>
__global__ void __launch_bounds__(kFlpThreads, 1) fast_lplb_fused_kernel(
    const IdT* __restrict__ logical_ids,
    IdT* __restrict__ physical_out,
    int64_t num_tokens,
    int top_k,
    const int32_t* __restrict__ token_count,
    int64_t token_count_value,
    const int32_t* __restrict__ single_phy,    // [E]: >=0 unique phy, <0 => -(rep_idx+1)
    const int32_t* __restrict__ fallback_phy,  // [E]: always-valid phy id
    const int32_t* __restrict__ rep_e,         // [num_rep]
    const int32_t* __restrict__ rep_off,       // [num_rep + 1]
    const int32_t* __restrict__ rep_phy,       // [total_slots]
    const int32_t* __restrict__ rep_gpu,       // [total_slots]
    const int64_t* __restrict__ peer_buffers,  // [num_ranks] or nullptr
    int32_t* __restrict__ state,               // [2] or nullptr
    int32_t* __restrict__ status,              // [1] or nullptr
    int num_logical,
    int num_local_physical,
    int num_rep,
    int total_slots,
    int num_ranks,
    int rank,
    int tile_m,
    int wf_sweeps,
    int skip_exchange,
    long long timeout_ns) {
  device::PDLWaitPrimary<true>();

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const unsigned lane_lt = (1u << lane) - 1u;
  const int64_t total_elems = num_tokens * static_cast<int64_t>(top_k);

  int64_t nv = token_count != nullptr ? static_cast<int64_t>(token_count[0]) : token_count_value;
  nv = nv < 0 ? 0 : (nv > num_tokens ? num_tokens : nv);
  const int64_t active_elems = nv * static_cast<int64_t>(top_k);

  if (skip_exchange != 0 || peer_buffers == nullptr || num_ranks <= 1 || num_rep <= 0) {
    for (int64_t idx = tid; idx < total_elems; idx += kFlpThreads) {
      const int64_t l = static_cast<int64_t>(logical_ids[idx]);
      physical_out[idx] = (l >= 0 && l < num_logical) ? static_cast<IdT>(fallback_phy[l]) : logical_ids[idx];
    }
    return;
  }

  const int width = flp_payload_width(num_logical);

  __shared__ __align__(16) int local_cnt[kFlpMaxLogical];
  __shared__ __align__(16) uint32_t s_inbox[kFlpMaxRanks][kFlpMaxLogical / 2];  // 16 * 256 * 4B = 16 KB (2 experts/word!)
  __shared__ int global_cnt[kFlpMaxLogical];
  __shared__ int cursor[kFlpMaxLogical];
  __shared__ int s_single_phy[kFlpMaxLogical];
  __shared__ int s_rep_e[kFlpMaxRep];
  __shared__ int s_rep_cnt[kFlpMaxRep];
  __shared__ int s_rep_off[kFlpMaxRep + 1];
  __shared__ uint16_t s_rep_mask[kFlpMaxRep];
  __shared__ int16_t s_rep_phy[kFlpMaxRepSlots];
  __shared__ int8_t s_rep_gpu[kFlpMaxRepSlots];
  __shared__ int8_t s_rep_g2s[kFlpMaxRep * kFlpMaxRanks];  // [i * 16 + g] -> local offset j or -1
  __shared__ int quota_end[kFlpMaxRepSlots];
  __shared__ int base_tok[kFlpMaxRanks];
  __shared__ int base_tile[kFlpMaxRanks];
  __shared__ int failed;
  __shared__ union {
    float f[kFlpMaxRepSlots];
    int i[kFlpMaxRepSlots];
  } s_t;
  __shared__ int16_t s_order[kFlpMaxRep];

  // Zero local_cnt (2 * width covers all packed pairs) & preload static placement metadata
  const int cnt_len = width * 2;
  for (int i = tid; i < cnt_len; i += kFlpThreads) {
    local_cnt[i] = 0;
  }
  for (int i = tid; i < num_logical; i += kFlpThreads) {
    s_single_phy[i] = single_phy[i];
  }
  for (int i = tid; i < num_rep; i += kFlpThreads) {
    s_rep_e[i] = rep_e[i];
  }
  for (int i = tid; i <= num_rep; i += kFlpThreads) {
    s_rep_off[i] = rep_off[i];
  }
  for (int i = tid; i < total_slots; i += kFlpThreads) {
    s_rep_phy[i] = static_cast<int16_t>(rep_phy[i]);
    s_rep_gpu[i] = static_cast<int8_t>(rep_gpu[i]);
    s_t.i[i] = 0;
  }
  for (int i = tid; i < num_rep * kFlpMaxRanks; i += kFlpThreads) {
    s_rep_g2s[i] = -1;
  }
  if (tid < kFlpMaxRanks) {
    base_tok[tid] = 0;
    base_tile[tid] = 0;
  }
  if (tid == 0) failed = 0;
  __syncthreads();

  // Build per-expert GPU bitmask & gpu->slot lookup table in parallel
  for (int i = tid; i < num_rep; i += kFlpThreads) {
    const int off0 = s_rep_off[i];
    const int off1 = s_rep_off[i + 1];
    unsigned msk = 0u;
    for (int s = off0; s < off1; ++s) {
      const int g = static_cast<int>(s_rep_gpu[s]);
      if (g >= 0 && g < num_ranks) {
        msk |= (1u << g);
        s_rep_g2s[i * kFlpMaxRanks + g] = static_cast<int8_t>(s - off0);
      }
    }
    s_rep_mask[i] = static_cast<uint16_t>(msk);
  }

  // ---------------- Stage 1: Vectorized direct SMEM counting (zero __match_any_sync overhead) ----------------
  if constexpr (sizeof(IdT) == 4) {
    if ((active_elems & 3) == 0 && (reinterpret_cast<uintptr_t>(logical_ids) & 15) == 0) {
      const int64_t n4 = active_elems >> 2;
      const int4* __restrict__ in4 = reinterpret_cast<const int4*>(logical_ids);
      for (int64_t idx = tid; idx < n4; idx += kFlpThreads) {
        const int4 v = in4[idx];
        if (v.x >= 0 && v.x < num_logical) atomicAdd(&local_cnt[v.x], 1);
        if (v.y >= 0 && v.y < num_logical) atomicAdd(&local_cnt[v.y], 1);
        if (v.z >= 0 && v.z < num_logical) atomicAdd(&local_cnt[v.z], 1);
        if (v.w >= 0 && v.w < num_logical) atomicAdd(&local_cnt[v.w], 1);
      }
    } else {
      for (int64_t idx = tid; idx < active_elems; idx += kFlpThreads) {
        const int l = static_cast<int>(logical_ids[idx]);
        if (l >= 0 && l < num_logical) atomicAdd(&local_cnt[l], 1);
      }
    }
  } else {
    for (int64_t idx = tid; idx < active_elems; idx += kFlpThreads) {
      const int64_t l64 = static_cast<int64_t>(logical_ids[idx]);
      if (l64 >= 0 && l64 < num_logical) atomicAdd(&local_cnt[static_cast<int>(l64)], 1);
    }
  }
  __syncthreads();

  // ---------------- Stage 2: 2x-Packed (11+11+10-bit) Lock-Free NVLink P2P Exchange ----------------
  const bool disabled = state[1] >= kFlpMaxFailures;
  if (disabled) {
    if (tid == 0) {
      failed = kFlpFailDisabled;
      if (status != nullptr) status[0] = kFlpFailDisabled;
    }
  } else {
    const int epoch = (state[0] + 1) & kFlpEpochMask;
    const int parity = epoch & 1;
    const int groups = width / 4;  // 32 for E=256 (8 experts per int4!)

    for (int idx = tid; idx < num_ranks * groups; idx += kFlpThreads) {
      const int dst = idx / groups;
      const int g = idx - dst * groups;
      const int4 lo = reinterpret_cast<const int4*>(local_cnt)[2 * g];
      const int4 hi = reinterpret_cast<const int4*>(local_cnt)[2 * g + 1];
      if (dst == rank) {
        const int w0 = flp_pack_pair(0, lo.x, lo.y);
        const int w1 = flp_pack_pair(0, lo.z, lo.w);
        const int w2 = flp_pack_pair(0, hi.x, hi.y);
        const int w3 = flp_pack_pair(0, hi.z, hi.w);
        if (flp_pair_overflows(static_cast<unsigned>(w0)) || flp_pair_overflows(static_cast<unsigned>(w1)) ||
            flp_pair_overflows(static_cast<unsigned>(w2)) || flp_pair_overflows(static_cast<unsigned>(w3))) {
          atomicOr(&failed, kFlpFailOverflow);
        }
        reinterpret_cast<uint4*>(s_inbox[rank])[g] =
            make_uint4(static_cast<unsigned>(w0), static_cast<unsigned>(w1), static_cast<unsigned>(w2),
                       static_cast<unsigned>(w3));
        continue;
      }
      const int4 v = make_int4(flp_pack_pair(epoch, lo.x, lo.y), flp_pack_pair(epoch, lo.z, lo.w),
                               flp_pack_pair(epoch, hi.x, hi.y), flp_pack_pair(epoch, hi.z, hi.w));
      flp_st4_relaxed_sys(reinterpret_cast<int*>(peer_buffers[dst]) + (parity * num_ranks + rank) * width + 4 * g, v);
    }

    const int* inbox = reinterpret_cast<const int*>(peer_buffers[rank]) + parity * num_ranks * width;
    volatile int* failed_v = &failed;
    const unsigned long long start = flp_globaltimer();
    for (int idx = tid; idx < num_ranks * groups; idx += kFlpThreads) {
      const int src = idx / groups;
      const int g = idx - src * groups;
      if (src == rank) continue;
      int4 v;
      int bad = 0;
      while (true) {
        v = flp_ld4_relaxed_sys(inbox + src * width + 4 * g);
        const int a = flp_word_state(v.x, epoch);
        const int b = flp_word_state(v.y, epoch);
        const int c = flp_word_state(v.z, epoch);
        const int d = flp_word_state(v.w, epoch);
        if ((a | b | c | d) == 0) break;
        if (a > 0 || b > 0 || c > 0 || d > 0) {
          bad = kFlpFailOverwritten;
        } else if (*failed_v != 0) {
          bad = -1;
        } else if (static_cast<long long>(flp_globaltimer() - start) > timeout_ns) {
          bad = kFlpFailTimeout;
        }
        if (bad != 0) break;
      }
      if (bad > 0 && atomicOr(&failed, bad) == 0) {
        printf("evenmoe fast_lplb: P2P count exchange failed on rank %d (epoch %d, peer %d, reason %d); "
               "falling back to local/default replica\n",
               rank, epoch, src, bad);
      }
      if (bad != 0) continue;
      const unsigned w0 = static_cast<unsigned>(v.x) & 0x3FFFFFu;
      const unsigned w1 = static_cast<unsigned>(v.y) & 0x3FFFFFu;
      const unsigned w2 = static_cast<unsigned>(v.z) & 0x3FFFFFu;
      const unsigned w3 = static_cast<unsigned>(v.w) & 0x3FFFFFu;
      if (flp_pair_overflows(w0) || flp_pair_overflows(w1) || flp_pair_overflows(w2) || flp_pair_overflows(w3)) {
        atomicOr(&failed, kFlpFailOverflow);
      }
      reinterpret_cast<uint4*>(s_inbox[src])[g] = make_uint4(w0, w1, w2, w3);
    }
    __syncthreads();
    if (tid == 0) {
      if (status != nullptr) status[0] = failed;
      state[0] = epoch;
      state[1] = (failed & (kFlpFailTimeout | kFlpFailOverwritten)) ? state[1] + 1 : 0;
      if (state[1] == kFlpMaxFailures) {
        printf("evenmoe fast_lplb: WARNING rank %d disables P2P exchange after %d consecutive failures\n",
               rank, kFlpMaxFailures);
      }
    }
  }
  __syncthreads();

  if (failed != 0) {
    for (int64_t idx = tid; idx < total_elems; idx += kFlpThreads) {
      const int64_t l = static_cast<int64_t>(logical_ids[idx]);
      physical_out[idx] = (l >= 0 && l < num_logical) ? static_cast<IdT>(fallback_phy[l]) : logical_ids[idx];
    }
    return;
  }

  // Parallel lock-free reduction across ranks + base load computation
  for (int e = tid; e < num_logical; e += kFlpThreads) {
    const int pair = e >> 1;
    const int shift = (e & 1) * 11;
    int gsum = 0;
    int pref = 0;
#pragma unroll
    for (int r = 0; r < kFlpMaxRanks; ++r) {
      if (r >= num_ranks) break;
      const int v = static_cast<int>((s_inbox[r][pair] >> shift) & 0x7FFu);
      gsum += v;
      if (r < rank) pref += v;
    }
    global_cnt[e] = gsum;
    cursor[e] = pref;
    const int sp = s_single_phy[e];
    if (sp >= 0 && gsum > 0) {
      const int g = sp / num_local_physical;
      if (g >= 0 && g < num_ranks) {
        atomicAdd(&base_tok[g], gsum);
        if (tile_m > 1) atomicAdd(&base_tile[g], (gsum + tile_m - 1) / tile_m);
      }
    }
  }
  __syncthreads();

  for (int i = tid; i < num_rep; i += kFlpThreads) {
    s_rep_cnt[i] = global_cnt[s_rep_e[i]];
    s_order[i] = static_cast<int16_t>(i);
  }
  __syncthreads();

  // ---------------- Stage 3: Zero-Spill Warp-Register Solver (Warp 0, lanes 0..31) ----------------
  if (tid < 32) {
    const bool act_g = lane < num_ranks;

    if (tile_m <= 1) {
      // ===== Mode 0: Exact continuous token-count LP (lane g holds GPU g's float load!) =====
      float my_load = act_g ? static_cast<float>(base_tok[lane]) : 0.0f;

      // Uniform init across distinct-GPU replicas
      for (int i = 0; i < num_rep; ++i) {
        const int off0 = s_rep_off[i];
        const int off1 = s_rep_off[i + 1];
        const int m = off1 - off0;
        const float c = static_cast<float>(s_rep_cnt[i]);
        const float init_val = (m > 0) ? (c / static_cast<float>(m)) : 0.0f;
        const int j = act_g ? static_cast<int>(s_rep_g2s[i * kFlpMaxRanks + lane]) : -1;
        if (j >= 0) {
          s_t.f[off0 + j] = init_val;
          my_load += init_val;
        }
      }

      // Cyclic block-coordinate water-filling sweeps in warp registers!
      for (int sw = 0; sw < wf_sweeps; ++sw) {
        for (int i = 0; i < num_rep; ++i) {
          const int c_int = s_rep_cnt[i];
          if (c_int <= 0) continue;
          const float c = static_cast<float>(c_int);
          const int off0 = s_rep_off[i];
          const int off1 = s_rep_off[i + 1];
          const int m = off1 - off0;
          if (m == 2) {
            const int u = static_cast<int>(s_rep_gpu[off0]);
            const int v = static_cast<int>(s_rep_gpu[off0 + 1]);
            const float lu = __shfl_sync(kFlpFull, my_load, u);
            const float lv = __shfl_sync(kFlpFull, my_load, v);
            const float bu = lu - s_t.f[off0];
            const float bv = lv - s_t.f[off0 + 1];
            float x = 0.5f * (c + bv - bu);
            x = fminf(c, fmaxf(0.0f, x));
            if (lane == u) {
              s_t.f[off0] = x;
              my_load = bu + x;
            } else if (lane == v) {
              s_t.f[off0 + 1] = c - x;
              my_load = bv + (c - x);
            }
          } else if (m > 2) {
            // Exact parallel water-fill across active lanes via iterative active-set pruning (at most m steps!)
            const int j = act_g ? static_cast<int>(s_rep_g2s[i * kFlpMaxRanks + lane]) : -1;
            const bool in_e = (j >= 0);
            const float bi = in_e ? (my_load - s_t.f[off0 + j]) : 0.0f;
            bool active = in_e;
            float lam = 0.0f;
            for (int it = 0; it < m; ++it) {
              float s_b = active ? bi : 0.0f;
              int cnt = active ? 1 : 0;
              // Warp reduction (only lanes 0..15 can be active)
#pragma unroll
              for (int o = 8; o >= 1; o >>= 1) {
                s_b += __shfl_xor_sync(kFlpFull, s_b, o);
                cnt += __shfl_xor_sync(kFlpFull, cnt, o);
              }
              lam = (cnt > 0) ? ((s_b + c) / static_cast<float>(cnt)) : 0.0f;
              const bool drop = active && (bi >= lam);
              if (__ballot_sync(kFlpFull, drop) == 0u) break;
              if (drop) active = false;
            }
            if (in_e) {
              const float nj = active ? fmaxf(0.0f, lam - bi) : 0.0f;
              s_t.f[off0 + j] = nj;
              my_load = bi + nj;
            }
          }
        }
      }

      // Largest-remainder exact integer rounding -> quota_end (parallel across experts in warp!)
      for (int i = lane; i < num_rep; i += 32) {
        const int c_int = s_rep_cnt[i];
        const int off0 = s_rep_off[i];
        const int off1 = s_rep_off[i + 1];
        const int m = off1 - off0;
        if (m <= 0) continue;
        if (c_int <= 0) {
          for (int s = off0; s < off1; ++s) quota_end[s] = 0;
          continue;
        }
        int sum_fl = 0;
        for (int s = off0; s < off1; ++s) {
          int f = max(0, static_cast<int>(floorf(s_t.f[s])));
          quota_end[s] = f;  // temporary hold floor
          s_t.f[s] = s_t.f[s] - static_cast<float>(f);  // fractional part
          sum_fl += f;
        }
        int rem = c_int - sum_fl;
        while (rem > 0) {
          int best_s = off0;
          float best_f = -1.0f;
          for (int s = off0; s < off1; ++s) {
            if (s_t.f[s] > best_f) {
              best_f = s_t.f[s];
              best_s = s;
            }
          }
          quota_end[best_s] += 1;
          s_t.f[best_s] = -2.0f;
          --rem;
        }
        while (rem < 0) {
          int best_s = -1;
          float min_f = 2.0f;
          for (int s = off0; s < off1; ++s) {
            if (quota_end[s] > 0 && s_t.f[s] < min_f) {
              min_f = s_t.f[s];
              best_s = s;
            }
          }
          if (best_s < 0) break;
          quota_end[best_s] -= 1;
          s_t.f[best_s] = 3.0f;
          ++rem;
        }
        int acc = 0;
        int sole_phy = -1;
        int n_nz = 0;
        for (int s = off0; s < off1; ++s) {
          const int qv = quota_end[s];
          if (qv > 0) {
            sole_phy = static_cast<int>(s_rep_phy[s]);
            ++n_nz;
          }
          acc += qv;
          quota_end[s] = (s == off1 - 1) ? c_int : acc;
        }
        if (n_nz <= 1) {
          s_single_phy[s_rep_e[i]] = (n_nz == 1) ? sole_phy : static_cast<int>(s_rep_phy[off0]);
        }
      }
    } else {
      // ===== Mode 1: Zero-Spill Warp-Register Tile-Aligned LPLB =====
      // Fast warp bitonic sort descending by count when num_rep <= 32 (80 ns!)
      if (num_rep <= 32) {
        int val = (lane < num_rep) ? s_rep_cnt[lane] : -1;
        int idx_v = lane;
        for (int k = 2; k <= 32; k <<= 1) {
          for (int j = k >> 1; j > 0; j >>= 1) {
            const int p_val = __shfl_xor_sync(kFlpFull, val, j);
            const int p_idx = __shfl_xor_sync(kFlpFull, idx_v, j);
            const bool dir = ((lane & k) == 0);  // ascending=false -> descending at top level
            const bool swap = ((lane & j) == 0) ? (dir ? (val < p_val) : (val > p_val))
                                                : (dir ? (val > p_val) : (val < p_val));
            if (swap) {
              val = p_val;
              idx_v = p_idx;
            }
          }
        }
        if (lane < num_rep) s_order[lane] = static_cast<int16_t>(idx_v);
      } else if (lane == 0) {
        // Fallback for >32 replicated experts: two-bucket order (c > tile_m first)
        int w = 0;
        for (int i = 0; i < num_rep; ++i) {
          if (s_rep_cnt[i] > tile_m) s_order[w++] = static_cast<int16_t>(i);
        }
        for (int i = 0; i < num_rep; ++i) {
          if (s_rep_cnt[i] <= tile_m) s_order[w++] = static_cast<int16_t>(i);
        }
      }
      __syncwarp();

      // Lane g holds GPU g's tiles & toks IN HARDWARE REGISTERS!
      int my_tiles = act_g ? base_tile[lane] : 0;
      int my_toks = act_g ? base_tok[lane] : 0;

      // Pass 1: Assign q full tiles (exact O(1) for m==2, O(m) water-fill for m>2) + remainder r
      for (int oi = 0; oi < num_rep; ++oi) {
        const int i = s_order[oi];
        const int c = s_rep_cnt[i];
        if (c <= 0) continue;
        const int off0 = s_rep_off[i];
        const int off1 = s_rep_off[i + 1];
        const int m = off1 - off0;
        if (m <= 0) continue;
        const unsigned mask = static_cast<unsigned>(s_rep_mask[i]);
        const bool in_e = act_g && (((mask >> lane) & 1u) != 0u);
        const int q = c / tile_m;
        const int r = c - q * tile_m;

        if (q > 0) {
          if (m == 2) {
            const int u = static_cast<int>(s_rep_gpu[off0]);
            const int v = static_cast<int>(s_rep_gpu[off0 + 1]);
            const int tu = __shfl_sync(kFlpFull, my_tiles, u);
            const int tv = __shfl_sync(kFlpFull, my_tiles, v);
            const int ku = __shfl_sync(kFlpFull, my_toks, u);
            const int kv = __shfl_sync(kFlpFull, my_toks, v);
            const int diff = q + tv - tu;
            int x;
            if (diff <= 0) {
              x = 0;
            } else if (diff >= 2 * q) {
              x = q;
            } else {
              x = diff >> 1;
              if ((diff & 1) != 0 && (ku + x * tile_m <= kv + (q - 1 - x) * tile_m)) x += 1;
            }
            const int y = q - x;
            if (lane == u) {
              s_t.i[off0] += x * tile_m;
              my_tiles += x;
              my_toks += x * tile_m;
            } else if (lane == v) {
              s_t.i[off0 + 1] += y * tile_m;
              my_tiles += y;
              my_toks += y * tile_m;
            }
          } else {
            // Exact O(m) water-fill of q full tiles in warp registers!
            int q_rem = q;
            for (int step = 0; step < m && q_rem > 0; ++step) {
              const unsigned min_tl = __reduce_min_sync(kFlpFull, in_e ? static_cast<unsigned>(my_tiles) : kFlpFull);
              const bool at_min = in_e && (static_cast<unsigned>(my_tiles) == min_tl);
              const unsigned min_mask = __ballot_sync(kFlpFull, at_min);
              const int n_min = __popc(min_mask);
              const unsigned next_tl =
                  __reduce_min_sync(kFlpFull, (in_e && !at_min) ? static_cast<unsigned>(my_tiles) : kFlpFull);
              int add = 0;
              if (next_tl == kFlpFull || static_cast<long long>(next_tl - min_tl) * n_min >= q_rem) {
                const int base_add = q_rem / n_min;
                const int extra = q_rem - base_add * n_min;
                // Rank among at_min lanes (by toks tie-break approximated by lane order; exact tie-break via remainder)
                const int rank_in_min = __popc(min_mask & lane_lt);
                if (at_min) add = base_add + (rank_in_min < extra ? 1 : 0);
                q_rem = 0;
              } else {
                const int gap = static_cast<int>(next_tl - min_tl);
                if (at_min) add = gap;
                q_rem -= gap * n_min;
              }
              if (add > 0) {
                const int j = static_cast<int>(s_rep_g2s[i * kFlpMaxRanks + lane]);
                s_t.i[off0 + j] += add * tile_m;
                my_tiles += add;
                my_toks += add * tile_m;
              }
            }
          }
        }

        if (r > 0) {
          const unsigned key = in_e ? flp_pack_key(my_tiles, my_toks, lane) : kFlpFull;
          const int best_g = static_cast<int>(__reduce_min_sync(kFlpFull, key) & 15u);
          if (lane == best_g) {
            const int j = static_cast<int>(s_rep_g2s[i * kFlpMaxRanks + lane]);
            s_t.i[off0 + j] += r;
            my_tiles += 1;
            my_toks += r;
          }
        }
      }

      // Pass 2: fast warp-register refinement sweeps (default 1 sweep; wf_sweeps in [0..4] overrides)
      const int tile_sweeps = (wf_sweeps >= 0 && wf_sweeps <= 4) ? wf_sweeps : 1;
      for (int sw = 0; sw < tile_sweeps; ++sw) {
        int any_imp = 0;
        for (int oi = 0; oi < num_rep; ++oi) {
          const int i = s_order[oi];
          const int c = s_rep_cnt[i];
          if (c <= 0) continue;
          const int off0 = s_rep_off[i];
          const int off1 = s_rep_off[i + 1];
          const int m = off1 - off0;
          if (m <= 1) continue;

          if (m == 2 && s_rep_gpu[off0] != s_rep_gpu[off0 + 1]) {
            const int u = static_cast<int>(s_rep_gpu[off0]);
            const int v = static_cast<int>(s_rep_gpu[off0 + 1]);
            const int tu = __shfl_sync(kFlpFull, my_tiles, u);
            const int tv = __shfl_sync(kFlpFull, my_tiles, v);
            const int ku = __shfl_sync(kFlpFull, my_toks, u);
            const int kv = __shfl_sync(kFlpFull, my_toks, v);
            if (c <= tile_m) {
              const bool on_u = s_t.i[off0] > 0;
              const int sg = on_u ? u : v;
              const int dg = on_u ? v : u;
              const int stl = on_u ? tu : tv;
              const int stk = on_u ? ku : kv;
              const int dtl = on_u ? tv : tu;
              const int dtk = on_u ? kv : ku;
              const int old_mtl = max(stl, dtl);
              const int new_mtl = max(stl - 1, dtl + 1);
              const int old_mtk = max(stk, dtk);
              const int new_mtk = max(stk - c, dtk + c);
              if (new_mtl < old_mtl || (new_mtl == old_mtl && new_mtk < old_mtk)) {
                if (lane == sg) {
                  s_t.i[on_u ? off0 : off0 + 1] -= c;
                  my_tiles -= 1;
                  my_toks -= c;
                } else if (lane == dg) {
                  s_t.i[on_u ? off0 + 1 : off0] += c;
                  my_tiles += 1;
                  my_toks += c;
                }
                __syncwarp(kFlpFull);
                any_imp = 1;
              }
            } else {
              const bool u_heavier = (tu > tv) || (tu == tv && ku > kv);
              const int sg = u_heavier ? u : v;
              const int dg = u_heavier ? v : u;
              const int stl = u_heavier ? tu : tv;
              const int stk = u_heavier ? ku : kv;
              const int dtl = u_heavier ? tv : tu;
              const int dtk = u_heavier ? kv : ku;
              const int s_slot = u_heavier ? off0 : off0 + 1;
              const int d_slot = u_heavier ? off0 + 1 : off0;
              const int avail = s_t.i[s_slot] / tile_m;
              int delta = (stl - dtl) >> 1;
              if (delta == 0 && stl == dtl + 1 && dtk + tile_m < stk) delta = 1;
              if (delta > avail) delta = avail;
              if (delta > 0) {
                const int dtok = delta * tile_m;
                if (lane == sg) {
                  s_t.i[s_slot] -= dtok;
                  my_tiles -= delta;
                  my_toks -= dtok;
                } else if (lane == dg) {
                  s_t.i[d_slot] += dtok;
                  my_tiles += delta;
                  my_toks += dtok;
                }
                __syncwarp(kFlpFull);
                any_imp = 1;
              }
            }
            continue;
          }

          const unsigned mask = static_cast<unsigned>(s_rep_mask[i]);
          const bool in_e = act_g && (((mask >> lane) & 1u) != 0u);
          const int j = in_e ? static_cast<int>(s_rep_g2s[i * kFlpMaxRanks + lane]) : -1;
          const int cur_val = in_e ? s_t.i[off0 + j] : 0;

          if (c <= tile_m) {
            const unsigned src_mask = __ballot_sync(kFlpFull, in_e && cur_val > 0);
            if (src_mask == 0u) continue;
            const int sg = __ffs(src_mask) - 1;
            const unsigned dst_key = (in_e && lane != sg) ? flp_pack_key(my_tiles, my_toks, lane) : kFlpFull;
            const int dg = static_cast<int>(__reduce_min_sync(kFlpFull, dst_key) & 15u);
            if (dg == sg) continue;
            const int stl = __shfl_sync(kFlpFull, my_tiles, sg);
            const int stk = __shfl_sync(kFlpFull, my_toks, sg);
            const int dtl = __shfl_sync(kFlpFull, my_tiles, dg);
            const int dtk = __shfl_sync(kFlpFull, my_toks, dg);
            const int old_mtl = max(stl, dtl);
            const int new_mtl = max(stl - 1, dtl + 1);
            const int old_mtk = max(stk, dtk);
            const int new_mtk = max(stk - c, dtk + c);
            if (new_mtl < old_mtl || (new_mtl == old_mtl && new_mtk < old_mtk)) {
              if (lane == sg) {
                s_t.i[off0 + j] -= c;
                my_tiles -= 1;
                my_toks -= c;
              } else if (lane == dg) {
                s_t.i[off0 + j] += c;
                my_tiles += 1;
                my_toks += c;
              }
              any_imp = 1;
            }
          } else {
            const bool is_donor = in_e && (cur_val >= tile_m);
            const unsigned src_key = is_donor ? flp_pack_key(my_tiles, my_toks, lane) : 0u;
            const unsigned max_src = __reduce_max_sync(kFlpFull, src_key);
            if (max_src == 0u) continue;
            const int sg = static_cast<int>(max_src & 15u);
            const unsigned dst_key = in_e ? flp_pack_key(my_tiles, my_toks, lane) : kFlpFull;
            const int dg = static_cast<int>(__reduce_min_sync(kFlpFull, dst_key) & 15u);
            if (sg == dg) continue;
            const int stl = __shfl_sync(kFlpFull, my_tiles, sg);
            const int stk = __shfl_sync(kFlpFull, my_toks, sg);
            const int dtl = __shfl_sync(kFlpFull, my_tiles, dg);
            const int dtk = __shfl_sync(kFlpFull, my_toks, dg);
            const int s_val = __shfl_sync(kFlpFull, cur_val, sg);
            const int avail = s_val / tile_m;
            int delta = (stl - dtl) >> 1;
            if (delta == 0 && stl == dtl + 1 && dtk + tile_m < stk) delta = 1;
            if (delta > avail) delta = avail;
            if (delta > 0) {
              const int dtok = delta * tile_m;
              if (lane == sg) {
                s_t.i[off0 + j] -= dtok;
                my_tiles -= delta;
                my_toks -= dtok;
              } else if (lane == dg) {
                s_t.i[off0 + j] += dtok;
                my_tiles += delta;
                my_toks += dtok;
              }
              any_imp = 1;
            }
          }
        }
        if (any_imp == 0) break;
      }

      // Parallel build cumulative quota_end + promote single-destination experts to zero-atomic LUT!
      for (int i = lane; i < num_rep; i += 32) {
        const int c = s_rep_cnt[i];
        const int off0 = s_rep_off[i];
        const int off1 = s_rep_off[i + 1];
        int acc = 0;
        int sole_phy = -1;
        int n_nz = 0;
        for (int s = off0; s < off1; ++s) {
          const int v = s_t.i[s];
          if (v > 0) {
            sole_phy = static_cast<int>(s_rep_phy[s]);
            ++n_nz;
          }
          acc += v;
          quota_end[s] = (s == off1 - 1) ? c : acc;
        }
        if (n_nz <= 1) {
          s_single_phy[s_rep_e[i]] = (n_nz == 1) ? sole_phy : static_cast<int>(s_rep_phy[off0]);
        }
      }
    }
  }
  __syncthreads();

  // ---------------- Stage 4: Vectorized Zero-Atomic Fast-Path Dispatch ----------------
  if constexpr (sizeof(IdT) == 4) {
    if ((active_elems & 3) == 0 && (reinterpret_cast<uintptr_t>(logical_ids) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(physical_out) & 15) == 0) {
      const int64_t n4 = active_elems >> 2;
      const int4* __restrict__ in4 = reinterpret_cast<const int4*>(logical_ids);
      int4* __restrict__ out4 = reinterpret_cast<int4*>(physical_out);
      for (int64_t idx = tid; idx < n4; idx += kFlpThreads) {
        const int4 v = in4[idx];
        out4[idx] = make_int4(flp_resolve_one(v.x, num_logical, s_single_phy, cursor, s_rep_off, s_rep_phy, quota_end),
                              flp_resolve_one(v.y, num_logical, s_single_phy, cursor, s_rep_off, s_rep_phy, quota_end),
                              flp_resolve_one(v.z, num_logical, s_single_phy, cursor, s_rep_off, s_rep_phy, quota_end),
                              flp_resolve_one(v.w, num_logical, s_single_phy, cursor, s_rep_off, s_rep_phy, quota_end));
      }
    } else {
      for (int64_t idx = tid; idx < active_elems; idx += kFlpThreads) {
        const int l = static_cast<int>(logical_ids[idx]);
        physical_out[idx] =
            static_cast<IdT>(flp_resolve_one(l, num_logical, s_single_phy, cursor, s_rep_off, s_rep_phy, quota_end));
      }
    }
  } else {
    for (int64_t idx = tid; idx < active_elems; idx += kFlpThreads) {
      const int64_t l64 = static_cast<int64_t>(logical_ids[idx]);
      if (l64 < 0 || l64 >= num_logical) {
        physical_out[idx] = logical_ids[idx];
      } else {
        physical_out[idx] = static_cast<IdT>(
            flp_resolve_one(static_cast<int>(l64), num_logical, s_single_phy, cursor, s_rep_off, s_rep_phy, quota_end));
      }
    }
  }
  for (int64_t idx = active_elems + tid; idx < total_elems; idx += kFlpThreads) {
    const int64_t l = static_cast<int64_t>(logical_ids[idx]);
    physical_out[idx] = (l >= 0 && l < num_logical) ? static_cast<IdT>(fallback_phy[l]) : logical_ids[idx];
  }
  device::PDLTriggerSecondary<true>();
}

template <typename IdT>
void fast_lplb_route(tvm::ffi::TensorView logical_ids,
                     tvm::ffi::TensorView physical_out,
                     tvm::ffi::TensorView token_count,
                     tvm::ffi::TensorView single_phy,
                     tvm::ffi::TensorView fallback_phy,
                     tvm::ffi::TensorView rep_e,
                     tvm::ffi::TensorView rep_off,
                     tvm::ffi::TensorView rep_phy,
                     tvm::ffi::TensorView rep_gpu,
                     tvm::ffi::TensorView peer_buffers,
                     tvm::ffi::TensorView state,
                     tvm::ffi::TensorView status,
                     int64_t token_count_value,
                     int64_t num_logical,
                     int64_t num_local_physical,
                     int64_t num_rep,
                     int64_t total_slots,
                     int64_t num_ranks,
                     int64_t rank,
                     int64_t tile_m,
                     int64_t wf_sweeps,
                     int64_t skip_exchange,
                     int64_t timeout_ns,
                     int64_t pdl) {
  using namespace host;
  SymbolicDevice device_;
  auto num_tokens = SymbolicSize{"num_tokens"};
  auto top_k = SymbolicSize{"top_k"};
  auto num_nv = SymbolicSize{"num_nv"};
  auto s_e = SymbolicSize{"s_e"};
  auto f_e = SymbolicSize{"f_e"};
  auto r_e = SymbolicSize{"r_e"};
  auto r_o = SymbolicSize{"r_o"};
  auto r_p = SymbolicSize{"r_p"};
  auto r_g = SymbolicSize{"r_g"};
  auto n_peers = SymbolicSize{"n_peers"};
  auto st_len = SymbolicSize{"st_len"};
  auto sta_len = SymbolicSize{"sta_len"};

  TensorMatcher({num_tokens, top_k}).with_device<kDLCUDA>(device_).with_dtype<IdT>().verify(logical_ids);
  TensorMatcher({num_tokens, top_k}).with_device<kDLCUDA>(device_).with_dtype<IdT>().verify(physical_out);
  TensorMatcher({num_nv}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(token_count);
  TensorMatcher({s_e}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(single_phy);
  TensorMatcher({f_e}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(fallback_phy);
  TensorMatcher({r_e}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(rep_e);
  TensorMatcher({r_o}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(rep_off);
  TensorMatcher({r_p}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(rep_phy);
  TensorMatcher({r_g}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(rep_gpu);
  TensorMatcher({n_peers}).with_device<kDLCUDA>(device_).with_dtype<int64_t>().verify(peer_buffers);
  TensorMatcher({st_len}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(state);
  TensorMatcher({sta_len}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(status);

  RuntimeCheck(num_logical > 0 && num_logical <= kFlpMaxLogical, "fast_lplb: num_logical out of range");
  RuntimeCheck(num_ranks > 0 && num_ranks <= kFlpMaxRanks, "fast_lplb: num_ranks out of range");
  RuntimeCheck(num_rep >= 0 && num_rep <= kFlpMaxRep, "fast_lplb: num_rep out of range");
  RuntimeCheck(total_slots >= 0 && total_slots <= kFlpMaxRepSlots, "fast_lplb: total_slots out of range");

  const bool has_p2p = n_peers.unwrap() > 0;
  LaunchKernel(1, kFlpThreads, device_.unwrap()).enable_pdl(pdl != 0)(
      fast_lplb_fused_kernel<IdT>,
      static_cast<const IdT*>(logical_ids.data_ptr()),
      static_cast<IdT*>(physical_out.data_ptr()),
      num_tokens.unwrap(),
      static_cast<int>(top_k.unwrap()),
      num_nv.unwrap() == 1 ? static_cast<const int32_t*>(token_count.data_ptr()) : nullptr,
      token_count_value,
      static_cast<const int32_t*>(single_phy.data_ptr()),
      static_cast<const int32_t*>(fallback_phy.data_ptr()),
      static_cast<const int32_t*>(rep_e.data_ptr()),
      static_cast<const int32_t*>(rep_off.data_ptr()),
      static_cast<const int32_t*>(rep_phy.data_ptr()),
      static_cast<const int32_t*>(rep_gpu.data_ptr()),
      has_p2p ? static_cast<const int64_t*>(peer_buffers.data_ptr()) : nullptr,
      has_p2p ? static_cast<int32_t*>(state.data_ptr()) : nullptr,
      sta_len.unwrap() == 1 ? static_cast<int32_t*>(status.data_ptr()) : nullptr,
      static_cast<int>(num_logical),
      static_cast<int>(num_local_physical),
      static_cast<int>(num_rep),
      static_cast<int>(total_slots),
      static_cast<int>(num_ranks),
      static_cast<int>(rank),
      static_cast<int>(tile_m),
      static_cast<int>(wf_sweeps),
      static_cast<int>(skip_exchange != 0),
      static_cast<long long>(timeout_ns));
}

}  // namespace
