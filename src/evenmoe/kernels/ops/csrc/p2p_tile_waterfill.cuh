// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Zero-Spill Warp-Register In-Place NVLink P2P Tile-Aware Local-First Waterfill
//
// Adaptive Single-CTA (small/decode batches <= 4096 elems) + PDL-Chained 3-Kernel
// Multi-CTA Pipeline (large prefill batches > 4096 elems, ~12-15 us/layer at T=8192):
//   - Small/decode path (<= 4096 elems, all CUDA-graphed decode batches & idle T=0):
//     single fused CTA (__launch_bounds__(512, 1)), skips histogram zeroing when T=0,
//     overlaps metadata loads behind NVLink P2P flight time, and promotes single-dest
//     experts to zero-atomic LUT remap.
//   - Large prefill path (> 4096 elems, e.g. T=8192 = 49,152 elems):
//       1) Multi-CTA 4-bank SMEM Count (up to 64 CTAs x 256 threads, ~1.8 us)
//       2) Single-CTA P2P Exchange + Constrained-First Tile Waterfill + Local-First
//          Exact-Quota Slicing (~9.5 us; reads & immediately clears scratch_local_cnt,
//          overlaps metadata preload behind NVLink RTT, identical P2P epoch protocol so
//          heterogeneous ranks interoperate bit-for-bit across 1-CTA and Multi-CTA)
//       3) Multi-CTA Warp-Aggregated (__match_any_sync) Remap + Fused Mask-Padded
//          (up to 64 CTAs x 256 threads, ~1.8 us; pure zero-atomic LUT fast path when
//          all experts have a single destination on this rank).
//   - Fixed-capacity device metadata updated in-place on L1 commits + fixed-size
//     7.2 KB per-stream scratch -> zero per-call allocations, 100% CUDA-graph safe.

#pragma once

#include <evenmoe_jit/tensor.h>
#include <evenmoe_jit/utils.h>

#include <evenmoe_jit/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kPtwThreads = 512;
constexpr int kPtwMultiCtaBlock = 256;
constexpr int kPtwSmallHistBanks = 4;
constexpr int kPtwMultiCountBanks = 4;
constexpr int64_t kPtwMultiCtaElemThreshold = 8192;
constexpr int kPtwMaxLogical = 512;
constexpr int kPtwMaxRanks = 16;
constexpr int kPtwMaxRep = 256;
constexpr int kPtwMaxRepSlots = 512;

// Fixed scratch layout (int32 elements) for the PDL-chained Multi-CTA pipeline:
//   [0 .. 511]     : scratch_local_cnt  (accumulated by K1, read & cleared by K2)
//   [512 .. 1023]  : plan_single_phy    (written by K2, read by K3)
//   [1024 .. 1535] : plan_quota_end     (written by K2, read by K3)
//   [1536 .. 1791] : plan_cursor        (cleared by K2, atomically incremented by K3)
//   [1792 .. 1795] : plan_status        ([0]: 0=ok+splits, 1=fallback, 2=ok pure-LUT)
constexpr int kPtwScrLocalCntOff = 0;
constexpr int kPtwScrSinglePhyOff = kPtwScrLocalCntOff + kPtwMaxLogical;
constexpr int kPtwScrQuotaEndOff = kPtwScrSinglePhyOff + kPtwMaxLogical;
constexpr int kPtwScrCursorOff = kPtwScrQuotaEndOff + kPtwMaxRepSlots;
constexpr int kPtwScrStatusOff = kPtwScrCursorOff + kPtwMaxRep;
constexpr int kPtwScratchInts = kPtwScrStatusOff + 4;

constexpr unsigned kPtwValueMask = 0x3FFFFFu;   // 22-bit count (max valid 4,194,302)
constexpr int kPtwValueMax = 0x3FFFFF;          // 4,194,303 = overflow sentinel
constexpr unsigned kPtwEpochMask = 0x3FFu;      // 10-bit epoch tag (0..1023)
constexpr int kPtwFailTimeout = 1;
constexpr int kPtwFailOverwritten = 2;
constexpr int kPtwFailOverflow = 4;
constexpr int kPtwFailDisabled = 8;
constexpr int kPtwMaxFailures = 8;
constexpr unsigned kPtwFull = 0xFFFFFFFFu;

__host__ __device__ constexpr int ptw_payload_width(int num_logical) {
  return ((num_logical + 3) / 4) * 4;
}

__device__ __forceinline__ void ptw_st4_relaxed_sys(int* ptr, int4 v) {
  asm volatile("st.relaxed.sys.global.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

__device__ __forceinline__ int4 ptw_ld4_relaxed_sys(const int* ptr) {
  int4 v;
  asm volatile("ld.relaxed.sys.global.v4.s32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long ptw_globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ int ptw_pack_word(unsigned epoch, int count) {
  const unsigned v = static_cast<unsigned>(min(max(count, 0), kPtwValueMax));
  return static_cast<int>((epoch << 22) | v);
}

__device__ __forceinline__ int ptw_word_state(int word, unsigned epoch) {
  const unsigned e = static_cast<unsigned>(word) >> 22;
  if (e == epoch) return 0;
  const int diff = static_cast<int16_t>((e - epoch) << 6) >> 6;
  return diff > 0 ? kPtwFailOverwritten : -1;
}

// Exact integer division by common Blackwell DeepGEMM tile sizes (zero slow int div).
__device__ __forceinline__ int ptw_div_tile(int x, int tm) {
  if (tm == 64) return x >> 6;
  if (tm == 240) return static_cast<int>(__umulhi(static_cast<unsigned>(x), 0x88888889u) >> 7);
  if (tm == 128) return x >> 7;
  if (tm == 192) return static_cast<int>(__umulhi(static_cast<unsigned>(x), 0xAAAAAAABu) >> 7);
  if (tm == 16) return x >> 4;
  if (tm == 1) return x;
  return x / tm;
}

// Exact integer division for small divisor d in [1..8] (used for q_rem / n_min).
__device__ __forceinline__ int ptw_div_small(int x, int d) {
  switch (d) {
    case 1: return x;
    case 2: return x >> 1;
    case 3: return static_cast<int>(__umulhi(static_cast<unsigned>(x), 0xAAAAAAABu) >> 1);
    case 4: return x >> 2;
    case 5: return static_cast<int>(__umulhi(static_cast<unsigned>(x), 0xCCCCCCCDu) >> 2);
    case 6: return static_cast<int>(__umulhi(static_cast<unsigned>(x), 0xAAAAAAABu) >> 2);
    case 7: return static_cast<int>((static_cast<unsigned long long>(static_cast<unsigned>(x)) * 0x24924925ull) >> 32);
    case 8: return x >> 3;
    default: return x / d;
  }
}

// Pack (tiles, toks_scaled, gpu) into a 32-bit sortable key (lower is lighter).
// tiles: 12 bits [0..4095], toks_scaled: 16 bits [0..65535], gpu: 4 bits [0..15].
__device__ __forceinline__ unsigned ptw_pack_key(int tiles, int toks, int tk_shift, int gpu) {
  const unsigned tl = static_cast<unsigned>(min(max(tiles, 0), 4095));
  const unsigned tk = static_cast<unsigned>(min(max(toks >> tk_shift, 0), 65535));
  return (tl << 20) | (tk << 4) | static_cast<unsigned>(gpu & 15);
}

__device__ __forceinline__ int ptw_lut_one(int l, int num_logical, const int* __restrict__ s_single_phy) {
  return (l >= 0 && l < num_logical) ? s_single_phy[l] : l;
}

__device__ __forceinline__ int ptw_resolve_one_smem(int l,
                                                    int num_logical,
                                                    const int* __restrict__ s_single_phy,
                                                    int* __restrict__ s_cursor,
                                                    const int* __restrict__ s_rep_off,
                                                    const int16_t* __restrict__ s_rep_phy,
                                                    const int* __restrict__ my_quota_end) {
  if (l < 0 || l >= num_logical) return l;
  const int sp = s_single_phy[l];
  if (sp >= 0) return sp;
  const int r = -sp - 1;
  const int pos = atomicAdd(&s_cursor[r], 1);
  const int off0 = s_rep_off[r];
  const int off1 = s_rep_off[r + 1];
  if (off1 - off0 == 2) {
    return static_cast<int>(pos < my_quota_end[off0] ? s_rep_phy[off0] : s_rep_phy[off0 + 1]);
  }
  int chosen = static_cast<int>(s_rep_phy[off1 - 1]);
  for (int s = off0; s < off1; ++s) {
    if (pos < my_quota_end[s]) {
      chosen = static_cast<int>(s_rep_phy[s]);
      break;
    }
  }
  return chosen;
}

// Warp-convergent aggregated atomic resolver for Multi-CTA remap (all 32 lanes
// in the warp MUST enter together; invalid lanes pass l = -1).
__device__ __forceinline__ int ptw_resolve_one_warp_agg(int l,
                                                        int num_logical,
                                                        const int* __restrict__ s_single_phy,
                                                        int* __restrict__ g_cursor,
                                                        const int* __restrict__ s_rep_off,
                                                        const int16_t* __restrict__ s_rep_phy,
                                                        const int* __restrict__ s_quota_end,
                                                        int lane,
                                                        unsigned lane_lt) {
  const bool in_range = (l >= 0 && l < num_logical);
  const int sp = in_range ? s_single_phy[l] : 0;
  const bool is_split = in_range && (sp < 0);
  const unsigned split_mask = __ballot_sync(kPtwFull, is_split);
  if (split_mask == 0u || !is_split) {
    return in_range ? sp : l;
  }
  const int r = -sp - 1;
  int pos;
#if __CUDA_ARCH__ >= 700
  const unsigned peers = __match_any_sync(split_mask, r);
  const int leader = __ffs(peers) - 1;
  const int rank_in_peers = __popc(peers & lane_lt);
  int base = 0;
  if (lane == leader) {
    base = atomicAdd(&g_cursor[r], __popc(peers));
  }
  pos = __shfl_sync(peers, base, leader) + rank_in_peers;
#else
  pos = atomicAdd(&g_cursor[r], 1);
#endif
  const int off0 = s_rep_off[r];
  const int off1 = s_rep_off[r + 1];
  if (off1 - off0 == 2) {
    return static_cast<int>(pos < s_quota_end[off0] ? s_rep_phy[off0] : s_rep_phy[off0 + 1]);
  }
  int chosen = static_cast<int>(s_rep_phy[off1 - 1]);
  for (int s = off0; s < off1; ++s) {
    if (pos < s_quota_end[s]) {
      chosen = static_cast<int>(s_rep_phy[s]);
      break;
    }
  }
  return chosen;
}

template <typename IdT>
__device__ __forceinline__ void ptw_lut_remap_grid(IdT* __restrict__ topk_ids,
                                                   const int* __restrict__ lut,
                                                   int64_t active_elems,
                                                   int64_t total_elems,
                                                   int num_logical,
                                                   int mask_padded,
                                                   int64_t gtid,
                                                   int64_t gstride) {
  if (active_elems > 0) {
    if constexpr (sizeof(IdT) == 4) {
      if ((active_elems & 3) == 0 && (reinterpret_cast<uintptr_t>(topk_ids) & 15) == 0) {
        const int64_t n4 = active_elems >> 2;
        int4* __restrict__ io4 = reinterpret_cast<int4*>(topk_ids);
        for (int64_t idx = gtid; idx < n4; idx += gstride) {
          const int4 v = io4[idx];
          io4[idx] = make_int4(ptw_lut_one(v.x, num_logical, lut),
                               ptw_lut_one(v.y, num_logical, lut),
                               ptw_lut_one(v.z, num_logical, lut),
                               ptw_lut_one(v.w, num_logical, lut));
        }
      } else {
        for (int64_t idx = gtid; idx < active_elems; idx += gstride) {
          const int l = static_cast<int>(topk_ids[idx]);
          if (l >= 0 && l < num_logical) {
            topk_ids[idx] = static_cast<IdT>(lut[l]);
          }
        }
      }
    } else {
      for (int64_t idx = gtid; idx < active_elems; idx += gstride) {
        const int64_t l64 = static_cast<int64_t>(topk_ids[idx]);
        if (l64 >= 0 && l64 < num_logical) {
          topk_ids[idx] = static_cast<IdT>(lut[static_cast<int>(l64)]);
        }
      }
    }
  }
  if (mask_padded != 0) {
    for (int64_t idx = active_elems + gtid; idx < total_elems; idx += gstride) {
      topk_ids[idx] = static_cast<IdT>(-1);
    }
  }
}

// Shared Stage 2 (overlapped NVLink P2P exchange + metadata preload) +
// Stage 3 (Constrained-First Warp-Register Tile Waterfill) +
// Pass 3 (Local-First Exact-Quota Slicing).
//
// Preconditions on entry:
//   - local_cnt[0..width-1] is populated and visible to all 512 threads (__syncthreads done).
//   - s_inbox has size >= num_ranks * width ints (may alias dead Stage-1 s_hist).
//
// Returns status code (broadcast via SMEM, synced on exit):
//   1 = failed/disabled (caller should run fallback_phy remap)
//   2 = succeeded & ALL experts have single destination on this rank (pure-LUT fast path!)
//   0 = succeeded with >= 1 split replicated expert on this rank
__device__ __forceinline__ int ptw_exchange_and_solve(
    int tid,
    int lane,
    int num_logical,
    int num_local_physical,
    int num_ranks,
    int rank,
    int top_k,
    int num_rep,
    int total_slots,
    int width,
    int tile_m_override,
    int tile_m_small,
    int tile_m_large,
    int tile_m_threshold,
    int wf_sweeps,
    bool skip_solve,
    long long timeout_ns,
    const int32_t* __restrict__ single_phy,
    const int32_t* __restrict__ rep_e,
    const int32_t* __restrict__ rep_off,
    const int32_t* __restrict__ rep_phy,
    const int32_t* __restrict__ rep_gpu,
    const int64_t* __restrict__ peer_buffers,
    int32_t* __restrict__ state,
    int32_t* __restrict__ status,
    const int* __restrict__ local_cnt,
    int* __restrict__ s_inbox,
    int* __restrict__ s_single_phy,
    int* __restrict__ s_rep_off,
    int16_t* __restrict__ s_rep_phy,
    int* __restrict__ my_quota_end) {
  __shared__ int global_cnt[kPtwMaxLogical];
  __shared__ int s_rep_e[kPtwMaxRep];
  __shared__ int s_rep_cnt[kPtwMaxRep];
  __shared__ int s_rep_q[kPtwMaxRep];
  __shared__ int s_rep_r[kPtwMaxRep];
  __shared__ uint16_t s_rep_mask[kPtwMaxRep];
  __shared__ int8_t s_rep_gpu[kPtwMaxRepSlots];
  __shared__ int8_t s_rep_g2s[kPtwMaxRep * kPtwMaxRanks];
  __shared__ int s_t[kPtwMaxRepSlots];
  __shared__ int16_t s_order[kPtwMaxRep];
  __shared__ int base_tok[kPtwMaxRanks];
  __shared__ int base_tile[kPtwMaxRanks];
  __shared__ int failed;
  __shared__ int has_split;
  __shared__ int total_global_elems_s;
  __shared__ int eff_tile_m_s;

  const bool disabled = state[1] >= kPtwMaxFailures;
  if (tid == 0) {
    failed = disabled ? kPtwFailDisabled : 0;
    has_split = 0;
    total_global_elems_s = 0;
    eff_tile_m_s = 1;
    if (disabled && status != nullptr) status[0] = kPtwFailDisabled;
  }
  __syncthreads();

  if (disabled) {
    return 1;
  }

  const unsigned epoch = static_cast<unsigned>((state[0] + 1) & static_cast<int>(kPtwEpochMask));
  const int parity = static_cast<int>(epoch & 1u);
  const int groups = width / 4;

  // Step 2a: IMMEDIATELY push local histogram to all peers over NVLink so packets
  // fly in parallel while we preload placement metadata into SMEM below!
  for (int idx = tid; idx < num_ranks * groups; idx += kPtwThreads) {
    const int dst = idx / groups;
    const int g = idx - dst * groups;
    const int4 c4 = reinterpret_cast<const int4*>(local_cnt)[g];
    if (dst == rank) {
      if (c4.x >= kPtwValueMax || c4.y >= kPtwValueMax || c4.z >= kPtwValueMax || c4.w >= kPtwValueMax) {
        atomicOr(&failed, kPtwFailOverflow);
      }
      reinterpret_cast<int4*>(s_inbox + rank * width)[g] = c4;
      continue;
    }
    const int4 v = make_int4(ptw_pack_word(epoch, c4.x),
                             ptw_pack_word(epoch, c4.y),
                             ptw_pack_word(epoch, c4.z),
                             ptw_pack_word(epoch, c4.w));
    ptw_st4_relaxed_sys(
        reinterpret_cast<int*>(peer_buffers[dst]) + (parity * num_ranks + rank) * width + 4 * g, v);
  }

  // Step 2b: Overlapped metadata preload (100% hidden behind NVLink flight time).
  for (int i = tid; i < num_logical; i += kPtwThreads) {
    s_single_phy[i] = single_phy[i];
  }
  for (int i = tid; i < num_rep; i += kPtwThreads) {
    s_rep_e[i] = rep_e[i];
  }
  for (int i = tid; i <= num_rep; i += kPtwThreads) {
    s_rep_off[i] = rep_off[i];
  }
  for (int i = tid; i < total_slots; i += kPtwThreads) {
    s_rep_phy[i] = static_cast<int16_t>(rep_phy[i]);
    s_rep_gpu[i] = static_cast<int8_t>(rep_gpu[i]);
    s_t[i] = 0;
  }
  for (int i = tid; i < num_rep * kPtwMaxRanks; i += kPtwThreads) {
    s_rep_g2s[i] = -1;
  }
  if (tid < kPtwMaxRanks) {
    base_tok[tid] = 0;
    base_tile[tid] = 0;
  }
  __syncthreads();

  for (int i = tid; i < num_rep; i += kPtwThreads) {
    const int off0 = s_rep_off[i];
    const int off1 = s_rep_off[i + 1];
    unsigned msk = 0u;
    for (int s = off0; s < off1; ++s) {
      const int g = static_cast<int>(s_rep_gpu[s]);
      if (g >= 0 && g < num_ranks) {
        msk |= (1u << g);
        s_rep_g2s[i * kPtwMaxRanks + g] = static_cast<int8_t>(s - off0);
      }
    }
    s_rep_mask[i] = static_cast<uint16_t>(msk);
  }

  // Step 2c: Poll peer NVLink inbox (most/all words already landed during Step 2b).
  const int* inbox = reinterpret_cast<const int*>(peer_buffers[rank]) + parity * num_ranks * width;
  volatile int* failed_v = &failed;
  const unsigned long long start = ptw_globaltimer();
  for (int idx = tid; idx < num_ranks * groups; idx += kPtwThreads) {
    const int src = idx / groups;
    const int g = idx - src * groups;
    if (src == rank) continue;
    int4 v;
    int bad = 0;
    int spins = 0;
    while (true) {
      v = ptw_ld4_relaxed_sys(inbox + src * width + 4 * g);
      const int a = ptw_word_state(v.x, epoch);
      const int b = ptw_word_state(v.y, epoch);
      const int c = ptw_word_state(v.z, epoch);
      const int d = ptw_word_state(v.w, epoch);
      if ((a | b | c | d) == 0) break;
      if (a > 0 || b > 0 || c > 0 || d > 0) {
        bad = kPtwFailOverwritten;
      } else if (*failed_v != 0) {
        bad = -1;
      } else if (static_cast<long long>(ptw_globaltimer() - start) > timeout_ns) {
        bad = kPtwFailTimeout;
      }
      if (bad != 0) break;
      if (++spins > 4) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
      }
    }
    if (bad > 0 && atomicOr(&failed, bad) == 0) {
      printf(
          "evenmoe p2p_tile_waterfill: P2P exchange failed on rank %d (epoch %u, peer %d, reason %d); "
          "falling back to local/affinity LUT\n",
          rank, epoch, src, bad);
    }
    if (bad != 0) continue;
    const int x0 = static_cast<int>(static_cast<unsigned>(v.x) & kPtwValueMask);
    const int x1 = static_cast<int>(static_cast<unsigned>(v.y) & kPtwValueMask);
    const int x2 = static_cast<int>(static_cast<unsigned>(v.z) & kPtwValueMask);
    const int x3 = static_cast<int>(static_cast<unsigned>(v.w) & kPtwValueMask);
    if (x0 >= kPtwValueMax || x1 >= kPtwValueMax || x2 >= kPtwValueMax || x3 >= kPtwValueMax) {
      atomicOr(&failed, kPtwFailOverflow);
    }
    reinterpret_cast<int4*>(s_inbox + src * width)[g] = make_int4(x0, x1, x2, x3);
  }
  __syncthreads();

  if (tid == 0) {
    if (status != nullptr) status[0] = failed;
    state[0] = static_cast<int>(epoch);
    state[1] = (failed & (kPtwFailTimeout | kPtwFailOverwritten)) ? state[1] + 1 : 0;
    if (state[1] == kPtwMaxFailures) {
      printf(
          "evenmoe p2p_tile_waterfill: WARNING rank %d disables P2P exchange after %d consecutive failures\n",
          rank, kPtwMaxFailures);
    }
  }
  __syncthreads();

  if (failed != 0) {
    return 1;
  }
  // Idle rank (active_elems == 0): P2P epoch exchange succeeded; nothing to remap.
  if (skip_solve) {
    return 2;
  }

  // Parallel reduction across ranks -> global_cnt[e] and total_global_elems_s.
  int thread_tot = 0;
  for (int e = tid; e < num_logical; e += kPtwThreads) {
    int gsum = 0;
#pragma unroll
    for (int r = 0; r < kPtwMaxRanks; ++r) {
      if (r >= num_ranks) break;
      gsum += s_inbox[r * width + e];
    }
    global_cnt[e] = gsum;
    thread_tot += gsum;
  }
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    thread_tot += __shfl_xor_sync(kPtwFull, thread_tot, o);
  }
  if (lane == 0 && thread_tot > 0) {
    atomicAdd(&total_global_elems_s, thread_tot);
  }
  __syncthreads();

  // Compute deterministic in-kernel tile_m (identical on every EP rank).
  if (tid == 0) {
    int tm = tile_m_override;
    if (tm <= 0) {
      const int gtok = (top_k > 0) ? (total_global_elems_s / top_k) : 0;
      if (tile_m_small == 64 && tile_m_large == 240 && tile_m_threshold == 16384) {
        if (gtok <= 64) {
          tm = 16;
        } else if (gtok <= 2048) {
          tm = 64;
        } else if (gtok <= 6144) {
          tm = 128;
        } else if (gtok <= 12288) {
          tm = 192;
        } else if (gtok <= 20480) {
          tm = 128;
        } else if (gtok <= 40960) {
          tm = 192;
        } else {
          tm = 240;
        }
      } else {
        tm = (gtok >= tile_m_threshold) ? tile_m_large : tile_m_small;
      }
    }
    eff_tile_m_s = max(1, tm);
  }
  __syncthreads();
  const int eff_tile_m = eff_tile_m_s;

  // Accumulate base_tok and base_tile for single-GPU experts using exact eff_tile_m
  // (warp-aggregated via __match_any_sync to avoid 48-way SMEM atomic contention).
  static_assert(kPtwMaxLogical <= kPtwThreads, "kPtwMaxLogical must not exceed kPtwThreads");
  {
    int my_g = -1;
    int my_tk = 0;
    int my_tl = 0;
    if (tid < num_logical) {
      const int gsum = global_cnt[tid];
      const int sp = s_single_phy[tid];
      if (sp >= 0 && gsum > 0) {
        const int g = sp / num_local_physical;
        if (g >= 0 && g < num_ranks) {
          my_g = g;
          my_tk = gsum;
          my_tl = ptw_div_tile(gsum + eff_tile_m - 1, eff_tile_m);
        }
      }
    }
#if __CUDA_ARCH__ >= 700
    const unsigned act_m = __ballot_sync(kPtwFull, my_g >= 0);
    if (my_g >= 0) {
      const unsigned peers = __match_any_sync(act_m, my_g);
      const int leader = __ffs(peers) - 1;
      int sum_tk = 0;
      int sum_tl = 0;
      unsigned rem = peers;
      while (rem != 0u) {
        const int src = __ffs(rem) - 1;
        sum_tk += __shfl_sync(peers, my_tk, src);
        sum_tl += __shfl_sync(peers, my_tl, src);
        rem &= rem - 1u;
      }
      if (lane == leader) {
        atomicAdd(&base_tok[my_g], sum_tk);
        atomicAdd(&base_tile[my_g], sum_tl);
      }
    }
#else
    if (my_g >= 0) {
      atomicAdd(&base_tok[my_g], my_tk);
      atomicAdd(&base_tile[my_g], my_tl);
    }
#endif
  }
  for (int i = tid; i < num_rep; i += kPtwThreads) {
    const int c = global_cnt[s_rep_e[i]];
    s_rep_cnt[i] = c;
    const int q = ptw_div_tile(c, eff_tile_m);
    s_rep_q[i] = q;
    s_rep_r[i] = c - q * eff_tile_m;
    s_order[i] = static_cast<int16_t>(i);
  }
  __syncthreads();

  // ---------------- Stage 3: Constrained-First Warp-Register Tile Waterfill (Warp 0) ----------------
  if (tid < 32 && total_global_elems_s > 0) {
    const bool act_g = lane < num_ranks;
    const int tk_shift = (total_global_elems_s >= 65536) ? 3 : 0;

    if (num_rep <= 32) {
      unsigned key = 0u;
      if (lane < num_rep) {
        const int m = s_rep_off[lane + 1] - s_rep_off[lane];
        const unsigned c_clamped = static_cast<unsigned>(min(max(s_rep_cnt[lane], 0), 0x1FFFFFF));
        const unsigned is_constrained = (m < num_ranks) ? 1u : 0u;
        // Stable descending key: valid (bit 31), constrained-first (bit 30),
        // 25-bit count (bits 29..5), ascending expert tie-break (31 - lane, bits 4..0).
        key = (1u << 31) | (is_constrained << 30) | (c_clamped << 5) | static_cast<unsigned>(31 - lane);
      }
      int idx_v = lane;
      for (int k = 2; k <= 32; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
          const unsigned p_key = __shfl_xor_sync(kPtwFull, key, j);
          const int p_idx = __shfl_xor_sync(kPtwFull, idx_v, j);
          const bool dir = ((lane & k) == 0);
          const bool swap = ((lane & j) == 0) ? (dir ? (key < p_key) : (key > p_key))
                                              : (dir ? (key > p_key) : (key < p_key));
          if (swap) {
            key = p_key;
            idx_v = p_idx;
          }
        }
      }
      if (lane < num_rep) s_order[lane] = static_cast<int16_t>(idx_v);
    } else if (lane == 0) {
      int w = 0;
      for (int bucket = 0; bucket < 4; ++bucket) {
        const bool want_constrained = (bucket < 2);
        const bool want_heavy = ((bucket & 1) == 0);
        for (int i = 0; i < num_rep; ++i) {
          const bool is_c = (s_rep_off[i + 1] - s_rep_off[i]) < num_ranks;
          const bool is_h = s_rep_cnt[i] > eff_tile_m;
          if (is_c == want_constrained && is_h == want_heavy) {
            s_order[w++] = static_cast<int16_t>(i);
          }
        }
      }
    }
    __syncwarp();

    int my_tiles = act_g ? base_tile[lane] : 0;
    int my_toks = act_g ? base_tok[lane] : 0;

    // Register-cache sorted expert metadata across Warp 0 lanes when num_rep <= 32
    // (eliminates all 6-hop serial SMEM pointer chasing inside Pass 1 & Pass 2!).
    const bool use_reg_meta = (num_rep <= 32);
    int r_i = 0, r_c = 0, r_off0 = 0, r_m = 0, r_q = 0, r_r = 0, r_u = 0, r_v = 0;
    unsigned r_mask = 0u;
    if (use_reg_meta && lane < num_rep) {
      r_i = s_order[lane];
      r_c = s_rep_cnt[r_i];
      r_off0 = s_rep_off[r_i];
      r_m = s_rep_off[r_i + 1] - r_off0;
      r_q = s_rep_q[r_i];
      r_r = s_rep_r[r_i];
      r_mask = static_cast<unsigned>(s_rep_mask[r_i]);
      if (r_m == 2) {
        r_u = static_cast<int>(s_rep_gpu[r_off0]);
        r_v = static_cast<int>(s_rep_gpu[r_off0 + 1]);
      }
    }

    // Pass 1: Zero-spillover tile-aligned waterfill.
    for (int oi = 0; oi < num_rep; ++oi) {
      const int i = use_reg_meta ? __shfl_sync(kPtwFull, r_i, oi) : s_order[oi];
      const int c = use_reg_meta ? __shfl_sync(kPtwFull, r_c, oi) : s_rep_cnt[i];
      if (c <= 0) continue;
      const int off0 = use_reg_meta ? __shfl_sync(kPtwFull, r_off0, oi) : s_rep_off[i];
      const int m = use_reg_meta ? __shfl_sync(kPtwFull, r_m, oi) : (s_rep_off[i + 1] - off0);
      if (m <= 0) continue;
      const int q = use_reg_meta ? __shfl_sync(kPtwFull, r_q, oi) : s_rep_q[i];
      const int r = use_reg_meta ? __shfl_sync(kPtwFull, r_r, oi) : s_rep_r[i];

      if (m == 2) {
        const int u = use_reg_meta ? __shfl_sync(kPtwFull, r_u, oi) : static_cast<int>(s_rep_gpu[off0]);
        const int v = use_reg_meta ? __shfl_sync(kPtwFull, r_v, oi) : static_cast<int>(s_rep_gpu[off0 + 1]);
        if (u != v) {
          int tu = __shfl_sync(kPtwFull, my_tiles, u);
          int tv = __shfl_sync(kPtwFull, my_tiles, v);
          int ku = __shfl_sync(kPtwFull, my_toks, u);
          int kv = __shfl_sync(kPtwFull, my_toks, v);
          int add_u = 0;
          int add_v = 0;
          int dtl_u = 0;
          int dtl_v = 0;
          if (q > 0) {
            const int diff = q + tv - tu;
            int x;
            if (diff <= 0) {
              x = 0;
            } else if (diff >= 2 * q) {
              x = q;
            } else {
              x = diff >> 1;
              if ((diff & 1) != 0 && (ku + x * eff_tile_m <= kv + (q - 1 - x) * eff_tile_m)) x += 1;
            }
            const int y = q - x;
            add_u = x * eff_tile_m;
            add_v = y * eff_tile_m;
            dtl_u = x;
            dtl_v = y;
            tu += x;
            tv += y;
            ku += add_u;
            kv += add_v;
          }
          if (r > 0) {
            const int kus = ku >> tk_shift;
            const int kvs = kv >> tk_shift;
            const bool pick_u = (tu < tv) || (tu == tv && (kus < kvs || (kus == kvs && u < v)));
            if (pick_u) {
              add_u += r;
              dtl_u += 1;
            } else {
              add_v += r;
              dtl_v += 1;
            }
          }
          if (lane == u) {
            if (add_u > 0) {
              s_t[off0] = add_u;
              my_tiles += dtl_u;
              my_toks += add_u;
            }
          } else if (lane == v) {
            if (add_v > 0) {
              s_t[off0 + 1] = add_v;
              my_tiles += dtl_v;
              my_toks += add_v;
            }
          }
          continue;
        }
      }

      const unsigned mask = use_reg_meta ? __shfl_sync(kPtwFull, r_mask, oi) : static_cast<unsigned>(s_rep_mask[i]);
      const bool in_e = act_g && (((mask >> lane) & 1u) != 0u);

      if (q > 0) {
        int q_rem = q;
        for (int step = 0; step < m && q_rem > 0; ++step) {
          const unsigned min_tl =
              __reduce_min_sync(kPtwFull, in_e ? static_cast<unsigned>(my_tiles) : kPtwFull);
          const bool at_min = in_e && (static_cast<unsigned>(my_tiles) == min_tl);
          const unsigned min_mask = __ballot_sync(kPtwFull, at_min);
          const int n_min = __popc(min_mask);
          const unsigned next_tl =
              __reduce_min_sync(kPtwFull, (in_e && !at_min) ? static_cast<unsigned>(my_tiles) : kPtwFull);
          int add = 0;
          if (next_tl == kPtwFull || static_cast<long long>(next_tl - min_tl) * n_min >= q_rem) {
            const int base_add = ptw_div_small(q_rem, n_min);
            const int extra = q_rem - base_add * n_min;
            if (at_min) add = base_add;
            if (extra > 0) {
              unsigned rem_mask = min_mask;
              for (int ex = 0; ex < extra; ++ex) {
                const bool cand = ((rem_mask >> lane) & 1u) != 0u;
                const unsigned tk_key = cand ? ptw_pack_key(0, my_toks, tk_shift, lane) : kPtwFull;
                const int pick = static_cast<int>(__reduce_min_sync(kPtwFull, tk_key) & 15u);
                if (lane == pick) add += 1;
                rem_mask &= ~(1u << pick);
              }
            }
            q_rem = 0;
          } else {
            const int gap = static_cast<int>(next_tl - min_tl);
            if (at_min) add = gap;
            q_rem -= gap * n_min;
          }
          if (add > 0) {
            const int j = static_cast<int>(s_rep_g2s[i * kPtwMaxRanks + lane]);
            s_t[off0 + j] += add * eff_tile_m;
            my_tiles += add;
            my_toks += add * eff_tile_m;
          }
        }
      }

      if (r > 0) {
        const unsigned key = in_e ? ptw_pack_key(my_tiles, my_toks, tk_shift, lane) : kPtwFull;
        const int best_g = static_cast<int>(__reduce_min_sync(kPtwFull, key) & 15u);
        if (lane == best_g) {
          const int j = static_cast<int>(s_rep_g2s[i * kPtwMaxRanks + lane]);
          s_t[off0 + j] += r;
          my_tiles += 1;
          my_toks += r;
        }
      }
    }

    // Pass 2: Adaptive warp-register tile refinement sweeps.
    // Skip Pass 2 completely whenever Pass 1 already achieved optimal tile spread
    // (max_tiles - min_tiles <= 1, where no integer tile-count reduction is possible).
    const int tile_sweeps = (wf_sweeps >= 0 && wf_sweeps <= 4) ? wf_sweeps : 1;
    for (int sw = 0; sw < tile_sweeps; ++sw) {
      const int g_max_tl = __reduce_max_sync(kPtwFull, act_g ? my_tiles : 0);
      const int g_min_tl = __reduce_min_sync(kPtwFull, act_g ? my_tiles : 0x7FFFFFFF);
      if (g_max_tl - g_min_tl <= 1) break;
      __syncwarp(kPtwFull);
      int any_imp = 0;
      for (int oi = 0; oi < num_rep; ++oi) {
        const int i = use_reg_meta ? __shfl_sync(kPtwFull, r_i, oi) : s_order[oi];
        const int c = use_reg_meta ? __shfl_sync(kPtwFull, r_c, oi) : s_rep_cnt[i];
        if (c <= 0) continue;
        const int off0 = use_reg_meta ? __shfl_sync(kPtwFull, r_off0, oi) : s_rep_off[i];
        const int m = use_reg_meta ? __shfl_sync(kPtwFull, r_m, oi) : (s_rep_off[i + 1] - off0);
        if (m <= 1) continue;

        if (m == 2) {
          const int u = use_reg_meta ? __shfl_sync(kPtwFull, r_u, oi) : static_cast<int>(s_rep_gpu[off0]);
          const int v = use_reg_meta ? __shfl_sync(kPtwFull, r_v, oi) : static_cast<int>(s_rep_gpu[off0 + 1]);
          if (u != v) {
            const int tu = __shfl_sync(kPtwFull, my_tiles, u);
            const int tv = __shfl_sync(kPtwFull, my_tiles, v);
            if (tu == tv) continue;
            const int ku = __shfl_sync(kPtwFull, my_toks, u);
            const int kv = __shfl_sync(kPtwFull, my_toks, v);
            if (c <= eff_tile_m) {
              const bool on_u = s_t[off0] > 0;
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
                  s_t[on_u ? off0 : off0 + 1] -= c;
                  my_tiles -= 1;
                  my_toks -= c;
                } else if (lane == dg) {
                  s_t[on_u ? off0 + 1 : off0] += c;
                  my_tiles += 1;
                  my_toks += c;
                }
                any_imp = 1;
              }
            } else {
              const bool u_heavier = (tu > tv);
              const int sg = u_heavier ? u : v;
              const int dg = u_heavier ? v : u;
              const int stl = u_heavier ? tu : tv;
              const int stk = u_heavier ? ku : kv;
              const int dtl = u_heavier ? tv : tu;
              const int dtk = u_heavier ? kv : ku;
              const int s_slot = u_heavier ? off0 : off0 + 1;
              const int d_slot = u_heavier ? off0 + 1 : off0;
              int delta = (stl - dtl) >> 1;
              if (delta == 0 && stl == dtl + 1 && dtk + eff_tile_m < stk) delta = 1;
              if (delta > 0) {
                const int avail = ptw_div_tile(s_t[s_slot], eff_tile_m);
                if (delta > avail) delta = avail;
                if (delta > 0) {
                  const int dtok = delta * eff_tile_m;
                  if (lane == sg) {
                    s_t[s_slot] -= dtok;
                    my_tiles -= delta;
                    my_toks -= dtok;
                  } else if (lane == dg) {
                    s_t[d_slot] += dtok;
                    my_tiles += delta;
                    my_toks += dtok;
                  }
                  any_imp = 1;
                }
              }
            }
            continue;
          }
        }

        const unsigned mask = use_reg_meta ? __shfl_sync(kPtwFull, r_mask, oi) : static_cast<unsigned>(s_rep_mask[i]);
        const bool in_e = act_g && (((mask >> lane) & 1u) != 0u);
        const int max_tl_e = __reduce_max_sync(kPtwFull, in_e ? my_tiles : 0);
        const int min_tl_e = __reduce_min_sync(kPtwFull, in_e ? my_tiles : 0x7FFFFFFF);
        if (max_tl_e <= min_tl_e) continue;

        const int j = in_e ? static_cast<int>(s_rep_g2s[i * kPtwMaxRanks + lane]) : -1;
        const int cur_val = in_e ? s_t[off0 + j] : 0;

        if (c <= eff_tile_m) {
          const unsigned src_mask = __ballot_sync(kPtwFull, in_e && cur_val > 0);
          if (src_mask == 0u) continue;
          const int sg = __ffs(src_mask) - 1;
          const unsigned dst_key = (in_e && lane != sg) ? ptw_pack_key(my_tiles, my_toks, tk_shift, lane) : kPtwFull;
          const int dg = static_cast<int>(__reduce_min_sync(kPtwFull, dst_key) & 15u);
          if (dg == sg) continue;
          const int stl = __shfl_sync(kPtwFull, my_tiles, sg);
          const int stk = __shfl_sync(kPtwFull, my_toks, sg);
          const int dtl = __shfl_sync(kPtwFull, my_tiles, dg);
          const int dtk = __shfl_sync(kPtwFull, my_toks, dg);
          const int old_mtl = max(stl, dtl);
          const int new_mtl = max(stl - 1, dtl + 1);
          const int old_mtk = max(stk, dtk);
          const int new_mtk = max(stk - c, dtk + c);
          if (new_mtl < old_mtl || (new_mtl == old_mtl && new_mtk < old_mtk)) {
            if (lane == sg) {
              s_t[off0 + j] -= c;
              my_tiles -= 1;
              my_toks -= c;
            } else if (lane == dg) {
              s_t[off0 + j] += c;
              my_tiles += 1;
              my_toks += c;
            }
            any_imp = 1;
          }
        } else {
          const bool is_donor = in_e && (cur_val >= eff_tile_m);
          const unsigned src_key = is_donor ? ptw_pack_key(my_tiles, my_toks, tk_shift, lane) : 0u;
          const unsigned max_src = __reduce_max_sync(kPtwFull, src_key);
          if (max_src == 0u) continue;
          const int sg = static_cast<int>(max_src & 15u);
          const unsigned dst_key = in_e ? ptw_pack_key(my_tiles, my_toks, tk_shift, lane) : kPtwFull;
          const int dg = static_cast<int>(__reduce_min_sync(kPtwFull, dst_key) & 15u);
          if (sg == dg) continue;
          const int stl = __shfl_sync(kPtwFull, my_tiles, sg);
          const int stk = __shfl_sync(kPtwFull, my_toks, sg);
          const int dtl = __shfl_sync(kPtwFull, my_tiles, dg);
          const int dtk = __shfl_sync(kPtwFull, my_toks, dg);
          int delta = (stl - dtl) >> 1;
          if (delta == 0 && stl == dtl + 1 && dtk + eff_tile_m < stk) delta = 1;
          if (delta > 0) {
            const int s_val = __shfl_sync(kPtwFull, cur_val, sg);
            const int avail = ptw_div_tile(s_val, eff_tile_m);
            if (delta > avail) delta = avail;
            if (delta > 0) {
              const int dtok = delta * eff_tile_m;
              if (lane == sg) {
                s_t[off0 + j] -= dtok;
                my_tiles -= delta;
                my_toks -= dtok;
              } else if (lane == dg) {
                s_t[off0 + j] += dtok;
                my_tiles += delta;
                my_toks += dtok;
              }
              any_imp = 1;
            }
          }
        }
      }
      if (any_imp == 0) break;
      if (sw + 1 < tile_sweeps) __syncwarp(kPtwFull);
    }
  }
  __syncthreads();

  // ---------------- Pass 3: Parallel Local-First Exact-Quota Slicing ----------------
  for (int i = tid; i < num_rep; i += kPtwThreads) {
    const int e = s_rep_e[i];
    const int off0 = s_rep_off[i];
    const int off1 = s_rep_off[i + 1];
    const int my_c = s_inbox[rank * width + e];
    if (my_c <= 0) {
      for (int s = off0; s < off1; ++s) my_quota_end[s] = 0;
      s_single_phy[e] = static_cast<int>(s_rep_phy[off0]);
      continue;
    }
    int my_sur_start = 0;
    int my_loc = 0;
    int my_sur = 0;
    for (int r = 0; r < num_ranks; ++r) {
      const int cr = s_inbox[r * width + e];
      const int sr = static_cast<int>(s_rep_g2s[i * kPtwMaxRanks + r]);
      const int qr = (sr >= 0) ? s_t[off0 + sr] : 0;
      const int loc_r = min(cr, qr);
      const int sur_r = cr - loc_r;
      if (r < rank) {
        my_sur_start += sur_r;
      } else if (r == rank) {
        my_loc = loc_r;
        my_sur = sur_r;
      }
    }
    const int my_sur_end = my_sur_start + my_sur;
    int def_acc = 0;
    int acc = 0;
    int sole_phy = -1;
    int n_nz = 0;
    for (int s = off0; s < off1; ++s) {
      const int g = static_cast<int>(s_rep_gpu[s]);
      const int qg = s_t[s];
      const int cg = (g >= 0 && g < num_ranks) ? s_inbox[g * width + e] : 0;
      const int def_s = qg - min(cg, qg);
      int send_s = 0;
      if (def_s > 0 && my_sur > 0) {
        const int lo = max(my_sur_start, def_acc);
        const int hi = min(my_sur_end, def_acc + def_s);
        if (hi > lo) send_s += (hi - lo);
      }
      def_acc += def_s;
      if (g == rank) {
        send_s += my_loc;
      }
      if (send_s > 0) {
        sole_phy = static_cast<int>(s_rep_phy[s]);
        ++n_nz;
      }
      acc += send_s;
      my_quota_end[s] = (s == off1 - 1) ? my_c : acc;
    }
    if (n_nz <= 1) {
      s_single_phy[e] = (n_nz == 1) ? sole_phy : static_cast<int>(s_rep_phy[off0]);
    } else {
      atomicOr(&has_split, 1);
    }
  }
  __syncthreads();

  return (has_split == 0) ? 2 : 0;
}

// ======================= Path A: Single-CTA Fused Kernel (<= 4096 elems) =======================
template <typename IdT>
__global__ void __launch_bounds__(kPtwThreads, 1) p2p_tile_waterfill_inplace_kernel(
    IdT* __restrict__ topk_ids,
    int64_t num_tokens,
    int top_k,
    const int32_t* __restrict__ num_token_non_padded,
    const int32_t* __restrict__ single_phy,
    const int32_t* __restrict__ fallback_phy,
    const int32_t* __restrict__ rep_e,
    const int32_t* __restrict__ rep_off,
    const int32_t* __restrict__ rep_phy,
    const int32_t* __restrict__ rep_gpu,
    const int32_t* __restrict__ meta,
    const int64_t* __restrict__ peer_buffers,
    int32_t* __restrict__ state,
    int32_t* __restrict__ status,
    int num_logical,
    int num_local_physical,
    int num_ranks,
    int rank,
    int tile_m_override,
    int tile_m_small,
    int tile_m_large,
    int tile_m_threshold,
    int wf_sweeps,
    int mask_padded,
    int skip_exchange,
    long long timeout_ns) {
  device::PDLWaitPrimary<true>();

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int64_t total_elems = num_tokens * static_cast<int64_t>(top_k);

  int64_t nv = num_token_non_padded != nullptr ? static_cast<int64_t>(num_token_non_padded[0]) : num_tokens;
  nv = nv < 0 ? 0 : (nv > num_tokens ? num_tokens : nv);
  const int64_t active_elems = nv * static_cast<int64_t>(top_k);

  const int num_rep = meta[0];
  const int total_slots = meta[1];

  if (skip_exchange != 0 || peer_buffers == nullptr || num_ranks <= 1 || num_rep <= 0 || num_rep > kPtwMaxRep ||
      total_slots <= 0 || total_slots > kPtwMaxRepSlots) {
    ptw_lut_remap_grid(topk_ids, fallback_phy, active_elems, total_elems, num_logical, mask_padded, tid, kPtwThreads);
    device::PDLTriggerSecondary<true>();
    return;
  }

  const int width = ptw_payload_width(num_logical);
  extern __shared__ int dyn_smem[];
  int* s_hist = dyn_smem;
  int* s_inbox = dyn_smem;

  __shared__ __align__(16) int local_cnt[kPtwMaxLogical];
  __shared__ int s_single_phy[kPtwMaxLogical];
  __shared__ int s_rep_off[kPtwMaxRep + 1];
  __shared__ int16_t s_rep_phy[kPtwMaxRepSlots];
  __shared__ int my_quota_end[kPtwMaxRepSlots];
  __shared__ int s_cursor[kPtwMaxRep];

  // ---------------- Stage 1: Local Counting (zero-work bypass when active_elems == 0) ----------------
  if (active_elems <= 0) {
    for (int e = tid; e < width; e += kPtwThreads) {
      local_cnt[e] = 0;
    }
  } else {
    const int hist_len = kPtwSmallHistBanks * width;
    for (int i = tid; i < hist_len; i += kPtwThreads) {
      s_hist[i] = 0;
    }
    __syncthreads();

    int* my_bank = s_hist + (warp_id & (kPtwSmallHistBanks - 1)) * width;
    if constexpr (sizeof(IdT) == 4) {
      if ((active_elems & 3) == 0 && (reinterpret_cast<uintptr_t>(topk_ids) & 15) == 0) {
        const int64_t n4 = active_elems >> 2;
        const int4* __restrict__ in4 = reinterpret_cast<const int4*>(topk_ids);
        for (int64_t idx = tid; idx < n4; idx += kPtwThreads) {
          const int4 v = in4[idx];
          if (v.x >= 0 && v.x < num_logical) atomicAdd(&my_bank[v.x], 1);
          if (v.y >= 0 && v.y < num_logical) atomicAdd(&my_bank[v.y], 1);
          if (v.z >= 0 && v.z < num_logical) atomicAdd(&my_bank[v.z], 1);
          if (v.w >= 0 && v.w < num_logical) atomicAdd(&my_bank[v.w], 1);
        }
      } else {
        for (int64_t idx = tid; idx < active_elems; idx += kPtwThreads) {
          const int l = static_cast<int>(topk_ids[idx]);
          if (l >= 0 && l < num_logical) atomicAdd(&my_bank[l], 1);
        }
      }
    } else {
      for (int64_t idx = tid; idx < active_elems; idx += kPtwThreads) {
        const int64_t l64 = static_cast<int64_t>(topk_ids[idx]);
        if (l64 >= 0 && l64 < num_logical) atomicAdd(&my_bank[static_cast<int>(l64)], 1);
      }
    }
    __syncthreads();

    for (int e = tid; e < width; e += kPtwThreads) {
      int sum = 0;
      if (e < num_logical) {
#pragma unroll
        for (int b = 0; b < kPtwSmallHistBanks; ++b) {
          sum += s_hist[b * width + e];
        }
      }
      local_cnt[e] = sum;
    }
  }
  for (int i = tid; i < num_rep; i += kPtwThreads) {
    s_cursor[i] = 0;
  }
  __syncthreads();

  const int plan_rc = ptw_exchange_and_solve(
      tid, lane, num_logical, num_local_physical, num_ranks, rank, top_k, num_rep, total_slots, width,
      tile_m_override, tile_m_small, tile_m_large, tile_m_threshold, wf_sweeps, (active_elems <= 0), timeout_ns,
      single_phy, rep_e, rep_off, rep_phy, rep_gpu, peer_buffers, state, status,
      local_cnt, s_inbox, s_single_phy, s_rep_off, s_rep_phy, my_quota_end);

  if (plan_rc == 1) {
    ptw_lut_remap_grid(topk_ids, fallback_phy, active_elems, total_elems, num_logical, mask_padded, tid, kPtwThreads);
    device::PDLTriggerSecondary<true>();
    return;
  }

  // ---------------- Stage 4: In-Place Remap + Fused Mask-Padded ----------------
  if (plan_rc == 2) {
    ptw_lut_remap_grid(topk_ids, s_single_phy, active_elems, total_elems, num_logical, mask_padded, tid, kPtwThreads);
    device::PDLTriggerSecondary<true>();
    return;
  }

  if (active_elems > 0) {
    if constexpr (sizeof(IdT) == 4) {
      if ((active_elems & 3) == 0 && (reinterpret_cast<uintptr_t>(topk_ids) & 15) == 0) {
        const int64_t n4 = active_elems >> 2;
        int4* __restrict__ io4 = reinterpret_cast<int4*>(topk_ids);
        for (int64_t idx = tid; idx < n4; idx += kPtwThreads) {
          const int4 v = io4[idx];
          io4[idx] = make_int4(
              ptw_resolve_one_smem(v.x, num_logical, s_single_phy, s_cursor, s_rep_off, s_rep_phy, my_quota_end),
              ptw_resolve_one_smem(v.y, num_logical, s_single_phy, s_cursor, s_rep_off, s_rep_phy, my_quota_end),
              ptw_resolve_one_smem(v.z, num_logical, s_single_phy, s_cursor, s_rep_off, s_rep_phy, my_quota_end),
              ptw_resolve_one_smem(v.w, num_logical, s_single_phy, s_cursor, s_rep_off, s_rep_phy, my_quota_end));
        }
      } else {
        for (int64_t idx = tid; idx < active_elems; idx += kPtwThreads) {
          const int l = static_cast<int>(topk_ids[idx]);
          topk_ids[idx] = static_cast<IdT>(
              ptw_resolve_one_smem(l, num_logical, s_single_phy, s_cursor, s_rep_off, s_rep_phy, my_quota_end));
        }
      }
    } else {
      for (int64_t idx = tid; idx < active_elems; idx += kPtwThreads) {
        const int64_t l64 = static_cast<int64_t>(topk_ids[idx]);
        if (l64 >= 0 && l64 < num_logical) {
          topk_ids[idx] = static_cast<IdT>(ptw_resolve_one_smem(
              static_cast<int>(l64), num_logical, s_single_phy, s_cursor, s_rep_off, s_rep_phy, my_quota_end));
        }
      }
    }
  }
  if (mask_padded != 0) {
    for (int64_t idx = active_elems + tid; idx < total_elems; idx += kPtwThreads) {
      topk_ids[idx] = static_cast<IdT>(-1);
    }
  }
  device::PDLTriggerSecondary<true>();
}

// ======================= Path B: PDL-Chained 3-Kernel Multi-CTA Pipeline (> 4096 elems) =======================

// Kernel 1: Multi-CTA 4-bank SMEM Histogram -> global scratch_local_cnt[0..num_logical-1]
template <typename IdT>
__global__ void __launch_bounds__(kPtwMultiCtaBlock, 2) ptw_count_multi_cta_kernel(
    const IdT* __restrict__ topk_ids,
    int64_t num_tokens,
    int top_k,
    const int32_t* __restrict__ num_token_non_padded,
    const int32_t* __restrict__ meta,
    const int64_t* __restrict__ peer_buffers,
    int32_t* __restrict__ scratch,
    int num_logical,
    int num_ranks,
    int skip_exchange) {
  device::PDLWaitPrimary<true>();

  const int num_rep = meta[0];
  const int total_slots = meta[1];
  if (skip_exchange != 0 || peer_buffers == nullptr || num_ranks <= 1 || num_rep <= 0 || num_rep > kPtwMaxRep ||
      total_slots <= 0 || total_slots > kPtwMaxRepSlots) {
    device::PDLTriggerSecondary<true>();
    return;
  }

  int64_t nv = num_token_non_padded != nullptr ? static_cast<int64_t>(num_token_non_padded[0]) : num_tokens;
  nv = nv < 0 ? 0 : (nv > num_tokens ? num_tokens : nv);
  const int64_t active_elems = nv * static_cast<int64_t>(top_k);
  if (active_elems <= 0) {
    device::PDLTriggerSecondary<true>();
    return;
  }

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int width = ptw_payload_width(num_logical);
  extern __shared__ int s_hist[];
  const int hist_len = kPtwMultiCountBanks * width;
  for (int i = tid; i < hist_len; i += kPtwMultiCtaBlock) {
    s_hist[i] = 0;
  }
  __syncthreads();

  int* my_bank = s_hist + (warp_id & (kPtwMultiCountBanks - 1)) * width;
  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * kPtwMultiCtaBlock + tid;
  const int64_t gstride = static_cast<int64_t>(gridDim.x) * kPtwMultiCtaBlock;

  if constexpr (sizeof(IdT) == 4) {
    if ((active_elems & 3) == 0 && (reinterpret_cast<uintptr_t>(topk_ids) & 15) == 0) {
      const int64_t n4 = active_elems >> 2;
      const int4* __restrict__ in4 = reinterpret_cast<const int4*>(topk_ids);
      for (int64_t idx = gtid; idx < n4; idx += gstride) {
        const int4 v = in4[idx];
        if (v.x >= 0 && v.x < num_logical) atomicAdd(&my_bank[v.x], 1);
        if (v.y >= 0 && v.y < num_logical) atomicAdd(&my_bank[v.y], 1);
        if (v.z >= 0 && v.z < num_logical) atomicAdd(&my_bank[v.z], 1);
        if (v.w >= 0 && v.w < num_logical) atomicAdd(&my_bank[v.w], 1);
      }
    } else {
      for (int64_t idx = gtid; idx < active_elems; idx += gstride) {
        const int l = static_cast<int>(topk_ids[idx]);
        if (l >= 0 && l < num_logical) atomicAdd(&my_bank[l], 1);
      }
    }
  } else {
    for (int64_t idx = gtid; idx < active_elems; idx += gstride) {
      const int64_t l64 = static_cast<int64_t>(topk_ids[idx]);
      if (l64 >= 0 && l64 < num_logical) atomicAdd(&my_bank[static_cast<int>(l64)], 1);
    }
  }
  __syncthreads();

  int* g_local_cnt = scratch + kPtwScrLocalCntOff;
  for (int e = tid; e < num_logical; e += kPtwMultiCtaBlock) {
    int sum = 0;
#pragma unroll
    for (int b = 0; b < kPtwMultiCountBanks; ++b) {
      sum += s_hist[b * width + e];
    }
    if (sum > 0) {
      atomicAdd(&g_local_cnt[e], sum);
    }
  }
  device::PDLTriggerSecondary<true>();
}

// Kernel 2: Single-CTA P2P Exchange + Tile Waterfill + Local-First Slicing
// Reads & immediately clears scratch_local_cnt so zero external memset is ever needed.
__global__ void __launch_bounds__(kPtwThreads, 1) ptw_exchange_solve_kernel(
    int top_k,
    const int32_t* __restrict__ single_phy,
    const int32_t* __restrict__ rep_e,
    const int32_t* __restrict__ rep_off,
    const int32_t* __restrict__ rep_phy,
    const int32_t* __restrict__ rep_gpu,
    const int32_t* __restrict__ meta,
    const int64_t* __restrict__ peer_buffers,
    int32_t* __restrict__ state,
    int32_t* __restrict__ status,
    int32_t* __restrict__ scratch,
    int num_logical,
    int num_local_physical,
    int num_ranks,
    int rank,
    int tile_m_override,
    int tile_m_small,
    int tile_m_large,
    int tile_m_threshold,
    int wf_sweeps,
    int skip_exchange,
    long long timeout_ns) {
  device::PDLWaitPrimary<true>();

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int width = ptw_payload_width(num_logical);

  int* g_local_cnt = scratch + kPtwScrLocalCntOff;
  int* plan_single_phy = scratch + kPtwScrSinglePhyOff;
  int* plan_quota_end = scratch + kPtwScrQuotaEndOff;
  int* plan_cursor = scratch + kPtwScrCursorOff;
  int* plan_status = scratch + kPtwScrStatusOff;

  __shared__ __align__(16) int local_cnt[kPtwMaxLogical];
  __shared__ int any_local_nz;
  if (tid == 0) any_local_nz = 0;
  __syncthreads();
  // Always consume and immediately clear scratch_local_cnt BEFORE any early return.
  int my_nz = 0;
  for (int e = tid; e < width; e += kPtwThreads) {
    const int v = (e < num_logical) ? g_local_cnt[e] : 0;
    local_cnt[e] = v;
    if (v != 0) my_nz = 1;
    if (e < num_logical && v != 0) {
      g_local_cnt[e] = 0;
    }
  }
  if (my_nz != 0) atomicOr(&any_local_nz, 1);
  __syncthreads();

  const int num_rep = meta[0];
  const int total_slots = meta[1];
  if (skip_exchange != 0 || peer_buffers == nullptr || num_ranks <= 1 || num_rep <= 0 || num_rep > kPtwMaxRep ||
      total_slots <= 0 || total_slots > kPtwMaxRepSlots) {
    if (tid == 0) plan_status[0] = 1;
    device::PDLTriggerSecondary<true>();
    return;
  }

  extern __shared__ int s_inbox[];
  __shared__ int s_single_phy[kPtwMaxLogical];
  __shared__ int s_rep_off[kPtwMaxRep + 1];
  __shared__ int16_t s_rep_phy[kPtwMaxRepSlots];
  __shared__ int my_quota_end[kPtwMaxRepSlots];

  const int plan_rc = ptw_exchange_and_solve(
      tid, lane, num_logical, num_local_physical, num_ranks, rank, top_k, num_rep, total_slots, width,
      tile_m_override, tile_m_small, tile_m_large, tile_m_threshold, wf_sweeps, (any_local_nz == 0), timeout_ns,
      single_phy, rep_e, rep_off, rep_phy, rep_gpu, peer_buffers, state, status,
      local_cnt, s_inbox, s_single_phy, s_rep_off, s_rep_phy, my_quota_end);

  if (plan_rc == 1) {
    if (tid == 0) plan_status[0] = 1;
    device::PDLTriggerSecondary<true>();
    return;
  }

  for (int e = tid; e < num_logical; e += kPtwThreads) {
    plan_single_phy[e] = s_single_phy[e];
  }
  if (plan_rc == 0) {
    for (int s = tid; s < total_slots; s += kPtwThreads) {
      plan_quota_end[s] = my_quota_end[s];
    }
    for (int i = tid; i < num_rep; i += kPtwThreads) {
      plan_cursor[i] = 0;
    }
  }
  if (tid == 0) {
    plan_status[0] = plan_rc;
  }
  device::PDLTriggerSecondary<true>();
}

// Kernel 3: Multi-CTA Warp-Aggregated Remap + Fused Mask-Padded
template <typename IdT>
__global__ void __launch_bounds__(kPtwMultiCtaBlock, 2) ptw_remap_multi_cta_kernel(
    IdT* __restrict__ topk_ids,
    int64_t num_tokens,
    int top_k,
    const int32_t* __restrict__ num_token_non_padded,
    const int32_t* __restrict__ fallback_phy,
    const int32_t* __restrict__ rep_off,
    const int32_t* __restrict__ rep_phy,
    const int32_t* __restrict__ meta,
    int32_t* __restrict__ scratch,
    int num_logical,
    int mask_padded) {
  device::PDLWaitPrimary<true>();

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const unsigned lane_lt = (1u << lane) - 1u;
  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * kPtwMultiCtaBlock + tid;
  const int64_t gstride = static_cast<int64_t>(gridDim.x) * kPtwMultiCtaBlock;
  const int64_t total_elems = num_tokens * static_cast<int64_t>(top_k);

  int64_t nv = num_token_non_padded != nullptr ? static_cast<int64_t>(num_token_non_padded[0]) : num_tokens;
  nv = nv < 0 ? 0 : (nv > num_tokens ? num_tokens : nv);
  const int64_t active_elems = nv * static_cast<int64_t>(top_k);

  const int* plan_single_phy = scratch + kPtwScrSinglePhyOff;
  const int* plan_quota_end = scratch + kPtwScrQuotaEndOff;
  int* plan_cursor = scratch + kPtwScrCursorOff;
  const int plan_rc = scratch[kPtwScrStatusOff];

  __shared__ int s_single_phy[kPtwMaxLogical];

  if (plan_rc == 1) {
    for (int e = tid; e < num_logical; e += kPtwMultiCtaBlock) {
      s_single_phy[e] = fallback_phy[e];
    }
    __syncthreads();
    ptw_lut_remap_grid(topk_ids, s_single_phy, active_elems, total_elems, num_logical, mask_padded, gtid, gstride);
    device::PDLTriggerSecondary<true>();
    return;
  }

  for (int e = tid; e < num_logical; e += kPtwMultiCtaBlock) {
    s_single_phy[e] = plan_single_phy[e];
  }

  if (plan_rc == 2) {
    __syncthreads();
    ptw_lut_remap_grid(topk_ids, s_single_phy, active_elems, total_elems, num_logical, mask_padded, gtid, gstride);
    device::PDLTriggerSecondary<true>();
    return;
  }

  const int num_rep = meta[0];
  const int total_slots = meta[1];
  __shared__ int s_rep_off[kPtwMaxRep + 1];
  __shared__ int16_t s_rep_phy[kPtwMaxRepSlots];
  __shared__ int s_quota_end[kPtwMaxRepSlots];

  for (int i = tid; i <= num_rep; i += kPtwMultiCtaBlock) {
    s_rep_off[i] = rep_off[i];
  }
  for (int s = tid; s < total_slots; s += kPtwMultiCtaBlock) {
    s_rep_phy[s] = static_cast<int16_t>(rep_phy[s]);
    s_quota_end[s] = plan_quota_end[s];
  }
  __syncthreads();

  if (active_elems > 0) {
    const int warp_global_id = static_cast<int>(gtid >> 5);
    const int num_global_warps = static_cast<int>(gstride >> 5);
    if constexpr (sizeof(IdT) == 4) {
      if ((active_elems & 3) == 0 && (reinterpret_cast<uintptr_t>(topk_ids) & 15) == 0) {
        const int64_t n4 = active_elems >> 2;
        int4* __restrict__ io4 = reinterpret_cast<int4*>(topk_ids);
        for (int64_t base = static_cast<int64_t>(warp_global_id) * 32; base < n4;
             base += static_cast<int64_t>(num_global_warps) * 32) {
          const int64_t idx = base + lane;
          const bool valid = idx < n4;
          const int4 v = valid ? io4[idx] : make_int4(-1, -1, -1, -1);
          const int r0 = ptw_resolve_one_warp_agg(
              v.x, num_logical, s_single_phy, plan_cursor, s_rep_off, s_rep_phy, s_quota_end, lane, lane_lt);
          const int r1 = ptw_resolve_one_warp_agg(
              v.y, num_logical, s_single_phy, plan_cursor, s_rep_off, s_rep_phy, s_quota_end, lane, lane_lt);
          const int r2 = ptw_resolve_one_warp_agg(
              v.z, num_logical, s_single_phy, plan_cursor, s_rep_off, s_rep_phy, s_quota_end, lane, lane_lt);
          const int r3 = ptw_resolve_one_warp_agg(
              v.w, num_logical, s_single_phy, plan_cursor, s_rep_off, s_rep_phy, s_quota_end, lane, lane_lt);
          if (valid) {
            io4[idx] = make_int4(r0, r1, r2, r3);
          }
        }
      } else {
        for (int64_t base = static_cast<int64_t>(warp_global_id) * 32; base < active_elems;
             base += static_cast<int64_t>(num_global_warps) * 32) {
          const int64_t idx = base + lane;
          const bool valid = idx < active_elems;
          const int l = valid ? static_cast<int>(topk_ids[idx]) : -1;
          const int res = ptw_resolve_one_warp_agg(
              l, num_logical, s_single_phy, plan_cursor, s_rep_off, s_rep_phy, s_quota_end, lane, lane_lt);
          if (valid) {
            topk_ids[idx] = static_cast<IdT>(res);
          }
        }
      }
    } else {
      for (int64_t base = static_cast<int64_t>(warp_global_id) * 32; base < active_elems;
           base += static_cast<int64_t>(num_global_warps) * 32) {
        const int64_t idx = base + lane;
        const bool valid = idx < active_elems;
        const int64_t l64 = valid ? static_cast<int64_t>(topk_ids[idx]) : -1;
        const int l32 = (l64 >= 0 && l64 < num_logical) ? static_cast<int>(l64) : -1;
        const int res = ptw_resolve_one_warp_agg(
            l32, num_logical, s_single_phy, plan_cursor, s_rep_off, s_rep_phy, s_quota_end, lane, lane_lt);
        if (valid && l64 >= 0 && l64 < num_logical) {
          topk_ids[idx] = static_cast<IdT>(res);
        }
      }
    }
  }
  if (mask_padded != 0) {
    for (int64_t idx = active_elems + gtid; idx < total_elems; idx += gstride) {
      topk_ids[idx] = static_cast<IdT>(-1);
    }
  }
  device::PDLTriggerSecondary<true>();
}

template <typename IdT>
void p2p_tile_waterfill_route_inplace(tvm::ffi::TensorView topk_ids,
                                      tvm::ffi::TensorView num_token_non_padded,
                                      tvm::ffi::TensorView single_phy,
                                      tvm::ffi::TensorView fallback_phy,
                                      tvm::ffi::TensorView rep_e,
                                      tvm::ffi::TensorView rep_off,
                                      tvm::ffi::TensorView rep_phy,
                                      tvm::ffi::TensorView rep_gpu,
                                      tvm::ffi::TensorView meta,
                                      tvm::ffi::TensorView peer_buffers,
                                      tvm::ffi::TensorView state,
                                      tvm::ffi::TensorView status,
                                      tvm::ffi::TensorView scratch,
                                      int64_t num_logical,
                                      int64_t num_local_physical,
                                      int64_t num_ranks,
                                      int64_t rank,
                                      int64_t tile_m_override,
                                      int64_t tile_m_small,
                                      int64_t tile_m_large,
                                      int64_t tile_m_threshold,
                                      int64_t wf_sweeps,
                                      int64_t mask_padded,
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
  auto m_len = SymbolicSize{"m_len"};
  auto n_peers = SymbolicSize{"n_peers"};
  auto st_len = SymbolicSize{"st_len"};
  auto sta_len = SymbolicSize{"sta_len"};
  auto scr_len = SymbolicSize{"scr_len"};

  TensorMatcher({num_tokens, top_k}).with_device<kDLCUDA>(device_).with_dtype<IdT>().verify(topk_ids);
  TensorMatcher({num_nv}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(num_token_non_padded);
  TensorMatcher({s_e}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(single_phy);
  TensorMatcher({f_e}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(fallback_phy);
  TensorMatcher({r_e}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(rep_e);
  TensorMatcher({r_o}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(rep_off);
  TensorMatcher({r_p}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(rep_phy);
  TensorMatcher({r_g}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(rep_gpu);
  TensorMatcher({m_len}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(meta);
  TensorMatcher({n_peers}).with_device<kDLCUDA>(device_).with_dtype<int64_t>().verify(peer_buffers);
  TensorMatcher({st_len}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(state);
  TensorMatcher({sta_len}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(status);
  TensorMatcher({scr_len}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(scratch);

  RuntimeCheck(num_logical > 0 && num_logical <= kPtwMaxLogical,
               "p2p_tile_waterfill: num_logical out of range");
  RuntimeCheck(num_ranks > 0 && num_ranks <= kPtwMaxRanks,
               "p2p_tile_waterfill: num_ranks out of range");
  RuntimeCheck(m_len.unwrap() >= 2, "p2p_tile_waterfill: meta must have length >= 2");

  const int width = ptw_payload_width(static_cast<int>(num_logical));
  const bool has_p2p = n_peers.unwrap() > 0;
  const int64_t total_elems = num_tokens.unwrap() * top_k.unwrap();
  const bool use_multi_cta = (total_elems > kPtwMultiCtaElemThreshold) && (scr_len.unwrap() >= kPtwScratchInts);

  const int32_t* nv_ptr = num_nv.unwrap() >= 1 ? static_cast<const int32_t*>(num_token_non_padded.data_ptr()) : nullptr;
  const int64_t* peer_ptr = has_p2p ? static_cast<const int64_t*>(peer_buffers.data_ptr()) : nullptr;
  int32_t* state_ptr = has_p2p ? static_cast<int32_t*>(state.data_ptr()) : nullptr;
  int32_t* status_ptr = sta_len.unwrap() >= 1 ? static_cast<int32_t*>(status.data_ptr()) : nullptr;

  if (use_multi_cta) {
    const std::size_t count_smem =
        static_cast<std::size_t>(kPtwMultiCountBanks) * static_cast<std::size_t>(width) * sizeof(int);
    const std::size_t solve_smem =
        static_cast<std::size_t>(num_ranks) * static_cast<std::size_t>(width) * sizeof(int);
#ifndef USE_ROCM
    if (solve_smem > 16384) {
      RuntimeDeviceCheck(::cudaFuncSetAttribute(
          ptw_exchange_solve_kernel,
          ::cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(solve_smem)));
    }
#endif
    const int n_ctas_count =
        static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(64, (total_elems + 1535) / 1536)));
    const int64_t remap_units = (sizeof(IdT) == 4) ? ((total_elems + 3) / 4) : total_elems;
    const int n_ctas_remap =
        static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(64, (remap_units + kPtwMultiCtaBlock - 1) / kPtwMultiCtaBlock)));
    int32_t* scr_ptr = static_cast<int32_t*>(scratch.data_ptr());

    LaunchKernel(n_ctas_count, kPtwMultiCtaBlock, device_.unwrap(), count_smem).enable_pdl(pdl != 0)(
        ptw_count_multi_cta_kernel<IdT>,
        static_cast<const IdT*>(topk_ids.data_ptr()),
        num_tokens.unwrap(),
        static_cast<int>(top_k.unwrap()),
        nv_ptr,
        static_cast<const int32_t*>(meta.data_ptr()),
        peer_ptr,
        scr_ptr,
        static_cast<int>(num_logical),
        static_cast<int>(num_ranks),
        static_cast<int>(skip_exchange != 0));

    LaunchKernel(1, kPtwThreads, device_.unwrap(), solve_smem).enable_pdl(pdl != 0)(
        ptw_exchange_solve_kernel,
        static_cast<int>(top_k.unwrap()),
        static_cast<const int32_t*>(single_phy.data_ptr()),
        static_cast<const int32_t*>(rep_e.data_ptr()),
        static_cast<const int32_t*>(rep_off.data_ptr()),
        static_cast<const int32_t*>(rep_phy.data_ptr()),
        static_cast<const int32_t*>(rep_gpu.data_ptr()),
        static_cast<const int32_t*>(meta.data_ptr()),
        peer_ptr,
        state_ptr,
        status_ptr,
        scr_ptr,
        static_cast<int>(num_logical),
        static_cast<int>(num_local_physical),
        static_cast<int>(num_ranks),
        static_cast<int>(rank),
        static_cast<int>(tile_m_override),
        static_cast<int>(tile_m_small),
        static_cast<int>(tile_m_large),
        static_cast<int>(tile_m_threshold),
        static_cast<int>(wf_sweeps),
        static_cast<int>(skip_exchange != 0),
        static_cast<long long>(timeout_ns));

    LaunchKernel(n_ctas_remap, kPtwMultiCtaBlock, device_.unwrap(), 0).enable_pdl(pdl != 0)(
        ptw_remap_multi_cta_kernel<IdT>,
        static_cast<IdT*>(topk_ids.data_ptr()),
        num_tokens.unwrap(),
        static_cast<int>(top_k.unwrap()),
        nv_ptr,
        static_cast<const int32_t*>(fallback_phy.data_ptr()),
        static_cast<const int32_t*>(rep_off.data_ptr()),
        static_cast<const int32_t*>(rep_phy.data_ptr()),
        static_cast<const int32_t*>(meta.data_ptr()),
        scr_ptr,
        static_cast<int>(num_logical),
        static_cast<int>(mask_padded != 0));
    return;
  }

  const std::size_t dyn_smem_bytes =
      static_cast<std::size_t>(std::max(kPtwSmallHistBanks, static_cast<int>(num_ranks))) *
      static_cast<std::size_t>(width) * sizeof(int);
#ifndef USE_ROCM
  if (dyn_smem_bytes > 16384) {
    RuntimeDeviceCheck(::cudaFuncSetAttribute(
        p2p_tile_waterfill_inplace_kernel<IdT>,
        ::cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(dyn_smem_bytes)));
  }
#endif

  LaunchKernel(1, kPtwThreads, device_.unwrap(), dyn_smem_bytes).enable_pdl(pdl != 0)(
      p2p_tile_waterfill_inplace_kernel<IdT>,
      static_cast<IdT*>(topk_ids.data_ptr()),
      num_tokens.unwrap(),
      static_cast<int>(top_k.unwrap()),
      nv_ptr,
      static_cast<const int32_t*>(single_phy.data_ptr()),
      static_cast<const int32_t*>(fallback_phy.data_ptr()),
      static_cast<const int32_t*>(rep_e.data_ptr()),
      static_cast<const int32_t*>(rep_off.data_ptr()),
      static_cast<const int32_t*>(rep_phy.data_ptr()),
      static_cast<const int32_t*>(rep_gpu.data_ptr()),
      static_cast<const int32_t*>(meta.data_ptr()),
      peer_ptr,
      state_ptr,
      status_ptr,
      static_cast<int>(num_logical),
      static_cast<int>(num_local_physical),
      static_cast<int>(num_ranks),
      static_cast<int>(rank),
      static_cast<int>(tile_m_override),
      static_cast<int>(tile_m_small),
      static_cast<int>(tile_m_large),
      static_cast<int>(tile_m_threshold),
      static_cast<int>(wf_sweeps),
      static_cast<int>(mask_padded != 0),
      static_cast<int>(skip_exchange != 0),
      static_cast<long long>(timeout_ns));
}

}  // namespace
