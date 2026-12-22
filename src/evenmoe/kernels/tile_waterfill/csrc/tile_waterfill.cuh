// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// One CTA per EP rank. Exchange the histogram of routed physical IDs,
// compute identical tile quotas on all ranks and assign this rank's rows.
// SM80+ for warp reductions. See tests/_waterfill_tile_reference.py.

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

constexpr int kTwfThreads = 512;
constexpr int kTwfMaxRanks = 32;      // one warp lane per rank
constexpr int kTwfValueMax = 0xFFFF;  // 16-bit payload values on the wire
constexpr int kTwfFailTimeout = 1, kTwfFailOverwritten = 2, kTwfFailOverflow = 4, kTwfFailDisabled = 8;
constexpr int kTwfFailMissed = kTwfFailTimeout | kTwfFailOverwritten;  // a peer out of step
constexpr int kTwfMaxFailures = 8;  // consecutive failed exchanges before this process stops exchanging
constexpr unsigned kTwfCostLimit = 1u << 25;  // key = cls(2) | cost(25) | rank(5)
constexpr int64_t kTwfMaxSharedBytes = 48 * 1024;
constexpr unsigned kFull = 0xFFFFFFFFu;

__host__ __device__ constexpr int twf_payload_width(int num_physical) {
  return (num_physical + 2 + 3) / 4 * 4;
}

__device__ __forceinline__ void twf_st4_relaxed_sys(int* ptr, int4 v) {
  asm volatile("st.relaxed.sys.global.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

__device__ __forceinline__ int4 twf_ld4_relaxed_sys(const int* ptr) {
  int4 v;
  asm volatile("ld.relaxed.sys.global.v4.s32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long twf_globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ bool twf_overflows(int4 v) {
  return v.x >= kTwfValueMax || v.y >= kTwfValueMax || v.z >= kTwfValueMax || v.w >= kTwfValueMax;
}

// 0 when ``word`` carries ``epoch``, -1 while still stale, kTwfFailOverwritten when the peer is past this call.
__device__ __forceinline__ int twf_word_state(int word, int epoch) {
  const unsigned e = static_cast<unsigned>(word) >> 16;
  if (e == static_cast<unsigned>(epoch)) return 0;
  return static_cast<int16_t>(static_cast<uint16_t>(e - static_cast<unsigned>(epoch))) > 0 ? kTwfFailOverwritten : -1;
}

// The inbox holds two epochs. Never stop polling on overflow alone:
// every peer must finish this epoch before a slot can be reused.
__device__ int exchange_counts(const int* payload, int* gathered, const int64_t* peer_buffers,
                               int* state, int num_ranks, int rank, int width, long long timeout_ns) {
  const int tid = threadIdx.x;
  __shared__ int failed;
  if (tid == 0) failed = 0;
  __syncthreads();
  if (state[1] >= kTwfMaxFailures) {  // peers keep missing calls: stop waiting, keep rows local
    for (int j = tid; j < width; j += kTwfThreads) gathered[rank * width + j] = payload[j];
    return kTwfFailDisabled;
  }
  const int epoch = (state[0] + 1) & 0xFFFF;
  const int parity = epoch & 1;
  const int groups = width / 4;
  // Publish row ``rank`` into every peer's buffer (and keep it locally).
  for (int idx = tid; idx < num_ranks * groups; idx += kTwfThreads) {
    const int dst = idx / groups, g = idx - dst * groups;
    int4 v = reinterpret_cast<const int4*>(payload)[g];
    if (dst == rank) {
      reinterpret_cast<int4*>(gathered + rank * width)[g] = v;
      if (twf_overflows(v)) atomicOr(&failed, kTwfFailOverflow);
      continue;
    }
    const int tag = epoch << 16;
    v = make_int4(tag | min(max(v.x, 0), kTwfValueMax), tag | min(max(v.y, 0), kTwfValueMax),
                  tag | min(max(v.z, 0), kTwfValueMax), tag | min(max(v.w, 0), kTwfValueMax));
    twf_st4_relaxed_sys(reinterpret_cast<int*>(peer_buffers[dst]) + (parity * num_ranks + rank) * width + 4 * g, v);
  }
  // Gather: poll this rank's own buffer until every peer's words carry the epoch.
  const int* inbox = reinterpret_cast<const int*>(peer_buffers[rank]) + parity * num_ranks * width;
  volatile int* failed_v = &failed;
  const unsigned long long start = twf_globaltimer();
  for (int idx = tid; idx < num_ranks * groups; idx += kTwfThreads) {
    const int src = idx / groups, g = idx - src * groups;
    if (src == rank) continue;
    int4 v;
    int bad = 0;
    while (true) {
      v = twf_ld4_relaxed_sys(inbox + src * width + 4 * g);
      const int a = twf_word_state(v.x, epoch), b = twf_word_state(v.y, epoch);
      const int c = twf_word_state(v.z, epoch), d = twf_word_state(v.w, epoch);
      if ((a | b | c | d) == 0) break;
      if (a > 0 || b > 0 || c > 0 || d > 0) {
        bad = kTwfFailOverwritten;
      } else if ((*failed_v & kTwfFailMissed) != 0) {
        // Another thread found a peer out of step: the call keeps every row
        // local anyway. An overflow alone still waits for every peer, so no
        // rank runs ahead and overwrites a slot a peer has not read.
        bad = -1;
      } else if (static_cast<long long>(twf_globaltimer() - start) > timeout_ns) {
        bad = kTwfFailTimeout;
      }
      if (bad != 0) break;
    }
    if (bad > 0 && (atomicOr(&failed, bad) & kTwfFailMissed) == 0) {
      printf("evenmoe waterfill: P2P count exchange failed on rank %d (epoch %d, peer %d, %s); "
             "this call keeps every shared row local\n",
             rank, epoch, src, bad == kTwfFailTimeout ? "timed out" : "slot overwritten by a later call");
    }
    if (bad != 0) continue;
    v = make_int4(v.x & 0xFFFF, v.y & 0xFFFF, v.z & 0xFFFF, v.w & 0xFFFF);
    if (twf_overflows(v)) atomicOr(&failed, kTwfFailOverflow);
    reinterpret_cast<int4*>(gathered + src * width)[g] = v;
  }
  __syncthreads();
  if (tid == 0) {
    state[0] = epoch;
    // Only a missed call counts toward stopping the exchange: an overflow (a
    // batch of 0xFFFF rows or more) is in step and keeps this call local.
    state[1] = (failed & kTwfFailMissed) ? state[1] + 1 : 0;
    if (state[1] == kTwfMaxFailures) {
      printf("evenmoe waterfill: WARNING rank %d stops the P2P count exchange after %d consecutive failures "
             "(a rank keeps missing routing calls); shared rows stay local from now on\n",
             rank, kTwfMaxFailures);
    }
  }
  return failed;
}

// One warp per rank sums the routed rows and occupied GEMM tiles. The
// first warp then awards shared tiles, with one lane per destination.
struct Plan {
  int tiles[32], rows[32], tokens[32], end[32];
  int local;
};

__device__ void plan_tiles(const int* counts, int ranks, int per, int tile, Plan& plan) {
  const int tid = threadIdx.x, lane = tid % 32;
  const int experts = ranks * per, width = twf_payload_width(experts);
  for (int r = tid / 32; r < ranks; r += kTwfThreads / 32) {
    int tiles = 0, rows = 0;
    for (int p = r * per + lane; p < (r + 1) * per; p += 32) {
      int n = 0;
      for (int src = 0; src < ranks; ++src) n += counts[src * width + p];
      tiles += (n + tile - 1) / tile;
      rows += n;
    }
    tiles = __reduce_add_sync(kFull, tiles);
    rows = __reduce_add_sync(kFull, rows);
    if (lane == 0) {
      plan.tiles[r] = tiles;
      plan.rows[r] = rows;
      plan.tokens[r] = counts[r * width + experts];
    }
  }
  __syncthreads();
  if (tid >= 32) return;

  const bool active = lane < ranks;
  int tiles = active ? plan.tiles[lane] : 0;
  int rows = active ? plan.rows[lane] : 0;
  const int nv = active ? plan.tokens[lane] : 0;
  const int max_tiles = __reduce_max_sync(kFull, tiles);
  const int max_rows = __reduce_max_sync(kFull, rows);
  const int total = __reduce_add_sync(kFull, nv);

  // Order by capacity class, then cost (4 per tile row, 6 per routed
  // row), then rank. The key reserves 25 cost bits and 5 rank bits.
  const long long cost = 4LL * tile * tiles + 6LL * rows;
  const long long step = 10LL * tile;
  const bool veto = active && nv > 0 && counts[lane * width + experts + 1] != 0;
  const bool local = __any_sync(kFull, veto || cost + (total / tile + 1LL) * step >= kTwfCostLimit);
  if (lane == 0) plan.local = local;
  if (local) return;

  unsigned score = static_cast<unsigned>(cost);
  int quota = 0;
  for (int remaining = total; remaining > 0; remaining -= tile) {
    const int take = min(remaining, tile);
    const unsigned cls = tiles >= max_tiles ? 2u : (rows + take > max_rows ? 1u : 0u);
    const unsigned key = active ? (cls << 30) | (score << 5) | lane : kFull;
    if (static_cast<int>(__reduce_min_sync(kFull, key) & 31u) == lane) {
      quota += take;
      score += step;
      ++tiles;
      rows += take;
    }
  }
  for (int offset = 1; offset < 32; offset *= 2) {
    const int prev = __shfl_up_sync(kFull, quota, offset);
    if (lane >= offset) quota += prev;
  }
  plan.end[lane] = quota;
}

template <typename IdT>
__global__ void __launch_bounds__(kTwfThreads) tile_waterfill_kernel(
    const IdT* ids, int64_t num_tokens, int top_k, const int* token_count, int64_t token_count_value,
    int keep_local, int* gathered, const int64_t* peer_buffers, int* state, int* status,
    int num_ranks, int rank, int num_physical, long long timeout_ns, int tile, IdT* shared_rank) {
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  const int tid = threadIdx.x, width = twf_payload_width(num_physical);
  extern __shared__ __align__(16) int payload[];
  int64_t nv = token_count != nullptr ? token_count[0] : token_count_value;
  nv = nv < 0 ? 0 : (nv > num_tokens ? num_tokens : nv);
  for (int j = tid; j < width; j += kTwfThreads) {
    payload[j] = j == num_physical ? static_cast<int>(nv) : (j == num_physical + 1 ? keep_local : 0);
  }
  __syncthreads();
  // Non-decode ranks still exchange nv and keep_local, but need no histogram.
  const int64_t slots = keep_local ? 0 : nv * top_k;
#pragma unroll 2
  for (int64_t e = tid; e < slots; e += kTwfThreads) {
    const int64_t p = static_cast<int64_t>(ids[e]);
    if (p >= 0 && p < num_physical) atomicAdd(&payload[p], 1);
  }
  const int failed = exchange_counts(payload, gathered, peer_buffers, state, num_ranks, rank, width, timeout_ns);
  if (tid == 0) *status = failed;
  if (keep_local) return;  // Non-decode ranks only participate in the exchange.

  // Reuse the histogram after publication. On failure peer rows may be unset.
  Plan& plan = *reinterpret_cast<Plan*>(payload);
  if (!failed) plan_tiles(gathered, num_ranks, num_physical / num_ranks, tile, plan);
  __syncthreads();
  for (int64_t i = tid; i < num_tokens; i += kTwfThreads) {
    int dest = -1;
    if (i < nv) {
      dest = rank;
      if (!failed && !plan.local) {
        // Cut rows interleaved by source (s0 row 0, s1 row 0, ...) at quota boundaries.
        int position = 0;
        for (int r = 0; r < num_ranks; ++r)
          position += min(plan.tokens[r], static_cast<int>(i)) + (r < rank && plan.tokens[r] > i);
        dest = 0;
        while (dest + 1 < num_ranks && plan.end[dest] <= position) ++dest;
      }
    }
    shared_rank[i] = static_cast<IdT>(dest);
  }
}

template <typename IdT>
void tile_waterfill(tvm::ffi::TensorView ids, tvm::ffi::TensorView token_count,
                    tvm::ffi::TensorView gathered, tvm::ffi::TensorView peer_buffers,
                    tvm::ffi::TensorView state, tvm::ffi::TensorView status, tvm::ffi::TensorView shared_rank,
                    int64_t token_count_value, int64_t keep_local, int64_t num_physical, int64_t tile,
                    int64_t rank, int64_t buffer_words, int64_t timeout_ns, int64_t pdl) {
  using namespace host;
  SymbolicDevice device_;
  auto num_tokens = SymbolicSize{"num_tokens"}, top_k = SymbolicSize{"top_k"}, num_nv = SymbolicSize{"num_nv"};
  auto num_peers = SymbolicSize{"num_peers"};
  auto gathered_rows = SymbolicSize{"gathered_rows"}, gathered_cols = SymbolicSize{"gathered_cols"};
  auto e1 = SymbolicSize{"state"}, s1 = SymbolicSize{"status"};
  TensorMatcher({num_tokens, top_k}).with_device<kDLCUDA>(device_).with_dtype<IdT>().verify(ids);
  TensorMatcher({num_nv}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(token_count);
  TensorMatcher({gathered_rows, gathered_cols}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(gathered);
  TensorMatcher({num_peers}).with_device<kDLCUDA>(device_).with_dtype<int64_t>().verify(peer_buffers);
  TensorMatcher({e1}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(state);
  TensorMatcher({s1}).with_device<kDLCUDA>(device_).with_dtype<int32_t>().verify(status);
  auto destinations = SymbolicSize{"destinations"};
  TensorMatcher({destinations}).with_device<kDLCUDA>(device_).with_dtype<IdT>().verify(shared_rank);
  RuntimeCheck(destinations.unwrap() == (keep_local ? 0 : num_tokens.unwrap()), "bad shared rank output");
  // Reserve 16 bytes for static shared memory and two words for nv and keep_local.
  constexpr int64_t max_experts = (kTwfMaxSharedBytes - 16) / sizeof(int) - 2;
  RuntimeCheck(num_physical > 0 && num_physical <= max_experts,
               "waterfill tile mode needs 1..", max_experts, " physical experts for the shared memory count");
  const int64_t w = twf_payload_width(static_cast<int>(num_physical));
  const int64_t num_ranks = gathered_rows.unwrap();
  RuntimeCheck(num_nv.unwrap() <= 1, "bad token_count");
  RuntimeCheck(num_ranks > 0 && num_ranks <= kTwfMaxRanks && timeout_ns > 0,
               "P2P exchange needs 1..", kTwfMaxRanks, " ranks and a positive timeout");
  RuntimeCheck(num_peers.unwrap() == num_ranks && rank >= 0 && rank < num_ranks && gathered_cols.unwrap() == w &&
                   e1.unwrap() == 2 && s1.unwrap() == 1 && buffer_words >= 2 * num_ranks * w,
               "P2P exchange arguments do not match the EP group or the payload width");
  RuntimeCheck(num_physical % num_ranks == 0 && tile >= 1 && tile <= kTwfCostLimit,
               "invalid per-rank expert count or tile size");
  LaunchKernel(1, kTwfThreads, device_.unwrap(), std::max(w * sizeof(int), sizeof(Plan))).enable_pdl(pdl != 0)(
      tile_waterfill_kernel<IdT>, static_cast<const IdT*>(ids.data_ptr()), num_tokens.unwrap(),
      static_cast<int>(top_k.unwrap()), num_nv.unwrap() == 1 ? static_cast<const int32_t*>(token_count.data_ptr()) : nullptr,
      token_count_value, static_cast<int>(keep_local != 0), static_cast<int32_t*>(gathered.data_ptr()),
      static_cast<const int64_t*>(peer_buffers.data_ptr()), static_cast<int32_t*>(state.data_ptr()),
      static_cast<int32_t*>(status.data_ptr()), static_cast<int>(num_ranks), static_cast<int>(rank),
      static_cast<int>(num_physical), static_cast<long long>(timeout_ns), static_cast<int>(tile),
      static_cast<IdT*>(shared_rank.data_ptr()));
}

}  // namespace
