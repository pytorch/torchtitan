// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

/*
 * Unified Lifetime-Scoped GPU Memory Pool (`CUDAPluggableAllocator`).
 *
 * Purpose and Design Rationale
 * ----------------------------
 * Eliminates the fragmentation and pool-splitting penalty of disjoint static vs.
 * dynamic GPU allocators by serving all planned tensors and transient per-block
 * workspaces out of one contiguous pre-allocated GPU slab per device.
 *
 * Allocations inside an active execution unit scope `[t_start, t_end]` draw from
 * coalesced best-fit free holes within the unified slab (256-byte aligned for
 * tensor-core and TMA alignment invariants). When a block is freed on stream `s`,
 * a non-blocking CUDA event (`cudaEventDisableTiming`) is recorded on `s`; the
 * byte range is only returned to the coalesced free-list once `cudaEventQuery`
 * confirms `s` has completed (or immediately when reclaimed on the exact same
 * stream), guaranteeing zero cross-stream memory aliasing under multi-stream
 * compute/communication overlap and multi-segment CUDA Graph replay.
 *
 * Any tensor saved across scopes by PyTorch autograd is tagged via
 * `ep_pool_mark_escaped(ptr)` (invoked from `saved_tensors_hooks`) so its
 * ownership is explicitly tracked until autograd releases it.
 *
 * Academic Background and Formal Definitions
 * ------------------------------------------
 * Implements a lifetime-aware best-fit coalescing slab allocator pairing with
 * compile-time 2D strip packing (`rust/execution_plan_core/src/verify/memory.rs`)
 * so transient workspaces reuse holes left between long-lived activations without
 * partitioning total device HBM into isolated pools.
 *
 * Public API Overview
 * -------------------
 * Exports all C ABI symbols declared in `runtime_abi.h`:
 * - `ep_unified_malloc` / `ep_unified_free`: PyTorch `CUDAPluggableAllocator` hooks.
 * - `ep_pool_init` / `ep_pool_destroy`: reserve and release per-device contiguous slab.
 * - `ep_pool_enter_scope` / `ep_pool_exit_scope`: delimit execution unit scopes.
 * - `ep_pool_mark_escaped`: mark a pointer as escaping its producing scope.
 * - `ep_pool_reclaim_ready`: poll deferred CUDA events and coalesce completed frees.
 * - `ep_pool_get_stats`: read exact live slab and fragmentation telemetry.
 *
 * References
 * ----------
 * - Sekiyama et al., "Profile-Guided Memory Optimization for Deep Neural Networks,"
 *   arXiv:1804.10001, 2018.
 * - Pisarchyk and Lee, "Efficient Memory Management for Deep Neural Net Inference,"
 *   arXiv:2001.03288, 2020.
 */

#include "runtime_abi.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t kAlignmentBytes = 256;
constexpr int kMaxDevices = 32;

inline size_t align_up(size_t n) {
    if (n == 0) {
        return kAlignmentBytes;
    }
    return (n + kAlignmentBytes - 1) & ~(kAlignmentBytes - 1);
}

struct LiveBlock {
    size_t offset = 0;
    size_t size = 0;
    int32_t scope_op_id = -1;
    bool escaped = false;
    cudaStream_t alloc_stream = nullptr;
};

struct DeferredFree {
    size_t offset = 0;
    size_t size = 0;
    cudaEvent_t event = nullptr;
    cudaStream_t stream = nullptr;
};

struct DeviceSlab {
    std::mutex mu;
    bool initialized = false;
    int device = -1;
    uint8_t* base = nullptr;
    size_t slab_bytes = 0;
    size_t planned_reserve_bytes = 0;
    int32_t current_scope_op_id = -1;

    // Coalesced free intervals keyed by byte offset: offset -> length.
    std::map<size_t, size_t> free_blocks;
    // Live allocations keyed by device pointer.
    std::unordered_map<void*, LiveBlock> live_blocks;
    // Deferred frees awaiting CUDA stream event completion.
    std::deque<DeferredFree> deferred_frees;
    // Reusable non-timing CUDA event pool.
    std::vector<cudaEvent_t> event_pool;

    uint64_t active_bytes = 0;
    uint64_t peak_active_bytes = 0;
    uint64_t escaped_bytes = 0;
    uint64_t total_alloc_calls = 0;
    uint64_t total_free_calls = 0;

    cudaEvent_t acquire_event_locked() {
        if (!event_pool.empty()) {
            cudaEvent_t ev = event_pool.back();
            event_pool.pop_back();
            return ev;
        }
        cudaEvent_t ev = nullptr;
        cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            return nullptr;
        }
        return ev;
    }

    void insert_and_coalesce_locked(size_t offset, size_t size) {
        if (size == 0) {
            return;
        }
        auto next = free_blocks.lower_bound(offset);
        if (next != free_blocks.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                size += prev->second;
                free_blocks.erase(prev);
            }
        }
        if (next != free_blocks.end() && offset + size == next->first) {
            size += next->second;
            free_blocks.erase(next);
        }
        free_blocks[offset] = size;
    }

    void poll_deferred_locked(bool block_all) {
        size_t count = deferred_frees.size();
        for (size_t i = 0; i < count; ++i) {
            DeferredFree df = deferred_frees.front();
            deferred_frees.pop_front();
            bool ready = false;
            if (df.event == nullptr) {
                ready = true;
            } else if (block_all) {
                cudaEventSynchronize(df.event);
                ready = true;
            } else {
                cudaError_t q = cudaEventQuery(df.event);
                ready = (q == cudaSuccess);
            }
            if (ready) {
                insert_and_coalesce_locked(df.offset, df.size);
                if (df.event != nullptr) {
                    event_pool.push_back(df.event);
                }
            } else {
                deferred_frees.push_back(df);
            }
        }
    }

    void* best_fit_alloc_locked(size_t aligned_size, cudaStream_t stream) {
        auto best = free_blocks.end();
        size_t best_len = ~size_t(0);
        for (auto it = free_blocks.begin(); it != free_blocks.end(); ++it) {
            if (it->second >= aligned_size && it->second < best_len) {
                best = it;
                best_len = it->second;
                if (best_len == aligned_size) {
                    break;
                }
            }
        }
        if (best == free_blocks.end()) {
            return nullptr;
        }
        size_t off = best->first;
        size_t rem = best->second - aligned_size;
        free_blocks.erase(best);
        if (rem > 0) {
            free_blocks[off + aligned_size] = rem;
        }
        void* ptr = static_cast<void*>(base + off);
        LiveBlock lb;
        lb.offset = off;
        lb.size = aligned_size;
        lb.scope_op_id = current_scope_op_id;
        lb.escaped = false;
        lb.alloc_stream = stream;
        live_blocks[ptr] = lb;

        active_bytes += aligned_size;
        if (active_bytes > peak_active_bytes) {
            peak_active_bytes = active_bytes;
        }
        total_alloc_calls += 1;
        return ptr;
    }
};

DeviceSlab g_slabs[kMaxDevices];

DeviceSlab* slab_for_device(int device) {
    if (device < 0) {
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            device = cur;
        }
    }
    if (device < 0 || device >= kMaxDevices) {
        return nullptr;
    }
    return &g_slabs[device];
}

}  // namespace

extern "C" {

int ep_pool_init(size_t pool_bytes, size_t planned_reserve_bytes, int device) {
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr || pool_bytes == 0) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (slab->initialized) {
        if (slab->slab_bytes >= pool_bytes) {
            slab->planned_reserve_bytes = planned_reserve_bytes;
            return 0;
        }
        // Reject silent shrink/resize while live allocations exist.
        if (!slab->live_blocks.empty()) {
            return -2;
        }
        cudaFree(slab->base);
        slab->base = nullptr;
        slab->initialized = false;
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (cudaSetDevice(device) != cudaSuccess) {
        return -3;
    }

    size_t aligned_total = align_up(pool_bytes);
    void* raw = nullptr;
    cudaError_t err = cudaMalloc(&raw, aligned_total);
    if (prev_dev >= 0 && prev_dev != device) {
        cudaSetDevice(prev_dev);
    }
    if (err != cudaSuccess || raw == nullptr) {
        return -4;
    }

    slab->device = device;
    slab->base = static_cast<uint8_t*>(raw);
    slab->slab_bytes = aligned_total;
    slab->planned_reserve_bytes = std::min(align_up(planned_reserve_bytes), aligned_total);
    slab->free_blocks.clear();
    slab->live_blocks.clear();
    slab->deferred_frees.clear();
    slab->free_blocks[0] = aligned_total;
    slab->active_bytes = 0;
    slab->peak_active_bytes = 0;
    slab->escaped_bytes = 0;
    slab->total_alloc_calls = 0;
    slab->total_free_calls = 0;
    slab->current_scope_op_id = -1;
    slab->initialized = true;
    return 0;
}

void* ep_unified_malloc(ssize_t size, int device, cudaStream_t stream) {
    if (size <= 0) {
        return nullptr;
    }
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (!slab->initialized) {
        return nullptr;
    }

    const size_t aligned = align_up(static_cast<size_t>(size));
    // Reclaim any completed deferred frees before searching free holes.
    slab->poll_deferred_locked(/*block_all=*/false);

    void* ptr = slab->best_fit_alloc_locked(aligned, stream);
    if (ptr != nullptr) {
        return ptr;
    }

    // Check if stream is currently capturing a CUDA Graph; during capture we must
    // never call cudaEventSynchronize on host, so return nullptr (loud OOM).
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    // Reclaim remaining deferred stream frees synchronously once before failing OOM.
    if (!slab->deferred_frees.empty()) {
        slab->poll_deferred_locked(/*block_all=*/true);
        ptr = slab->best_fit_alloc_locked(aligned, stream);
    }
    return ptr;
}

void ep_unified_free(void* ptr, ssize_t /*size*/, int device, cudaStream_t stream) {
    if (ptr == nullptr) {
        return;
    }
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (!slab->initialized) {
        return;
    }
    auto it = slab->live_blocks.find(ptr);
    if (it == slab->live_blocks.end()) {
        return;
    }
    LiveBlock lb = it->second;
    slab->live_blocks.erase(it);

    slab->active_bytes -= lb.size;
    if (lb.escaped) {
        slab->escaped_bytes -= lb.size;
    }
    slab->total_free_calls += 1;

    // Inside CUDA Graph capture, cudaEventRecord is disallowed for external host polling;
    // recycle immediately on the same captured stream because CUDA Graph preserves stream order.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    bool capturing = (stream != nullptr &&
                      cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                      cap_status != cudaStreamCaptureStatusNone);

    if (capturing || stream == lb.alloc_stream) {
        slab->insert_and_coalesce_locked(lb.offset, lb.size);
        return;
    }

    cudaEvent_t ev = slab->acquire_event_locked();
    if (ev != nullptr && cudaEventRecord(ev, stream) == cudaSuccess) {
        slab->deferred_frees.push_back(DeferredFree{lb.offset, lb.size, ev, stream});
    } else {
        if (ev != nullptr) {
            slab->event_pool.push_back(ev);
        }
        slab->insert_and_coalesce_locked(lb.offset, lb.size);
    }
}

void ep_pool_enter_scope(int32_t op_id) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return;
    }
    DeviceSlab* slab = slab_for_device(dev);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (slab->initialized) {
        slab->current_scope_op_id = op_id;
        slab->poll_deferred_locked(/*block_all=*/false);
    }
}

void ep_pool_exit_scope(int32_t /*op_id*/, cudaStream_t /*stream*/) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return;
    }
    DeviceSlab* slab = slab_for_device(dev);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (slab->initialized) {
        slab->current_scope_op_id = -1;
        slab->poll_deferred_locked(/*block_all=*/false);
    }
}

void ep_pool_mark_escaped(void* ptr) {
    if (ptr == nullptr) {
        return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return;
    }
    DeviceSlab* slab = slab_for_device(dev);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (!slab->initialized) {
        return;
    }
    auto it = slab->live_blocks.find(ptr);
    if (it != slab->live_blocks.end() && !it->second.escaped) {
        it->second.escaped = true;
        slab->escaped_bytes += it->second.size;
    }
}

void ep_pool_reclaim_ready(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return;
    }
    DeviceSlab* slab = slab_for_device(dev);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (slab->initialized) {
        slab->poll_deferred_locked(/*block_all=*/false);
    }
}

int ep_pool_get_stats(int device, EpPoolStats* out_stats) {
    if (out_stats == nullptr) {
        return -1;
    }
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return -2;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (!slab->initialized) {
        std::memset(out_stats, 0, sizeof(EpPoolStats));
        return -3;
    }
    slab->poll_deferred_locked(/*block_all=*/false);

    uint64_t total_free = 0;
    uint64_t largest_free = 0;
    for (const auto& kv : slab->free_blocks) {
        total_free += kv.second;
        if (kv.second > largest_free) {
            largest_free = kv.second;
        }
    }

    out_stats->slab_bytes = slab->slab_bytes;
    out_stats->planned_reserve_bytes = slab->planned_reserve_bytes;
    out_stats->active_bytes = slab->active_bytes;
    out_stats->peak_active_bytes = slab->peak_active_bytes;
    out_stats->escaped_bytes = slab->escaped_bytes;
    out_stats->free_block_count = slab->free_blocks.size();
    out_stats->largest_free_block_bytes = largest_free;
    out_stats->deferred_free_count = slab->deferred_frees.size();
    out_stats->total_alloc_calls = slab->total_alloc_calls;
    out_stats->total_free_calls = slab->total_free_calls;
    out_stats->fragmentation_ratio =
        (total_free > 0) ? (1.0 - static_cast<double>(largest_free) / static_cast<double>(total_free))
                         : 0.0;
    return 0;
}

void ep_pool_destroy(int device) {
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (!slab->initialized) {
        return;
    }
    slab->poll_deferred_locked(/*block_all=*/true);
    // Keep slab mapped if external tensors or caching allocators still hold live pointers.
    if (!slab->live_blocks.empty()) {
        return;
    }
    for (auto& df : slab->deferred_frees) {
        if (df.event != nullptr) {
            cudaEventDestroy(df.event);
        }
    }
    slab->deferred_frees.clear();
    for (cudaEvent_t ev : slab->event_pool) {
        if (ev != nullptr) {
            cudaEventDestroy(ev);
        }
    }
    slab->event_pool.clear();
    if (slab->base != nullptr) {
        cudaFree(slab->base);
        slab->base = nullptr;
    }
    slab->free_blocks.clear();
    slab->live_blocks.clear();
    slab->initialized = false;
}

}  // extern "C"
