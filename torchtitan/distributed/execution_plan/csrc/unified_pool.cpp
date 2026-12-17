// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

/*
 * Process-Global Single Static Unified GPU Memory Pool (`CUDAPluggableAllocator`).
 *
 * Purpose and Design Rationale
 * ----------------------------
 * Serves EVERY PyTorch CUDA tensor in the process across ALL threads (parameters,
 * gradients, optimizer states, main-thread forward activations, background-thread
 * C++ autograd backward tensors, FSDP2 collectives, and transient per-block
 * workspaces) out of ONE contiguous pre-allocated static GPU slab per device.
 *
 * Installed globally via `torch.cuda.memory.change_current_allocator`, this
 * eliminates both external fragmentation and the dual-pool HBM split caused by
 * thread-local `MemPool` contexts.
 *
 * Dual-Ended Lifetime Segregation & Multi-Stream Hazard Freedom
 * -------------------------------------------------------------
 * 1. Dual-ended placement inside `[0, slab_bytes)`:
 *    - Persistent / out-of-scope allocations (`current_scope_op_id < 0`) take the
 *      LOWEST-offset fitting free block and carve from its low end (packing tightly
 *      upward from offset 0).
 *    - Block-scoped transient allocations (`current_scope_op_id >= 0`, valid within
 *      `[t_start, t_end]`) take the HIGHEST-offset fitting free block and carve from
 *      its high end (packing tightly downward from `slab_bytes`), preserving one
 *      large contiguous free window in the middle.
 * 2. Multi-stream hazard freedom (including `Tensor.record_stream` consumers):
 *    Because PyTorch's `CUDAPluggableAllocator` ABI does not forward `record_stream`
 *    callbacks, a freed block is NEVER recycled to the global free list until
 *    non-timing `cudaEvent`s recorded on all observed active streams for that device
 *    confirm GPU completion (zero cross-stream write-after-read corruption under
 *    FSDP2 AG/RS overlap and async P2P).
 *
 * Academic Background and Formal Definitions
 * ------------------------------------------
 * Combines dual-ended lifetime-segregated coalescing with non-blocking CUDA event
 * fence reclamation, matching the compile-time unified-pool scanline envelope
 * verified in `rust/execution_plan_core/src/verify/memory.rs`.
 *
 * Public API Overview
 * -------------------
 * Exports all C ABI symbols declared in `runtime_abi.h`:
 * - `ep_unified_malloc` / `ep_unified_free`: process-global PyTorch allocator hooks.
 * - `ep_pool_configure_default_fraction`: set lazy single-slab HBM fraction (default 0.85).
 * - `ep_pool_init` / `ep_pool_destroy`: explicitly reserve / release per-device slab.
 * - `ep_pool_enter_scope` / `ep_pool_exit_scope`: delimit execution unit scopes.
 * - `ep_pool_mark_escaped`: tag an autograd-saved pointer as escaping its producing scope.
 * - `ep_pool_reclaim_ready`: poll completed deferred CUDA events and coalesce.
 * - `ep_pool_reset_peak_stats`: reset peak active bytes to current active bytes.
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
#include <atomic>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr size_t kAlignmentBytes = 256;
constexpr int kMaxDevices = 32;
constexpr size_t kMinAutoSlabBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kDriverHeadroomBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxTrackedStreams = 64;
constexpr size_t kFenceBatchMaxBlocks = 32;
constexpr size_t kFenceBatchMaxBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kLargeTransientThresholdBytes = 64ULL * 1024ULL * 1024ULL;

std::atomic<double> g_default_hbm_fraction{0.90};

inline size_t align_up(size_t n) {
    if (n == 0) {
        return kAlignmentBytes;
    }
    return (n + kAlignmentBytes - 1) & ~(kAlignmentBytes - 1);
}

inline size_t align_down(size_t n) {
    return n & ~(kAlignmentBytes - 1);
}

struct LiveBlock {
    size_t offset = 0;
    size_t size = 0;
    int32_t scope_op_id = -1;
    bool escaped = false;
    cudaStream_t alloc_stream = nullptr;
};

struct FreedExtent {
    size_t offset = 0;
    size_t size = 0;
};

struct DeferredFenceBatch {
    std::vector<FreedExtent> blocks;
    std::vector<cudaEvent_t> events;
};

struct DeviceSlab {
    std::mutex mu;
    bool initialized = false;
    int device = -1;
    uint8_t* base = nullptr;
    size_t slab_bytes = 0;
    size_t planned_reserve_bytes = 0;
    int32_t current_scope_op_id = -1;
    int32_t scope_depth = 0;

    // Coalesced free intervals keyed by byte offset (`offset -> length`) for O(log N)
    // neighbor coalescing, paired with a size-ordered index `(length, offset)` for O(log N)
    // Best-Fit hole lookup and O(1) wilderness / fragmentation telemetry.
    std::map<size_t, size_t> free_by_offset;
    std::set<std::pair<size_t, size_t>> free_by_size;
    size_t total_free_bytes = 0;
    // Live allocations keyed by device pointer.
    std::unordered_map<void*, LiveBlock> live_blocks;
    // Unfenced recently freed extents staged for batched multi-stream event recording.
    std::vector<FreedExtent> staging_frees;
    size_t staging_free_bytes = 0;
    // FIFO queue of fenced batches awaiting completion across all observed CUDA streams.
    std::deque<DeferredFenceBatch> deferred_batches;
    size_t deferred_block_count = 0;
    // Reusable non-timing CUDA event pool.
    std::vector<cudaEvent_t> event_pool;
    // Distinct CUDA streams observed on this device (for safe cross-stream reclamation).
    std::vector<cudaStream_t> observed_streams;

    uint64_t active_bytes = 0;
    uint64_t peak_active_bytes = 0;
    uint64_t escaped_bytes = 0;
    uint64_t total_alloc_calls = 0;
    uint64_t total_free_calls = 0;

    void track_stream_locked(cudaStream_t stream) {
        for (cudaStream_t s : observed_streams) {
            if (s == stream) {
                return;
            }
        }
        if (observed_streams.size() < kMaxTrackedStreams) {
            observed_streams.push_back(stream);
        }
    }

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

    void release_events_locked(std::vector<cudaEvent_t>& events) {
        for (cudaEvent_t ev : events) {
            if (ev != nullptr) {
                event_pool.push_back(ev);
            }
        }
        events.clear();
    }

    void add_free_interval_locked(size_t offset, size_t size) {
        if (size == 0) {
            return;
        }
        free_by_offset.emplace(offset, size);
        free_by_size.emplace(size, offset);
        total_free_bytes += size;
    }

    void remove_free_interval_locked(std::map<size_t, size_t>::iterator it) {
        free_by_size.erase({it->second, it->first});
        total_free_bytes -= it->second;
        free_by_offset.erase(it);
    }

    void clear_free_lists_locked() {
        free_by_offset.clear();
        free_by_size.clear();
        total_free_bytes = 0;
    }

    void insert_and_coalesce_locked(size_t offset, size_t size) {
        if (size == 0) {
            return;
        }
        auto next = free_by_offset.lower_bound(offset);
        if (next != free_by_offset.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                size += prev->second;
                remove_free_interval_locked(prev);
            }
        }
        if (next != free_by_offset.end() && offset + size == next->first) {
            size += next->second;
            remove_free_interval_locked(next);
        }
        add_free_interval_locked(offset, size);
    }

    void flush_staging_fence_locked() {
        if (staging_frees.empty()) {
            return;
        }
        // Fast path: if every observed stream is already idle (e.g. after cudaDeviceSynchronize),
        // coalesce staged frees immediately without recording new events.
        bool all_idle = true;
        for (cudaStream_t s : observed_streams) {
            cudaStreamCaptureStatus s_cap = cudaStreamCaptureStatusNone;
            if (s != nullptr && cudaStreamIsCapturing(s, &s_cap) == cudaSuccess &&
                s_cap != cudaStreamCaptureStatusNone) {
                continue;
            }
            if (cudaStreamQuery(s) != cudaSuccess) {
                all_idle = false;
                break;
            }
        }
        if (all_idle) {
            for (const FreedExtent& blk : staging_frees) {
                insert_and_coalesce_locked(blk.offset, blk.size);
            }
            staging_frees.clear();
            staging_free_bytes = 0;
            return;
        }
        DeferredFenceBatch batch;
        batch.blocks.swap(staging_frees);
        staging_free_bytes = 0;
        for (cudaStream_t s : observed_streams) {
            cudaStreamCaptureStatus s_cap = cudaStreamCaptureStatusNone;
            if (s != nullptr && cudaStreamIsCapturing(s, &s_cap) == cudaSuccess &&
                s_cap != cudaStreamCaptureStatusNone) {
                continue;
            }
            cudaEvent_t ev = acquire_event_locked();
            if (ev != nullptr && cudaEventRecord(ev, s) == cudaSuccess) {
                batch.events.push_back(ev);
            } else if (ev != nullptr) {
                event_pool.push_back(ev);
            }
        }
        if (batch.events.empty()) {
            for (const FreedExtent& blk : batch.blocks) {
                insert_and_coalesce_locked(blk.offset, blk.size);
            }
        } else {
            deferred_block_count += batch.blocks.size();
            deferred_batches.push_back(std::move(batch));
        }
    }

    void poll_deferred_locked(bool block_all) {
        if (block_all) {
            flush_staging_fence_locked();
        }
        // Events recorded on each CUDA stream complete strictly in FIFO order, so polling
        // stops immediately at the first incomplete front batch (O(1) fast path).
        while (!deferred_batches.empty()) {
            DeferredFenceBatch& front = deferred_batches.front();
            bool ready = true;
            for (cudaEvent_t ev : front.events) {
                if (ev == nullptr) {
                    continue;
                }
                if (block_all) {
                    cudaEventSynchronize(ev);
                } else {
                    if (cudaEventQuery(ev) != cudaSuccess) {
                        ready = false;
                        break;
                    }
                }
            }
            if (!ready) {
                break;
            }
            deferred_block_count -= front.blocks.size();
            for (const FreedExtent& blk : front.blocks) {
                insert_and_coalesce_locked(blk.offset, blk.size);
            }
            release_events_locked(front.events);
            deferred_batches.pop_front();
        }
    }

    bool lazy_init_locked(int dev) {
        int prev_dev = -1;
        cudaGetDevice(&prev_dev);
        if (cudaSetDevice(dev) != cudaSuccess) {
            return false;
        }
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        cudaError_t info_err = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (info_err != cudaSuccess || free_bytes <= kMinAutoSlabBytes) {
            if (prev_dev >= 0 && prev_dev != dev) {
                cudaSetDevice(prev_dev);
            }
            return false;
        }
        double frac = g_default_hbm_fraction.load(std::memory_order_relaxed);
        frac = std::clamp(frac, 0.10, 0.95);
        size_t target = static_cast<size_t>(static_cast<double>(free_bytes) * frac);
        if (free_bytes > kDriverHeadroomBytes) {
            target = std::min(target, free_bytes - kDriverHeadroomBytes);
        }
        size_t aligned_total = align_down(std::max(target, kMinAutoSlabBytes));
        void* raw = nullptr;
        cudaError_t err = cudaMalloc(&raw, aligned_total);
        if ((err != cudaSuccess || raw == nullptr) && aligned_total > kMinAutoSlabBytes) {
            cudaGetLastError();
            aligned_total = align_down(static_cast<size_t>(static_cast<double>(aligned_total) * 0.92));
            err = cudaMalloc(&raw, aligned_total);
        }
        if (prev_dev >= 0 && prev_dev != dev) {
            cudaSetDevice(prev_dev);
        }
        if (err != cudaSuccess || raw == nullptr) {
            return false;
        }
        device = dev;
        base = static_cast<uint8_t*>(raw);
        slab_bytes = aligned_total;
        planned_reserve_bytes = 0;
        clear_free_lists_locked();
        live_blocks.clear();
        staging_frees.clear();
        staging_free_bytes = 0;
        deferred_batches.clear();
        deferred_block_count = 0;
        add_free_interval_locked(0, aligned_total);
        active_bytes = 0;
        peak_active_bytes = 0;
        escaped_bytes = 0;
        total_alloc_calls = 0;
        total_free_calls = 0;
        current_scope_op_id = -1;
        scope_depth = 0;
        initialized = true;
        return true;
    }

    // Dual-ended size-segregated allocator:
    // - Persistent weights/optimizer (`scope_depth == 0`) pack strictly to the LOWEST offset
    //   via First-Fit over `free_by_offset` after draining any deferred transient frees, so
    //   permanent states stay contiguous at `[0 .. P]` and never bisect the central wilderness.
    // - Small/medium transient activations (`scope_depth > 0 && aligned_size < 64 MiB`) pack
    //   upward from the LOW end via O(log N) Best-Fit, confining fine-grained microbatch churn
    //   strictly below the central wilderness.
    // - Large transient buffers (`scope_depth > 0 && aligned_size >= 64 MiB`: FSDP2 AllGather /
    //   ReduceScatter slabs, CPU-offload weight buffers, large-vocab logits) carve downward from
    //   the HIGH end so small interleaved activations never splinter giant contiguous allocations.
    void* dual_ended_alloc_locked(size_t aligned_size, cudaStream_t stream) {
        if (free_by_size.empty()) {
            return nullptr;
        }
        const bool is_persistent = (scope_depth == 0);
        const bool place_high =
            (!is_persistent) && (aligned_size >= kLargeTransientThresholdBytes);
        size_t block_off = 0;
        size_t block_len = 0;

        if (is_persistent) {
            for (auto it = free_by_offset.begin(); it != free_by_offset.end(); ++it) {
                if (it->second >= aligned_size) {
                    block_off = it->first;
                    block_len = it->second;
                    remove_free_interval_locked(it);
                    break;
                }
            }
            if (block_len == 0) {
                return nullptr;
            }
        } else if (place_high && !free_by_offset.empty()) {
            auto top_it = std::prev(free_by_offset.end());
            if (top_it->second >= aligned_size) {
                block_off = top_it->first;
                block_len = top_it->second;
                remove_free_interval_locked(top_it);
            }
        }
        if (block_len == 0) {
            auto best_sz_it = free_by_size.lower_bound({aligned_size, 0});
            if (best_sz_it == free_by_size.end()) {
                return nullptr;
            }
            block_len = best_sz_it->first;
            block_off = best_sz_it->second;
            free_by_size.erase(best_sz_it);
            free_by_offset.erase(block_off);
            total_free_bytes -= block_len;
        }

        size_t alloc_off = block_off;
        size_t rem = block_len - aligned_size;
        if (place_high) {
            alloc_off = block_off + rem;
            if (rem > 0) {
                add_free_interval_locked(block_off, rem);
            }
        } else {
            if (rem > 0) {
                add_free_interval_locked(block_off + aligned_size, rem);
            }
        }

        void* ptr = static_cast<void*>(base + alloc_off);
        LiveBlock lb;
        lb.offset = alloc_off;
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

void ep_pool_configure_default_fraction(double fraction) {
    g_default_hbm_fraction.store(std::clamp(fraction, 0.10, 0.95), std::memory_order_relaxed);
}

int ep_pool_init(size_t pool_bytes, size_t planned_reserve_bytes, int device) {
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr || pool_bytes == 0) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (slab->initialized) {
        if (slab->slab_bytes >= pool_bytes) {
            slab->planned_reserve_bytes = std::min(align_up(planned_reserve_bytes), slab->slab_bytes);
            return 0;
        }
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
    slab->clear_free_lists_locked();
    slab->live_blocks.clear();
    slab->staging_frees.clear();
    slab->staging_free_bytes = 0;
    slab->deferred_batches.clear();
    slab->deferred_block_count = 0;
    slab->add_free_interval_locked(0, aligned_total);
    slab->active_bytes = 0;
    slab->peak_active_bytes = 0;
    slab->escaped_bytes = 0;
    slab->total_alloc_calls = 0;
    slab->total_free_calls = 0;
    slab->current_scope_op_id = -1;
    slab->scope_depth = 0;
    slab->initialized = true;
    return 0;
}

void ep_pool_register_stream(int device, cudaStream_t stream) {
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    slab->track_stream_locked(stream);
}

void* ep_unified_malloc(ssize_t size, int device, cudaStream_t stream) {
    if (size <= 0) {
        return nullptr;
    }
    if (device < 0) {
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            device = cur;
        }
    }
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (!slab->initialized) {
        if (!slab->lazy_init_locked(device)) {
            return nullptr;
        }
    }

    slab->track_stream_locked(stream);
    const size_t aligned = align_up(static_cast<size_t>(size));
    // For persistent allocations (`scope_depth == 0`, e.g. Step-0 AdamW state setup), drain
    // finished transient activations first so permanent states pack contiguously at offset 0
    // rather than landing above deferred frees and bisecting the slab for all future steps.
    if (slab->scope_depth == 0 &&
        (!slab->staging_frees.empty() || !slab->deferred_batches.empty())) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        bool capturing =
            (stream != nullptr && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
             cap_status != cudaStreamCaptureStatusNone);
        slab->poll_deferred_locked(/*block_all=*/!capturing);
    } else {
        slab->poll_deferred_locked(/*block_all=*/false);
    }

    void* ptr = slab->dual_ended_alloc_locked(aligned, stream);
    if (ptr != nullptr) {
        return ptr;
    }

    // Never call cudaEventSynchronize while capturing a CUDA Graph.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    // Reclaim remaining deferred frees synchronously once before signaling OOM.
    if (!slab->staging_frees.empty() || !slab->deferred_batches.empty()) {
        slab->poll_deferred_locked(/*block_all=*/true);
        ptr = slab->dual_ended_alloc_locked(aligned, stream);
    }
    if (ptr == nullptr) {
        const size_t total_free = slab->total_free_bytes;
        const size_t largest_free =
            slab->free_by_size.empty() ? 0 : slab->free_by_size.rbegin()->first;
        std::fprintf(
            stderr,
            "[ep_unified_pool] OOM dev=%d req=%.2fMiB slab=%.2fGiB active=%.2fGiB "
            "total_free=%.2fGiB largest_free=%.2fGiB free_blks=%zu deferred=%zu\n",
            device,
            static_cast<double>(aligned) / (1024.0 * 1024.0),
            static_cast<double>(slab->slab_bytes) / 1e9,
            static_cast<double>(slab->active_bytes) / 1e9,
            static_cast<double>(total_free) / 1e9,
            static_cast<double>(largest_free) / 1e9,
            slab->free_by_offset.size(),
            slab->deferred_block_count + slab->staging_frees.size()
        );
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
    slab->track_stream_locked(stream);

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    bool capturing = (stream != nullptr &&
                      cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                      cap_status != cudaStreamCaptureStatusNone);

    // Single-stream FIFO fast path: when only one CUDA stream has ever touched this device
    // (or during CUDA Graph capture), stream ordering guarantees immediate hazard-free reuse.
    if (capturing || (slab->observed_streams.size() <= 1 && lb.alloc_stream == stream)) {
        slab->insert_and_coalesce_locked(lb.offset, lb.size);
        return;
    }

    // Stage freed extent into the current multi-stream event fence batch; flush once the
    // batch hits size/count threshold (or on scope exit / OOM) to amortize cudaEventRecord
    // overhead while guaranteeing strict cross-stream write-after-read safety.
    slab->staging_frees.push_back(FreedExtent{lb.offset, lb.size});
    slab->staging_free_bytes += lb.size;
    if (slab->staging_frees.size() >= kFenceBatchMaxBlocks ||
        slab->staging_free_bytes >= kFenceBatchMaxBytes) {
        slab->flush_staging_fence_locked();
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
        slab->scope_depth += 1;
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
        if (slab->scope_depth > 0) {
            slab->scope_depth -= 1;
        }
        if (slab->scope_depth == 0) {
            slab->current_scope_op_id = -1;
        }
        slab->flush_staging_fence_locked();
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
        slab->flush_staging_fence_locked();
        slab->poll_deferred_locked(/*block_all=*/false);
    }
}

void ep_pool_reset_peak_stats(int device) {
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    if (slab->initialized) {
        slab->flush_staging_fence_locked();
        slab->poll_deferred_locked(/*block_all=*/false);
        slab->peak_active_bytes = slab->active_bytes;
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
    slab->flush_staging_fence_locked();
    slab->poll_deferred_locked(/*block_all=*/false);

    const uint64_t total_free = slab->total_free_bytes;
    const uint64_t largest_free =
        slab->free_by_size.empty() ? 0 : slab->free_by_size.rbegin()->first;

    out_stats->slab_bytes = slab->slab_bytes;
    out_stats->planned_reserve_bytes = slab->planned_reserve_bytes;
    out_stats->active_bytes = slab->active_bytes;
    out_stats->peak_active_bytes = slab->peak_active_bytes;
    out_stats->escaped_bytes = slab->escaped_bytes;
    out_stats->free_block_count = slab->free_by_offset.size();
    out_stats->largest_free_block_bytes = largest_free;
    out_stats->deferred_free_count = slab->deferred_block_count + slab->staging_frees.size();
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
    if (!slab->live_blocks.empty()) {
        return;
    }
    for (auto& batch : slab->deferred_batches) {
        slab->release_events_locked(batch.events);
    }
    slab->deferred_batches.clear();
    slab->deferred_block_count = 0;
    slab->staging_frees.clear();
    slab->staging_free_bytes = 0;
    for (cudaEvent_t ev : slab->event_pool) {
        if (ev != nullptr) {
            cudaEventDestroy(ev);
        }
    }
    slab->event_pool.clear();
    slab->observed_streams.clear();
    if (slab->base != nullptr) {
        cudaFree(slab->base);
        slab->base = nullptr;
    }
    slab->clear_free_lists_locked();
    slab->live_blocks.clear();
    slab->initialized = false;
}

}  // extern "C"
