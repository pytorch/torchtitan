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
 *    - Persistent / out-of-scope allocations (`scope_depth == 0`) take the
 *      LOWEST-offset fitting free block and carve from its low end (packing tightly
 *      upward from offset 0).
 *    - Small/medium transient activations (`scope_depth > 0 && size < 64 MiB`) pack
 *      upward via O(log N) lowest-offset Best-Fit.
 *    - Large transient buffers (`scope_depth > 0 && size >= 64 MiB`) take the
 *      HIGHEST-offset fitting free block and carve from its high end (packing
 *      tightly downward from `slab_bytes`), preserving one large contiguous free
 *      window in the middle.
 * 2. Multi-stream hazard freedom with zero-stall same-stream FIFO reuse:
 *    Because PyTorch's `CUDAPluggableAllocator` ABI does not forward `record_stream`
 *    callbacks, a freed block is never recycled until non-timing `cudaEvent`s
 *    recorded on all OTHER observed streams confirm GPU completion. Once all other
 *    streams have passed the free point, the freeing stream can immediately reuse
 *    and coalesce the block via CUDA stream FIFO ordering (with zero host stall and
 *    zero deferred backlog), while any other stream skips it for globally clean
 *    space or orders via a non-blocking GPU-side `cudaStreamWaitEvent`.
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
 * - `ep_pool_configure_default_fraction`: set lazy single-slab HBM fraction (default 0.90).
 * - `ep_pool_init` / `ep_pool_destroy`: explicitly reserve / release per-device slab.
 * - `ep_pool_bind_static_plan` / `ep_pool_clear_static_plan` / `ep_pool_static_offset_hits`:
 *   bind and query compile-time 2D strip-packed static byte offsets inside the slab.
 * - `ep_pool_enter_scope` / `ep_pool_exit_scope`: delimit execution unit scopes.
 * - `ep_pool_mark_escaped`: tag an autograd-saved pointer as escaping its producing scope.
 * - `ep_pool_reclaim_ready`: poll completed deferred CUDA events and coalesce.
 * - `ep_pool_reset_peak_stats`: reset peak active bytes to current active bytes.
 * - `ep_pool_get_stats`: read exact live slab and fragmentation telemetry.
 * - Optional `LD_PRELOAD` constructor (`EP_UNIFIED_POOL_PRELOAD=1`): pre-configures
 *   slab fraction and exports `EP_UNIFIED_POOL_PRELOADED_SO` before Python imports load.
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
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// Minimal CUDA Driver API Virtual Memory Management (VMM) ABI loaded dynamically via
// `libcuda.so.1` (zero extra link-time dependency). Backs the single static physical HBM
// pool with fixed physical chunks mapped inside an oversized contiguous virtual address
// reservation so rare external fragmentation is resolved in-place via zero-copy page-table
// remapping (`cuMemUnmap` + `cuMemMap` on free chunks) without ever moving live tensors.
using CUresult = int;
using CUdeviceptr = unsigned long long;
using CUmemGenericAllocationHandle = unsigned long long;
constexpr CUresult kCuSuccess = 0;
constexpr int kCuMemAllocationTypePinned = 1;
constexpr int kCuMemLocationTypeDevice = 1;
constexpr int kCuMemAllocGranularityMinimum = 0;
constexpr int kCuMemAccessFlagsProtReadWrite = 3;

struct EpCuMemLocation {
    int type;
    int id;
};

struct EpCuMemAllocationProp {
    int type;
    int requestedHandleTypes;
    EpCuMemLocation location;
    void* win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
};

struct EpCuMemAccessDesc {
    EpCuMemLocation location;
    int flags;
};

struct VmmApi {
    bool available = false;
    CUresult (*cuMemGetAllocationGranularity)(size_t*, const EpCuMemAllocationProp*, int) = nullptr;
    CUresult (*cuMemAddressReserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*cuMemAddressFree)(CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemCreate)(CUmemGenericAllocationHandle*, size_t, const EpCuMemAllocationProp*, unsigned long long) = nullptr;
    CUresult (*cuMemRelease)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*cuMemUnmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const EpCuMemAccessDesc*, size_t) = nullptr;

    VmmApi() {
        void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) {
            return;
        }
        cuMemGetAllocationGranularity = reinterpret_cast<decltype(cuMemGetAllocationGranularity)>(
            dlsym(handle, "cuMemGetAllocationGranularity")
        );
        cuMemAddressReserve = reinterpret_cast<decltype(cuMemAddressReserve)>(
            dlsym(handle, "cuMemAddressReserve")
        );
        cuMemAddressFree = reinterpret_cast<decltype(cuMemAddressFree)>(
            dlsym(handle, "cuMemAddressFree")
        );
        cuMemCreate = reinterpret_cast<decltype(cuMemCreate)>(dlsym(handle, "cuMemCreate"));
        cuMemRelease = reinterpret_cast<decltype(cuMemRelease)>(dlsym(handle, "cuMemRelease"));
        cuMemMap = reinterpret_cast<decltype(cuMemMap)>(dlsym(handle, "cuMemMap"));
        cuMemUnmap = reinterpret_cast<decltype(cuMemUnmap)>(dlsym(handle, "cuMemUnmap"));
        cuMemSetAccess = reinterpret_cast<decltype(cuMemSetAccess)>(dlsym(handle, "cuMemSetAccess"));
        available = (cuMemGetAllocationGranularity != nullptr && cuMemAddressReserve != nullptr &&
                     cuMemAddressFree != nullptr && cuMemCreate != nullptr &&
                     cuMemRelease != nullptr && cuMemMap != nullptr && cuMemUnmap != nullptr &&
                     cuMemSetAccess != nullptr);
    }
};

const VmmApi& get_vmm_api() {
    static const VmmApi api;
    return api;
}

constexpr size_t kAlignmentBytes = 256;
constexpr int kMaxDevices = 32;
constexpr size_t kMinAutoSlabBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kDriverHeadroomBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxTrackedStreams = 64;
constexpr size_t kFenceBatchMaxBlocks = 16;
constexpr size_t kFenceBatchMaxBytes = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kLargeTransientThresholdBytes = 64ULL * 1024ULL * 1024ULL;

std::atomic<double> g_default_hbm_fraction{0.90};
std::atomic<bool> g_preload_active{false};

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
    int32_t static_slot_idx = -1;
    uint64_t static_plan_gen = 0;
};

struct BoundStaticSlot {
    size_t offset_bytes = 0;
    size_t size_bytes = 0;
    int32_t birth_op = -1;
    int32_t death_op = -1;
    uint8_t region = 0;
    bool in_use = false;
};

struct FreedExtent {
    size_t offset = 0;
    size_t size = 0;
    cudaStream_t free_stream = nullptr;
};

struct FreeInterval {
    size_t size = 0;
    // When `!has_owner` (or `ready_epoch <= completed_epoch[owner_stream]`),
    // all observed CUDA streams have passed the free point -> globally clean.
    // Otherwise, every OTHER stream has passed the free point, so `owner_stream`
    // (which may legitimately be the default stream `nullptr`) can reuse and
    // coalesce this extent immediately via CUDA stream FIFO ordering, while any
    // other stream prefers globally clean blocks or orders via `cudaStreamWaitEvent`.
    bool has_owner = false;
    cudaStream_t owner_stream = nullptr;
    uint64_t ready_epoch = 0;
};

struct StreamEpochFence {
    uint64_t epoch = 0;
    cudaEvent_t event = nullptr;
};

struct DeferredFenceBatch {
    std::vector<FreedExtent> blocks;
    bool has_common_stream = false;
    cudaStream_t common_stream = nullptr;
    cudaEvent_t common_event = nullptr;
    std::vector<cudaEvent_t> wait_events;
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
    std::vector<int32_t> scope_op_stack;

    // Compile-time static offset slots indexed by `birth_op` for deterministic placement.
    std::vector<BoundStaticSlot> static_slots;
    std::unordered_map<int32_t, std::vector<size_t>> static_slots_by_birth_op;
    uint64_t static_plan_generation = 0;
    uint64_t static_offset_hits = 0;

    // Optional CUDA Driver VMM backing for zero-copy hardware-MMU defragmentation of free chunks.
    bool vmm_enabled = false;
    CUdeviceptr vmm_va_base = 0;
    size_t vmm_va_bytes = 0;
    size_t vmm_chunk_bytes = 0;
    std::unordered_map<size_t, CUmemGenericAllocationHandle> vmm_mapped_chunks;
    std::map<size_t, size_t> vmm_unmapped_va_by_offset;
    uint64_t vmm_defrag_count = 0;

    // Coalesced free intervals keyed by byte offset (`offset -> FreeInterval`) for O(log N)
    // neighbor coalescing, paired with a size-ordered index `(length, offset)` for O(log N)
    // Best-Fit hole lookup and O(1) wilderness / fragmentation telemetry.
    std::map<size_t, FreeInterval> free_by_offset;
    std::set<std::pair<size_t, size_t>> free_by_size;
    size_t total_free_bytes = 0;
    // Live allocations keyed by device pointer.
    std::unordered_map<void*, LiveBlock> live_blocks;
    // Unfenced recently freed extents staged for batched multi-stream event recording.
    std::vector<FreedExtent> staging_frees;
    size_t staging_free_bytes = 0;
    // FIFO queue of fenced batches awaiting completion on non-owner observed CUDA streams.
    std::deque<DeferredFenceBatch> deferred_batches;
    size_t deferred_block_count = 0;
    // Per-stream FIFO epoch events tracking when same-stream-reclaimed blocks become
    // globally clean for every other CUDA stream.
    std::unordered_map<cudaStream_t, std::deque<StreamEpochFence>> stream_epochs;
    std::unordered_map<cudaStream_t, uint64_t> completed_epoch;
    uint64_t next_epoch = 1;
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

    static bool is_stream_capturing(cudaStream_t s) {
        if (s == nullptr) {
            return false;
        }
        cudaStreamCaptureStatus s_cap = cudaStreamCaptureStatusNone;
        return (cudaStreamIsCapturing(s, &s_cap) == cudaSuccess &&
                s_cap != cudaStreamCaptureStatusNone);
    }

    uint64_t completed_epoch_locked(cudaStream_t s) const {
        auto it = completed_epoch.find(s);
        return (it == completed_epoch.end()) ? 0 : it->second;
    }

    void normalize_owner_locked(bool& has_owner, cudaStream_t& owner, uint64_t& epoch) const {
        if (has_owner && epoch <= completed_epoch_locked(owner)) {
            has_owner = false;
            owner = nullptr;
            epoch = 0;
        }
    }

    bool is_interval_clean_for_stream_locked(const FreeInterval& fi, cudaStream_t req_stream) const {
        if (!fi.has_owner || fi.owner_stream == req_stream) {
            return true;
        }
        return fi.ready_epoch <= completed_epoch_locked(fi.owner_stream);
    }

    cudaEvent_t find_epoch_event_locked(bool has_owner, cudaStream_t owner, uint64_t epoch) const {
        if (!has_owner || epoch <= completed_epoch_locked(owner)) {
            return nullptr;
        }
        auto it = stream_epochs.find(owner);
        if (it == stream_epochs.end()) {
            return nullptr;
        }
        for (const StreamEpochFence& f : it->second) {
            if (f.epoch >= epoch) {
                return f.event;
            }
        }
        return nullptr;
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

    void release_event_locked(cudaEvent_t ev) {
        if (ev != nullptr) {
            event_pool.push_back(ev);
        }
    }

    void release_events_locked(std::vector<cudaEvent_t>& events) {
        for (cudaEvent_t ev : events) {
            if (ev != nullptr) {
                event_pool.push_back(ev);
            }
        }
        events.clear();
    }

    void add_free_interval_locked(
        size_t offset,
        size_t size,
        bool has_owner = false,
        cudaStream_t owner_stream = nullptr,
        uint64_t ready_epoch = 0
    ) {
        if (size == 0) {
            return;
        }
        normalize_owner_locked(has_owner, owner_stream, ready_epoch);
        free_by_offset.emplace(offset, FreeInterval{size, has_owner, owner_stream, ready_epoch});
        free_by_size.emplace(size, offset);
        total_free_bytes += size;
    }

    void remove_free_interval_locked(std::map<size_t, FreeInterval>::iterator it) {
        free_by_size.erase({it->second.size, it->first});
        total_free_bytes -= it->second.size;
        free_by_offset.erase(it);
    }

    void clear_free_lists_locked() {
        free_by_offset.clear();
        free_by_size.clear();
        total_free_bytes = 0;
    }

    void clear_stream_epochs_locked() {
        for (auto& kv : stream_epochs) {
            for (const StreamEpochFence& f : kv.second) {
                release_event_locked(f.event);
            }
            kv.second.clear();
        }
        stream_epochs.clear();
        completed_epoch.clear();
        next_epoch = 1;
    }

    void insert_and_coalesce_locked(
        size_t offset,
        size_t size,
        bool has_owner = false,
        cudaStream_t owner_stream = nullptr,
        uint64_t ready_epoch = 0
    ) {
        if (size == 0) {
            return;
        }
        normalize_owner_locked(has_owner, owner_stream, ready_epoch);
        auto next = free_by_offset.lower_bound(offset);
        if (next != free_by_offset.begin()) {
            auto prev = std::prev(next);
            bool prev_has_owner = prev->second.has_owner;
            cudaStream_t prev_owner = prev->second.owner_stream;
            uint64_t prev_epoch = prev->second.ready_epoch;
            normalize_owner_locked(prev_has_owner, prev_owner, prev_epoch);
            if (prev->first + prev->second.size == offset &&
                (!prev_has_owner || !has_owner || prev_owner == owner_stream)) {
                offset = prev->first;
                size += prev->second.size;
                if (!has_owner) {
                    has_owner = prev_has_owner;
                    owner_stream = prev_owner;
                    ready_epoch = prev_epoch;
                } else if (prev_has_owner && prev_owner == owner_stream) {
                    ready_epoch = std::max(ready_epoch, prev_epoch);
                }
                remove_free_interval_locked(prev);
            }
        }
        if (next != free_by_offset.end() && offset + size == next->first) {
            bool next_has_owner = next->second.has_owner;
            cudaStream_t next_owner = next->second.owner_stream;
            uint64_t next_epoch = next->second.ready_epoch;
            normalize_owner_locked(next_has_owner, next_owner, next_epoch);
            if (!next_has_owner || !has_owner || next_owner == owner_stream) {
                size += next->second.size;
                if (!has_owner) {
                    has_owner = next_has_owner;
                    owner_stream = next_owner;
                    ready_epoch = next_epoch;
                } else if (next_has_owner && next_owner == owner_stream) {
                    ready_epoch = std::max(ready_epoch, next_epoch);
                }
                remove_free_interval_locked(next);
            }
        }
        add_free_interval_locked(offset, size, has_owner, owner_stream, ready_epoch);
    }

    // Coalesce any adjacent free intervals whose stream epochs have since completed.
    void coalesce_adjacent_clean_locked() {
        if (free_by_offset.size() < 2) {
            return;
        }
        auto it = free_by_offset.begin();
        while (it != free_by_offset.end()) {
            normalize_owner_locked(
                it->second.has_owner, it->second.owner_stream, it->second.ready_epoch
            );
            auto next = std::next(it);
            if (next == free_by_offset.end()) {
                break;
            }
            normalize_owner_locked(
                next->second.has_owner, next->second.owner_stream, next->second.ready_epoch
            );
            if (it->first + it->second.size == next->first &&
                (!it->second.has_owner || !next->second.has_owner ||
                 it->second.owner_stream == next->second.owner_stream)) {
                size_t merged_off = it->first;
                size_t merged_sz = it->second.size + next->second.size;
                bool merged_has_owner = it->second.has_owner || next->second.has_owner;
                cudaStream_t merged_owner =
                    it->second.has_owner ? it->second.owner_stream : next->second.owner_stream;
                uint64_t merged_epoch = std::max(it->second.ready_epoch, next->second.ready_epoch);
                remove_free_interval_locked(next);
                remove_free_interval_locked(it);
                add_free_interval_locked(
                    merged_off, merged_sz, merged_has_owner, merged_owner, merged_epoch
                );
                it = free_by_offset.find(merged_off);
            } else {
                ++it;
            }
        }
    }

    void poll_stream_epochs_locked(bool block_all) {
        for (auto& kv : stream_epochs) {
            cudaStream_t s = kv.first;
            auto& q = kv.second;
            while (!q.empty()) {
                StreamEpochFence& front = q.front();
                if (front.event != nullptr) {
                    if (block_all) {
                        cudaEventSynchronize(front.event);
                    } else if (cudaEventQuery(front.event) != cudaSuccess) {
                        break;
                    }
                    release_event_locked(front.event);
                }
                uint64_t& comp = completed_epoch[s];
                if (front.epoch > comp) {
                    comp = front.epoch;
                }
                q.pop_front();
            }
        }
    }

    void flush_staging_fence_locked() {
        if (staging_frees.empty()) {
            return;
        }
        bool same_stream = true;
        cudaStream_t common_s = staging_frees[0].free_stream;
        for (size_t i = 1; i < staging_frees.size(); ++i) {
            if (staging_frees[i].free_stream != common_s) {
                same_stream = false;
                break;
            }
        }

        // Check whether all non-owner observed streams (or all streams if mixed) are already idle.
        bool all_others_idle = true;
        bool common_idle = true;
        for (cudaStream_t s : observed_streams) {
            if (is_stream_capturing(s)) {
                continue;
            }
            bool idle = (cudaStreamQuery(s) == cudaSuccess);
            if (same_stream && s == common_s) {
                common_idle = idle;
            } else if (!idle) {
                all_others_idle = false;
            }
        }

        // Fast path 1: every observed stream is idle -> globally clean immediately.
        if (all_others_idle && (!same_stream || common_idle)) {
            for (const FreedExtent& blk : staging_frees) {
                insert_and_coalesce_locked(blk.offset, blk.size, false, nullptr, 0);
            }
            staging_frees.clear();
            staging_free_bytes = 0;
            return;
        }

        // Fast path 2: all OTHER observed streams are idle while `common_s` is busy ->
        // immediately reclaim into `free_by_offset` tagged with `(common_s, epoch)` so
        // subsequent layers on `common_s` reuse this memory with zero stall/backlog.
        if (same_stream && all_others_idle && !is_stream_capturing(common_s)) {
            cudaEvent_t owner_ev = acquire_event_locked();
            uint64_t epoch = 0;
            bool has_owner_tag = false;
            cudaStream_t owner_tag = nullptr;
            if (owner_ev != nullptr && cudaEventRecord(owner_ev, common_s) == cudaSuccess) {
                epoch = next_epoch++;
                has_owner_tag = true;
                owner_tag = common_s;
                stream_epochs[common_s].push_back(StreamEpochFence{epoch, owner_ev});
            } else if (owner_ev != nullptr) {
                release_event_locked(owner_ev);
            }
            for (const FreedExtent& blk : staging_frees) {
                insert_and_coalesce_locked(blk.offset, blk.size, has_owner_tag, owner_tag, epoch);
            }
            staging_frees.clear();
            staging_free_bytes = 0;
            return;
        }

        // General multi-stream path: record events on busy non-owner streams (and an optional
        // epoch event on `common_s`) so blocks reclaim as soon as non-owner streams finish.
        DeferredFenceBatch batch;
        batch.blocks.swap(staging_frees);
        staging_free_bytes = 0;
        batch.has_common_stream = same_stream;
        batch.common_stream = same_stream ? common_s : nullptr;

        for (cudaStream_t s : observed_streams) {
            if (is_stream_capturing(s)) {
                continue;
            }
            if (cudaStreamQuery(s) == cudaSuccess) {
                continue;
            }
            cudaEvent_t ev = acquire_event_locked();
            if (ev != nullptr && cudaEventRecord(ev, s) == cudaSuccess) {
                if (same_stream && s == common_s) {
                    batch.common_event = ev;
                } else {
                    batch.wait_events.push_back(ev);
                }
            } else if (ev != nullptr) {
                release_event_locked(ev);
            }
        }

        if (batch.wait_events.empty()) {
            uint64_t epoch = 0;
            bool has_owner_tag = false;
            cudaStream_t owner_tag = nullptr;
            if (batch.has_common_stream && batch.common_event != nullptr) {
                epoch = next_epoch++;
                has_owner_tag = true;
                owner_tag = batch.common_stream;
                stream_epochs[batch.common_stream].push_back(
                    StreamEpochFence{epoch, batch.common_event}
                );
                batch.common_event = nullptr;
            }
            for (const FreedExtent& blk : batch.blocks) {
                insert_and_coalesce_locked(blk.offset, blk.size, has_owner_tag, owner_tag, epoch);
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
        poll_stream_epochs_locked(block_all);
        // Events recorded on each CUDA stream complete strictly in FIFO order, so polling
        // stops immediately at the first incomplete front batch (O(1) fast path).
        while (!deferred_batches.empty()) {
            DeferredFenceBatch& front = deferred_batches.front();
            bool ready = true;
            for (cudaEvent_t ev : front.wait_events) {
                if (ev == nullptr) {
                    continue;
                }
                if (block_all) {
                    cudaEventSynchronize(ev);
                } else if (cudaEventQuery(ev) != cudaSuccess) {
                    ready = false;
                    break;
                }
            }
            if (!ready) {
                break;
            }
            bool has_owner_tag = false;
            cudaStream_t owner_tag = nullptr;
            uint64_t epoch = 0;
            if (front.has_common_stream && front.common_event != nullptr) {
                if (block_all) {
                    cudaEventSynchronize(front.common_event);
                    release_event_locked(front.common_event);
                    front.common_event = nullptr;
                } else if (cudaEventQuery(front.common_event) == cudaSuccess) {
                    release_event_locked(front.common_event);
                    front.common_event = nullptr;
                } else {
                    epoch = next_epoch++;
                    has_owner_tag = true;
                    owner_tag = front.common_stream;
                    stream_epochs[front.common_stream].push_back(
                        StreamEpochFence{epoch, front.common_event}
                    );
                    front.common_event = nullptr;
                }
            }
            deferred_block_count -= front.blocks.size();
            for (const FreedExtent& blk : front.blocks) {
                insert_and_coalesce_locked(blk.offset, blk.size, has_owner_tag, owner_tag, epoch);
            }
            release_events_locked(front.wait_events);
            deferred_batches.pop_front();
        }
    }

    void insert_unmapped_va_locked(size_t offset, size_t size) {
        if (size == 0) {
            return;
        }
        auto next = vmm_unmapped_va_by_offset.lower_bound(offset);
        if (next != vmm_unmapped_va_by_offset.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                size += prev->second;
                vmm_unmapped_va_by_offset.erase(prev);
            }
        }
        if (next != vmm_unmapped_va_by_offset.end() && offset + size == next->first) {
            size += next->second;
            vmm_unmapped_va_by_offset.erase(next);
        }
        vmm_unmapped_va_by_offset.emplace(offset, size);
    }

    bool alloc_unmapped_va_locked(size_t need_bytes, size_t& out_offset) {
        for (auto it = vmm_unmapped_va_by_offset.begin(); it != vmm_unmapped_va_by_offset.end(); ++it) {
            if (it->second >= need_bytes) {
                out_offset = it->first;
                size_t rem = it->second - need_bytes;
                vmm_unmapped_va_by_offset.erase(it);
                if (rem > 0) {
                    vmm_unmapped_va_by_offset.emplace(out_offset + need_bytes, rem);
                }
                return true;
            }
        }
        return false;
    }

    void release_slab_memory_locked() {
        if (vmm_enabled) {
            const VmmApi& vmm = get_vmm_api();
            if (vmm.available && vmm_va_base != 0) {
                for (const auto& kv : vmm_mapped_chunks) {
                    vmm.cuMemUnmap(vmm_va_base + kv.first * vmm_chunk_bytes, vmm_chunk_bytes);
                    vmm.cuMemRelease(kv.second);
                }
                vmm.cuMemAddressFree(vmm_va_base, vmm_va_bytes);
            }
            vmm_mapped_chunks.clear();
            vmm_unmapped_va_by_offset.clear();
            vmm_va_base = 0;
            vmm_va_bytes = 0;
            vmm_chunk_bytes = 0;
            vmm_enabled = false;
            base = nullptr;
            return;
        }
        if (base != nullptr) {
            cudaFree(base);
            base = nullptr;
        }
    }

    bool try_alloc_vmm_slab_locked(
        int dev,
        size_t target_bytes,
        bool allow_shrink,
        size_t min_bytes,
        size_t& out_slab_bytes
    ) {
        const VmmApi& vmm = get_vmm_api();
        if (!vmm.available) {
            return false;
        }
        EpCuMemAllocationProp prop{};
        prop.type = kCuMemAllocationTypePinned;
        prop.requestedHandleTypes = 0;
        prop.location.type = kCuMemLocationTypeDevice;
        prop.location.id = dev;

        size_t min_gran = 0;
        if (vmm.cuMemGetAllocationGranularity(&min_gran, &prop, kCuMemAllocGranularityMinimum) !=
                kCuSuccess ||
            min_gran == 0) {
            return false;
        }
        size_t chunk_sz = min_gran;
        if (target_bytes > static_cast<size_t>(4ULL * 1024ULL * 1024ULL * 1024ULL)) {
            chunk_sz = std::max<size_t>(min_gran, static_cast<size_t>(8ULL * 1024ULL * 1024ULL));
        } else if (target_bytes > static_cast<size_t>(256ULL * 1024ULL * 1024ULL)) {
            chunk_sz = std::max<size_t>(min_gran, static_cast<size_t>(4ULL * 1024ULL * 1024ULL));
        }
        if (chunk_sz % min_gran != 0) {
            chunk_sz = ((chunk_sz + min_gran - 1) / min_gran) * min_gran;
        }
        size_t aligned_total = allow_shrink
            ? (target_bytes / chunk_sz) * chunk_sz
            : ((target_bytes + chunk_sz - 1) / chunk_sz) * chunk_sz;
        if (aligned_total < chunk_sz) {
            aligned_total = chunk_sz;
        }
        size_t num_chunks = aligned_total / chunk_sz;

        // Reserve 4x virtual address space (zero physical HBM cost) for zero-copy remapping.
        size_t va_mult = 4;
        CUdeviceptr va_base = 0;
        size_t va_bytes = aligned_total * va_mult;
        if (vmm.cuMemAddressReserve(&va_base, va_bytes, chunk_sz, 0, 0) != kCuSuccess) {
            va_mult = 2;
            va_bytes = aligned_total * va_mult;
            if (vmm.cuMemAddressReserve(&va_base, va_bytes, chunk_sz, 0, 0) != kCuSuccess) {
                return false;
            }
        }

        std::vector<CUmemGenericAllocationHandle> handles;
        handles.reserve(num_chunks);
        for (size_t i = 0; i < num_chunks; ++i) {
            CUmemGenericAllocationHandle h = 0;
            if (vmm.cuMemCreate(&h, chunk_sz, &prop, 0) != kCuSuccess) {
                if (!allow_shrink || handles.size() * chunk_sz < min_bytes) {
                    for (CUmemGenericAllocationHandle prev_h : handles) {
                        vmm.cuMemRelease(prev_h);
                    }
                    vmm.cuMemAddressFree(va_base, va_bytes);
                    return false;
                }
                break;
            }
            handles.push_back(h);
        }

        size_t actual_bytes = handles.size() * chunk_sz;
        for (size_t i = 0; i < handles.size(); ++i) {
            if (vmm.cuMemMap(va_base + i * chunk_sz, chunk_sz, 0, handles[i], 0) != kCuSuccess) {
                for (size_t j = 0; j < i; ++j) {
                    vmm.cuMemUnmap(va_base + j * chunk_sz, chunk_sz);
                }
                for (CUmemGenericAllocationHandle h : handles) {
                    vmm.cuMemRelease(h);
                }
                vmm.cuMemAddressFree(va_base, va_bytes);
                return false;
            }
        }

        EpCuMemAccessDesc desc{};
        desc.location.type = kCuMemLocationTypeDevice;
        desc.location.id = dev;
        desc.flags = kCuMemAccessFlagsProtReadWrite;
        if (vmm.cuMemSetAccess(va_base, actual_bytes, &desc, 1) != kCuSuccess) {
            for (size_t i = 0; i < handles.size(); ++i) {
                vmm.cuMemUnmap(va_base + i * chunk_sz, chunk_sz);
                vmm.cuMemRelease(handles[i]);
            }
            vmm.cuMemAddressFree(va_base, va_bytes);
            return false;
        }

        vmm_enabled = true;
        vmm_va_base = va_base;
        vmm_va_bytes = va_bytes;
        vmm_chunk_bytes = chunk_sz;
        vmm_mapped_chunks.clear();
        vmm_mapped_chunks.reserve(handles.size() * 2);
        for (size_t i = 0; i < handles.size(); ++i) {
            vmm_mapped_chunks.emplace(i, handles[i]);
        }
        vmm_unmapped_va_by_offset.clear();
        if (va_bytes > actual_bytes) {
            vmm_unmapped_va_by_offset.emplace(actual_bytes, va_bytes - actual_bytes);
        }
        base = reinterpret_cast<uint8_t*>(va_base);
        out_slab_bytes = actual_bytes;
        return true;
    }

    // Zero-copy hardware MMU defragmentation: unmaps completely free physical VMM chunks
    // scattered across fragmented holes and remaps them contiguously into spare virtual
    // address space without moving any live tensor or copying a single byte of HBM.
    bool defragment_via_vmm_locked(size_t need_bytes) {
        if (!vmm_enabled || vmm_chunk_bytes == 0 || total_free_bytes < need_bytes) {
            return false;
        }
        const VmmApi& vmm = get_vmm_api();
        if (!vmm.available) {
            return false;
        }
        const size_t chunk_sz = vmm_chunk_bytes;
        const size_t need_chunks = (need_bytes + chunk_sz - 1) / chunk_sz;
        const size_t target_bytes = need_chunks * chunk_sz;

        std::vector<size_t> harvest_offsets;
        harvest_offsets.reserve(need_chunks);
        for (const auto& kv : free_by_offset) {
            size_t off = kv.first;
            size_t end = off + kv.second.size;
            size_t first_aligned = ((off + chunk_sz - 1) / chunk_sz) * chunk_sz;
            size_t last_aligned = (end / chunk_sz) * chunk_sz;
            for (size_t c = first_aligned; c + chunk_sz <= last_aligned; c += chunk_sz) {
                if (vmm_mapped_chunks.find(c / chunk_sz) == vmm_mapped_chunks.end()) {
                    continue;
                }
                harvest_offsets.push_back(c);
                if (harvest_offsets.size() == need_chunks) {
                    break;
                }
            }
            if (harvest_offsets.size() == need_chunks) {
                break;
            }
        }
        if (harvest_offsets.size() < need_chunks) {
            return false;
        }

        size_t dst_off = 0;
        if (!alloc_unmapped_va_locked(target_bytes, dst_off)) {
            return false;
        }

        int prev_dev = -1;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(device);

        // Unmap harvested free physical chunks and remap them contiguously at `dst_off`.
        std::vector<std::pair<size_t, CUmemGenericAllocationHandle>> moved;
        moved.reserve(need_chunks);
        bool ok = true;
        for (size_t idx = 0; idx < need_chunks; ++idx) {
            size_t src_off = harvest_offsets[idx];
            size_t src_idx = src_off / chunk_sz;
            auto h_it = vmm_mapped_chunks.find(src_idx);
            if (h_it == vmm_mapped_chunks.end()) {
                ok = false;
                break;
            }
            CUmemGenericAllocationHandle h = h_it->second;
            if (vmm.cuMemUnmap(vmm_va_base + src_off, chunk_sz) != kCuSuccess) {
                ok = false;
                break;
            }
            size_t cur_dst = dst_off + idx * chunk_sz;
            if (vmm.cuMemMap(vmm_va_base + cur_dst, chunk_sz, 0, h, 0) != kCuSuccess) {
                // Restore original mapping before aborting.
                vmm.cuMemMap(vmm_va_base + src_off, chunk_sz, 0, h, 0);
                EpCuMemAccessDesc rdesc{};
                rdesc.location.type = kCuMemLocationTypeDevice;
                rdesc.location.id = device;
                rdesc.flags = kCuMemAccessFlagsProtReadWrite;
                vmm.cuMemSetAccess(vmm_va_base + src_off, chunk_sz, &rdesc, 1);
                ok = false;
                break;
            }
            vmm_mapped_chunks.erase(h_it);
            vmm_mapped_chunks.emplace(cur_dst / chunk_sz, h);
            moved.emplace_back(src_off, h);
        }

        EpCuMemAccessDesc desc{};
        desc.location.type = kCuMemLocationTypeDevice;
        desc.location.id = device;
        desc.flags = kCuMemAccessFlagsProtReadWrite;
        if (ok && vmm.cuMemSetAccess(vmm_va_base + dst_off, target_bytes, &desc, 1) != kCuSuccess) {
            ok = false;
        }

        if (!ok) {
            // Roll back all partially remapped chunks cleanly.
            for (size_t idx = 0; idx < moved.size(); ++idx) {
                size_t src_off = moved[idx].first;
                CUmemGenericAllocationHandle h = moved[idx].second;
                size_t cur_dst = dst_off + idx * chunk_sz;
                vmm.cuMemUnmap(vmm_va_base + cur_dst, chunk_sz);
                vmm_mapped_chunks.erase(cur_dst / chunk_sz);
                vmm.cuMemMap(vmm_va_base + src_off, chunk_sz, 0, h, 0);
                vmm.cuMemSetAccess(vmm_va_base + src_off, chunk_sz, &desc, 1);
                vmm_mapped_chunks.emplace(src_off / chunk_sz, h);
            }
            insert_unmapped_va_locked(dst_off, target_bytes);
            if (prev_dev >= 0 && prev_dev != device) {
                cudaSetDevice(prev_dev);
            }
            return false;
        }

        // Commit free-list updates: carve harvested free chunks from old intervals, return
        // their old VA ranges to `vmm_unmapped_va_by_offset`, and add the new contiguous span.
        for (size_t src_off : harvest_offsets) {
            auto ub = free_by_offset.upper_bound(src_off);
            if (ub != free_by_offset.begin()) {
                auto it = std::prev(ub);
                size_t int_off = it->first;
                size_t int_end = int_off + it->second.size;
                if (src_off >= int_off && src_off + chunk_sz <= int_end) {
                    size_t left_len = src_off - int_off;
                    size_t right_off = src_off + chunk_sz;
                    size_t right_len = int_end - right_off;
                    remove_free_interval_locked(it);
                    if (left_len > 0) {
                        add_free_interval_locked(int_off, left_len, false, nullptr, 0);
                    }
                    if (right_len > 0) {
                        add_free_interval_locked(right_off, right_len, false, nullptr, 0);
                    }
                }
            }
            insert_unmapped_va_locked(src_off, chunk_sz);
        }
        insert_and_coalesce_locked(dst_off, target_bytes, false, nullptr, 0);
        vmm_defrag_count += 1;

        if (prev_dev >= 0 && prev_dev != device) {
            cudaSetDevice(prev_dev);
        }
        return true;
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
        size_t vmm_slab_bytes = 0;
        if (!try_alloc_vmm_slab_locked(
                dev, aligned_total, /*allow_shrink=*/true, kMinAutoSlabBytes, vmm_slab_bytes
            )) {
            void* raw = nullptr;
            cudaError_t err = cudaMalloc(&raw, aligned_total);
            if ((err != cudaSuccess || raw == nullptr) && aligned_total > kMinAutoSlabBytes) {
                cudaGetLastError();
                aligned_total =
                    align_down(static_cast<size_t>(static_cast<double>(aligned_total) * 0.92));
                err = cudaMalloc(&raw, aligned_total);
            }
            if (err != cudaSuccess || raw == nullptr) {
                if (prev_dev >= 0 && prev_dev != dev) {
                    cudaSetDevice(prev_dev);
                }
                return false;
            }
            base = static_cast<uint8_t*>(raw);
            vmm_enabled = false;
            vmm_slab_bytes = aligned_total;
        }
        if (prev_dev >= 0 && prev_dev != dev) {
            cudaSetDevice(prev_dev);
        }
        device = dev;
        slab_bytes = vmm_slab_bytes;
        planned_reserve_bytes = 0;
        clear_free_lists_locked();
        live_blocks.clear();
        staging_frees.clear();
        staging_free_bytes = 0;
        deferred_batches.clear();
        deferred_block_count = 0;
        clear_stream_epochs_locked();
        add_free_interval_locked(0, vmm_slab_bytes, false, nullptr, 0);
        active_bytes = 0;
        peak_active_bytes = 0;
        escaped_bytes = 0;
        total_alloc_calls = 0;
        total_free_calls = 0;
        initialized = true;
        return true;
    }

    void clear_static_plan_locked() {
        static_slots.clear();
        static_slots_by_birth_op.clear();
        static_plan_generation += 1;
        static_offset_hits = 0;
    }

    void bind_static_plan_locked(const EpStaticOffsetEntry* entries, size_t count) {
        clear_static_plan_locked();
        if (entries == nullptr || count == 0) {
            return;
        }
        static_slots.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const EpStaticOffsetEntry& e = entries[i];
            if (e.size_bytes == 0) {
                continue;
            }
            BoundStaticSlot slot;
            slot.offset_bytes = static_cast<size_t>(e.offset_bytes);
            slot.size_bytes = static_cast<size_t>(e.size_bytes);
            slot.birth_op = e.birth_op;
            slot.death_op = e.death_op;
            slot.region = e.region;
            slot.in_use = false;
            const size_t idx = static_slots.size();
            static_slots.push_back(slot);
            static_slots_by_birth_op[slot.birth_op].push_back(idx);
        }
    }

    // Attempt deterministic static-offset placement for planned allocations born during
    // `current_scope_op_id`. Carves the exact `[offset, offset + aligned_size)` span from
    // `free_by_offset` / `free_by_size` when free and stream-clean, otherwise returns nullptr
    // so the caller seamlessly falls through to dual-ended dynamic placement.
    void* try_static_offset_alloc_locked(size_t aligned_size, cudaStream_t stream) {
        if (scope_depth <= 0 || current_scope_op_id < 0 || static_slots_by_birth_op.empty()) {
            return nullptr;
        }
        auto map_it = static_slots_by_birth_op.find(current_scope_op_id);
        if (map_it == static_slots_by_birth_op.end()) {
            return nullptr;
        }

        size_t best_slot_idx = std::numeric_limits<size_t>::max();
        auto best_free_it = free_by_offset.end();
        bool best_is_exact = false;

        for (size_t slot_idx : map_it->second) {
            const BoundStaticSlot& slot = static_slots[slot_idx];
            if (slot.in_use) {
                continue;
            }
            if ((slot.offset_bytes & (kAlignmentBytes - 1)) != 0) {
                continue;
            }
            const size_t slot_aligned = align_up(slot.size_bytes);
            const bool is_exact = (slot.size_bytes == aligned_size || slot_aligned == aligned_size);
            const bool is_within_align =
                (slot.size_bytes >= aligned_size &&
                 (slot.size_bytes - aligned_size) <= kAlignmentBytes);
            if (!is_exact && !is_within_align) {
                continue;
            }
            if (best_is_exact && !is_exact) {
                continue;
            }
            const size_t req_off = slot.offset_bytes;
            const size_t req_end = req_off + aligned_size;
            if (req_end < req_off) {
                continue;
            }
            auto ub = free_by_offset.upper_bound(req_off);
            if (ub == free_by_offset.begin()) {
                continue;
            }
            auto it = std::prev(ub);
            const size_t int_off = it->first;
            const size_t int_end = int_off + it->second.size;
            if (req_off < int_off || req_end > int_end) {
                continue;
            }
            if (!is_interval_clean_for_stream_locked(it->second, stream)) {
                continue;
            }
            best_slot_idx = slot_idx;
            best_free_it = it;
            best_is_exact = is_exact;
            if (is_exact) {
                break;
            }
        }

        if (best_free_it == free_by_offset.end()) {
            return nullptr;
        }

        BoundStaticSlot& slot = static_slots[best_slot_idx];
        const size_t req_off = slot.offset_bytes;
        const size_t req_end = req_off + aligned_size;
        const size_t int_off = best_free_it->first;
        const size_t int_end = int_off + best_free_it->second.size;
        const bool blk_has_owner = best_free_it->second.has_owner;
        const cudaStream_t blk_owner = best_free_it->second.owner_stream;
        const uint64_t blk_epoch = best_free_it->second.ready_epoch;

        remove_free_interval_locked(best_free_it);
        if (req_off > int_off) {
            add_free_interval_locked(
                int_off, req_off - int_off, blk_has_owner, blk_owner, blk_epoch
            );
        }
        if (int_end > req_end) {
            add_free_interval_locked(
                req_end, int_end - req_end, blk_has_owner, blk_owner, blk_epoch
            );
        }

        slot.in_use = true;

        void* ptr = static_cast<void*>(base + req_off);
        LiveBlock lb;
        lb.offset = req_off;
        lb.size = aligned_size;
        lb.scope_op_id = current_scope_op_id;
        lb.escaped = false;
        lb.alloc_stream = stream;
        lb.static_slot_idx = static_cast<int32_t>(best_slot_idx);
        lb.static_plan_gen = static_plan_generation;
        live_blocks[ptr] = lb;

        active_bytes += aligned_size;
        if (active_bytes > peak_active_bytes) {
            peak_active_bytes = active_bytes;
        }
        total_alloc_calls += 1;
        static_offset_hits += 1;
        return ptr;
    }

    // Dual-ended size-segregated allocator with stream-aware zero-stall reuse:
    // - Persistent weights/optimizer (`scope_depth == 0`) pack strictly to the LOWEST offset
    //   via First-Fit over `free_by_offset` after draining any deferred transient frees, so
    //   permanent states stay contiguous at `[0 .. P]` and never bisect the central wilderness.
    // - Small/medium transient activations (`scope_depth > 0 && aligned_size < 64 MiB`) pack
    //   upward from the LOW end via O(log N) Best-Fit, confining fine-grained microbatch churn
    //   strictly below the central wilderness.
    // - Large transient buffers (`scope_depth > 0 && aligned_size >= 64 MiB`: FSDP2 AllGather /
    //   ReduceScatter slabs, CPU-offload weight buffers, large-vocab logits) scan downward from
    //   the HIGH end (`free_by_offset.rbegin()`) so small interleaved activations never splinter
    //   giant contiguous allocations.
    void* dual_ended_alloc_locked(
        size_t aligned_size,
        cudaStream_t stream,
        bool allow_cross_stream_wait = false
    ) {
        if (free_by_size.empty()) {
            return nullptr;
        }
        const bool is_persistent = (scope_depth == 0);
        const bool place_high =
            (!is_persistent) && (aligned_size >= kLargeTransientThresholdBytes);
        size_t block_off = 0;
        size_t block_len = 0;
        bool blk_has_owner = false;
        cudaStream_t blk_owner = nullptr;
        uint64_t blk_epoch = 0;

        auto accept_interval = [&](const FreeInterval& fi) -> bool {
            return allow_cross_stream_wait || is_interval_clean_for_stream_locked(fi, stream);
        };

        if (is_persistent) {
            for (auto it = free_by_offset.begin(); it != free_by_offset.end(); ++it) {
                if (it->second.size >= aligned_size && accept_interval(it->second)) {
                    block_off = it->first;
                    block_len = it->second.size;
                    blk_has_owner = it->second.has_owner;
                    blk_owner = it->second.owner_stream;
                    blk_epoch = it->second.ready_epoch;
                    remove_free_interval_locked(it);
                    break;
                }
            }
            if (block_len == 0) {
                return nullptr;
            }
        } else if (place_high) {
            for (auto rit = free_by_offset.rbegin(); rit != free_by_offset.rend(); ++rit) {
                if (rit->second.size >= aligned_size && accept_interval(rit->second)) {
                    auto it = std::prev(rit.base());
                    block_off = it->first;
                    block_len = it->second.size;
                    blk_has_owner = it->second.has_owner;
                    blk_owner = it->second.owner_stream;
                    blk_epoch = it->second.ready_epoch;
                    remove_free_interval_locked(it);
                    break;
                }
            }
            if (block_len == 0) {
                return nullptr;
            }
        } else {
            for (auto sz_it = free_by_size.lower_bound({aligned_size, 0});
                 sz_it != free_by_size.end();
                 ++sz_it) {
                auto off_it = free_by_offset.find(sz_it->second);
                if (off_it != free_by_offset.end() && accept_interval(off_it->second)) {
                    block_off = off_it->first;
                    block_len = off_it->second.size;
                    blk_has_owner = off_it->second.has_owner;
                    blk_owner = off_it->second.owner_stream;
                    blk_epoch = off_it->second.ready_epoch;
                    remove_free_interval_locked(off_it);
                    break;
                }
            }
            if (block_len == 0) {
                return nullptr;
            }
        }

        // If reusing a block owned by a different stream whose epoch is still in flight,
        // order `stream` strictly after `blk_owner` on the GPU with zero host stall.
        normalize_owner_locked(blk_has_owner, blk_owner, blk_epoch);
        if (blk_has_owner && blk_owner != stream) {
            cudaEvent_t dep_ev = find_epoch_event_locked(blk_has_owner, blk_owner, blk_epoch);
            if (dep_ev != nullptr) {
                cudaStreamWaitEvent(stream, dep_ev, 0);
            }
        }

        size_t alloc_off = block_off;
        size_t rem = block_len - aligned_size;
        if (place_high) {
            alloc_off = block_off + rem;
            if (rem > 0) {
                add_free_interval_locked(block_off, rem, blk_has_owner, blk_owner, blk_epoch);
            }
        } else {
            if (rem > 0) {
                add_free_interval_locked(
                    block_off + aligned_size, rem, blk_has_owner, blk_owner, blk_epoch
                );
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
        slab->release_slab_memory_locked();
        slab->initialized = false;
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (cudaSetDevice(device) != cudaSuccess) {
        return -3;
    }

    size_t aligned_total = align_up(pool_bytes);
    size_t actual_slab_bytes = 0;
    if (!slab->try_alloc_vmm_slab_locked(
            device, aligned_total, /*allow_shrink=*/false, aligned_total, actual_slab_bytes
        )) {
        void* raw = nullptr;
        cudaError_t err = cudaMalloc(&raw, aligned_total);
        if (err != cudaSuccess || raw == nullptr) {
            if (prev_dev >= 0 && prev_dev != device) {
                cudaSetDevice(prev_dev);
            }
            return -4;
        }
        slab->base = static_cast<uint8_t*>(raw);
        slab->vmm_enabled = false;
        actual_slab_bytes = aligned_total;
    }
    if (prev_dev >= 0 && prev_dev != device) {
        cudaSetDevice(prev_dev);
    }

    slab->device = device;
    slab->slab_bytes = actual_slab_bytes;
    slab->planned_reserve_bytes = std::min(align_up(planned_reserve_bytes), actual_slab_bytes);
    slab->clear_free_lists_locked();
    slab->live_blocks.clear();
    slab->staging_frees.clear();
    slab->staging_free_bytes = 0;
    slab->deferred_batches.clear();
    slab->deferred_block_count = 0;
    slab->clear_stream_epochs_locked();
    slab->add_free_interval_locked(0, actual_slab_bytes, false, nullptr, 0);
    slab->active_bytes = 0;
    slab->peak_active_bytes = 0;
    slab->escaped_bytes = 0;
    slab->total_alloc_calls = 0;
    slab->total_free_calls = 0;
    slab->current_scope_op_id = -1;
    slab->scope_depth = 0;
    slab->scope_op_stack.clear();
    slab->initialized = true;
    return 0;
}

int ep_pool_bind_static_plan(int device, const EpStaticOffsetEntry* entries, size_t count) {
    if (count > 0 && entries == nullptr) {
        return -1;
    }
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return -2;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    slab->bind_static_plan_locked(entries, count);
    return 0;
}

void ep_pool_clear_static_plan(int device) {
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    slab->clear_static_plan_locked();
}

uint64_t ep_pool_static_offset_hits(int device) {
    DeviceSlab* slab = slab_for_device(device);
    if (slab == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(slab->mu);
    return slab->static_offset_hits;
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
    // Periodically drain completed deferred events on the hot path without issuing
    // `cudaEventQuery` / `cudaStreamIsCapturing` on every single allocation (`enter_scope`
    // and `exit_scope` already poll once per op, and misses always poll immediately below).
    if (((slab->total_alloc_calls & 127ULL) == 0ULL) &&
        (!slab->deferred_batches.empty() || !slab->stream_epochs.empty())) {
        slab->poll_deferred_locked(/*block_all=*/false);
    }

    // Static-offset fast path: place planned allocations at their compile-time 2D strip-packed
    // byte offsets when the exact target span is free and stream-clean.
    void* ptr = slab->try_static_offset_alloc_locked(aligned, stream);
    if (ptr != nullptr) {
        return ptr;
    }

    // Fast path: zero-wait allocation from globally clean or same-stream FIFO-safe extents.
    ptr = slab->dual_ended_alloc_locked(aligned, stream, /*allow_cross_stream_wait=*/false);
    if (ptr != nullptr) {
        return ptr;
    }

    // Never record or synchronize CUDA events while capturing a CUDA Graph.
    if (DeviceSlab::is_stream_capturing(stream)) {
        return nullptr;
    }

    // Non-blocking reclaim: flush staged frees, advance completed stream epochs, and coalesce
    // any adjacent intervals before attempting static placement or dynamic fallback.
    slab->flush_staging_fence_locked();
    slab->poll_deferred_locked(/*block_all=*/false);
    slab->coalesce_adjacent_clean_locked();
    ptr = slab->try_static_offset_alloc_locked(aligned, stream);
    if (ptr != nullptr) {
        return ptr;
    }
    ptr = slab->dual_ended_alloc_locked(aligned, stream, /*allow_cross_stream_wait=*/false);
    if (ptr != nullptr) {
        return ptr;
    }

    // Non-blocking cross-stream reuse via GPU-side `cudaStreamWaitEvent` (zero host stall).
    ptr = slab->dual_ended_alloc_locked(aligned, stream, /*allow_cross_stream_wait=*/true);
    if (ptr != nullptr) {
        return ptr;
    }

    // Reclaim remaining deferred frees synchronously once before hardware VMM defrag / OOM.
    if (!slab->staging_frees.empty() || !slab->deferred_batches.empty() ||
        !slab->stream_epochs.empty()) {
        slab->poll_deferred_locked(/*block_all=*/true);
        slab->coalesce_adjacent_clean_locked();
        ptr = slab->dual_ended_alloc_locked(aligned, stream, /*allow_cross_stream_wait=*/false);
    }
    // Zero-copy hardware MMU defragmentation: if sufficient free physical HBM exists across
    // fragmented holes, remap free VMM chunks into a contiguous virtual span and retry.
    if (ptr == nullptr && slab->defragment_via_vmm_locked(aligned)) {
        ptr = slab->dual_ended_alloc_locked(aligned, stream, /*allow_cross_stream_wait=*/false);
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

    if (lb.static_slot_idx >= 0 && lb.static_plan_gen == slab->static_plan_generation) {
        const size_t sidx = static_cast<size_t>(lb.static_slot_idx);
        if (sidx < slab->static_slots.size()) {
            slab->static_slots[sidx].in_use = false;
        }
    }

    slab->active_bytes -= lb.size;
    if (lb.escaped) {
        slab->escaped_bytes -= lb.size;
    }
    slab->total_free_calls += 1;
    slab->track_stream_locked(stream);

    // Single-stream FIFO fast path: when only one CUDA stream has ever touched this device
    // (or during CUDA Graph capture), stream ordering guarantees immediate hazard-free reuse.
    if ((slab->observed_streams.size() <= 1 && lb.alloc_stream == stream) ||
        DeviceSlab::is_stream_capturing(stream)) {
        slab->insert_and_coalesce_locked(lb.offset, lb.size);
        return;
    }

    // Stage freed extent into the current multi-stream event fence batch; flush once the
    // batch hits size/count threshold (or on scope exit / OOM) to amortize cudaEventRecord
    // overhead while guaranteeing strict cross-stream write-after-read safety.
    slab->staging_frees.push_back(FreedExtent{lb.offset, lb.size, stream});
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
    slab->scope_depth += 1;
    slab->scope_op_stack.push_back(op_id);
    slab->current_scope_op_id = op_id;
    if (slab->initialized) {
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
    if (slab->scope_depth > 0) {
        slab->scope_depth -= 1;
    }
    if (!slab->scope_op_stack.empty()) {
        slab->scope_op_stack.pop_back();
    }
    slab->current_scope_op_id =
        slab->scope_op_stack.empty() ? -1 : slab->scope_op_stack.back();
    if (slab->initialized) {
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
    slab->coalesce_adjacent_clean_locked();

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
        slab->release_events_locked(batch.wait_events);
        slab->release_event_locked(batch.common_event);
        batch.common_event = nullptr;
    }
    slab->deferred_batches.clear();
    slab->deferred_block_count = 0;
    slab->staging_frees.clear();
    slab->staging_free_bytes = 0;
    slab->clear_stream_epochs_locked();
    for (cudaEvent_t ev : slab->event_pool) {
        if (ev != nullptr) {
            cudaEventDestroy(ev);
        }
    }
    slab->event_pool.clear();
    slab->observed_streams.clear();
    slab->release_slab_memory_locked();
    slab->clear_free_lists_locked();
    slab->clear_static_plan_locked();
    slab->scope_op_stack.clear();
    slab->scope_depth = 0;
    slab->current_scope_op_id = -1;
    slab->live_blocks.clear();
    slab->initialized = false;
}

}  // extern "C"

namespace {

// Optional zero-boilerplate LD_PRELOAD auto-hijack constructor guarded by
// `EP_UNIFIED_POOL_PRELOAD=1`. Runs before any Python module loads to pre-configure
// the unified pool HBM fraction and export `EP_UNIFIED_POOL_PRELOADED_SO` so Python
// binds directly to the preloaded library image without spawning a second slab.
__attribute__((constructor)) void ep_unified_pool_preload_ctor() {
    const char* env_preload = std::getenv("EP_UNIFIED_POOL_PRELOAD");
    if (env_preload == nullptr || std::strcmp(env_preload, "1") != 0) {
        return;
    }
    const char* env_frac = std::getenv("EP_UNIFIED_POOL_HBM_FRACTION");
    if (env_frac != nullptr && env_frac[0] != '\0') {
        char* endptr = nullptr;
        const double frac = std::strtod(env_frac, &endptr);
        if (endptr != env_frac && frac >= 0.10 && frac <= 0.95) {
            g_default_hbm_fraction.store(frac, std::memory_order_relaxed);
        }
    }
    Dl_info dl_info{};
    if (dladdr(reinterpret_cast<const void*>(&ep_unified_pool_preload_ctor), &dl_info) != 0 &&
        dl_info.dli_fname != nullptr && dl_info.dli_fname[0] != '\0') {
        setenv("EP_UNIFIED_POOL_PRELOADED_SO", dl_info.dli_fname, 0);
    }
    g_preload_active.store(true, std::memory_order_release);
}

}  // namespace
