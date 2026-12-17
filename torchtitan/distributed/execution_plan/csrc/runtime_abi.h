// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

/*
 * Shared C/C++20 runtime ABI for the process-global single static GPU memory
 * pool and Rust-generated native execution plans (`plan_<hash>.so`).
 *
 * Purpose and Design Rationale
 * ----------------------------
 * Decouples the compiled execution plan binary (`plan_<hash>.so`) from the
 * process-global unified GPU slab allocator (`ep_unified_pool.so`) through a
 * minimal, stable C ABI. Installed process-wide via PyTorch's
 * `torch.cuda.memory.change_current_allocator`, every GPU allocation across
 * all threads (parameters, optimizer states, forward activations, background
 * autograd backward tensors, FSDP2 collectives, and transient workspaces) is
 * served from one contiguous pre-allocated static slab per device.
 *
 * Public API Overview
 * -------------------
 * - `EpPoolStats`: Snapshot of slab capacity, allocated bytes, peak usage,
 *   escaped autograd bytes, deferred stream frees, and fragmentation ratio.
 * - `EpStaticOffsetEntry`: POD descriptor for one compile-time planned byte
 *   offset span bound into the unified pool for zero-fragmentation static placement.
 * - `EpPoolOpCode`: Compact opcode tag emitted by Rust `CppAotCodegenBackend`
 *   into static schedule tables inside `plan_<hash>.cpp`.
 * - `EpScheduledOpDesc`: POD descriptor for one lowered timeline operation.
 * - `EpCudaGraphSegmentDesc`: POD descriptor for one static CUDA Graph capture
 *   segment `[start_op_idx, end_op_idx]` on a single device.
 * - C entry points exported by `ep_unified_pool.so`:
 *   - `ep_unified_malloc(ssize_t size, int device, cudaStream_t stream)`
 *   - `ep_unified_free(void* ptr, ssize_t size, int device, cudaStream_t stream)`
 *   - `ep_pool_configure_default_fraction(double fraction)`
 *   - `ep_pool_init(size_t pool_bytes, size_t planned_reserve_bytes, int device)`
 *   - `ep_pool_bind_static_plan(int device, const EpStaticOffsetEntry* entries, size_t count)`
 *   - `ep_pool_clear_static_plan(int device)`
 *   - `ep_pool_static_offset_hits(int device)`
 *   - `ep_pool_enter_scope(int32_t op_id)`
 *   - `ep_pool_exit_scope(int32_t op_id, cudaStream_t stream)`
 *   - `ep_pool_mark_escaped(void* ptr)`
 *   - `ep_pool_reclaim_ready()`
 *   - `ep_pool_get_stats(int device, EpPoolStats* out_stats)`
 *   - `ep_pool_destroy(int device)`
 */

#ifndef TORCHTITAN_EXECUTION_PLAN_RUNTIME_ABI_H_
#define TORCHTITAN_EXECUTION_PLAN_RUNTIME_ABI_H_

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EpPoolStats {
    uint64_t slab_bytes;
    uint64_t planned_reserve_bytes;
    uint64_t active_bytes;
    uint64_t peak_active_bytes;
    uint64_t escaped_bytes;
    uint64_t free_block_count;
    uint64_t largest_free_block_bytes;
    uint64_t deferred_free_count;
    uint64_t total_alloc_calls;
    uint64_t total_free_calls;
    double fragmentation_ratio;
} EpPoolStats;

typedef struct EpStaticOffsetEntry {
    uint64_t offset_bytes;
    uint64_t size_bytes;
    int32_t birth_op;
    int32_t death_op;
    uint8_t region;  // 0 = LowPersistent, 1 = HighLongLivedActivation, 2 = ScopedDynamic
} EpStaticOffsetEntry;

typedef enum EpPoolOpCode {
    EP_OP_EXEC_UNIT = 0,
    EP_OP_COMM_P2P = 1,
    EP_OP_COMM_COLLECTIVE = 2,
    EP_OP_COMM_HOST_OFFLOAD = 3,
    EP_OP_COMM_PEER_OFFLOAD = 4,
    EP_OP_GLOBAL_BARRIER = 5
} EpPoolOpCode;

typedef struct EpScheduledOpDesc {
    uint32_t op_id;
    uint8_t opcode;
    uint8_t is_recompute;
    uint8_t engine_id;
    uint8_t comm_kind_id;
    int32_t unit_id;
    int32_t microbatch;
    int32_t value_id;
    int32_t state_id;
    int32_t primary_device;
    uint64_t nbytes;
} EpScheduledOpDesc;

typedef struct EpCudaGraphSegmentDesc {
    uint32_t segment_id;
    int32_t device;
    uint32_t start_op_idx;
    uint32_t end_op_idx;
} EpCudaGraphSegmentDesc;

void* ep_unified_malloc(ssize_t size, int device, cudaStream_t stream);
void ep_unified_free(void* ptr, ssize_t size, int device, cudaStream_t stream);

void ep_pool_configure_default_fraction(double fraction);
int ep_pool_init(size_t pool_bytes, size_t planned_reserve_bytes, int device);
int ep_pool_bind_static_plan(int device, const EpStaticOffsetEntry* entries, size_t count);
void ep_pool_clear_static_plan(int device);
uint64_t ep_pool_static_offset_hits(int device);
void ep_pool_register_stream(int device, cudaStream_t stream);
void ep_pool_enter_scope(int32_t op_id);
void ep_pool_exit_scope(int32_t op_id, cudaStream_t stream);
void ep_pool_mark_escaped(void* ptr);
void ep_pool_reclaim_ready(void);
void ep_pool_reset_peak_stats(int device);
int ep_pool_get_stats(int device, EpPoolStats* out_stats);
void ep_pool_destroy(int device);

#ifdef __cplusplus
}
#endif

#endif  // TORCHTITAN_EXECUTION_PLAN_RUNTIME_ABI_H_
