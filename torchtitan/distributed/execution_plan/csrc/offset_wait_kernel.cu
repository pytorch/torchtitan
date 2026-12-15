// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

/*
 * Sub-microsecond GPU-side timed-offset wait kernel (`offset_wait_kernel.cu`).
 *
 * Purpose and Design Rationale
 * ----------------------------
 * Accurate compute-communication overlap microbenchmarking requires launching a
 * communication operation on stream S2 at a precise time offset `delta_t` after a
 * compute block starts on stream S1, without CPU scheduling jitter. Issuing a tiny
 * single-thread GPU spin kernel reading `%globaltimer` (nanosecond monotonic GPU
 * clock) on stream S2 immediately after `cudaStreamWaitEvent(S2, start_event_S1)`
 * guarantees sub-microsecond launch offset accuracy on the GPU command processor.
 *
 * Public API Overview
 * -------------------
 * - `ep_gpu_wait_ns_kernel(uint64_t delay_ns)`: Single-thread device kernel waiting
 *   for `delay_ns` nanoseconds using PTX `%%globaltimer`.
 * - `ep_launch_gpu_offset_wait_ns(uint64_t delay_ns, cudaStream_t stream)`: Host C
 *   launcher enqueuing the exact delay on `stream`.
 *
 * Example
 * -------
 *   cudaEventRecord(start_ev, compute_stream);
 *   cudaStreamWaitEvent(comm_stream, start_ev, 0);
 *   ep_launch_gpu_offset_wait_ns(1000000ULL, comm_stream); // exact 1.0 ms offset
 */

#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void ep_gpu_wait_ns_kernel(uint64_t delay_ns) {
    uint64_t start_ns = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start_ns));
    uint64_t now_ns = start_ns;
    while ((now_ns - start_ns) < delay_ns) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
    }
}

extern "C" cudaError_t ep_launch_gpu_offset_wait_ns(
    uint64_t delay_ns,
    cudaStream_t stream
) {
    if (delay_ns == 0) {
        return cudaSuccess;
    }
    ep_gpu_wait_ns_kernel<<<1, 1, 0, stream>>>(delay_ns);
    return cudaGetLastError();
}
