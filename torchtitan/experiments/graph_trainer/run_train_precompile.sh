#!/usr/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Dedicated training script for graph_trainer with CooR precompile support.
# On CUDA it passes --virtual-local-rank to torchrun, so every worker sees
# LOCAL_RANK=0 and torchrun maps device 0 to a different physical GPU per
# worker via CUDA_VISIBLE_DEVICES.
#
# XPU omits the flag. torchrun masks only CUDA_VISIBLE_DEVICES, and a
# per-worker ZE_AFFINITY_MASK leaves oneCCL unable to build its node topology
# (it resolves device UUIDs across every rank on the host). The artifact does
# not need device 0: CooR emits torch.ops.coor.current_device, which each rank
# resolves to its own current device.

set -ex

NGPU=${NGPU:-"8"}
export LOG_RANK=${LOG_RANK:-0}
MODULE=${MODULE:-"torchtitan_recipes.tests.graph_trainer.llama3"}
CONFIG=${CONFIG:-"graph_trainer_llama3_debugmodel"}
DEVICE_TYPE=${DEVICE_TYPE:-$(python -c \
    'from torch._utils import _get_available_device_type; print(_get_available_device_type() or "cuda")')}

if [ "${DEVICE_TYPE}" = "xpu" ]; then
    VIRTUAL_LOCAL_RANK=()
    # Expandable segments remap allocations behind a reserved virtual range,
    # which the CXI provider cannot register with the NIC: collectives fail
    # with "cxil_map: write error" and fi_trecvmsg EFAULT.
    ALLOC_CONF=()
else
    VIRTUAL_LOCAL_RANK=(--virtual-local-rank)
    ALLOC_CONF=(PYTORCH_ALLOC_CONF="expandable_segments:True")
fi

env "${ALLOC_CONF[@]}" \
torchrun --nproc_per_node=${NGPU} --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
"${VIRTUAL_LOCAL_RANK[@]}" \
--local-ranks-filter ${LOG_RANK} --role rank --tee 3 \
-m torchtitan.train --module ${MODULE} --config ${CONFIG} "$@"
