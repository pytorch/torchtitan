#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Stable entrypoint for PyTorch CI to run torchtitan integration tests.
# PyTorch CI calls this script so that torchtitan maintainers can adjust
# test configuration without modifying the PyTorch repo.

set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-artifacts-to-be-uploaded}"
NGPU="${NGPU:-8}"

# PyTorch CI sets these so ROCm (and other non-CUDA) jobs compare against the
# matching golden numerics. Unset on CUDA, which keeps the script defaults.
GPU_ARCH_ARGS=()
if [[ -n "${GPU_ARCH_TYPE:-}" ]]; then
    GPU_ARCH_ARGS+=(--gpu_arch_type "${GPU_ARCH_TYPE}")
fi
if [[ -n "${GPU_ARCH:-}" ]]; then
    GPU_ARCH_ARGS+=(--gpu_arch "${GPU_ARCH}")
fi

usage() {
    echo "Usage: $0 <command> [extra run_tests args]"
    echo ""
    echo "Commands:"
    echo "  feature_tests   Run feature integration tests"
    echo "  model_tests     Run model golden-loss tests on 1 GPU with Fake PG"
    echo ""
    echo "GPU_ARCH_TYPE and GPU_ARCH, when set, are passed through as"
    echo "--gpu_arch_type and --gpu_arch. Any further arguments are forwarded"
    echo "to run_tests."
    exit 1
}

if [[ $# -lt 1 ]]; then
    usage
fi

COMMAND="$1"
shift

case "$COMMAND" in
    feature_tests)
        python -m tests.integration_tests.run_tests \
            --test_suite features \
            "${GPU_ARCH_ARGS[@]}" \
            --exclude "cpu_offload+opt_in_bwd+TP+DP+CP" \
            --ngpu "$NGPU" \
            "$@" \
            "$OUTPUT_DIR"
        ;;
    model_tests)
        # The golden losses of a dense and an MoE model, so a PyTorch change to
        # their numerics fails on the commit that makes it. Fake PG runs each
        # test on one GPU, so this ignores NGPU (PyTorch's test.sh exports 8).
        python -m tests.integration_tests.run_tests \
            --test_suite models \
            "${GPU_ARCH_ARGS[@]}" \
            --execution_mode fake_pg \
            --test_name "llama3_fsdp+tp+cp,deepseek_v3_fsdp+ep" \
            --ngpu 1 \
            "$@" \
            "$OUTPUT_DIR"
        ;;
    *)
        echo "Unknown command: $COMMAND"
        usage
        ;;
esac
