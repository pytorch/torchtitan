#!/usr/bin/env bash
# Pretrain a dense gpt_trainstation model (130m or 2b) on Megatron .bin/.idx data.
#
# Usage (from anywhere):
#   DATA_PATHS=/data/shard_00000,/data/shard_00001 \
#     scripts/gpt_trainstation/pretrain.sh [extra trainer args]
#
# Environment:
#   DATA_PATHS       (required) comma-separated Megatron prefixes (no .bin/.idx),
#                    tokenized with trainstation-project/deepseek-v4-d1-tokenizer-digit-split
#   DATA_WEIGHTS     optional space-separated sampling weight per prefix, e.g. "0.7 0.3";
#                    unset concatenates the prefixes in proportion to their size
#   DATA_CACHE_PATH  where the sample index is cached (default ./outputs/megatron-data-cache)
#   CONFIG           trainer config (default gpt_trainstation_130m; or gpt_trainstation_2b)
#   NGPU, LOG_RANK   forwarded to run_train.sh (defaults 8 and 0)
#
# Extra args go to the trainer, e.g. --training.steps 10000 --dump_folder ./outputs/130m

set -euo pipefail

if [[ -z "${DATA_PATHS:-}" ]]; then
    echo "DATA_PATHS is required: comma-separated Megatron dataset prefixes" >&2
    exit 1
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TOKENIZER_REPO="trainstation-project/deepseek-v4-d1-tokenizer-digit-split"
if [[ ! -f "assets/hf/${TOKENIZER_REPO#*/}/tokenizer.json" ]]; then
    python scripts/download_hf_assets.py --repo_id "${TOKENIZER_REPO}" --assets tokenizer
fi

# MegatronDataLoader compiles C++ helpers on first use, which needs ninja on PATH.
if ! command -v ninja >/dev/null; then
    if ! NINJA_BIN_DIR="$(python -c 'import ninja; print(ninja.BIN_DIR)' 2>/dev/null)"; then
        echo "ninja not found; install it with: pip install ninja" >&2
        exit 1
    fi
    export PATH="${NINJA_BIN_DIR}:${PATH}"
fi

DATA_ARGS=(--dataloader.data_paths "${DATA_PATHS}")
if [[ -n "${DATA_WEIGHTS:-}" ]]; then
    read -r -a weights <<< "${DATA_WEIGHTS}"
    DATA_ARGS+=(--dataloader.data_weights "${weights[@]}")
fi
if [[ -n "${DATA_CACHE_PATH:-}" ]]; then
    DATA_ARGS+=(--dataloader.data_cache_path "${DATA_CACHE_PATH}")
fi

MODULE=gpt_trainstation CONFIG="${CONFIG:-gpt_trainstation_130m}" \
    exec ./run_train.sh "${DATA_ARGS[@]}" "$@"
