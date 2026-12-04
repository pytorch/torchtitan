#!/usr/bin/env bash
# One-time host setup for Terminal-Bench 2.1 (idempotent): bash setup.sh
#   1. uv and zstd
#   2. the vLLM venv ($PTE_VENV): vLLM 0.33.0 ROCm wheel + pip ROCm SDK 10.0.0. Restored from $PTE_VENV_TARBALL when it
#      exists, else built (~30 min) and saved there for the next host.
#   3. the client venv (.venv here): Harbor, LiteLLM, from uv.lock
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
mkdir -p "$PTE_ROOT" "$PTE_SHARED"

command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v zstd > /dev/null || (apt-get update -qq && apt-get install -y -qq zstd) > /dev/null

if [ ! -x "$PTE_VENV/bin/vllm" ]; then
    if [ -f "$PTE_VENV_TARBALL" ]; then
        echo "restoring the vLLM venv from $PTE_VENV_TARBALL"
        tar -C "$(dirname "$PTE_VENV")" -I zstd -xf "$PTE_VENV_TARBALL"
    else
        echo "building the vLLM venv in $PTE_VENV"
        uv venv --python 3.12 --seed "$PTE_VENV"
        source "$here/env.sh"
        uv pip install -U packaging 'cmake<4' ninja wheel 'setuptools<80'
        uv pip install "vllm==$VLLM_VERSION" --extra-index-url "https://wheels.vllm.ai/rocm/$VLLM_VERSION/$VLLM_ROCM_VARIANT"
        torch_ver="$(python -c 'import importlib.metadata as m; print(m.version("torch"))')"
        python -m pip install -q --index-url "$ROCM_WHL_RELEASE" --extra-index-url "$ROCM_WHL_NIGHTLY" \
            "rocm[libraries,devel]==$ROCM_SDK_VERSION"
        rocm-sdk init
        python -m pip install -q --index-url "$ROCM_WHL_RELEASE" --extra-index-url "$ROCM_WHL_NIGHTLY" \
            "torch[device-$GPU_ARCH]==$torch_ver" "rocm[device-$GPU_ARCH]==$ROCM_SDK_VERSION"
        source "$here/env.sh"
        (cd "$SDK_CORE/share/amd_smi" && python -m pip install -q .)
        mkdir -p "$(dirname "$PTE_VENV_TARBALL")"
        tar -C "$(dirname "$PTE_VENV")" -I 'zstd -T0 -3' -cf "$PTE_VENV_TARBALL.partial" "$(basename "$PTE_VENV")"
        mv "$PTE_VENV_TARBALL.partial" "$PTE_VENV_TARBALL"
    fi
fi
source "$here/env.sh"
python -c 'import torch, vllm; assert torch.cuda.is_available(), "no GPU visible"; print(f"vllm {vllm.__version__}, torch {torch.__version__}, {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}")'

(cd "$here" && uv sync --frozen -q)
echo "harbor $("$here/.venv/bin/python" -c 'import importlib.metadata as m; print(m.version("harbor"))')"
[ -f "$PTE_SECRETS" ] || echo "WARNING: $PTE_SECRETS is missing: write 'export DAYTONA_API_URL=...' and 'export DAYTONA_API_KEY=...' there (mode 600)"
echo "setup done"
