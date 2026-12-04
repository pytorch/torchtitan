# Source this: version pins and paths for Terminal-Bench 2.1, and the vLLM venv once setup.sh has built it.
# vLLM 0.33.0 is the version SkyRL uses (SkyRL @ 30535ce, pyproject.toml:134). The venv carries its own ROCm
# user-space (pip ROCm SDK), so the host needs only the amdgpu driver.

# ---- pins ----
export VLLM_VERSION="${VLLM_VERSION:-0.33.0}"
export VLLM_ROCM_VARIANT="${VLLM_ROCM_VARIANT:-rocm100}"  # wheels.vllm.ai/rocm/<version>/<variant>
export ROCM_SDK_VERSION="${ROCM_SDK_VERSION:-10.0.0}"     # pip ROCm SDK the vLLM ROCm wheel is built against
export GPU_ARCH="${GPU_ARCH:-gfx950}"                      # MI355X
export ROCM_WHL_RELEASE="https://stable.repo.amd.com/rocm/whl-next/"
export ROCM_WHL_NIGHTLY="https://nightly.repo.amd.com/rocm/whl-next/"
export TB21_DATASET="wxzhengberkeley/terminal-bench-2.1-fixed"
export TB21_REVISION="08f2bae0f2399d4b4e5f0a1eeac45f6914fc0e85"   # repaired Terminal-Bench 2.1, oracle 89/89

# ---- paths ----
export PTE_ROOT="${PTE_ROOT:-/root/post_train_eval}"                 # fast local disk: venvs, model weights
export PTE_SHARED="${PTE_SHARED:-/mnt/shared/wxzheng/post_train_eval}" # persistent: jobs, logs, dataset, venv tarball
export PTE_VENV="${PTE_VENV:-$PTE_ROOT/venv-vllm}"
export PTE_VENV_TARBALL="${PTE_VENV_TARBALL:-$PTE_SHARED/cache/venv-vllm-${VLLM_VERSION}-${VLLM_ROCM_VARIANT}-py312.tar.zst}"
export PTE_JOBS="${PTE_JOBS:-$PTE_SHARED/jobs}"
export PTE_LOGS="${PTE_LOGS:-$PTE_SHARED/logs}"
export PTE_SECRETS="${PTE_SECRETS:-/root/.config/post_train_eval/dune.env}"  # export DAYTONA_API_URL/KEY; mode 600, never on shared disk
export HF_HOME="${HF_HOME:-$PTE_ROOT/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PTE_ROOT/uv-cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PTE_ROOT/pip-cache}"
export PATH="$HOME/.local/bin:$PATH"                      # uv
export HSA_NO_SCRATCH_RECLAIM=1                           # as in vLLM's ROCm image; needed for RCCL and MoE

# ---- the vLLM venv and the ROCm SDK inside it ----
if [ -x "$PTE_VENV/bin/python" ]; then
    # shellcheck disable=SC1091
    source "$PTE_VENV/bin/activate"
    SITE_PACKAGES="$("$PTE_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    if [ -d "$SITE_PACKAGES/_rocm_sdk_core" ]; then
        export SDK_DEV="$SITE_PACKAGES/_rocm_sdk_devel" SDK_CORE="$SITE_PACKAGES/_rocm_sdk_core"
        export ROCM_PATH="$SDK_DEV" ROCM_HOME="$SDK_DEV" HIP_PATH="$SDK_DEV" HIP_PLATFORM=amd
        export HIP_CLANG_PATH="$SDK_DEV/lib/llvm/bin" HIP_DEVICE_LIB_PATH="$SDK_CORE/lib/llvm/amdgcn/bitcode"
        export CMAKE_PREFIX_PATH="$SDK_DEV/lib/cmake/"
        # Only the SDK's runtime tree: with the devel tree on the library path too, processes vLLM spawns load
        # librocprofiler-sdk twice and abort ("ROCPROFILER_REGISTER_LIBRARY is already set").
        export LD_LIBRARY_PATH="$SDK_CORE/lib:$SDK_CORE/lib/rocm_sysdeps/lib"
        export PATH="$SDK_DEV/bin:$SDK_DEV/lib/llvm/bin:$SDK_CORE/bin:$PATH"
        export PYTHONPATH="$SDK_CORE/share/amd_smi${PYTHONPATH:+:$PYTHONPATH}"
    fi
fi
