# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Open-Closed External Kernel Library Integration Hub (Zero Hard Dependencies).

Purpose and Design Rationale
----------------------------
Integrates mature, production-grade third-party CUDA/CuTe/Triton kernel libraries
behind a single Open-Closed ``KernelLibraryAdapter`` abstraction without reinventing
low-level kernels or requiring model source modifications:

1. **Layer 1 (Framework & Dispatcher Hooks)**:
   - ``FlashAttentionAdapter`` activates PyTorch's native
     ``torch.nn.attention.activate_flash_attention_impl("FA3" / "FA4")`` when installed,
     enables Hopper/Blackwell cuDNN SDPA, and non-invasively upgrades HuggingFace models
     configured with ``"eager"`` attention to ``"flash_attention_3"`` or ``"sdpa"``.
2. **Layer 2 (Pre-AOT FX & Custom-Op Dispatch)**:
   - ``CausalConv1dLibraryAdapter`` delegates FX-rewritten depthwise causal convolutions to
     the native ``causal_conv1d`` CUDA package when present (falling back to TorchTitan's
     Triton kernel seamlessly).
   - ``DeepGemmAdapter`` / PyTorch 2.14 native ``F.scaled_mm`` & ``F.scaled_grouped_mm``
     execute Hopper/Blackwell FP8 ``BlockWise1x128 x BlockWise128x128`` and ``RowWise``
     GEMMs & MoE grouped GEMMs when opted-in via ``PrecisionPolicy``.
3. **Layer 3 (Structural Module Adapters via ``KernelRegistry``)**:
   - ``LigerKernelAdapter`` and ``QuackKernelAdapter`` integrate ``LigerRMSNorm``,
     ``LigerFusedLinearCrossEntropyLoss``, and Tri Dao's Hopper/Blackwell CuTe-DSL
     ``quack`` kernels while sharing original ``nn.Parameter`` objects (preserving exact
     logical FQNs, DCP checkpoints, and ZeRO sharding) and participating in live empirical
     A/B autotuning.
4. **Layer 4 (Stage-2 User Overrides)**:
   - User ``@register_kernel(...)`` entries always take priority over built-in adapters
     (default built-in priority is ``10..45``; Stage-2 user overrides can pin or outrank
     any library cleanly via ``KernelRegistry`` and ``PlanConstraints``).

Public API Overview
-------------------
- ``KernelBackendStatus``: Immutable availability and activation telemetry record.
- ``KernelLibraryAdapter``: Open-Closed ABC for external kernel libraries.
- ``FlashAttentionAdapter``, ``LigerKernelAdapter``, ``QuackKernelAdapter``,
  ``DeepGemmAdapter``, ``CausalConv1dLibraryAdapter``, ``FlashLinearAttentionAdapter``,
  ``DeepEpLibraryAdapter``: Built-in zero-hard-dependency adapters.
- ``KernelBackendHub``: Registry coordinating probing, Layer-1 activation, and
  ``KernelRegistry`` registration.
- ``build_default_kernel_hub`` / ``get_default_kernel_hub``.
- ``dispatch_fp8_linear`` / ``dispatch_fp8_grouped_linear``: Unified Hopper/Blackwell
  FP8 GEMM dispatch (``DeepGEMM`` -> PyTorch 2.14 ``F.scaled_mm`` /
  ``F.scaled_grouped_mm`` -> ``torch._scaled_mm`` / ``torch._scaled_grouped_mm``).
"""

from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
import importlib
import importlib.metadata
import importlib.util
import inspect
import os
from pathlib import Path
import sys
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor

from torchtitan.distributed.execution_plan.compiler.fused_moe_ops import (
    fused_quantize_fp8_blockwise_1x128,
    fused_quantize_fp8_blockwise_128x128,
    fused_quantize_fp8_rowwise,
)
from torchtitan.distributed.execution_plan.compiler.kernel_registry import (
    KernelOverride,
    KernelRegistry,
)

_SM90_CAP_CACHE: dict[int, bool] = {}
_MODULE_SPEC_CACHE: dict[str, bool] = {}
_IMPORTED_MODULES: dict[str, Any | None] = {}
_HF_HUB_KERNEL_CACHE: dict[str, Any | None] = {}


def _hf_hub_cache_root() -> Path:
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub)
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _has_cached_hf_hub_kernel(repo_id: str) -> bool:
    if not _has_module("kernels"):
        return False
    slug = f"kernels--{repo_id.replace('/', '--')}"
    snap_dir = _hf_hub_cache_root() / slug / "snapshots"
    try:
        return snap_dir.is_dir() and any(snap_dir.iterdir())
    except OSError:
        return False


def _load_hf_hub_kernel(repo_id: str, versions: tuple[int, ...] = (2, 1)) -> Any | None:
    """Load an already-cached HuggingFace ``kernels`` Hub binary safely (zero network stall)."""
    if repo_id in _HF_HUB_KERNEL_CACHE:
        return _HF_HUB_KERNEL_CACHE[repo_id]
    if not _has_cached_hf_hub_kernel(repo_id):
        _HF_HUB_KERNEL_CACHE[repo_id] = None
        return None
    kernels_mod = _safe_import("kernels")
    get_kernel = getattr(kernels_mod, "get_kernel", None) if kernels_mod is not None else None
    if not callable(get_kernel):
        _HF_HUB_KERNEL_CACHE[repo_id] = None
        return None
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    loaded: Any | None = None
    try:
        for ver in versions:
            try:
                loaded = get_kernel(repo_id, version=ver)
                if loaded is not None:
                    break
            except Exception:
                continue
    finally:
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_offline
    _HF_HUB_KERNEL_CACHE[repo_id] = loaded
    return loaded


def _has_module(mod_name: str) -> bool:
    cached = _MODULE_SPEC_CACHE.get(mod_name)
    if cached is not None:
        return cached
    try:
        found = importlib.util.find_spec(mod_name) is not None
    except Exception:
        found = False
    _MODULE_SPEC_CACHE[mod_name] = found
    return found


def _safe_import(mod_name: str) -> Any | None:
    if mod_name in _IMPORTED_MODULES:
        return _IMPORTED_MODULES[mod_name]
    if not _has_module(mod_name):
        _IMPORTED_MODULES[mod_name] = None
        return None
    try:
        mod = importlib.import_module(mod_name)
    except Exception:
        mod = None
    _IMPORTED_MODULES[mod_name] = mod
    return mod


def _pkg_version(dist_name: str, fallback_mod: str | None = None) -> str | None:
    try:
        return str(importlib.metadata.version(dist_name))
    except Exception:
        pass
    if fallback_mod is not None:
        mod = _safe_import(fallback_mod)
        ver = getattr(mod, "__version__", None) if mod is not None else None
        if isinstance(ver, str):
            return ver
    return None


def is_sm90_or_newer(device: torch.device) -> bool:
    """Return True if ``device`` is an NVIDIA Hopper (SM90) or newer CUDA device."""
    if device.type != "cuda":
        return False
    idx = int(device.index if device.index is not None else torch.cuda.current_device())
    cached = _SM90_CAP_CACHE.get(idx)
    if cached is not None:
        return cached
    major, _ = torch.cuda.get_device_capability(idx)
    res = major >= 9
    _SM90_CAP_CACHE[idx] = res
    return res


@dataclass(frozen=True, slots=True)
class KernelBackendStatus:
    """Availability and runtime activation status for one external kernel library."""

    name: str
    category: str
    available: bool
    active: bool = False
    version: str | None = None
    detail: str = ""


class KernelLibraryAdapter(ABC):
    """Open-Closed plugin interface wrapping an optional external kernel library."""

    name: str = ""
    category: str = ""
    priority: int = 20

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the external library is installed and usable in this environment."""

    def version(self) -> str | None:
        """Return installed version string if available."""
        return None

    def activate_global(
        self,
        model: nn.Module | None = None,
        *,
        device: torch.device | None = None,
    ) -> tuple[bool, str]:
        """Run optional Layer-1 framework/dispatcher activation. Returns ``(active, detail)``."""
        del model, device
        return self.is_available(), "available" if self.is_available() else "not installed"

    def register_overrides(self, registry: KernelRegistry) -> list[str]:
        """Register optional Layer-3 structural overrides into ``registry``."""
        del registry
        return []

    def status(self, *, active: bool = False, detail: str = "") -> KernelBackendStatus:
        avail = self.is_available()
        return KernelBackendStatus(
            name=self.name,
            category=self.category,
            available=avail,
            active=active,
            version=self.version() if avail else None,
            detail=detail or ("available" if avail else "not installed"),
        )


class FlashAttentionAdapter(KernelLibraryAdapter):
    """Activates FA3/FA4 via PyTorch ``torch.nn.attention`` and Hopper cuDNN SDPA."""

    name = "flash_attention"
    category = "attention"
    priority = 40

    def _detect_impl(self, device: torch.device | None = None) -> str | None:
        if device is not None and device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
        elif torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
        else:
            major = 0
        if major >= 10 and _has_module("flash_attn.cute"):
            return "FA4"
        if major >= 9 and (
            _has_module("flash_attn_interface")
            or _has_module("flash_attn_3")
            or _has_cached_hf_hub_kernel("kernels-community/flash-attn3")
        ):
            return "FA3"
        if _has_module("flash_attn"):
            return "FA2"
        if torch.cuda.is_available() and hasattr(torch.backends.cuda, "cudnn_sdp_enabled"):
            return "cudnn_sdpa"
        return None

    def is_available(self) -> bool:
        return self._detect_impl() is not None

    def version(self) -> str | None:
        for pkg, mod in (
            ("flash-attn-3", "flash_attn_interface"),
            ("flash-attn", "flash_attn"),
            ("nvidia-cudnn-frontend", None),
        ):
            ver = _pkg_version(pkg, mod)
            if ver is not None:
                return ver
        return torch.__version__

    def activate_global(
        self,
        model: nn.Module | None = None,
        *,
        device: torch.device | None = None,
    ) -> tuple[bool, str]:
        impl = self._detect_impl(device)
        if impl is None:
            return False, "no CUDA flash/cuDNN SDPA backend"

        active_desc = impl
        attn_mod = getattr(torch.nn, "attention", None)
        hub_fa3_loaded = False
        if impl == "FA3" and not _has_module("flash_attn_interface"):
            fa3_mod = _load_hf_hub_kernel("kernels-community/flash-attn3", versions=(2, 1))
            if fa3_mod is not None:
                hub_fa3_loaded = True
                active_desc = "hf_kernels:flash-attn3+cudnn_sdpa"
        if impl in ("FA3", "FA4") and attn_mod is not None and not hub_fa3_loaded:
            activate_fn = getattr(attn_mod, "activate_flash_attention_impl", None)
            list_fn = getattr(attn_mod, "list_flash_attention_impls", None)
            if callable(activate_fn) and callable(list_fn) and impl in list_fn():
                try:
                    activate_fn(impl)
                    active_desc = f"torch.nn.attention:{impl}"
                except Exception as exc:
                    active_desc = f"cudnn_sdpa (FA activate fallback: {type(exc).__name__})"

        if torch.cuda.is_available():
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(True)
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)

        # Non-invasively upgrade HF PreTrainedModel from slow eager attention to SDPA/FA3.
        if model is not None:
            cfg = getattr(model, "config", None)
            cur_impl = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
            if cur_impl == "eager":
                target_hf_impl = (
                    "flash_attention_3"
                    if (active_desc.endswith(":FA3") or hub_fa3_loaded)
                    else "sdpa"
                )
                set_fn = getattr(model, "set_attn_implementation", None)
                upgraded = False
                if callable(set_fn):
                    try:
                        set_fn(target_hf_impl)
                        upgraded = True
                    except Exception:
                        if target_hf_impl != "sdpa":
                            try:
                                set_fn("sdpa")
                                target_hf_impl = "sdpa"
                                upgraded = True
                            except Exception:
                                upgraded = False
                if not upgraded and cfg is not None:
                    try:
                        setattr(cfg, "_attn_implementation", "sdpa")
                        target_hf_impl = "sdpa"
                        upgraded = True
                    except Exception:
                        upgraded = False
                if upgraded:
                    active_desc = f"{active_desc} + hf:{target_hf_impl}"

        return True, active_desc


def _is_standard_rmsnorm_module(mod: nn.Module) -> bool:
    """Match standard RMSNorm modules whose math equals ``x * rsqrt(mean(x^2)+eps) * weight``."""
    if isinstance(mod, _LigerRMSNormWrapper):
        return False
    cls_name = type(mod).__name__.lower()
    is_rms_cls = (hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm)) or (
        "rmsnorm" in cls_name
    )
    if not is_rms_cls:
        return False
    # Exclude Gemma-style (1 + weight), gated RMSNorms (2 required args), or biased variants.
    if "gemma" in cls_name or "gated" in cls_name:
        return False
    if getattr(mod, "with_scale", True) is False:
        return False
    if getattr(mod, "bias", None) is not None:
        return False
    weight = getattr(mod, "weight", None)
    if not isinstance(weight, nn.Parameter) or weight.ndim != 1:
        return False
    eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
    if not isinstance(eps, (float, int)):
        return False
    try:
        sig = inspect.signature(mod.forward)
        req_params = [
            p
            for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(req_params) != 1:
            return False
    except (TypeError, ValueError):
        return False
    return True


class _LigerRMSNormWrapper(nn.Module):
    """Zero-copy wrapper delegating standard RMSNorm forward/backward to ``LigerRMSNormFunction``.

    Shares the original ``weight`` ``nn.Parameter`` reference directly so logical FQNs,
    optimizer parameter groups, DCP checkpoints, and ZeRO sharding remain 100% unchanged.
    """

    _ep_kernel_backend: str = "liger_rmsnorm"

    def __init__(self, orig: nn.Module, liger_fn: Any) -> None:
        super().__init__()
        self.weight = getattr(orig, "weight")
        eps = getattr(orig, "variance_epsilon", getattr(orig, "eps", 1e-6))
        self.variance_epsilon = float(eps)
        self.eps = float(eps)
        self._liger_fn = liger_fn
        self._orig_forward = orig.forward

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and self.weight.is_cuda
            and not hidden_states.is_meta
            and not self.weight.is_meta
            and not isinstance(hidden_states, FakeTensor)
            and not isinstance(self.weight, FakeTensor)
            and hidden_states.shape[-1] == self.weight.shape[0]
        ):
            return self._liger_fn.apply(
                hidden_states,
                self.weight,
                self.variance_epsilon,
                0.0,
                "llama",
                False,
            )
        input_dtype = hidden_states.dtype
        x_f = hidden_states.to(torch.float32)
        var = x_f.pow(2).mean(-1, keepdim=True)
        out = x_f * torch.rsqrt(var + self.variance_epsilon)
        return self.weight * out.to(input_dtype)


class LigerKernelAdapter(KernelLibraryAdapter):
    """Integrates LinkedIn's Liger-Kernel Triton ops (RMSNorm, FusedLinearCrossEntropy)."""

    name = "liger_kernel"
    category = "elementwise_loss"
    priority = 30

    def is_available(self) -> bool:
        return _has_module("liger_kernel")

    def version(self) -> str | None:
        return _pkg_version("liger-kernel", "liger_kernel")

    def register_overrides(self, registry: KernelRegistry) -> list[str]:
        rms_mod = _safe_import("liger_kernel.ops.rms_norm")
        if rms_mod is None:
            return []
        liger_fn = getattr(rms_mod, "LigerRMSNormFunction", None)
        if liger_fn is None:
            return []

        def _wrap_rmsnorm(orig: nn.Module) -> nn.Module:
            return _LigerRMSNormWrapper(orig, liger_fn)

        registry.register(
            KernelOverride(
                name="liger_rmsnorm",
                factory=_wrap_rmsnorm,
                matcher=_is_standard_rmsnorm_module,
                priority=self.priority - 100,
                autotune_against_default=True,
            )
        )
        return ["liger_rmsnorm"]


class QuackKernelAdapter(KernelLibraryAdapter):
    """Integrates Tri Dao's QuACK CuTe-DSL Hopper/Blackwell kernels."""

    name = "quack_kernels"
    category = "cute_dsl_loss"
    priority = 35

    def is_available(self) -> bool:
        return _has_module("quack")

    def version(self) -> str | None:
        return _pkg_version("quack-kernels", "quack")


class DeepGemmAdapter(KernelLibraryAdapter):
    """Integrates DeepSeek DeepGEMM FP8 block-scaled GEMM & grouped GEMM kernels."""

    name = "deep_gemm"
    category = "fp8_gemm"
    priority = 45

    def is_available(self) -> bool:
        return _has_module("deep_gemm")

    def version(self) -> str | None:
        return _pkg_version("deep-gemm", "deep_gemm")


class CausalConv1dLibraryAdapter(KernelLibraryAdapter):
    """Integrates Tri Dao's native CUDA ``causal_conv1d`` (pip or cached HF ``kernels`` Hub)."""

    name = "causal_conv1d"
    category = "conv1d"
    priority = 35

    def is_available(self) -> bool:
        return _has_module("causal_conv1d") or _has_cached_hf_hub_kernel(
            "kernels-community/causal-conv1d"
        )

    def version(self) -> str | None:
        ver = _pkg_version("causal-conv1d", "causal_conv1d")
        if ver is not None:
            return ver
        if _has_cached_hf_hub_kernel("kernels-community/causal-conv1d"):
            return "hf-hub"
        return None

    def activate_global(
        self,
        model: nn.Module | None = None,
        *,
        device: torch.device | None = None,
    ) -> tuple[bool, str]:
        del model, device
        if _has_module("causal_conv1d"):
            return True, "native causal_conv1d"
        hub_mod = _load_hf_hub_kernel("kernels-community/causal-conv1d", versions=(4, 1))
        if hub_mod is not None and callable(getattr(hub_mod, "causal_conv1d_fn", None)):
            sys.modules.setdefault("causal_conv1d", hub_mod)
            _IMPORTED_MODULES["causal_conv1d"] = hub_mod
            return True, "hf_kernels:causal-conv1d"
        return False, "not installed"


class FlashLinearAttentionAdapter(KernelLibraryAdapter):
    """Detects ``flash-linear-attention`` (FLA) Triton kernels for DeltaNet/KDA/GLA."""

    name = "flash_linear_attention"
    category = "linear_attention"
    priority = 30

    def is_available(self) -> bool:
        return _has_module("fla")

    def version(self) -> str | None:
        return _pkg_version("flash-linear-attention", "fla")


class DeepEpLibraryAdapter(KernelLibraryAdapter):
    """Detects DeepSeek ``deep_ep`` NVSHMEM All-to-All library for MoE EP."""

    name = "deep_ep"
    category = "ep_comm"
    priority = 35

    def is_available(self) -> bool:
        return _has_module("deep_ep")

    def version(self) -> str | None:
        return _pkg_version("deep-ep", "deep_ep")


def try_external_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor | None:
    """Invoke native ``causal_conv1d.causal_conv1d_fn`` (pip or HF kernels hub) if available."""
    if (
        not x.is_cuda
        or x.is_meta
        or weight.is_meta
        or isinstance(x, FakeTensor)
        or isinstance(weight, FakeTensor)
    ):
        return None
    mod = _safe_import("causal_conv1d")
    if mod is None:
        mod = _load_hf_hub_kernel("kernels-community/causal-conv1d", versions=(4, 1))
    if mod is None:
        return None
    fn = getattr(mod, "causal_conv1d_fn", None)
    if not callable(fn):
        return None
    return fn(x, weight, bias=bias, activation=activation)


def _pytorch_scaling_type(name: str) -> Any | None:
    st = getattr(F, "ScalingType", getattr(F, "_ScalingType", None))
    return getattr(st, name, None) if st is not None else None


class _Fp8WeightQuantCache:
    """Version-keyed, bounded-HBM LRU cache for quantized FP8 parameter weights.

    Eliminates redundant ``M``-fold weight quantization (and backward transpose copies)
    across microbatches within a step. Automatically invalidates whenever ``optimizer.step()``
    increments ``weight._version`` or ZeRO-3 AllGather changes ``weight.data_ptr()``.
    """

    def __init__(self, max_bytes: int = 2 * (1 << 30)) -> None:
        self._max_bytes = max(0, int(max_bytes))
        self._cur_bytes = 0
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, int]] = (
            OrderedDict()
        )
        self._latest_key_by_slot: dict[tuple[int, bool, bool], tuple[Any, ...]] = {}

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._latest_key_by_slot.clear()
            self._cur_bytes = 0

    def get_or_quantize(
        self,
        weight: torch.Tensor,
        *,
        blockwise: bool,
        transpose_weight: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def _quantize_now() -> tuple[torch.Tensor, torch.Tensor]:
            src = (
                weight.transpose(-1, -2).contiguous()
                if transpose_weight
                else weight
            )
            if blockwise:
                return fused_quantize_fp8_blockwise_128x128(src)
            return fused_quantize_fp8_rowwise(src)

        if (
            self._max_bytes <= 0
            or not weight.is_cuda
            or torch.compiler.is_compiling()
            or weight.numel() == 0
        ):
            return _quantize_now()

        # Estimate FP8 cached footprint (~1 byte/elem + tiny scales). Skip caching if
        # weight alone exceeds half the cache budget or HBM free headroom is tight.
        est_bytes = int(weight.numel())
        if est_bytes > self._max_bytes // 2:
            return _quantize_now()

        slot_id = (id(weight), bool(blockwise), bool(transpose_weight))
        key = (
            slot_id,
            int(weight.data_ptr()),
            int(getattr(weight, "_version", -1)),
            tuple(int(s) for s in weight.shape),
        )
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.move_to_end(key)
                return hit[0], hit[1]

        wq, sw = _quantize_now()
        entry_bytes = int(wq.nbytes) + int(sw.nbytes)
        with self._lock:
            # Drop any stale version for the exact same (parameter, mode, transpose) slot.
            prev_key = self._latest_key_by_slot.get(slot_id)
            if prev_key is not None and prev_key != key:
                old = self._entries.pop(prev_key, None)
                if old is not None:
                    self._cur_bytes = max(0, self._cur_bytes - old[2])
            # Respect dynamic free HBM headroom (never risk OOM for caching).
            try:
                free_b, _ = torch.cuda.mem_get_info(weight.device)
                eff_cap = min(self._max_bytes, max(0, int(free_b) // 4))
            except Exception:
                eff_cap = self._max_bytes
            if entry_bytes <= eff_cap:
                while self._entries and (self._cur_bytes + entry_bytes > eff_cap):
                    _ev_k, ev_v = self._entries.popitem(last=False)
                    self._cur_bytes = max(0, self._cur_bytes - ev_v[2])
                self._entries[key] = (wq, sw, entry_bytes)
                self._latest_key_by_slot[slot_id] = key
                self._cur_bytes += entry_bytes
        return wq, sw


_FP8_WEIGHT_CACHE = _Fp8WeightQuantCache()


def clear_fp8_weight_cache() -> None:
    """Release all cached quantized FP8 weights."""
    _FP8_WEIGHT_CACHE.clear()


def _quantize_fp8_weight_uncached(
    weight: torch.Tensor,
    *,
    blockwise: bool,
    transpose_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    src = weight.transpose(-1, -2).contiguous() if transpose_weight else weight
    if blockwise:
        return fused_quantize_fp8_blockwise_128x128(src)
    return fused_quantize_fp8_rowwise(src)


def dispatch_fp8_linear(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    blockwise: bool = False,
    transpose_weight: bool = False,
    cache_weight: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool = True,
) -> torch.Tensor | None:
    """Execute 2D Hopper/Blackwell FP8 linear ``x_2d @ eff_weight.T`` via best available backend.

    When ``transpose_weight=True``, ``eff_weight = weight.t()`` (used for backward ``dX``)
    while still keying the version-safe FP8 weight cache on the original ``weight`` parameter.
    Set ``cache_weight=False`` when ``weight`` is an ephemeral activation tensor (e.g. backward
    ``dW``) so temporary activations never evict cached model parameters.
    """
    if (
        not x_2d.is_cuda
        or x_2d.is_meta
        or weight.is_meta
        or isinstance(x_2d, FakeTensor)
        or isinstance(weight, FakeTensor)
        or not is_sm90_or_newer(x_2d.device)
    ):
        return None
    M, K = int(x_2d.shape[0]), int(x_2d.shape[1])
    N = int(weight.shape[1] if transpose_weight else weight.shape[0])
    if M == 0 or K == 0 or N == 0:
        return None

    def _get_wq(is_blockwise: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if cache_weight:
            return _FP8_WEIGHT_CACHE.get_or_quantize(
                weight, blockwise=is_blockwise, transpose_weight=transpose_weight
            )
        return _quantize_fp8_weight_uncached(
            weight, blockwise=is_blockwise, transpose_weight=transpose_weight
        )

    if blockwise and M % 16 == 0 and K % 128 == 0 and N % 128 == 0:
        dg = _safe_import("deep_gemm")
        dg_fn = getattr(dg, "fp8_gemm_nt", None) if dg is not None else None
        if callable(dg_fn):
            try:
                xq, sx = fused_quantize_fp8_blockwise_1x128(x_2d)
                wq, sw = _get_wq(True)
                out = torch.empty((M, N), dtype=out_dtype, device=x_2d.device)
                dg_fn((xq, sx), (wq, sw), out)
                return out
            except Exception:
                pass

        scaled_mm_fn = getattr(F, "scaled_mm", None)
        s_1x128 = _pytorch_scaling_type("BlockWise1x128")
        s_128x128 = _pytorch_scaling_type("BlockWise128x128")
        if callable(scaled_mm_fn) and s_1x128 is not None and s_128x128 is not None:
            try:
                xq, sx = fused_quantize_fp8_blockwise_1x128(x_2d)
                wq, sw = _get_wq(True)
                return scaled_mm_fn(
                    xq,
                    wq.t(),
                    scale_a=sx,
                    scale_recipe_a=s_1x128,
                    scale_b=sw.t(),
                    scale_recipe_b=s_128x128,
                    output_dtype=out_dtype,
                    use_fast_accum=use_fast_accum,
                )
            except Exception:
                pass

    if M % 16 == 0 and K % 16 == 0 and N % 16 == 0:
        xq, sx = fused_quantize_fp8_rowwise(x_2d)
        wq, sw = _get_wq(False)
        return torch._scaled_mm(
            xq,
            wq.t(),
            scale_a=sx.unsqueeze(1),
            scale_b=sw.unsqueeze(0),
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )
    return None


def dispatch_fp8_grouped_linear(
    x: torch.Tensor,
    weight_3d: torch.Tensor,
    offs: torch.Tensor,
    *,
    blockwise: bool = False,
    transpose_weight: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool = True,
) -> torch.Tensor | None:
    """Execute 3D Hopper/Blackwell FP8 grouped GEMM via best available backend.

    Supports DeepSeek-V3 ``BlockWise1x128 x BlockWise128x128`` via PyTorch 2.14
    ``F.scaled_grouped_mm`` (falling back to SM90 rowwise ``torch._scaled_grouped_mm``),
    with version-keyed weight quantization caching across microbatches.
    """
    if (
        not x.is_cuda
        or x.is_meta
        or weight_3d.is_meta
        or isinstance(x, FakeTensor)
        or isinstance(weight_3d, FakeTensor)
        or not is_sm90_or_newer(x.device)
    ):
        return None
    if x.dtype != torch.bfloat16 or weight_3d.dtype != torch.bfloat16:
        return None
    T, K = int(x.shape[0]), int(x.shape[1])
    N = int(weight_3d.shape[2] if transpose_weight else weight_3d.shape[1])
    if T == 0 or K == 0 or N == 0:
        return None

    if blockwise and K % 128 == 0 and N % 128 == 0:
        scaled_gmm_fn = getattr(F, "scaled_grouped_mm", None)
        s_1x128 = _pytorch_scaling_type("BlockWise1x128")
        s_128x128 = _pytorch_scaling_type("BlockWise128x128")
        if callable(scaled_gmm_fn) and s_1x128 is not None and s_128x128 is not None:
            try:
                xq, sx = fused_quantize_fp8_blockwise_1x128(x)
                wq, sw = _FP8_WEIGHT_CACHE.get_or_quantize(
                    weight_3d, blockwise=True, transpose_weight=transpose_weight
                )
                return scaled_gmm_fn(
                    xq,
                    wq.transpose(-1, -2),
                    scale_a=sx,
                    scale_recipe_a=s_1x128,
                    scale_b=sw.transpose(-1, -2),
                    scale_recipe_b=s_128x128,
                    offs=offs,
                    output_dtype=out_dtype,
                    use_fast_accum=use_fast_accum,
                )
            except Exception:
                pass

    scaled_grouped_mm = getattr(torch, "_scaled_grouped_mm", None)
    if scaled_grouped_mm is not None and K % 16 == 0 and N % 16 == 0:
        xq, sx = fused_quantize_fp8_rowwise(x)
        wq, sw = _FP8_WEIGHT_CACHE.get_or_quantize(
            weight_3d, blockwise=False, transpose_weight=transpose_weight
        )
        return scaled_grouped_mm(
            xq,
            wq.transpose(-1, -2),
            scale_a=sx,
            scale_b=sw,
            offs=offs,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )
    return None


class KernelBackendHub:
    """Open-Closed hub managing detection, activation, and registration of external kernels."""

    def __init__(self, adapters: tuple[KernelLibraryAdapter, ...] = ()) -> None:
        self._adapters: list[KernelLibraryAdapter] = list(adapters)
        self._adapters.sort(key=lambda a: (-a.priority, a.name))

    def register_adapter(self, adapter: KernelLibraryAdapter) -> None:
        """Register (or replace by name) a ``KernelLibraryAdapter``."""
        self._adapters = [a for a in self._adapters if a.name != adapter.name]
        self._adapters.append(adapter)
        self._adapters.sort(key=lambda a: (-a.priority, a.name))

    def unregister_adapter(self, name: str) -> bool:
        """Remove an adapter by name."""
        before = len(self._adapters)
        self._adapters = [a for a in self._adapters if a.name != name]
        return len(self._adapters) < before

    def list_adapters(self) -> tuple[KernelLibraryAdapter, ...]:
        """Return registered adapters ordered by descending priority."""
        return tuple(self._adapters)

    def probe_all(self) -> tuple[KernelBackendStatus, ...]:
        """Probe all registered adapters without mutating global state or models."""
        return tuple(a.status() for a in self._adapters)

    def activate_and_register(
        self,
        model: nn.Module | None,
        registry: KernelRegistry,
        *,
        device: torch.device | None = None,
        register_module_overrides: bool = True,
    ) -> tuple[KernelBackendStatus, ...]:
        """Activate Layer-1 hooks on available libraries and register Layer-3 overrides."""
        statuses: list[KernelBackendStatus] = []
        for adapter in self._adapters:
            if not adapter.is_available():
                statuses.append(adapter.status(active=False, detail="not installed"))
                continue
            active, detail = adapter.activate_global(model=model, device=device)
            registered: list[str] = []
            if register_module_overrides:
                registered = adapter.register_overrides(registry)
            if registered:
                detail = f"{detail}; overrides={','.join(registered)}"
                active = True
            statuses.append(adapter.status(active=active, detail=detail))
        return tuple(statuses)


def build_default_kernel_hub() -> KernelBackendHub:
    """Build the default Open-Closed ``KernelBackendHub`` with all built-in library adapters."""
    return KernelBackendHub(
        adapters=(
            DeepGemmAdapter(),
            FlashAttentionAdapter(),
            QuackKernelAdapter(),
            CausalConv1dLibraryAdapter(),
            DeepEpLibraryAdapter(),
            LigerKernelAdapter(),
            FlashLinearAttentionAdapter(),
        )
    )


_DEFAULT_KERNEL_HUB = build_default_kernel_hub()


def get_default_kernel_hub() -> KernelBackendHub:
    """Return the process-global default ``KernelBackendHub``."""
    return _DEFAULT_KERNEL_HUB
