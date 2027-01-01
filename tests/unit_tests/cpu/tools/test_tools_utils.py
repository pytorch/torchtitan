# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest.mock import call, Mock

import pytest
import torch

from torchtitan.tools.garbage_collector import GarbageCollector
from torchtitan.tools.utils import (
    get_cuda_flash_attention_impl,
    get_local_device,
    get_peak_flops,
    get_visible_devices_env_var,
)


class _FakeDeviceModule:
    def __init__(self, num_devices: int):
        self.num_devices = num_devices

    def device_count(self) -> int:
        return self.num_devices


def test_gc_debug_collects_once_per_step(monkeypatch: pytest.MonkeyPatch) -> None:
    gc_collect = Mock()
    monkeypatch.setattr("torchtitan.tools.garbage_collector.gc.collect", gc_collect)
    garbage_collector = GarbageCollector.__new__(GarbageCollector)
    garbage_collector.debug = True

    for step in (1, 2):
        assert garbage_collector.run(step)
        gc_collect.assert_called_once_with(2)
        gc_collect.reset_mock()


def test_get_local_device_uses_local_rank_when_multiple_devices_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr("torchtitan.tools.utils.device_type", "cuda")
    monkeypatch.setattr("torchtitan.tools.utils.device_module", _FakeDeviceModule(8))

    assert get_local_device() == torch.device("cuda:3")


def test_get_local_device_uses_zero_when_one_device_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr("torchtitan.tools.utils.device_type", "cuda")
    monkeypatch.setattr("torchtitan.tools.utils.device_module", _FakeDeviceModule(1))

    assert get_local_device() == torch.device("cuda:0")


def test_get_local_device_rejects_out_of_range_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "8")
    monkeypatch.setattr("torchtitan.tools.utils.device_type", "cuda")
    monkeypatch.setattr("torchtitan.tools.utils.device_module", _FakeDeviceModule(8))

    with pytest.raises(ValueError, match="outside the visible cuda device count"):
        get_local_device()


@pytest.mark.parametrize(
    ("capability", "expected_impl"),
    [
        ((8, 0), None),
        ((9, 0), "FA3"),
        ((9, 1), "FA3"),
        ((10, 0), "FA4"),
        ((10, 3), "FA4"),
        # SM 11.0+ falls through to the newest known impl (FA4).
        ((11, 0), "FA4"),
    ],
)
def test_get_cuda_flash_attention_impl(monkeypatch, capability, expected_impl):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())

    assert get_cuda_flash_attention_impl() == expected_impl


def test_get_cuda_flash_attention_impl_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert get_cuda_flash_attention_impl() is None


@pytest.mark.parametrize("capability", [(9, 0), (9, 1)])
def test_get_cuda_flash_attention_impl_hopper_fa4_fallback(monkeypatch, capability):
    monkeypatch.setattr(
        "torchtitan.tools.utils.has_cuda_capability",
        lambda major, minor: capability >= (major, minor),
    )
    monkeypatch.setattr(torch.version, "hip", None)
    find_spec = Mock(
        side_effect=lambda name: object() if name == "flash_attn.cute" else None
    )
    monkeypatch.setattr("importlib.util.find_spec", find_spec)

    assert get_cuda_flash_attention_impl() == "FA4"
    find_spec.assert_has_calls(
        [call("flash_attn_interface"), call("flash_attn.cute")]
    )


def test_get_cuda_flash_attention_impl_hopper_prefers_fa3(monkeypatch):
    monkeypatch.setattr(
        "torchtitan.tools.utils.has_cuda_capability",
        lambda major, minor: (9, 0) >= (major, minor),
    )
    monkeypatch.setattr(torch.version, "hip", None)
    find_spec = Mock(return_value=object())
    monkeypatch.setattr("importlib.util.find_spec", find_spec)

    assert get_cuda_flash_attention_impl() == "FA3"
    find_spec.assert_called_once_with("flash_attn_interface")


def test_get_cuda_flash_attention_impl_on_rocm(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.0")

    assert get_cuda_flash_attention_impl() is None


@pytest.mark.parametrize(
    ("capability", "impl", "modules", "install_phrase"),
    [
        (
            (9, 0),
            "FA3",
            ["flash_attn_interface", "flash_attn.cute"],
            "Install a compatible FA3 or FA4 wheel",
        ),
        ((10, 0), "FA4", ["flash_attn.cute"], "Install a compatible FA4 wheel"),
    ],
)
@pytest.mark.parametrize("missing_parent", [False, True])
def test_missing_flash_attention_raises(
    monkeypatch, capability, impl, modules, install_phrase, missing_parent
):
    monkeypatch.setattr(
        "torchtitan.tools.utils.has_cuda_capability",
        lambda major, minor: capability >= (major, minor),
    )
    monkeypatch.setattr(torch.version, "hip", None)
    find_spec = Mock(
        return_value=None,
        side_effect=ModuleNotFoundError if missing_parent else None,
    )
    monkeypatch.setattr("importlib.util.find_spec", find_spec)

    with pytest.raises(ValueError, match=f"{impl} is required") as exc:
        get_cuda_flash_attention_impl()
    find_spec.assert_has_calls([call(module) for module in modules])
    for module in modules:
        assert module in str(exc.value)
    assert install_phrase in str(exc.value)


@pytest.mark.parametrize(
    ("device_name", "expected"),
    [
        ("NVIDIA H100 80GB HBM3", 989e12),
        ("NVIDIA A100-SXM4-80GB", 312e12),
        # Catches an unknown device silently using the A100 peak, which gives a
        # plausible but wrong MFU.
        ("Unlisted GPU", None),
        ("TPU v99", None),
    ],
)
def test_get_peak_flops(device_name, expected):
    assert get_peak_flops(device_name) == expected


def test_get_visible_devices_env_var_rejects_unknown_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("torchtitan.tools.utils.device_type", "cpu")
    with pytest.raises(ValueError, match="No visible-device mask env var"):
        get_visible_devices_env_var()
