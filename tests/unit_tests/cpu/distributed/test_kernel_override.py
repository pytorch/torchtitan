# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from torchtitan.distributed.kernel_override import kernel_override, override_kernels


class _Scaler:
    factor = 3

    @kernel_override("test_kernel_override.scale")
    def scale(self, x: int, *, offset: int = 0) -> int:
        return x * self.factor + offset


def scale_kernel(self: _Scaler, x: int, *, offset: int = 0) -> int:
    """Importable kernel for the ``module.attribute`` form."""
    return -(x * self.factor + offset)


class TestKernelOverride(unittest.TestCase):
    def test_kernel_runs_only_inside_block(self):
        scaler = _Scaler()
        self.assertEqual(scaler.scale(2, offset=1), 7)
        with override_kernels(
            {"test_kernel_override.scale": f"{__name__}.scale_kernel"}
        ):
            # The kernel gets the declared function's arguments, self included.
            self.assertEqual(scaler.scale(2, offset=1), -7)
            with override_kernels({"test_kernel_override.scale": lambda s, x, **_: 0}):
                self.assertEqual(scaler.scale(2), 0)
            self.assertEqual(scaler.scale(2, offset=1), -7)
        self.assertEqual(scaler.scale(2, offset=1), 7)

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "not declared"):
            with override_kernels({"test_kernel_override.missing": scale_kernel}):
                pass
        with self.assertRaisesRegex(ValueError, "already declared"):
            kernel_override("test_kernel_override.scale")(scale_kernel)
        with self.assertRaisesRegex(ValueError, "not a callable"):
            with override_kernels({"test_kernel_override.scale": f"{__name__}.nope"}):
                pass


if __name__ == "__main__":
    unittest.main()
