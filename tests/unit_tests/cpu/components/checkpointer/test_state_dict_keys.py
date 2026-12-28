# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contract test for model and optimizer state dict keys (llama3 debugmodel).

Verifies the key contract that distributed checkpointing relies on:
- ModelWrapper.state_dict() is keyed by canonical FQNs. This holds without any
  key cleaning because model.state_dict() is already canonical: the activation
  checkpoint wrapper strips its own _checkpoint_wrapped_module prefix via a
  state_dict hook, and torchtitan applies torch.compile in place (no segment).
- OptimizersContainer.state_dict() is keyed as state.{fqn}.{state_name} and
  param_groups.{fqn}.{key}, matching the model FQNs. The optimizer is built from
  named_parameters(), which (unlike state_dict()) keeps the wrapper prefix, so
  canonical_fqn must strip it during construction.
- The flatten/unflatten round-trip preserves optimizer state values exactly.

The test wraps each layer with the activation checkpoint wrapper to reproduce the
prefix asymmetry on CPU (named_parameters prefixed, state_dict clean), and derives
ground-truth keys from the unwrapped model.
"""

import subprocess
import sys
import unittest

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torchtitan.components.checkpointer import ModelWrapper
from torchtitan.components.optim import AdamW, EMA, OptimizersContainer
from torchtitan.components.optim.utils import (
    get_flat_optim_state_dict,
    init_optim_state,
    load_flat_optim_state_dict,
)

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3 import MODEL_FLAVORS
from torchtitan.models.llama3.model import Llama3Model

_WRAPPER_PREFIX = "_checkpoint_wrapped_module"

# AdamW creates these per-parameter state tensors (no amsgrad).
_ADAMW_STATE_NAMES = ("step", "exp_avg", "exp_avg_sq")


def _build_debugmodel() -> Llama3Model:
    build_config, max_context_length = MODEL_FLAVORS["debugmodel"]
    config = build_config(
        attn_backend="flex", seq_len=max_context_length, parallelism=ParallelismConfig()
    )
    model = Llama3Model(config)
    model.init_states()
    return model


def _wrap_layers_with_ac(model: Llama3Model) -> None:
    """Wrap each transformer block with the AC wrapper, in place (like apply_ac).

    This makes named_parameters() carry the _checkpoint_wrapped_module prefix
    while state_dict() stays clean (the wrapper strips it via a state_dict hook).
    """
    layers = model.get_submodule("layers")
    for layer_id, block in list(layers.named_children()):
        layers.register_module(layer_id, ptd_checkpoint_wrapper(block))


def _debugmodel_optimizer_config() -> OptimizersContainer.Config:
    # for-loop keeps the test on CPU (no fused/foreach CUDA path).
    return OptimizersContainer.Config(
        optimizers=[
            AdamW.Config(
                pattern=r".*",
                lr=8e-4,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.1,
                fused=False,
            )
        ],
    )


class TestStateDictKeys(unittest.TestCase):
    def test_state_dict_helpers_can_be_imported_first(self):
        # These modules sit below the `optimizer` and `checkpointer` packages,
        # whose __init__ files import from each other. Importing either leaf
        # module first, in a fresh interpreter, must not close an import cycle.
        for module, names in (
            (
                "torchtitan.components.optim.utils",
                "get_flat_optim_state_dict, init_optim_state, "
                "load_flat_optim_state_dict",
            ),
            ("torchtitan.components.checkpointer.utils", "canonical_fqn"),
        ):
            with self.subTest(module=module):
                subprocess.run(
                    [sys.executable, "-c", f"from {module} import {names}"],
                    check=True,
                )

    def setUp(self) -> None:
        # Ground-truth canonical keys come from the unwrapped model.
        model = _build_debugmodel()
        self.clean_state_keys = set(model.state_dict().keys())
        self.clean_param_fqns = {
            name for name, p in model.named_parameters() if p.requires_grad
        }
        # Wrapping introduces the _checkpoint_wrapped_module prefix on
        # named_parameters() but not on state_dict() (stripped by a hook).
        _wrap_layers_with_ac(model)
        self.model_parts = [model]

    def test_ac_prefix_only_on_named_parameters(self) -> None:
        """named_parameters() keeps the AC prefix; state_dict() is already clean.

        This is the asymmetry that justifies cleaning FQNs for the optimizer but
        not for the model state dict.
        """
        model = self.model_parts[0]
        self.assertTrue(
            any(_WRAPPER_PREFIX in n for n, _ in model.named_parameters()),
            "expected the AC wrapper prefix on named_parameters()",
        )
        self.assertFalse(
            any(_WRAPPER_PREFIX in k for k in model.state_dict()),
            "model.state_dict() should already be free of the AC wrapper prefix",
        )

    def test_model_state_dict_keys_are_canonical(self) -> None:
        """ModelWrapper.state_dict() yields canonical FQNs with no cleaning."""
        keys = set(ModelWrapper(self.model_parts).state_dict().keys())
        for key in keys:
            self.assertNotIn(_WRAPPER_PREFIX, key)
        self.assertEqual(keys, self.clean_state_keys)

    def test_optimizer_state_dict_keys(self) -> None:
        optimizers = _debugmodel_optimizer_config().build(model_parts=self.model_parts)
        optim_sd = optimizers.state_dict()

        state_keys = {k for k in optim_sd if k.startswith("state.")}
        expected_state_keys = {
            f"state.{fqn}.{name}"
            for fqn in self.clean_param_fqns
            for name in _ADAMW_STATE_NAMES
        }
        self.assertEqual(state_keys, expected_state_keys)

        # Every parameter FQN has param_groups entries, and pattern never leaks.
        pg_keys = {k for k in optim_sd if k.startswith("param_groups.")}
        for fqn in self.clean_param_fqns:
            self.assertTrue(
                any(k.startswith(f"param_groups.{fqn}.") for k in pg_keys),
                f"missing param_groups entries for {fqn}",
            )
        self.assertFalse(any(k.endswith(".pattern") for k in pg_keys))

    def test_optimizer_state_dict_roundtrip_keys(self) -> None:
        optimizers = _debugmodel_optimizer_config().build(model_parts=self.model_parts)
        optim_sd = optimizers.state_dict()
        optimizers.load_state_dict(optim_sd)
        self.assertEqual(set(optim_sd.keys()), set(optimizers.state_dict().keys()))

    def test_flat_optim_roundtrip_values(self) -> None:
        """get/load_flat_optim_state_dict preserve state values exactly."""
        optimizers = _debugmodel_optimizer_config().build(model_parts=self.model_parts)
        # Populate optimizer state with non-zero values via a real step.
        for p in self.model_parts[0].parameters():
            if p.requires_grad:
                p.grad = torch.randn_like(p)
        optimizers.step()

        flat: dict = {}
        for optim in optimizers.optimizers:
            flat.update(get_flat_optim_state_dict(optim))

        # Load into a fresh container (second model, matching FQNs).
        model2 = _build_debugmodel()
        _wrap_layers_with_ac(model2)
        optimizers2 = _debugmodel_optimizer_config().build(model_parts=[model2])
        for optim in optimizers2.optimizers:
            init_optim_state(optim)
            load_flat_optim_state_dict(optim, flat)

        flat2: dict = {}
        for optim in optimizers2.optimizers:
            flat2.update(get_flat_optim_state_dict(optim))

        self.assertEqual(set(flat), set(flat2))
        for key, v1 in flat.items():
            v2 = flat2[key]
            if isinstance(v1, torch.Tensor):
                self.assertTrue(
                    torch.equal(v1, v2),
                    f"value mismatch at {key}: max diff {(v1 - v2).abs().max()}",
                )
            else:
                self.assertEqual(v1, v2, f"value mismatch at {key}")

    def test_init_optim_state_materializes_missing_state(self) -> None:
        initialized = torch.nn.Parameter(torch.ones(1))
        missing = torch.nn.Parameter(torch.ones(1))
        optim = torch.optim.AdamW([initialized, missing], foreach=True)
        initialized.grad = torch.ones_like(initialized)
        optim.step()
        saved_grad = initialized.grad
        saved_params = [param.detach().clone() for param in (initialized, missing)]
        saved_lr = optim.param_groups[0]["lr"]
        saved_state = {
            key: value.clone() for key, value in optim.state[initialized].items()
        }

        init_optim_state(optim)

        self.assertIs(initialized.grad, saved_grad)
        self.assertIsNone(missing.grad)
        for key, value in saved_state.items():
            self.assertTrue(torch.equal(optim.state[initialized][key], value))
        self.assertEqual(optim.state[missing]["step"].item(), 0)
        self.assertEqual(optim.state[missing]["exp_avg"].count_nonzero().item(), 0)
        self.assertEqual(optim.state[missing]["exp_avg_sq"].count_nonzero().item(), 0)
        for param, value in zip((initialized, missing), saved_params):
            self.assertTrue(torch.equal(param, value))
        self.assertEqual(optim.param_groups[0]["lr"], saved_lr)

    def test_load_keeps_same_fqn_optimizer_states_separate(self) -> None:
        """Two model parts on one rank that hold the same FQNs, like the copies of
        one parameter on two pipeline stages, keep separate optimizer states
        after a load. The merged flat dict holds one tensor per FQN; sharing it
        would update the moments and step counter twice per step."""
        model_parts = [_build_debugmodel(), _build_debugmodel()]
        model_parts[1].load_state_dict(model_parts[0].state_dict())
        optimizers = _debugmodel_optimizer_config().build(model_parts=model_parts)

        def step_with_equal_grads() -> None:
            for param, copy in zip(
                model_parts[0].parameters(), model_parts[1].parameters()
            ):
                param.grad = torch.randn_like(param)
                copy.grad = param.grad.clone()
            optimizers.step()

        step_with_equal_grads()
        optimizers.load_state_dict(optimizers.state_dict())
        step_with_equal_grads()

        part_optimizers = optimizers.optimizers
        for (fqn, param), copy in zip(
            model_parts[0].named_parameters(), model_parts[1].parameters()
        ):
            self.assertTrue(torch.equal(param, copy), f"{fqn} copies diverged")
            for name, value in part_optimizers[0].state[param].items():
                copy_value = part_optimizers[1].state[copy][name]
                self.assertNotEqual(
                    value.data_ptr(), copy_value.data_ptr(), f"{fqn} shares {name}"
                )
                self.assertTrue(torch.equal(value, copy_value), f"{fqn} {name}")

    def test_load_keeps_same_fqn_nested_states_separate(self) -> None:
        """Nested per-parameter state (EMA's ``ema_params``) also stays separate
        for same-FQN parameters after a load, so neither copy's average is
        updated twice per step."""
        model_parts = [_build_debugmodel(), _build_debugmodel()]
        model_parts[1].load_state_dict(model_parts[0].state_dict())
        ema = EMA.Config(decays=[0.9]).build(model_parts=model_parts)
        ema.step(1)
        ema.load_state_dict(ema.state_dict())

        part_emas = ema.optimizers
        for (fqn, param), copy in zip(
            model_parts[0].named_parameters(), model_parts[1].parameters()
        ):
            averages = part_emas[0].state[param]["ema_params"]
            copy_averages = part_emas[1].state[copy]["ema_params"]
            for key, value in averages.items():
                self.assertNotEqual(
                    value.data_ptr(),
                    copy_averages[key].data_ptr(),
                    f"{fqn} shares ema_params.{key}",
                )


if __name__ == "__main__":
    unittest.main()
