# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F

import torchtitan.components.loss as loss_module
from torchtitan.distributed.batch_invariant import _native_in_backward


def test_batch_invariance_gathers_vocab_shards(monkeypatch):
    full_logits = torch.tensor([[2.0, -1.0, 0.5, 3.0], [-2.0, 0.25, 1.0, 0.0]])
    local_logits = full_logits[:, :2]
    labels = torch.tensor([3, 1])
    calls = []
    monkeypatch.setattr(loss_module, "is_in_batch_invariant_mode", lambda: True)
    tp_group = object()

    def gather(logits, *args, **kwargs):
        calls.append((logits, args, kwargs))
        return full_logits

    monkeypatch.setattr(loss_module.spmd, "redistribute", gather)
    logprobs, entropy = loss_module.compute_logprobs(
        local_logits,
        labels,
        vocab_parallel_group=tp_group,
        return_entropy=True,
        global_vocab_size=full_logits.shape[-1],
    )

    assert len(calls) == 1
    assert calls[0][0] is local_logits
    expected_logprobs = -F.cross_entropy(full_logits, labels, reduction="none")
    expected_entropy = torch.logsumexp(full_logits, dim=-1) - (
        torch.softmax(full_logits, dim=-1) * full_logits
    ).sum(dim=-1)
    torch.testing.assert_close(logprobs, expected_logprobs)
    torch.testing.assert_close(entropy, expected_entropy)


def test_vocab_parallel_policy_stats_require_global_vocab_size(monkeypatch):
    monkeypatch.setattr(loss_module, "is_in_batch_invariant_mode", lambda: False)
    tp_group = object()

    with pytest.raises(
        ValueError,
        match="global_vocab_size is required for vocab-parallel policy statistics",
    ):
        loss_module.compute_logprobs(
            torch.randn(2, 4),
            torch.tensor([0, 1]),
            vocab_parallel_group=tp_group,
        )


def test_replicated_policy_stats_do_not_infer_layout_from_spmd_context(monkeypatch):
    monkeypatch.setattr(
        loss_module.spmd,
        "redistribute",
        lambda *args, **kwargs: pytest.fail("replicated logits must not be gathered"),
    )
    monkeypatch.setattr(loss_module, "spmd_mesh_size", lambda _axis: 2)

    logits = torch.randn(2, 4)
    labels = torch.tensor([0, 1])
    actual = loss_module.compute_logprobs(
        logits,
        labels,
        vocab_parallel_group=None,
    )

    expected = -F.cross_entropy(logits, labels, reduction="none")
    torch.testing.assert_close(actual, expected)


def _load_batch_invariance() -> ModuleType:
    # Import by path so this CPU test does not load the RL package initializer,
    # which intentionally requires the optional vLLM runtime.
    module_path = (
        Path(loss_module.__file__).resolve().parents[1]
        / "rl/generator/vllm/batch_invariance.py"
    )
    spec = importlib.util.spec_from_file_location(
        "torchtitan_batch_invariance_test", module_path
    )
    assert spec is not None and spec.loader is not None
    batch_invariance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch_invariance)
    return batch_invariance


def test_vllm_sampler_patch_uses_trainer_ops(monkeypatch):
    """vLLM's sampler computes logprobs and divides by the temperature as the trainer does."""
    batch_invariance = _load_batch_invariance()

    module_names = (
        "vllm",
        "vllm.v1",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.sample",
        "vllm.v1.worker.gpu.sample.gumbel",
        "vllm.v1.worker.gpu.sample.logprob",
        "vllm.v1.worker.gpu.sample.prompt_logprob",
        "vllm.v1.worker.gpu.sample.states",
    )
    modules = {name: ModuleType(name) for name in module_names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if name != module_names[-1]:
            module.__path__ = []
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            setattr(modules[parent_name], child_name, module)

    # The vLLM functions the patch replaces, at the names vLLM calls them through.
    def vllm_compute_token_logprobs(logits, token_ids):
        raise AssertionError("vLLM's Triton logprob kernel ran")

    def vllm_apply_temperature(logits, expanded_idx_mapping, temperature):
        raise AssertionError("vLLM's Triton temperature kernel ran")

    sampler_package = "vllm.v1.worker.gpu.sample"
    for name in ("logprob", "prompt_logprob"):
        modules[
            f"{sampler_package}.{name}"
        ].compute_token_logprobs = vllm_compute_token_logprobs
    for name in ("gumbel", "states"):
        modules[f"{sampler_package}.{name}"].apply_temperature = vllm_apply_temperature

    calls = []
    compute_logprobs = loss_module.compute_logprobs
    compute_topk_logprobs = loss_module.compute_topk_logprobs

    def recording_compute_logprobs(logits, labels, **kwargs):
        calls.append(("compute_logprobs", logits, labels.clone(), kwargs))
        return compute_logprobs(logits, labels, **kwargs)

    def recording_compute_topk_logprobs(logits, token_ids, **kwargs):
        calls.append(("compute_topk_logprobs", logits, token_ids.clone(), kwargs))
        return compute_topk_logprobs(logits, token_ids, **kwargs)

    monkeypatch.setattr(loss_module, "compute_logprobs", recording_compute_logprobs)
    monkeypatch.setattr(
        loss_module, "compute_topk_logprobs", recording_compute_topk_logprobs
    )
    batch_invariance.force_trainer_logprobs_for_batch_invariance()

    logits = torch.tensor(
        [[1.0, -0.5, 0.25, 2.0], [-1.0, 0.0, 1.5, 0.5]],
        dtype=torch.bfloat16,
    )
    # The sampled token, then a top-2 (score centering).
    token_ids = torch.tensor([[3, 0, 2], [2, 1, 3]], dtype=torch.int32)
    actual = modules[f"{sampler_package}.prompt_logprob"].compute_token_logprobs(
        logits, token_ids
    )
    expected = torch.log_softmax(logits.float(), dim=-1).gather(
        -1, token_ids.to(torch.int64)
    )

    torch.testing.assert_close(actual, expected)
    # The trainer's functions: compute_logprobs for the sampled token (the importance
    # ratio), compute_topk_logprobs for the top-k (score centering's coefficients).
    assert [name for name, *_ in calls] == ["compute_logprobs", "compute_topk_logprobs"]
    _, sampled_logits, sampled_labels, sampled_kwargs = calls[0]
    assert sampled_logits is logits
    torch.testing.assert_close(sampled_labels, token_ids[:, 0].to(torch.int64))
    assert sampled_kwargs == {"vocab_parallel_group": None}
    _, topk_logits, topk_ids, topk_kwargs = calls[1]
    assert topk_logits is logits
    torch.testing.assert_close(topk_ids, token_ids[:, 1:].to(torch.int64))
    assert topk_kwargs["vocab_parallel_group"] is None
    # The top-k is scored from the sampled token's logprob.
    torch.testing.assert_close(topk_kwargs["labels"], token_ids[:, 0].to(torch.int64))

    # A row sampled with top-k/top-p holds -inf outside its kept set, and its top-k is the
    # kept set padded with -inf: its logprobs are the trainer's compute_kept_set_logprobs over
    # the row's ids, which the trainer replays. Row 1 sampled from the full vocabulary.
    logits = torch.tensor([[1.0, -torch.inf, 0.25, 2.0], [-1.0, 0.0, 1.5, 0.5]])
    token_ids = torch.tensor([[3, 3, 2, 1], [2, 1, 3, 0]], dtype=torch.int32)
    actual = modules[f"{sampler_package}.logprob"].compute_token_logprobs(
        logits, token_ids
    )
    kept_sampled, kept = loss_module.compute_kept_set_logprobs(
        logits[:1],
        token_ids[:1, 1:].long(),
        torch.tensor([[True, True, False]]),
        labels=token_ids[:1, 0].long(),
        vocab_parallel_group=None,
        global_vocab_size=None,
        temperature=torch.ones(1),
    )
    assert torch.equal(actual[0], torch.cat([kept_sampled, kept[0]]))
    assert actual[0, -1] == -torch.inf
    torch.testing.assert_close(
        actual[1], torch.log_softmax(logits[1], dim=-1)[token_ids[1].long()]
    )

    # Temperature divides like the trainer's compute_logprobs; greedy rows stay unchanged.
    logits = torch.randn(3, 5)
    temperature = torch.tensor([0.0, 0.8, 0.7])  # per request
    expanded_idx_mapping = torch.tensor([1, 0, 2])  # row -> request
    scaled = logits.clone()
    modules[f"{sampler_package}.states"].apply_temperature(
        scaled, expanded_idx_mapping, temperature
    )
    row_temperature = torch.tensor([0.8, 1.0, 0.7])
    assert torch.equal(scaled, logits / row_temperature.unsqueeze(-1).expand_as(logits))


def test_vllm_sampler_patch_covers_every_vllm_caller(monkeypatch):
    """No loaded vLLM module still holds the Triton kernels the patch replaces.

    The patch rebinds a fixed list of names; this fails when a vLLM upgrade imports
    one of the kernels by name in another module.
    """
    pytest.importorskip("vllm")
    import vllm.v1.worker.gpu.model_runner  # noqa: F401  (loads the V2 sampler)
    import vllm.v1.worker.gpu.sample.gumbel as vllm_gumbel
    import vllm.v1.worker.gpu.sample.logprob as vllm_logprob

    originals = {
        "compute_token_logprobs": vllm_logprob.compute_token_logprobs,
        "apply_temperature": vllm_gumbel.apply_temperature,
    }
    vllm_modules = [
        module
        for module_name, module in list(sys.modules.items())
        if module_name.startswith("vllm")
    ]
    # Restore vLLM's functions after the test.
    for module in vllm_modules:
        for name, original in originals.items():
            if vars(module).get(name) is original:
                monkeypatch.setattr(module, name, original)

    _load_batch_invariance().force_trainer_logprobs_for_batch_invariance()

    unpatched = [
        f"{module.__name__}.{name}"
        for module in vllm_modules
        for name, original in originals.items()
        if vars(module).get(name) is original
    ]
    assert unpatched == []


@pytest.fixture
def batch_invariant_calls():
    """Apply the forward-only dispatch rule on CPU and log each batch-invariant GEMM.

    batch_invariant_ops' Triton kernels need a GPU, so a counter around the native
    kernel stands in for them.
    """
    calls = []
    upstream_lib, forward_only_lib = (
        torch.library.Library("aten", "IMPL") for _ in range(2)
    )
    for op in ("aten::mm", "aten::addmm"):
        native_kernel = torch.library.get_kernel(op, "CPU")

        def batch_invariant(keys, *args, op=op, native_kernel=native_kernel, **kwargs):
            calls.append(op)
            return native_kernel.call_boxed(keys, *args, **kwargs)

        upstream_lib.impl(
            op, batch_invariant, "CPU", allow_override=True, with_keyset=True
        )
        forward_only_lib.impl(
            op,
            _native_in_backward(native_kernel, torch.library.get_kernel(op, "CPU")),
            "CPU",
            allow_override=True,
            with_keyset=True,
        )
    yield calls
    forward_only_lib._destroy()
    upstream_lib._destroy()


@pytest.mark.parametrize("replay", ["none", "torch_remat", "torch_checkpoint"])
def test_forward_only_replayed_forward_stays_batch_invariant(
    batch_invariant_calls, replay
):
    """Gradients use the native GEMM; every forward, replayed or not, does not.

    Checkpointing replays the forward inside the autograd engine, and ``Linear``'s
    ``autograd.Function`` runs its forward with grad mode off, so a replay looks
    like a gradient computation unless the dispatch rule checks for saved-tensor hooks.
    """
    import torch_remat as remat
    from torch.utils.checkpoint import checkpoint

    from torchtitan.models.common.linear import Linear

    linear = Linear.Config(in_features=4, out_features=3, bias=True).build().bfloat16()
    projection = torch.randn(3, 2, dtype=torch.bfloat16, requires_grad=True)
    input = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)

    # A bias makes Linear's GEMM an addmm. The relu saves the product, so the replay
    # has to run the matmul again.
    def forward(input):
        return torch.matmul(linear(input), projection).relu()

    if replay == "torch_remat":
        output = remat.checkpoint()(forward)(input)
    elif replay == "torch_checkpoint":
        output = checkpoint(forward, input, use_reentrant=False)
    else:
        output = forward(input)

    forward_gemms = ["aten::addmm", "aten::mm"]
    assert batch_invariant_calls == forward_gemms
    output.sum().backward()
    num_forwards = 1 if replay == "none" else 2
    assert batch_invariant_calls == forward_gemms * num_forwards


def test_forward_only_forward_in_backward_stays_batch_invariant(batch_invariant_calls):
    """A backward that reruns a forward under ``enable_grad``, as GDN's does, keeps the
    batch-invariant kernel for it."""
    input, weight = (
        torch.randn(4, 4, dtype=torch.bfloat16, requires_grad=True) for _ in range(2)
    )
    output = input.exp()

    @torch.enable_grad()
    def rerun_forward(grad):
        return grad + input.detach().mm(weight).detach()

    output.register_hook(rerun_forward)
    output.sum().backward()
    assert batch_invariant_calls == ["aten::mm"]


def test_forward_only_keeps_fp32_gradients_batch_invariant(batch_invariant_calls):
    """fp32 GEMMs keep the Triton kernel, whose TF32 the native kernels run without."""
    input, weight = (torch.randn(4, 4, requires_grad=True) for _ in range(2))
    input.mm(weight).sum().backward()
    assert batch_invariant_calls == ["aten::mm"] * 3  # forward, input and weight grad
