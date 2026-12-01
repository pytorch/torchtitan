# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit DP4/CUDA admission probe; never collected as an automatic GPU test.

CPU helper checks use --cpu-self-test. GPU execution requires torchrun with four
local processes and four visible GPUs. This qualifies loss plumbing on a tiny
FP32 model, not production BF16/NVFP4 expert kernels or live RDMA.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import stat
import sys
import tempfile
import traceback
import unittest
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, ClassVar, cast

# Read-only published input assets must not receive sibling bytecode files.
sys.dont_write_bytecode = True


def _startup_output_guard() -> None:
    """Put import-time caches in owned storage before loading Torch/Titan."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=Path)
    args, _ = parser.parse_known_args()
    if args.output_dir is None:
        return  # Normal argparse reports missing arguments/help below.
    root = args.output_dir
    root.mkdir(mode=0o700, exist_ok=True)
    root = root.resolve()
    info = root.stat()
    if info.st_uid != os.getuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ValueError("Output directory must be owned and not shared-writable")
    rank = int(os.environ.get("RANK", "0"))
    directory = root / f"startup-rank-{rank}"
    directory.mkdir(mode=0o700)
    for key, child in (
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
        ("CUDA_CACHE_PATH", "cuda-cache"),
        ("TORCH_COMPILE_DEBUG_DIR", "debug"),
        ("TMPDIR", "tmp"),
    ):
        target = directory / child
        target.mkdir(mode=0o700)
        os.environ[key] = str(target)
    tempfile.tempdir = str(directory / "tmp")
    if "TORCH_TRACE" in os.environ:
        os.environ["TORCH_TRACE"] = str(directory / "trace")
    if "NCCL_DEBUG_FILE" in os.environ:
        os.environ["NCCL_DEBUG_FILE"] = str(directory / "nccl.log")
    (directory / "started.json").write_text(
        json.dumps(
            {"status": "incomplete", "gpu_validation_passed": False, "rank": rank}
        )
    )


if __name__ == "__main__":
    try:
        _startup_output_guard()
    except (OSError, ValueError) as error:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "gpu_validation_passed": False,
                    "error": str(error),
                }
            )
        )
        sys.exit(1)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor

from torchtitan.components.loss import ChunkedLossWrapper, combine_loss_metrics
from torchtitan.distributed.accelerator_graph import (
    accelerator_graph_manager,
    accelerator_graph_teardown,
    wrap_fwd_bwd_with_accelerator_graph,
)
from torchtitan.distributed.fsdp import disable_fsdp_gradient_division
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.batcher import Batcher, TrainerStepBatch, TrainingMicrobatch
from torchtitan.rl.trainer.losses import DAPOLoss
from torchtitan.rl.trainer.losses.policy_gradient import (
    PolicyGradientLoss,
    ScoredTokens,
)
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleGroup,
)

BASELINE_COMMIT = "f89543252bf40734aba56de4bd523853e584d42f"
BASELINE_POLICY_SHA256 = (
    "e260df4cfb1eb49c1932378a70595a8943cad9824d0a5d7d3bd33adb549bc500"
)
DAPO_SHA256 = "bdf21a8c4dcc4481748a310cb803d7dd6fd1081272017a97f54f4a4825804736"
CONSUMER_SHA256 = "597600a38251cb191b4467024815abb6fad704ef84b62fa43b559d31ce234ec2"
WORLD_SIZE = 4
MICROBATCHES = 2
TOKENS = 128
CHUNKS = 8
VOCAB = 32
HIDDEN = 16
SCOPE = {
    "dp_shard": 4,
    "dp_replicate": 1,
    "tp": 1,
    "cp": 1,
    "pp": 1,
    "ep": 1,
    "chunks": 8,
    "microbatches": 2,
    "tokens_per_microbatch_per_rank": 128,
    "model": "tiny_fp32_decoder",
    "scored_logits": ["float32", "bfloat16"],
}


@dataclass
class Case:
    name: str
    batch: TrainerStepBatch
    sources: list[list[TrainingSample]]  # [microbatch][DP rank], one sample per slot
    eligible: int
    valid_tokens: int
    rows: list[list[TrainingMicrobatch]]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_asset(path: Path, expected: str, name: str):
    if _digest(path) != expected:
        raise ValueError(f"Unexpected SHA256 for {name}")
    if name in sys.modules:
        raise ValueError(f"Asset module already loaded: {name}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load asset {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_losses(baseline: Path, consumer: Path) -> dict[str, tuple[Any, Any]]:
    # The pinned scorer/normalizer is real source, not an extracted test or stub.
    before = _load_asset(baseline, BASELINE_POLICY_SHA256, "_admission_f895_policy")
    external = _load_asset(consumer, CONSUMER_SHA256, "_admission_proximal_consumer")
    expected_policy = (
        Path(__file__).resolve().parents[4]
        / "torchtitan/rl/trainer/losses/policy_gradient.py"
    )
    if Path(inspect.getfile(PolicyGradientLoss)).resolve() != expected_policy:
        raise ValueError(
            "Use PYTHONPATH from the same published source tree as this fixture"
        )
    dapo_path = Path(inspect.getfile(DAPOLoss))
    if _digest(dapo_path) != DAPO_SHA256:
        raise ValueError(
            "DAPO changed: the pre-change surrogate control is no longer valid"
        )
    consumer_class = external.SingleUpdateProximalLoss
    if not issubclass(consumer_class, PolicyGradientLoss):
        raise ValueError("Consumer must inherit the current policy loss contract")
    # Subclassing preserves the consumer's super() calls and proximal formula.
    before_dapo = type(
        "BeforeDAPO", (DAPOLoss,), {"__call__": before.PolicyGradientLoss.__call__}
    )
    before_consumer = type(
        "BeforeProximal",
        (consumer_class,),
        {"__call__": before.PolicyGradientLoss.__call__},
    )
    return {
        "dapo": (before_dapo, DAPOLoss),
        "proximal": (before_consumer, consumer_class),
    }


def _valid(sample: TrainingSample) -> np.ndarray:
    return sample.loss_mask[1:] & np.isfinite(sample.logprobs[1:])


def _new_batcher() -> Batcher:
    return Batcher.Config(loss_reduction="sample_mean", max_num_documents=1).build(
        num_tokens_per_microbatch_per_dp_rank=TOKENS,
        max_context_length=TOKENS,
        num_prompts_per_train_step=1,
        dp_degree=WORLD_SIZE,
        num_pp_microbatches=MICROBATCHES,
        pad_id=0,
        temperature=0.7,
    )


def _samples() -> list[TrainingSample]:
    samples = []
    for index, length in enumerate((9, 17, 31, 48, 65, 79, 100, 127)):
        mask = np.ones(length + 1, dtype=bool)
        mask[:3] = False
        references = np.zeros(length + 1, dtype=np.float32)
        references[4] = np.nan
        references[5] = -np.inf
        references[6] = np.inf
        samples.append(
            TrainingSample(
                min_policy_version=0,
                max_policy_version=0,
                rollout_id=RolloutTurnID(group_id=0, rollout_id=index, turn_id=0),
                token_ids=(np.arange(length + 1, dtype=np.int64) + 3 * index) % VOCAB,
                loss_mask=mask,
                logprobs=references,
                advantage=np.where(mask, np.float32(index / 2), np.float32(0)),
            )
        )
    return samples


def _case(name: str, samples: list[TrainingSample]) -> Case:
    batcher = _new_batcher()
    # Explicit TrainingSample identity, not advantages/mask-run boundary inference.
    assignment = batcher._assign_training_samples_to_microbatches(
        samples, num_pp_microbatches=MICROBATCHES
    )
    if len(assignment) != MICROBATCHES or any(
        len(slot) != 1 for row in assignment for slot in row
    ):
        raise ValueError(
            "Admission fixture requires one whole sample per DP/microbatch slot"
        )
    batch, _ = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(
            group_id=0, training_samples=samples, metrics=[]
        )
    )
    if batch is None or len(batch.microbatch_groups) != 1:
        raise ValueError("Unexpected admission packing geometry")
    if any(
        not isinstance(mb, TrainingMicrobatch)
        for row in batch.microbatch_groups[0]
        for mb in row
    ):
        raise ValueError("Admission does not use RDMA")
    eligible = sum(bool(_valid(sample).any()) for sample in samples)
    valid_tokens = sum(int(_valid(sample).sum()) for sample in samples)
    return Case(
        name,
        batch,
        [[slot[0] for slot in row] for row in assignment],
        eligible,
        valid_tokens,
        [
            [cast(TrainingMicrobatch, mb) for mb in row]
            for row in batch.microbatch_groups[0]
        ],
    )


def build_cases() -> list[Case]:
    base = _case("all", _samples())
    rank0_ids = {row[0].rollout_id.rollout_id for row in base.sources}
    cases = [base]
    for name in ("rank0_only", "thin", "missing_refs", "zero", "restore"):
        samples = _samples()
        for sample in samples:
            index = sample.rollout_id.rollout_id
            if name == "rank0_only" and index not in rank0_ids or name == "zero":
                sample.loss_mask[:] = False
            if name == "thin":
                sample.loss_mask[::2] = False
            if name == "missing_refs" and index not in (0, 3, 6):
                sample.logprobs[sample.loss_mask] = np.nan
        cases.append(_case(name, samples))
    return cases


class AdmissionHead(torch.nn.Linear):
    def __init__(self, score_dtype: torch.dtype, device: torch.device):
        super().__init__(HIDDEN, VOCAB, device=device)
        self.score_dtype = score_dtype

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight, self.bias).to(self.score_dtype)


class TinyDecoder(torch.nn.Module):
    def __init__(self, score_dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.embedding = torch.nn.Embedding(VOCAB, HIDDEN, device=device)
        self.projection = torch.nn.Linear(HIDDEN, HIDDEN, device=device)
        self.norm = torch.nn.LayerNorm(HIDDEN, device=device)
        self.lm_head = AdmissionHead(score_dtype, device)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.projection(self.embedding(tokens)))


def _scores(
    model: TinyDecoder,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    hidden = model(tokens)
    result = []
    for h, label, temp in zip(
        hidden.chunk(CHUNKS),
        labels.chunk(CHUNKS),
        temperature.chunk(CHUNKS),
        strict=True,
    ):
        logits = model.lm_head(h) / temp.unsqueeze(-1)
        result.append(-F.cross_entropy(logits.float(), label, reduction="none"))
    return torch.cat(result)


def _raw_input(sample: TrainingSample, device: torch.device) -> dict[str, Any]:
    """Independent shifted/padded numerator metadata from one whole raw sample."""
    length = len(sample.token_ids) - 1
    if not 0 < length <= TOKENS:
        raise AssertionError("Raw admission sample has unsupported length")
    fields = {}
    for key, values, dtype in (
        ("input", sample.token_ids[:-1], torch.int64),
        ("labels", sample.token_ids[1:], torch.int64),
        ("loss_mask", sample.loss_mask[1:], torch.bool),
        ("advantages", sample.advantage[1:], torch.float32),
        ("generator_logprobs", sample.logprobs[1:], torch.float32),
    ):
        value = torch.zeros(TOKENS, dtype=dtype, device=device)
        value[:length] = torch.tensor(values, dtype=dtype, device=device)
        fields[key] = value
    fields["positions"] = torch.cat(
        (
            torch.arange(length, device=device),
            torch.arange(TOKENS - length, device=device),
        )
    )
    fields["padding_mask"] = torch.arange(TOKENS, device=device) >= length
    fields["temperature"] = torch.full((TOKENS,), 0.7, device=device)
    raw_valid = _valid(sample)
    raw_weights = raw_valid.astype(np.float32) / max(int(raw_valid.sum()), 1)
    fields["loss_weights"] = torch.zeros(TOKENS, device=device)
    fields["loss_weights"][:length] = torch.tensor(raw_weights, device=device)
    return fields


def _assert_references(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Preserve missing references and signed infinities, not just finite counts."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            "Packed generator reference shape/dtype differs from raw sample"
        )
    for predicate in (torch.isnan, torch.isposinf, torch.isneginf):
        if not torch.equal(predicate(actual), predicate(expected)):
            raise AssertionError(
                "Packed nonfinite generator references differ from raw sample"
            )
    finite = torch.isfinite(expected)
    _bitwise(actual[finite], expected[finite], "raw generator references")


def _validate_payload(
    case: Case, rank: int, moved: list[dict[str, Any]], device: torch.device
) -> None:
    """Check every microbatch before score-based reference substitution."""
    samples = [sample for row in case.sources for sample in row]
    eligible = sum(bool(_valid(sample).any()) for sample in samples)
    valid_tokens = sum(int(_valid(sample).sum()) for sample in samples)
    if (case.eligible, case.valid_tokens) != (eligible, valid_tokens):
        raise AssertionError("Case denominators differ from raw samples")
    _bitwise(
        case.batch.global_loss_token_counts.to(device),
        torch.tensor([valid_tokens], dtype=torch.int64, device=device),
        "raw global token count",
    )
    if len(moved) != MICROBATCHES:
        raise AssertionError("Missing packed microbatch")
    for mb, item in enumerate(moved):
        expected = _raw_input(case.sources[mb][rank], device)
        if set(item) != {"input", "labels", "positions", "padding_mask", "loss_kwargs"}:
            raise AssertionError("Unexpected packed model field set")
        kwargs = item["loss_kwargs"]
        for value in (
            *[item[key] for key in ("input", "labels", "positions", "padding_mask")],
            *kwargs.values(),
        ):
            if not isinstance(value, torch.Tensor) or value.device != device:
                raise AssertionError(
                    "Packed replay input is not on the requested device"
                )
        if set(kwargs) != {
            "generator_logprobs",
            "temperature",
            "advantages",
            "loss_mask",
            "loss_weights",
            "global_loss_sample_count",
        }:
            raise AssertionError("Unexpected packed loss field set")
        for key in ("input", "labels", "positions", "padding_mask"):
            _bitwise(item[key], expected[key], f"raw microbatch {mb}/{key}")
        for key in ("temperature", "advantages", "loss_mask", "loss_weights"):
            _bitwise(kwargs[key], expected[key], f"raw microbatch {mb}/{key}")
        _assert_references(kwargs["generator_logprobs"], expected["generator_logprobs"])
        # Both microbatch scalars must be checked before selecting kwargs[0].
        _bitwise(
            kwargs["global_loss_sample_count"],
            torch.tensor(eligible, dtype=torch.int64, device=device),
            f"raw microbatch {mb}/global sample count",
        )


def payload(
    case: Case, rank: int, reference: TinyDecoder, family: str, device: torch.device
) -> tuple[torch.Tensor, ...]:
    # Intentionally exercises the production CPU-batcher -> device input boundary.
    moved = [row[rank].to_input_dict(device) for row in case.rows]
    _validate_payload(case, rank, moved, device)
    tokens = torch.stack([item["input"] for item in moved])
    labels = torch.stack([item["labels"] for item in moved])
    kwargs = [item["loss_kwargs"] for item in moved]
    temperature = torch.stack([item["temperature"] for item in kwargs])
    references = torch.stack([item["generator_logprobs"] for item in kwargs])
    with torch.no_grad():
        scores = torch.stack(
            [
                _scores(reference, t, l, temp)
                for t, l, temp in zip(tokens, labels, temperature, strict=True)
            ]
        )
        # Proximal consumer must retain ratio=1 despite genuine rollout disagreement.
        scores = scores - (1.5 if family == "proximal" else 0.0)
        references = torch.where(torch.isfinite(references), scores, references)
    return (
        tokens,
        labels,
        references,
        temperature,
        torch.stack([item["advantages"] for item in kwargs]),
        torch.stack([item["loss_mask"] for item in kwargs]),
        case.batch.global_loss_token_counts.to(device),
        torch.stack([item["loss_weights"] for item in kwargs]),
        kwargs[0]["global_loss_sample_count"],
    )


def _step(
    model: TinyDecoder,
    loss: ChunkedLossWrapper,
    sample_mean: bool,
    data: tuple[torch.Tensor, ...],
    fsdp: bool,
):
    (
        tokens,
        labels,
        references,
        temperature,
        advantages,
        mask,
        token_count,
        weights,
        sample_count,
    ) = data
    losses, metrics = [], []
    for index in range(MICROBATCHES):
        if fsdp:
            final = index == MICROBATCHES - 1
            sharded = cast(FSDPModule, model)
            sharded.set_requires_gradient_sync(final)
            sharded.set_reshard_after_backward(final)
            sharded.set_is_last_backward(final)
        kwargs = dict(
            generator_logprobs=references[index],
            temperature=temperature[index],
            advantages=advantages[index],
            loss_mask=mask[index],
        )
        if sample_mean:
            kwargs.update(
                loss_weights=weights[index], global_loss_sample_count=sample_count
            )
        value, diagnostic = loss(
            model(tokens[index]), labels[index], token_count, **kwargs
        )
        value.backward()
        losses.append(value.detach())
        metrics.append(diagnostic)
    return torch.stack(losses), combine_loss_metrics(metrics)


def _surrogate(
    logprobs: torch.Tensor,
    references: torch.Tensor,
    advantage: torch.Tensor,
    valid: torch.Tensor,
    family: str,
) -> torch.Tensor:
    if family == "proximal":
        scored = torch.where(valid, logprobs, 0)
        ratio = (scored - scored.detach()).exp()
    else:
        ratio = torch.where(valid, logprobs - references, 0).clamp(-10, 10).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)


def oracle(model: TinyDecoder, case: Case, family: str):
    model.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    total = torch.zeros((), device=device)
    samples = [sample for row in case.sources for sample in row]
    eligible = sum(bool(_valid(sample).any()) for sample in samples)
    for row in case.sources:
        for sample in row:
            # No packed payload participates in the numerator or denominator.
            raw = _raw_input(sample, device)
            logprobs = _scores(model, raw["input"], raw["labels"], raw["temperature"])
            references = torch.where(
                torch.isfinite(raw["generator_logprobs"]),
                logprobs.detach() - (1.5 if family == "proximal" else 0.0),
                raw["generator_logprobs"],
            )
            valid = raw["loss_mask"] & torch.isfinite(references)
            token_loss = _surrogate(
                logprobs, references, raw["advantages"], valid, family
            )
            value = (
                torch.where(valid, token_loss, 0).sum()
                / max(int(_valid(sample).sum()), 1)
                / max(eligible, 1)
            )
            value.backward()
            total = total + value.detach()
    return total, _gradients(model, False)


def _gradients(model: TinyDecoder, fsdp: bool) -> dict[str, torch.Tensor]:
    result = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            raise AssertionError(f"Missing gradient: {name}")
        if fsdp:
            if not isinstance(param.grad, DTensor):
                raise AssertionError(f"Gradient is not physically FSDP-sharded: {name}")
            gradient = param.grad.full_tensor()
        else:
            gradient = param.grad
        result[name] = gradient.detach().clone().float()
    return result


def _norm(gradients: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.linalg.vector_norm(
        torch.cat([value.reshape(-1) for value in gradients.values()])
    )


def _bitwise(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    if (
        actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or not torch.equal(
            actual.contiguous().reshape(-1).view(torch.uint8),
            expected.contiguous().reshape(-1).view(torch.uint8),
        )
    ):
        raise AssertionError(f"Token-default bitwise mismatch: {label}")


def _compare(
    actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype, label: str
) -> dict[str, float]:
    rtol, atol = (3e-4, 3e-6) if dtype == torch.float32 else (1e-2, 2e-5)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, msg=label)
    difference = (actual - expected).abs()
    return {"max_abs": float(difference.max().item()), "rtol": rtol, "atol": atol}


def _sample_metrics(
    sample: dict[str, torch.Tensor],
    token: dict[str, torch.Tensor],
    expected_loss: torch.Tensor,
    dtype: torch.dtype,
) -> list[dict[str, float]]:
    """Only loss/mean changes reduction; every diagnostic retains token means."""
    if set(sample) != set(token) or "loss/mean" not in sample:
        raise AssertionError("Sample/token metric key sets differ")
    errors = [_compare(sample["loss/mean"], expected_loss, dtype, "sample loss/mean")]
    for key in sorted(set(sample) - {"loss/mean"}):
        actual, expected = sample[key], token[key]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError(f"Diagnostic shape/dtype changed: {key}")
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            raise AssertionError(f"Nonfinite diagnostic: {key}")
        # Diagnostics are FP32 for both score dtypes. Allow only documented
        # chunk/compile reduction roundoff, not a changed sample denominator.
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6, msg=key)
        errors.append(
            {
                "max_abs": float((actual - expected).abs().max().item()),
                "rtol": 3e-5,
                "atol": 3e-6,
            }
        )
    return errors


def _wrapper(model: TinyDecoder, inner: Any) -> ChunkedLossWrapper:
    wrapper = ChunkedLossWrapper.Config(num_chunks=CHUNKS).build()
    wrapper.loss_fn = inner
    wrapper.set_lm_head(model.lm_head)
    return wrapper


class CountingCompile(LocalCompileConfig):
    counters: ClassVar[dict[str, Any]] = {}

    @staticmethod
    def _compile(reference, **kwargs):
        # Testing helper delegates to the real Inductor backend, not eager/fake execution.
        from torch._dynamo.testing import CompileCounterWithBackend

        key = f"{reference.__module__}.{reference.__qualname__}"
        counter = CompileCounterWithBackend("inductor")
        CountingCompile.counters[key] = counter
        return torch.compile(reference, backend=counter, **kwargs)

    @staticmethod
    def counts() -> dict[str, int]:
        return {
            name: int(counter.frame_count)
            for name, counter in CountingCompile.counters.items()
        }


def _fsdp_model(reference: TinyDecoder, mesh) -> TinyDecoder:
    model = copy.deepcopy(reference)
    fully_shard(model.projection, mesh=mesh)
    fully_shard(model.norm, mesh=mesh)
    fully_shard(model.lm_head, mesh=mesh, reshard_after_forward=False)
    fully_shard(model, mesh=mesh)
    # Production Titan normalization is a global SUM, not FSDP's default average.
    disable_fsdp_gradient_division(model)
    return model


def _global_snapshot(model: TinyDecoder, output) -> dict[str, Any]:
    losses, metrics = output
    local_loss = losses.sum().detach().clone()
    global_loss = local_loss.clone()
    dist.all_reduce(global_loss)
    reduced = {}
    for key in sorted(metrics):
        value = metrics[key].detach().clone()
        dist.all_reduce(
            value, op=dist.ReduceOp.MAX if key.endswith("/max") else dist.ReduceOp.SUM
        )
        reduced[key] = value
    gradients = _gradients(model, True)
    return {
        "loss": global_loss,
        "local_loss": local_loss,
        "metrics": reduced,
        "gradients": gradients,
        "norm": _norm(gradients),
    }


def _capture_record(name: str):
    found = [
        wrapper
        for wrapper in accelerator_graph_manager._wrappers
        if wrapper.name == name
    ]
    if len(found) != 1 or not isinstance(found[0]._graph, torch.cuda.CUDAGraph):
        raise AssertionError(f"Physical CUDA graph missing: {name}")
    wrapper = found[0]
    if wrapper._args is None:
        raise AssertionError("Captured inputs are absent")
    weights, count = wrapper._args[7:9]
    if weights.device.type != "cuda" or weights.shape != (MICROBATCHES, TOKENS):
        raise AssertionError("Weights are not a CUDA replay input")
    if count.device.type != "cuda" or count.ndim != 0 or count.dtype != torch.int64:
        raise AssertionError("Sample count is not a scalar CUDA replay input")
    return wrapper, (weights.data_ptr(), count.data_ptr())


def _exercise_mode(reference, inner, sample_mean, cases, inputs, rank, mesh, name):
    model = _fsdp_model(reference, mesh)
    loss = _wrapper(model, inner)
    calls = 0

    def body(*data):
        nonlocal calls
        calls += 1
        return _step(model, loss, sample_mean, data, True)

    before = CountingCompile.counts()
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        body(*inputs[0][rank])
    compiled = CountingCompile.counts()
    if sum(compiled.values()) <= sum(before.values()):
        raise AssertionError(f"No real local loss compilation observed: {name}")
    # Exercise changing values through the compiled front end before physical capture.
    for data in inputs:
        model.zero_grad(set_to_none=True)
        body(*data[rank])
    if CountingCompile.counts() != compiled:
        raise AssertionError(f"Count/weight changes caused host recompilation: {name}")
    run = wrap_fwd_bwd_with_accelerator_graph(
        body, parameters=model.parameters(), num_warmup_iterations=2, name=name
    )
    capture_inputs = tuple(value.clone() for value in inputs[0][rank])
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        run(*capture_inputs)
    record, addresses = _capture_record(name)
    captured_calls, captured_graph = calls, record._graph
    captured_compiles = CountingCompile.counts()
    outputs = []
    for case, data in zip(cases, inputs, strict=True):
        model.zero_grad(set_to_none=True)
        output = run(*data[rank])
        snapshot = _global_snapshot(model, output)
        if calls != captured_calls or record._graph is not captured_graph:
            raise AssertionError(f"A replay re-entered Python or recaptured: {name}")
        if CountingCompile.counts() != captured_compiles:
            raise AssertionError(f"A replay recompiled: {name}")
        _, current_addresses = _capture_record(name)
        if current_addresses != addresses:
            raise AssertionError("Replay input storage changed")
        outputs.append(snapshot)
    return outputs, {
        "name": name,
        "physical_cuda_graph": True,
        "compile_frames": captured_compiles,
        "python_calls_frozen": True,
    }


def _check_family(reference, family, classes, cases, inputs, rank, mesh, dtype):
    before_class, current_class = classes
    modes = (
        ("before_token", before_class, False),
        ("current_token", current_class, False),
        ("sample_mean", current_class, True),
    )
    results, captures = {}, []
    for mode, cls, weighted in modes:
        inner = cls(cls.Config(global_vocab_size=VOCAB))
        name = f"{family}/{dtype}/{mode}"
        results[mode], capture = _exercise_mode(
            reference, inner, weighted, cases, inputs, rank, mesh, name
        )
        captures.append(capture)
    errors = []
    for index, case in enumerate(cases):
        old, token, sample = [results[mode][index] for mode, _, _ in modes]
        for key in ("loss", "norm"):
            _bitwise(token[key], old[key], f"{family}/{case.name}/{key}")
        if set(token["metrics"]) != set(old["metrics"]) or set(
            token["gradients"]
        ) != set(old["gradients"]):
            raise AssertionError("Token-default metric/gradient key sets changed")
        for key in token["metrics"]:
            _bitwise(token["metrics"][key], old["metrics"][key], key)
        for key in token["gradients"]:
            _bitwise(token["gradients"][key], old["gradients"][key], key)
        expected, gradients = oracle(reference, case, family)
        errors.extend(
            _sample_metrics(sample["metrics"], token["metrics"], expected, dtype)
        )
        errors.append(
            _compare(sample["loss"], expected, dtype, f"{family}/{case.name}/loss")
        )
        for key in gradients:
            errors.append(
                _compare(sample["gradients"][key], gradients[key], dtype, key)
            )
        errors.append(_compare(sample["norm"], _norm(gradients), dtype, "gradnorm"))
        if family == "proximal":
            wanted = 1.0 if case.valid_tokens else 0.0
            torch.testing.assert_close(
                sample["metrics"]["loss/proximal_ratio_mean"],
                torch.tensor(wanted, device=expected.device),
                rtol=2e-6,
                atol=2e-6,
            )
            if sample["metrics"]["loss/proximal_ratio_clipped_frac"].item() != 0:
                raise AssertionError("Proximal ratio left one")
            torch.testing.assert_close(
                sample["metrics"]["loss/rollout_ratio_outside_bounds_frac"],
                torch.tensor(wanted, device=expected.device),
                rtol=2e-6,
                atol=2e-6,
            )
    if torch.allclose(
        results["sample_mean"][0]["loss"], results["current_token"][0]["loss"]
    ):
        raise AssertionError(
            "Unequal response lengths did not discriminate the reduction"
        )
    if all(
        torch.equal(
            results["sample_mean"][0]["gradients"][key],
            results["current_token"][0]["gradients"][key],
        )
        for key in results["sample_mean"][0]["gradients"]
    ):
        raise AssertionError("Weights did not affect gradients")
    if rank == 0:
        base, only = (
            results["sample_mean"][0]["local_loss"],
            results["sample_mean"][1]["local_loss"],
        )
        _compare(
            only,
            base * (cases[0].eligible / cases[1].eligible),
            dtype,
            "rank0 unchanged numerator / changed global count",
        )
    return {
        "family": family,
        "score_dtype": str(dtype),
        "captures": captures,
        "max_error": max(item["max_abs"] for item in errors),
    }


def _aggregate(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if len(reports) != WORLD_SIZE or {item["rank"] for item in reports} != set(
        range(WORLD_SIZE)
    ):
        raise AssertionError("Incomplete rank verdicts")
    if any(item["status"] != "passed" or item["scope"] != SCOPE for item in reports):
        raise AssertionError("A rank failed or used different geometry")
    for item in reports:
        checks = item.get("checks", [])
        if len(checks) != 4 or any(
            len(check.get("captures", [])) != 3
            or any(
                not record.get("physical_cuda_graph")
                or not record.get("python_calls_frozen")
                for record in check["captures"]
            )
            for check in checks
        ):
            raise AssertionError("A rank lacks complete physical-graph evidence")
    for key in (
        "fixture_sha256",
        "current_policy_sha256",
        "baseline_policy_sha256",
        "consumer_sha256",
    ):
        values = {item.get(key) for item in reports}
        if len(values) != 1 or None in values:
            raise AssertionError(
                f"Rank source mismatch or missing source evidence: {key}"
            )
    return {
        "status": "passed",
        "gpu_validation_passed": True,
        "production_model_admitted": False,
        "nvfp4_kernels_qualified": False,
        "live_rdma_qualified": False,
        "scope": SCOPE,
        "ranks": reports,
    }


def run_gpu(losses, rank: int, timeout: int) -> dict[str, Any]:
    if (
        int(os.environ.get("WORLD_SIZE", "0")) != WORLD_SIZE
        or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != WORLD_SIZE
    ):
        raise ValueError("Requires torchrun with four ranks on one host")
    if torch.version.hip is not None or torch.cuda.device_count() != WORLD_SIZE:
        raise ValueError("Requires exactly four visible NVIDIA CUDA GPUs")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError(
            "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization"
        )
    if os.environ.get("TORCHINDUCTOR_COMPILE_THREADS") != "1":
        raise ValueError(
            "Set TORCHINDUCTOR_COMPILE_THREADS=1 to bound compiler concurrency"
        )
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("BF16-scored controls require BF16 support")
    torch.cuda.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group(
        "nccl", timeout=timedelta(seconds=timeout), device_id=device
    )
    mesh = init_device_mesh("cuda", (WORLD_SIZE,), mesh_dim_names=("dp_shard",))
    CountingCompile(regions=["loss"]).apply()
    cases = build_cases()
    checks = []
    for dtype in (torch.float32, torch.bfloat16):
        torch.cuda.manual_seed(42)
        reference = TinyDecoder(dtype, device)
        for family, classes in losses.items():
            inputs = [
                [
                    payload(case, other, reference, family, device)
                    for other in range(WORLD_SIZE)
                ]
                for case in cases
            ]
            checks.append(
                _check_family(
                    reference, family, classes, cases, inputs, rank, mesh, dtype
                )
            )
    torch.cuda.synchronize()
    return {
        "rank": rank,
        "status": "passed",
        "scope": SCOPE,
        "checks": checks,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch_version": torch.__version__,
        "fixture_sha256": _digest(Path(__file__)),
        "current_policy_sha256": _digest(Path(inspect.getfile(PolicyGradientLoss))),
        "baseline_policy_sha256": BASELINE_POLICY_SHA256,
        "consumer_sha256": CONSUMER_SHA256,
    }


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
    temporary.replace(path)


def prepare_output(path: Path, rank: int) -> Path:
    path.mkdir(mode=0o700, exist_ok=True)
    root = path.resolve()
    info = root.stat()
    if info.st_uid != os.getuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ValueError(
            "Output directory must be owned by this user and not shared-writable"
        )
    directory = root / f"rank-{rank}"
    directory.mkdir(mode=0o700)  # No reuse/overwrite of an earlier rank's evidence.
    for key, child in (
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
        ("CUDA_CACHE_PATH", "cuda-cache"),
        ("TORCH_COMPILE_DEBUG_DIR", "debug"),
        ("TMPDIR", "tmp"),
    ):
        target = directory / child
        target.mkdir(mode=0o700)
        os.environ[key] = str(target)
    tempfile.tempdir = str(directory / "tmp")
    if "TORCH_TRACE" in os.environ:
        os.environ["TORCH_TRACE"] = str(directory / "trace")
    return directory


def _cpu_checks(losses) -> dict[str, Any]:
    class Helpers(unittest.TestCase):
        def test_raw_counts_and_rank0_constant_numerator(self):
            cases = build_cases()
            self.assertEqual([case.eligible for case in cases], [8, 2, 8, 3, 0, 8])
            for case in cases:
                self.assertEqual(
                    int(case.batch.global_loss_token_counts[0]), case.valid_tokens
                )
                for row in case.rows:
                    for mb in row:
                        self.assertEqual(
                            int(mb.loss_kwargs["global_loss_sample_count"]),
                            case.eligible,
                        )
            for before, after in zip(
                cases[0].rows,
                cases[1].rows,
                strict=True,
            ):
                _bitwise(
                    before[0].loss_kwargs["loss_weights"],
                    after[0].loss_kwargs["loss_weights"],
                    "rank0 weights",
                )
                _bitwise(before[0].loss_mask, after[0].loss_mask, "rank0 mask")

        def test_eager_cpu_oracle_and_token_baseline(self):
            for dtype in (torch.float32, torch.bfloat16):
                torch.random.default_generator.manual_seed(42)
                reference = TinyDecoder(dtype, torch.device("cpu"))
                for family, (before_cls, current_cls) in losses.items():
                    for case in build_cases():
                        data = [
                            payload(case, rank, reference, family, torch.device("cpu"))
                            for rank in range(WORLD_SIZE)
                        ]
                        snapshots = []
                        for cls, weighted in (
                            (before_cls, False),
                            (current_cls, False),
                            (current_cls, True),
                        ):
                            model = copy.deepcopy(reference)
                            model.zero_grad(set_to_none=True)
                            loss = _wrapper(
                                model, cls(cls.Config(global_vocab_size=VOCAB))
                            )
                            steps = [
                                _step(model, loss, weighted, item, False)
                                for item in data
                            ]
                            snapshots.append(
                                (
                                    torch.stack(
                                        [output[0].sum() for output in steps]
                                    ).sum(),
                                    _gradients(model, False),
                                    combine_loss_metrics(output[1] for output in steps),
                                )
                            )
                        _bitwise(snapshots[0][0], snapshots[1][0], "CPU token loss")
                        _bitwise(
                            _norm(snapshots[0][1]),
                            _norm(snapshots[1][1]),
                            "CPU token gradnorm",
                        )
                        self.assertEqual(set(snapshots[0][2]), set(snapshots[1][2]))
                        for key in snapshots[0][2]:
                            _bitwise(snapshots[0][2][key], snapshots[1][2][key], key)
                        for key in snapshots[0][1]:
                            _bitwise(snapshots[0][1][key], snapshots[1][1][key], key)
                        expected, gradients = oracle(reference, case, family)
                        _sample_metrics(
                            snapshots[2][2], snapshots[1][2], expected, dtype
                        )
                        _compare(snapshots[2][0], expected, dtype, "CPU sample mean")
                        for key in gradients:
                            _compare(snapshots[2][1][key], gradients[key], dtype, key)

        def test_payload_rejects_corrupted_raw_fields_and_second_count(self):
            reference = TinyDecoder(torch.float32, torch.device("cpu"))
            for corruption in (
                "input",
                "labels",
                "loss_mask",
                "advantages",
                "finite_reference",
                "nan_reference",
                "positive_infinity",
                "negative_infinity",
                "padding",
                "positions",
                "weights",
                "second_count",
                "token_count",
            ):
                with self.subTest(corruption=corruption):
                    case = build_cases()[0]
                    mb = case.rows[1 if corruption == "second_count" else 0][0]
                    if corruption in ("input", "labels"):
                        getattr(mb, corruption)[0] = (
                            getattr(mb, corruption)[0] + 1
                        ) % VOCAB
                    elif corruption == "loss_mask":
                        mb.loss_mask[0] = ~mb.loss_mask[0]
                    elif corruption == "advantages":
                        mb.advantages[2] += 1
                    elif corruption == "finite_reference":
                        mb.generator_logprobs[0] = -0.5
                    elif corruption == "nan_reference":
                        mb.generator_logprobs[3] = 0
                    elif corruption == "positive_infinity":
                        mb.generator_logprobs[5] = -torch.inf
                    elif corruption == "negative_infinity":
                        mb.generator_logprobs[4] = torch.inf
                    elif corruption == "padding":
                        mb.padding_mask[-1] = ~mb.padding_mask[-1]
                    elif corruption == "positions":
                        mb.positions[0] += 1
                    elif corruption == "weights":
                        mb.loss_kwargs["loss_weights"][2] += 1
                    elif corruption == "second_count":
                        # Separate scalar: the first microbatch stays correct.
                        mb.loss_kwargs["global_loss_sample_count"] = torch.tensor(
                            case.eligible + 1
                        )
                    else:
                        case.batch.global_loss_token_counts.add_(1)
                    with self.assertRaises(AssertionError):
                        payload(case, 0, reference, "dapo", torch.device("cpu"))

        def test_sample_metrics_reject_wrong_denominators_or_key_sets(self):
            reference = TinyDecoder(torch.float32, torch.device("cpu"))
            case = build_cases()[0]
            item = payload(case, 0, reference, "dapo", torch.device("cpu"))
            model = copy.deepcopy(reference)
            loss = _wrapper(model, DAPOLoss(DAPOLoss.Config(global_vocab_size=VOCAB)))
            values, token = _step(model, loss, False, item, False)
            # A local objective is sufficient to discriminate the diagnostic checker.
            expected = values.sum()
            _sample_metrics(token, token, expected, torch.float32)
            for corruption in (
                "denominator",
                "loss_mean",
                "missing_key",
                "extra_key",
                "nonfinite",
            ):
                with self.subTest(corruption=corruption):
                    changed = {key: value.clone() for key, value in token.items()}
                    if corruption == "denominator":
                        changed["trainer/entropy/mean"] *= (
                            case.valid_tokens / case.eligible
                        )
                    elif corruption == "loss_mean":
                        changed["loss/mean"] += 1
                    elif corruption == "missing_key":
                        changed.pop("loss/ratio_mean")
                    elif corruption == "extra_key":
                        changed["unsupported/mean"] = torch.zeros(())
                    else:
                        changed["trainer/entropy/mean"] = torch.tensor(torch.nan)
                    with self.assertRaises(AssertionError):
                        _sample_metrics(changed, token, expected, torch.float32)

        def test_proximal_ratio_value_and_derivative(self):
            _, cls = losses["proximal"]
            loss = cls(cls.Config())
            logprobs = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
            tokens = ScoredTokens(
                trainer_logprobs=logprobs,
                generator_logprobs=logprobs.detach() - 1.5,
                ratio=torch.full_like(logprobs, 4.0),
                advantages=torch.ones_like(logprobs),
            )
            ratio = loss._proximal_tokens(tokens).ratio
            _bitwise(ratio, torch.ones_like(ratio), "proximal ratio")
            _bitwise(
                torch.autograd.grad(ratio.sum(), logprobs)[0],
                torch.ones_like(logprobs),
                "proximal derivative",
            )

        def test_verdict_aggregation_is_fail_closed(self):
            with self.assertRaises(AssertionError):
                _aggregate([])
            reports = [
                {"rank": rank, "status": "passed", "scope": SCOPE}
                for rank in range(WORLD_SIZE)
            ]
            reports[2]["status"] = "failed"
            with self.assertRaises(AssertionError):
                _aggregate(reports)

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Helpers)
    )
    if not result.wasSuccessful() or result.skipped:
        raise AssertionError("CPU helper checks failed or skipped")
    return {
        "status": "cpu_helpers_passed",
        "gpu_validation_passed": False,
        "gpu_executed": False,
        "tests": result.testsRun,
        "skips": len(result.skipped),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baseline-policy-file", required=True, type=Path)
    parser.add_argument("--consumer-file", required=True, type=Path)
    parser.add_argument("--cpu-self-test", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=180)
    args = parser.parse_args(argv)
    rank = int(os.environ.get("RANK", "0"))
    directory = None
    report = None
    created_result = False
    result: dict[str, Any] = {
        "status": "incomplete",
        "gpu_validation_passed": False,
        "scope": SCOPE,
    }
    try:
        if rank == 0 and (args.output_dir / "result.json").exists():
            raise ValueError("Use a fresh output directory for each invocation")
        directory = prepare_output(args.output_dir, rank)
        root = directory.parent
        if rank == 0:
            _write_json(root / "result.json", result)
            created_result = True
        losses = load_losses(args.baseline_policy_file, args.consumer_file)
        if args.cpu_self_test:
            result = _cpu_checks(losses)
        else:
            report = run_gpu(losses, rank, args.timeout_seconds)
            _write_json(directory / "verdict.json", report)
            reports: list[Any] = [None] * WORLD_SIZE
            dist.all_gather_object(reports, report)
            result = _aggregate(reports)
        result.update(
            baseline_commit=BASELINE_COMMIT,
            baseline_policy_sha256=BASELINE_POLICY_SHA256,
            consumer_sha256=CONSUMER_SHA256,
            fixture_sha256=_digest(Path(__file__)),
            current_policy_sha256=_digest(Path(inspect.getfile(PolicyGradientLoss))),
        )
        _write_json(
            directory / "verdict.json", result if args.cpu_self_test else report
        )
        if rank == 0:
            _write_json(root / "result.json", result)
            print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as error:
        result.update(
            status="failed",
            rank=rank,
            error_type=type(error).__name__,
            error=str(error),
            gpu_validation_passed=False,
        )
        if directory is not None:
            _write_json(directory / "failure.json", result)
            (directory / "failure.txt").write_text(traceback.format_exc())
            if rank == 0 and created_result:
                _write_json(directory.parent / "result.json", result)
        print(json.dumps(result, sort_keys=True))
        return 1
    finally:
        accelerator_graph_teardown()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
