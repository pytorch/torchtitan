# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Playbook step 4: enumerate parallelism configs, keep the ones that fit,
rank them by predicted step time.

The enumerator covers what TorchTitan runs: FSDP (ZeRO-3) without PP, ZeRO-1
under PP (1F1B or Interleaved 1F1B), CP and TP inside a stage, EP carved from
the stage's GPUs, and one or two sequences per microbatch. A model plugs in
two functions:

- ``fit(config) -> FitResult``: the memory model (steps 1 and 2), which picks
  the config's remat setting or reports that nothing fits;
- ``step(config, fit) -> dict``: the latency model (step 3), with at least
  ``step`` (seconds) and ``split`` (seconds by category).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from torchtitan.experiments.training_playbook.latency.step import StepConfig
from torchtitan.experiments.training_playbook.memory.fit import FitResult

# The search space: power-of-two degrees.
_PP_DEGREES = (1, 2, 4, 8, 16, 32, 64)
_VPP_DEGREES = (1, 2, 4)
_CP_DEGREES = (1, 2, 4, 8)
_TP_DEGREES = (1, 2, 4, 8)
# CP and TP both split each sequence; their product stays small enough for
# both to run over NVLink.
_MAX_CP_TIMES_TP = 8
_SEQUENCES_PER_MICROBATCH = (1, 2)


def _pow2(lo: int, hi: int) -> list[int]:
    out, x = [], lo
    while x <= hi:
        out.append(x)
        x *= 2
    return out


def enumerate_configs(
    *,
    num_gpus: int,
    seq_len: int,
    global_tokens: int,
    num_layers: int,
    num_experts: int,
    nvlink_domain: int,
) -> list[StepConfig]:
    """Every runnable config of the search space (with the default remat;
    the fit picks the real one).

    Constraints: CP x TP <= ``_MAX_CP_TIMES_TP``; EP divides the stage and the
    experts, and is at least the stage's NVLink share (``min(stage,
    domain)``; a smaller EP only adds FSDP traffic over the NICs); a pipeline
    has at least ``pp`` microbatches (a multiple of ``pp`` when interleaved);
    every virtual stage holds at least one layer; the step's sequences split
    evenly over the data-parallel ranks.
    """
    out = []
    sequences = global_tokens // seq_len
    for pp in _PP_DEGREES:
        if num_gpus % pp:
            continue
        stage = num_gpus // pp
        for v in _VPP_DEGREES if pp > 1 else (1,):
            if num_layers < pp * v:
                continue
            for cp in _CP_DEGREES:
                for tp in _TP_DEGREES:
                    if (
                        cp * tp > _MAX_CP_TIMES_TP
                        or stage % (cp * tp)
                        or seq_len % (cp * tp)
                    ):
                        continue
                    for rows in _SEQUENCES_PER_MICROBATCH:
                        dp = stage // (cp * tp)
                        if sequences % (rows * dp):
                            continue
                        m = sequences // (rows * dp)
                        if pp > 1 and (m < pp or (v > 1 and m % pp)):
                            continue
                        for ep in _pow2(min(stage, nvlink_domain), stage):
                            if num_experts % ep or stage % ep:
                                continue
                            out.append(
                                StepConfig(
                                    num_gpus=num_gpus,
                                    seq_len=seq_len,
                                    global_tokens=global_tokens,
                                    pp=pp,
                                    v=v,
                                    cp=cp,
                                    tp=tp,
                                    ep=ep,
                                    rows=rows,
                                )
                            )
    return out


def label(c: StepConfig) -> str:
    """Short name of a config's layout, e.g. "PP 4 v=2, EP 64, TP 2"."""
    if c.pp == 1:
        parts = [f"FSDP {c.stage_gpus // c.tp}"]
    else:
        parts = [f"PP {c.pp}" + (f" v={c.v}" if c.v > 1 else " 1F1B")]
    parts.append(f"EP {c.ep}")
    parts += [f"CP {c.cp}"] if c.cp > 1 else []
    parts += [f"TP {c.tp}"] if c.tp > 1 else []
    parts += [f"{c.rows} seq/mb"] if c.rows > 1 else []
    return ", ".join(parts)


@dataclass(frozen=True)
class Ranked:
    config: StepConfig
    fit: FitResult
    step_s: float
    split: dict


def search(
    configs: Iterable[StepConfig],
    *,
    fit: Callable[[StepConfig], FitResult],
    step: Callable[[StepConfig, FitResult], dict],
) -> list[Ranked]:
    """Fit every config, time the ones that fit, rank by step time."""
    out = []
    for c in configs:
        g = fit(c)
        if g.remat is None:
            continue
        r = step(c, g)
        out.append(Ranked(c, g, r["step"], r["split"]))
    return sorted(out, key=lambda r: r.step_s)


_REMAT_LABELS = {
    "none": "no remat",
    "default": "default remat",
    "full": "full remat",
}


def report(ranked: list[Ranked], *, top: int) -> str:
    """Text table of the top configs."""
    if not ranked:
        return "no config fits"
    c0 = ranked[0].config
    lines = [
        f"{c0.num_gpus} GPUs, {c0.seq_len:,}-token sequences,"
        f" {c0.global_tokens:,} tokens per step: {len(ranked)} configs fit",
        f"{'rank':>4}  {'config':<38} {'remat':<20} {'step s':>7} {'tok/s/GPU':>9}"
        f" {'compute':>8} {'exposed':>8} {'penalty':>8} {'pipeline':>8}",
    ]
    for i, r in enumerate(ranked[:top]):
        c, s = r.config, r.split
        tok = c.global_tokens / c.num_gpus / r.step_s
        remat = _REMAT_LABELS[r.fit.remat] if r.fit.remat else ""
        lines.append(
            f"{i + 1:>4}  {label(c):<38} {remat:<20} {r.step_s:7.2f} {tok:9.0f}"
            f" {s['compute']:8.2f} {s['exposed']:8.2f} {s['penalty']:8.2f}"
            f" {s['pipeline']:8.2f}"
        )
    return "\n".join(lines)
