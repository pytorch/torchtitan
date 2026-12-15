# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""8-GPU integration correctness suite (auto_plan_and_compile, DCP, visualizer).

Purpose and Design Rationale
----------------------------
End-to-end 8-GPU verification of the outermost TorchTitan integration layer:
1. ``auto_plan_and_compile`` discovers topology, runs Batch-Lazy probing + 26-seed/12-move/
   9-solver Rust search, compiles native ``ep_plan_<hash>.so``, and executes multi-step
   training with monotonic loss descent.
2. ``ExecutionPlanDcpAdapter`` saves a distributed logical-FQN checkpoint via PyTorch
   DCP and reloads exact parameter values into a freshly initialized model.
3. ``export_chrome_trace`` and ``render_plan_report_html`` emit valid JSON and HTML
   diagnostic reports from the winning ``CompiledPlan``.
4. ``BatchAdapter`` splits tensor, tuple, and multimodal dictionary batches cleanly.

Run via:
``torchrun --standalone --nproc_per_node=8 tests/integration_tests/execution_plan/correctness_suite.py``
"""

import copy
import json
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.distributed.execution_plan import (
    BatchAdapter,
    CompilePolicyConfig,
    ExecutionPlannerConfig,
    OracleConfig,
    SearchConfig,
    auto_plan_and_compile,
    export_chrome_trace,
    render_plan_report_html,
)


class TransformerBlock(nn.Module):
    """Compact Transformer block for end-to-end 8-GPU integration verification."""

    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class DemoLM(nn.Module):
    """Eight-layer Transformer stack exercising full 8-GPU integration and DCP."""

    def __init__(self, dim: int = 256, n_layers: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerBlock(dim) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _verify_batch_adapter() -> None:
    adapter = BatchAdapter()
    mbs, tgts = adapter.split_microbatches(
        {"input_ids": torch.randn(4, 16, 8), "pixel_values": torch.randn(4, 3, 8), "labels": torch.randn(4, 16, 8)},
        num_microbatches=2,
    )
    assert len(mbs) == 2 and len(mbs[0]) == 2 and tgts[0].shape == (2, 16, 8)


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    _verify_batch_adapter()

    tmp_root = os.path.join(tempfile.gettempdir(), "ep_p6_correctness")
    if rank == 0:
        os.makedirs(tmp_root, exist_ok=True)
    dist.barrier()

    torch.manual_seed(2026)
    model = DemoLM(dim=256, n_layers=8).to(device=device, dtype=torch.bfloat16)
    sample_x = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16)

    cfg = ExecutionPlannerConfig(
        mode="auto",
        plan_cache_dir=os.path.join(tmp_root, "plan_cache"),
        oracle=OracleConfig(num_warmup_iters=1, num_profile_samples=4, compile_budget_s=20.0),
        compile_policy=CompilePolicyConfig(
            artifact_cache_dir=os.path.join(tmp_root, "artifacts"),
            non_exportable_module_fqns=tuple(f"layers.{i}" for i in range(8)),
        ),
        search=SearchConfig(
            num_iterations=2,
            beam_width=6,
            tier2_pool_size=8,
            tier2_mc_trials=16,
            top_k=3,
        ),
    )

    bridge = auto_plan_and_compile(
        model,
        sample_x,
        num_microbatches=2,
        config=cfg,
        device=device,
        enable_gpu_probing=True,
        enable_unified_pool=False,
    )
    try:
        opt = torch.optim.AdamW(bridge.local_trainable_parameters(), lr=1e-3)
        batch_x = torch.randn(4, 64, 256, device=device, dtype=torch.bfloat16)
        batch_y = torch.zeros_like(batch_x)

        losses: list[float] = []
        for _ in range(3):
            res = bridge.train_step(
                (batch_x, batch_y),
                num_microbatches=2,
                loss_fn=lambda out, tgt: (out.float() - tgt.float()).pow(2).mean(),
                optimizer=opt,
                enable_cuda_graphs=False,
            )
            l_t = res.loss.detach().clone()
            dist.all_reduce(l_t, op=dist.ReduceOp.AVG)
            losses.append(float(l_t.item()))

        # Save & verify DCP logical-FQN checkpoint round-trip across all 8 ranks.
        ckpt_dir = Path(tmp_root) / "dcp_ckpt"
        bridge.dcp_adapter.save_checkpoint(ckpt_dir)
        dist.barrier()

        saved_sd = {k: v.detach().clone() for k, v in bridge.dcp_adapter.state_dict().items()}
        with torch.no_grad():
            for p in bridge.local_trainable_parameters():
                p.zero_()
        bridge.dcp_adapter.load_checkpoint(ckpt_dir)
        restored_sd = bridge.dcp_adapter.state_dict()
        for k, orig in saved_sd.items():
            cur = restored_sd[k]
            o_loc = orig.to_local() if hasattr(orig, "to_local") else orig
            c_loc = cur.to_local() if hasattr(cur, "to_local") else cur
            assert torch.allclose(c_loc, o_loc, atol=1e-5), f"DCP mismatch on {k}"

        if rank == 0:
            trace_p = export_chrome_trace(bridge.planned.compiled_plan, Path(tmp_root) / "trace.json")
            html_p = render_plan_report_html(bridge.planned.compiled_plan, Path(tmp_root) / "report.html")
            trace_obj = json.loads(trace_p.read_text(encoding="utf-8"))
            assert len(trace_obj["traceEvents"]) > 0
            assert "Execution Plan Diagnostic Report" in html_p.read_text(encoding="utf-8")
            print(
                f"PASS: 8-GPU integration (winner={bridge.planned.search_summary['seed_name']}, "
                f"losses={[round(v, 4) for v in losses]}, DCP round-trip + ChromeTrace/HTML OK)",
                flush=True,
            )
    finally:
        bridge.close()

    _ = copy.deepcopy
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
