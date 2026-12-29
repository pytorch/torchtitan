# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run normally for local checks, or with torchrun for real multi-rank replay."""

import copy
import importlib.util
import os
import tempfile
import unittest

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensorMode


@unittest.skipUnless(importlib.util.find_spec("flex_shard"), "requires flex_shard")
class TestFlexShardCopyOps(unittest.TestCase):
    def test_fake_copy_out_preserves_padded_storage(self):
        from torchtitan.experiments.graph_trainer.flex_shard_copy_ops import copy_out

        # Shape alone misses the extra element in each rank's padded shard.
        with FakeTensorMode():
            gathered = torch.empty(12)
            first, second = copy_out(
                gathered, [4, 2], [1, 1], [7, 3], [1, 1], 2, torch.float32, False
            )
            self.assertEqual(first.shape, (7,))
            self.assertEqual(second.shape, (3,))
            self.assertEqual(first.untyped_storage().nbytes(), 8 * 4)
            self.assertEqual(second.untyped_storage().nbytes(), 4 * 4)
            self.assertIsNot(first.untyped_storage(), gathered.untyped_storage())
            self.assertIsNot(first.untyped_storage(), second.untyped_storage())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_copy_kernels_and_schemas(self):
        from torchtitan.experiments.graph_trainer.flex_shard_copy_ops import (
            copy_in,
            copy_out,
        )

        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        gathered = torch.arange(8320, device="cuda", dtype=torch.float32).bfloat16()
        args = (
            gathered,
            [4096, 64],
            [1, 1],
            [128, 64, 128],
            [2, 1],
            2,
            torch.bfloat16,
            False,
        )
        expected = [
            torch.empty(8192, device="cuda", dtype=torch.bfloat16),
            torch.empty(128, device="cuda", dtype=torch.bfloat16),
        ]
        torch.ops.fsdp._all_gather_copy_out_(expected, gathered, [4096, 64], [1, 1], 2)
        actual = copy_out(*args)
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value.reshape(-1), reference, rtol=0, atol=0)
            self.assertNotEqual(
                value.untyped_storage().data_ptr(),
                gathered.untyped_storage().data_ptr(),
            )
        self.assertNotEqual(
            actual[0].untyped_storage().data_ptr(),
            actual[1].untyped_storage().data_ptr(),
        )
        gradients = [
            torch.randn(128, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(128, device="cuda"),
        ]
        expected_pack = torch.empty(8320, device="cuda")
        torch.ops.fsdp.chunk_cat_mixed_dtype(
            gradients,
            dim=0,
            num_chunks=2,
            out=expected_pack.view(2, -1),
            num_leading_dims=[0, 0],
        )
        actual_pack = copy_in(gradients, 2, [0, 0], 8320, torch.float32)
        torch.testing.assert_close(actual_pack, expected_pack, rtol=0, atol=0)
        torch.library.opcheck(copy_out, args)
        torch.library.opcheck(copy_in, (gradients, 2, [0, 0], 8320, torch.float32))
        local = torch.arange(16, device="cuda", dtype=torch.float32)
        local_output = copy_out(local, [16], [1], [4, 4], [2], 1, torch.bfloat16, True)[
            0
        ]
        torch.testing.assert_close(
            local_output, local.bfloat16().view(4, 4), rtol=0, atol=0
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_traced_replay_and_cuda_graph_match_native(self):
        from flex_shard import BucketSpec, flex_shard, MixedPrecisionPolicy
        from flex_shard.custom_placements import Shard
        from torch.distributed.device_mesh import init_device_mesh

        from torchtitan.experiments.graph_trainer.common_utils import (
            annotate_module_fqns,
        )
        from torchtitan.experiments.graph_trainer.flex_shard_copy_ops import CopyOpShard
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            minimal_fx_tracer,
            run_traced,
        )

        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True)
        with tempfile.TemporaryDirectory() as directory:
            if "RANK" in os.environ:
                dist.init_process_group("nccl")
            else:
                dist.init_process_group(
                    "nccl", init_method=f"file://{directory}/pg", rank=0, world_size=1
                )
            captured = []
            try:
                mesh = init_device_mesh(
                    "cuda", (dist.get_world_size(),), mesh_dim_names=("fsdp",)
                )
                source = torch.nn.Sequential(
                    torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16)
                ).cuda()
                models, runners, graphs = [], [], []
                inputs = torch.randn(
                    32, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True
                )
                for placement in (Shard, CopyOpShard):
                    model = copy.deepcopy(source)
                    annotate_module_fqns(model)

                    def placements(named_params, mesh, placement=placement):
                        return {
                            name: (placement(1 if parameter.ndim == 2 else 0),)
                            for name, parameter in named_params
                        }

                    flex_shard(
                        model,
                        buckets=[
                            BucketSpec(
                                ["*"],
                                mesh=mesh,
                                placement_fn=placements,
                                mp_policy=MixedPrecisionPolicy(
                                    param_dtype=torch.bfloat16,
                                    reduce_dtype=torch.float32,
                                ),
                                reshard_after_forward=False,
                            )
                        ],
                    )

                    def joint(value, model=model):
                        loss = model(value).float().square().mean()
                        return loss, torch.autograd.grad(
                            loss, (*model.parameters(), value)
                        )

                    traced = minimal_fx_tracer(joint, module=model)(inputs)
                    traced.gm.graph.lint()
                    runners.append(run_traced(traced, module=model))
                    graphs.append(traced.gm)
                    models.append(model)
                targets = [
                    {
                        node.target
                        for node in graph.graph.nodes
                        if node.op == "call_function"
                    }
                    for graph in graphs
                ]
                self.assertIn(
                    torch.ops.torchtitan_flex_shard.copy_in.default, targets[1]
                )
                self.assertIn(
                    torch.ops.torchtitan_flex_shard.copy_out.default, targets[1]
                )
                self.assertNotIn(
                    torch.ops.fsdp._all_gather_copy_out_.default, targets[1]
                )
                if dist.get_world_size() > 1:
                    for target in (
                        torch.ops._c10d_functional.all_gather_into_tensor.default,
                        torch.ops._c10d_functional.reduce_scatter_tensor.default,
                        torch.ops._c10d_functional.wait_tensor.default,
                    ):
                        self.assertIn(target, targets[1])
                for _ in range(10):
                    outputs = [runner(inputs) for runner in runners]
                    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
                    with torch.no_grad():
                        for model, (_, gradients) in zip(models, outputs, strict=True):
                            for parameter, gradient in zip(
                                model.parameters(), gradients[:-1], strict=True
                            ):
                                parameter.add_(gradient, alpha=-0.01)
                outputs = []
                for runner in runners:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        outputs.append(runner(inputs))
                    captured.append(graph)
                for _ in range(10):
                    for graph in captured:
                        graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
            finally:
                # Captured collectives retain NCCL resources until graph reset.
                for graph in captured:
                    graph.reset()
                dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
