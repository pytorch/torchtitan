# FlexShard copy ops: standalone prototype

This draft tests a value interface for FlexShard's buffer fills. It does not
enable GraphTrainer/FlexShard integration on main or alter existing recipes.
The intended upstream owner of these operations is meta-pytorch/flex_shard.

## Boundary

```text
local parameter -> all_gather -> wait -> copy_out -> full parameters
parameter grads -> copy_in -> reduce_scatter -> wait -> local gradients
```

The collective launches and waits remain visible to graph scheduling. Copy-in
and copy-out allocate fresh outputs inside custom ops, then call the same FSDP
copy kernels as Shard. Each full parameter has its own padded allocation.
The fake implementation preserves the padding and strides, not only the shape.

Select `CopyOpShard` through FlexShard's placement interface:

```python
from flex_shard import BucketSpec
from torchtitan.experiments.graph_trainer.flex_shard_copy_ops import CopyOpShard

def placements(named_params, mesh):
    return {name: (CopyOpShard(0),) for name, _ in named_params}

bucket = BucketSpec(["layers.0.*"], mesh=mesh, placement_fn=placements)
```

The subclass changes only tracing. Native eager and persistent-buffer behavior
remain in Shard. The custom ops execute inside FlexShard's existing autograd
boundary, which supplies backward; no additional backward formula is registered.
There is no new Inductor lowering or decomposition.

## Checks

The fake-storage test catches loss of padding and accidental output aliasing.
The GPU kernel/schema test checks exact native copy results and custom-op
contracts. The replay test uses a mixed multi-parameter bucket, including
Shard(1) weights, compares ten deterministic parameter updates, verifies that
collectives remain visible, and compares CUDA-graph replay.

```bash
pytest torchtitan/experiments/graph_trainer/tests/test_flex_shard_copy_ops.py -q

CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 \
torchrun --standalone --nproc_per_node=4 \
  -m torchtitan.experiments.graph_trainer.tests.test_flex_shard_copy_ops
```

FlexShard is optional. The experiment needs a current meta-pytorch/flex_shard
installation and CUDA for real copy kernels and multi-rank replay.

## Production-path side comparison

A separate experiment used the full GraphTrainer/FlexShard stack at
`c7111803477d6c2c4a49b8c56931c51829c94cea`, regional compilation, default memory
policy, CUDA graphs, a six-layer Llama3 debug model, BF16 compute and FP32 reduce.
Both variants used the same production source, seed 42 and deterministic token
microbatches, ten warmup and twenty measured optimizer updates.

| Four-GPU layout | Native/copy step ms | Native/copy captured body ms | Graph pool MiB, both |
| --- | ---: | ---: | ---: |
| FSDP=4, 8192 tokens; three fresh-process pairs | 5.759 / 5.769 | 4.742 / 4.749 | 398 |
| FSDP=4, 16384 tokens; one pair | 9.395 / 9.408 | 7.097 / 7.112 | 710 |
| PP=2/FSDP=2, four 2048-token microbatches; one pair | 10.085 / 9.179 | 7.009 / 7.025 | 196 |

All thirty loss/grad_norm values and final parameter/gradient hashes matched on
all ranks. The larger-input profile had identical kernel names and counts.
The single PP pair is insufficient to claim a step-time improvement; its device
body differs by +0.22%. Allocated capture peaks also match within 1536 bytes.

That side comparison used temporary adapters for scheduler input ordering and
the PP reduction frontier. Those integrations are not part of this standalone
draft. It demonstrates feasibility, not that this draft alone replaces the
production mutation support. Remaining collective-buffer mutations, EP,
BlockShard, MXFP8, and non-layer SAC ownership need separate evaluation.
