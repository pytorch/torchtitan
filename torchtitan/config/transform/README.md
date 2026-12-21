# Model config transforms

A model config transform rewrites a complete model config tree. `build_model_config`
builds the base model before transforms run.

Transforms are one supported way to build and maintain configs. They are
optional, and users may build recipes with their own utilities.

## Using transforms

Set all training options first. Then call `apply_transforms` once.

```python
config = muse_glimmer_30b()
config.parallelism.context_parallel_degree = 8

config = apply_transforms(
    config,
    [
        ContextParallelTransform(
            inner_attention_map={
                FlexInnerAttention: AllGatherKVFlexInnerAttention,
                SlidingWindowFlexInnerAttention: (
                    AllGatherKVSlidingWindowFlexInnerAttention
                ),
            }
        )
    ],
)
```

Common attention and feed-forward configs contain synchronous tensor-parallel
projection roles by default. To overlap those collectives with their adjacent
GEMMs, select the asynchronous implementations with a transform:

```python
config.parallelism.tensor_parallel_degree = 8
config = apply_transforms(
    config,
    [
        AsyncTensorParallelTransform(
            enable_sequence_parallel=config.parallelism.enable_sequence_parallel
        )
    ],
)
```

Without a TP mesh, the synchronous projection classes behave as ordinary
linear modules.

The async TP transform matches projection owner classes exactly. It converts
`ColumnParallelLinear` and `RowParallelLinear`, but leaves arbitrary subclasses
unchanged because replacing one with an async base class would discard its
specialized forward behavior. With sequence parallelism disabled, constructing
the async TP transform is an error before any conversion occurs.

Transforms run on a model config that is already sharded for its parallelism
(`build_model_config(..., parallelism=...)`). A transform that replaces a config
keeps its `sharding_config`, or sets the sharding its replacement needs; it
never re-derives sharding for the whole model.

`apply_transforms` deep-copies the trainer config. It orders and applies the
transforms, then validates the result. It returns the changed copy. The input
config stays unchanged if a transform fails.

Quantization and `LMHeadFP32OutputTransform` run before `LoRATransform` in the
same `apply_transforms` call. LoRA replaces each target projection config with
an adapter and every other config with a frozen subclass. These transforms
convert only stock projection configs and raise on a frozen one, so apply them
in the same call as LoRA or in an earlier one.

Quantization and `LMHeadFP32OutputTransform` compose when they target different
Linears, e.g. `MXFP8LinearTransform(fqns=["layers."])` leaves `lm_head` to the
fp32 transform. Quantization runs first in the same call. The lm_head transform
raises on a quantized `lm_head`, and quantization raises on a `HiMidLoLinear`.

NOTE: With quantization followed by LoRA, LoRA freezes the original weights,
but the current quantized linear implementations still regenerate quantized
weight operands on every forward or FSDP unshard. This is avoidable work for
frozen weights. TODO: Cache their quantized operands across forwards.

Synchronous tensor-parallel boundaries compose with quantization and LoRA.
Their transforms replace the projection computation while preserving its
column- or row-parallel role. Async tensor parallelism does not yet support
converted projections; it conflicts with `LoRATransform`, `MXFP8LinearTransform`
and `NVFP4LinearTransform`. Grouped quantization changes only routed experts,
which async TP never converts.

Use `transform_model_config_` when there is no trainer config. It rewrites the
model config in place and returns the root. It does not copy or validate the
config.

```python
model_config = build_model_config(
    "0.6B", attn_backend="varlen", parallelism=ParallelismConfig()
)
model_config = transform_model_config_(
    model_config, [LoRATransform(target_modules=["wqkv", "wo"])]
)
```

### LoRA targets

Dense LoRA adds the adapter in `Linear._linear`. The default transform targets
the individual linears that run this computation. For example, Flash-Next's
`wq` and `in_proj` delegate to `projection` and `gates`. To adapt only the
query projection, use `LoRATransform(target_modules=["wq.projection"])`.

DeepSeek V4 reads `wo_a` and `attn_sink` weights directly. Kimi K3 does the
same for `attention_res_proj`, `ffn_res_proj` and `output_res_proj`. The
default transform skips these weights. To train one in full alongside LoRA,
use its config path, e.g. `LoRATransform(trainable_modules=["output_res_proj"])`.

An explicit target matching a composite or a directly read weight raises
before conversion, even if the suffix also matches a supported projection.
Use a more specific path to select only the supported projection.

Model authors can declare `linear_components` on a composite linear config
to name its child projections, or `weight_only_linears` on a consumer config
to name the children whose weights it reads directly. Both declarations are
class variables containing direct field names.

## What belongs here

Use `build_model_config` to select the base architecture, attention algorithm, and
attention metadata format. For example, FlexInnerAttention consumes a `BlockMask`,
while VarlenInnerAttention consumes cumulative sequence offsets.

Use a transform for options that replace or wrap configs in the built tree.
Context parallelism, TP GEMM backends, MoE communication backends,
quantization, and LoRA belong in transforms. Quantized modules, tensors, and
kernels live in `torchtitan/quantization`.

A CP transform specializes the selected attention for distributed execution.
It may change input sharding and preprocessing, but it preserves the selected
attention algorithm and metadata format.

Graph-safe varlen K/V all-gather supports contiguous and head-tail sharding.
Set `context_parallel_load_balancer=None` for one varlen call per rank.
Head-tail uses two calls to balance long causal documents. It also works for
sliding-only models because it does not need attention metadata. PTRR is not
supported by these varlen backends.

## Dependency direction

This package may import other `torchtitan` packages. Those packages must not
import this package. Recipes import and apply transforms.

Keep shared types outside this package. For example, `CPInnerAttention` lives
with the attention code. Only the transform that installs it belongs here.

## Writing a transform

Subclass `ModelConfigTransform`. Use a keyword-only dataclass for transform options.
Implement `transform`, rewrite configs in place, and return the model root. Return
a different config only when replacing the root.

```python
from dataclasses import dataclass

from torchtitan.config.transform import ModelConfigTransform, TransformRelations
from torchtitan.models.base.module import Module


class ExternalPrerequisiteTransform(ModelConfigTransform):
    def transform(self, model: Module.Config) -> Module.Config:
        return model


@dataclass(kw_only=True, slots=True)
class MyTransform(ModelConfigTransform):
    setting: int

    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        relations.add_precedence(
            before=ExternalPrerequisiteTransform,
            after=cls,
        )

    def transform(self, model: Module.Config) -> Module.Config:
        ...
        return model
```

A transform sees only the model config. Pass any value that depends on how the
model runs as a transform option, e.g. `TokenDispatcherTransform`'s
`num_max_tokens_per_rank`, which a trainer derives from its microbatch and an
inference engine from its per-step token budget. `apply_transforms(config, ...)`
works on any config that owns a `model`, such as a trainer or RL generator config.

Use `convert_config_type` to replace one config implementation with another.
The replacement config must inherit from the current config type. This preserves
fields and wrappers from earlier transforms.

## Ordering and conflicts

Relations for built-in TorchTitan transforms that can be safely imported from
`relations.py` are declared there. Transforms that cannot be imported there,
such as transforms that eagerly import optional dependencies or downstream
transforms defined outside TorchTitan, should override `contribute_relations`.
Use `add_precedence(before=A, after=B)` to run `A` before `B`, and use
`add_conflict(A, B)` to reject an incompatible pair.

Each application builds a fresh graph from the central relations and the
selected external transforms. Relations apply to subclasses. Conflict and
ordering checks finish before any transform runs, and only the graph induced by
the selected transforms must be acyclic. Unrelated transforms retain their
input order.

Use config validation, rather than relations, for instance-specific
requirements.

## Validation

See [Configuration validation](../README.md#validation) for where validation
belongs. `apply_transforms` validates the final trainer config after the last
transform. `ConfigLoader.load` validates again after launch options, and
`apply_overrides` validates again after registered overrides.

`__post_init__` also runs when a config is constructed. Set related training
options before calling `apply_transforms`. It can then validate the final
config.

## TODO

The `model.traverse` logic used in many transforms and config conversion
does not behave nicely with model configs that share the same `Config` object
at different places.
