# How to use checkpointing in `torchtitan`

You may want to enable checkpointing in `torchtitan` for better fault tolerance during training, or to enable easier importing and exporting of weights between `torchtitan` and other libraries. `torchtitan` offers varying degrees of support for other checkpoint formats which are listed further below.

## A general guide to use checkpoints during training

1. ENABLE CHECKPOINTING
In your recipe function, configure the checkpoint settings:
```python
checkpointer=CheckpointManager.Config(
    interval=500,
),
```
Checkpointing is configured in the recipe rather than on the CLI.

2. SAVE MODEL ONLY
By setting `last_save_model_only` to `True`, the checkpoint will only contain the model and exclude the optimizer state and extra train states, resulting in a smaller checkpoint size.
```python
checkpointer=CheckpointManager.Config(
    interval=500,
    last_save_model_only=True,
),
```
This final save cannot restore training, so it is written as an export under `exports/` rather than next to the resumable checkpoints. Automatic resume only considers `step-N` directories, so rerunning with a larger `training.steps` continues from the newest full checkpoint:
```
checkpoint/
|-- step-500/          # full checkpoint, resumable
|-- step-1000/         # full checkpoint, resumable
`-- exports/
    `-- step-1200/     # final model-only save (training.steps=1200)
```
To load an export, set `initial_load_path` to it (e.g. `.../checkpoint/exports/step-1200`); `initial_load_model_only` defaults to `True`. Run it from a job whose `checkpointer.folder` holds no `step-N`; otherwise the newest `step-N` is loaded and `initial_load_path` is ignored. A seed checkpoint stays at `step-0`.

3. CHOOSE DESIRED EXPORT PRECISION
The default model states are in `float32`. You can choose to export the checkpoint in a lower precision format such as `bfloat16`.
```python
checkpointer=CheckpointManager.Config(
    interval=500,
    last_save_model_only=True,
    export_dtype="bfloat16",
),
```

4. EXCLUDING SPECIFIC KEYS FROM CHECKPOINT LOADING
In some cases, you may want to partially load from a previous-trained checkpoint and modify certain settings, such as the number of GPUs or the current step. To achieve this, you can use the `exclude_from_loading` parameter to specify which keys should be excluded from loading.
```python
checkpointer=CheckpointManager.Config(
    exclude_from_loading=["dataloader", "lr_scheduler"],
),
```

The weight EMA (`optim.ema`) keeps one copy per entry of `decays` (fixed decay) and `half_life_fractions` (half-life schedule). Each copy is saved under
the `"ema"` key as `ema.state.<fqn>.ema_params.<ema_key>`, where the key is derived from the value, e.g. `decay_0p999` or `half_life_0p05`.
```python
optim=Optim.Config(
    ema=EMA.Config(decays=[0.999, 0.9999], half_life_fractions=[0.05]),
),
```

Turning on the weight EMA part-way through a run, or adding an entry to
`decays`/`half_life_fractions`, needs the same escape hatch: the existing
checkpoint has no matching EMA keys, so loading it fails until you exclude
`"ema"` once, after which every EMA copy cold-starts from the loaded weights.
```python
checkpointer=CheckpointManager.Config(
    exclude_from_loading=["ema"],   # only for the first resume after enabling EMA
),
```
Remove it again afterwards. Left in place it cold-starts the EMA on *every*
later resume, discarding all EMA history each time (this is logged as a
warning).

5. EXAMPLE CHECKPOINT CONFIGURATION
```python
checkpointer=CheckpointManager.Config(
    interval=10,
    load_step=5,
    last_save_model_only=True,
    export_dtype="bfloat16",
),
```

A more exhaustive and up-to-date list of checkpoint config options can be found in `torchtitan/components/checkpointer/base.py` (`BaseCheckpointManager.Config`). That includes `async_mode`: the DCP manager supports all three modes, and `TorchCheckpointingManager` supports `disabled` and `async_with_pinned_mem`.

## DCP load metadata

`CheckpointManager.Config(load_metadata_backend="gloo")` exchanges load metadata on a temporary CPU Gloo group. Use this for host-side plans when ordinary NCCL gather/scatter reserves too much GPU memory on the checkpoint coordinator. The default, `"default"`, keeps DCP's normal process group.

`load_metadata_backend="nccl_rma"` is experimental and keeps metadata on NCCL. It requires a PyTorch NCCL2 build with one-sided windows, NCCL 2.29 or newer, and a CUDA fabric that supports symmetric window registration across all ranks. A dedicated group and one symmetric GPU buffer serve the load; longer plans transfer in chunks. The group and buffer are released before training resumes. The 4 MiB limit applies to staging; DCP still serializes and pads its own metadata tensors.

The temporary groups use PyTorch's default timeout for their backend. Set the same option on every rank. It applies to native and Hugging Face DCP loads, including resume. Checkpoint storage, training collectives and the save path use their usual configuration. Single-process loads need no metadata exchange.

## Remote storage with `TorchCheckpointingManager`

`TorchCheckpointingManager` can keep checkpoints on a remote store through fsspec.
Point `folder` at a URI and install its driver, e.g. `gcsfs` for `gs://`:

```python
checkpointer=TorchCheckpointingManager.Config(
    folder="gs://my-bucket/run-1/checkpoint",
    interval=500,
),
```

Only `gs://` is verified. A URI that carries a host or port, such as
`hdfs://host:8020/path`, is not supported: the host would be read as part of the path.

Interval saves, the final save, resume, `keep_latest_k` retention, Hugging Face export
(`last_save_in_hf`), and Hugging Face load (`initial_load_in_hf`) all go through the
remote store. `initial_load_path` may be on other storage than `folder`, and a local
`hf_assets_path` works with a remote `folder`, e.g. HF weights on local disk with
checkpoints on `gs://`.

Keep `hf_assets_path` on local disk, and include the safetensors index even when the
weights are remote:
```bash
python scripts/download_hf_assets.py --repo_id <repo_id> --assets tokenizer index
```
State dict adapters read `model.safetensors.index.json` from `hf_assets_path`, not from
`initial_load_path`.

On GCS, use a bucket with hierarchical namespace (HNS). On a flat bucket a checkpoint is
committed by copying each object, so a job preempted mid-commit can leave a `step-N` that
resume selects and fails to load.

## Fake process groups with `TorchCheckpointingManager`

Under a fake process group (`--comm.backend fake` or `real_pp_fake_spmd`), each process
saves its own shards as a one-rank checkpoint in `<folder>/rank_<r>/step-N`, where `r`
is its logical rank, and runs `keep_latest_k` retention on that folder. A native
`initial_load_path` raises `ValueError`. Hugging Face loads work.

## Leaving base weights out of checkpoints
`checkpointer.model_param_checkpoint_type_map` is a `CallableFunction.Config` whose function maps a parameter's canonical FQN to a `ParamCheckpointType`: where the parameter is loaded from and saved to. It requires a base: `initial_load_path`, or `hf_assets_path` with `initial_load_in_hf=True`.

| `ParamCheckpointType` | Saved in step checkpoints | Fresh start loads it from | Resume loads it from | Example |
|---|---|---|---|---|
| `BASE` | no | base | base | frozen pretrained weights |
| `CHECKPOINT` | yes | base | checkpoint | pretrained weights that are trained |
| `NEW` | yes | (keeps its initial value) | checkpoint | LoRA adapters |

Buffers are saved in step checkpoints and read by every base load, so a fresh start takes them from the base and a resume from the checkpoint. Step checkpoints also hold the optimizer and other training state. For a LoRA model this keeps the frozen base weights out of every checkpoint:
```python
lora = LoRATransform(rank=8, trainable_modules=["vision_encoder"])
config.checkpointer.model_param_checkpoint_type_map = CallableFunction.Config(
    fn=lora.param_checkpoint_type
)
config = apply_transforms(config, [lora])
```
`LoRATransform.param_checkpoint_type` puts the adapters in `NEW`, the `trainable_modules` in `CHECKPOINT`, and the rest in `BASE`.

```
fresh start:  base (all but NEW)                   -> train -> step-500/
resume:       base (BASE), then step-500/ (the rest)
                                                   -> train -> step-1000/
```
- Loads from a native base and from step checkpoints are strict: a missing key raises. For an HF base, the load covers the keys that the state dict adapter's `to_hf` maps.
- A base without the `NEW` keys (e.g. without LoRA keys) can start and resume the run.
- The base must stay present and unchanged. Nothing checks it.
- Model-only exports (`last_save_model_only`), including the default seed checkpoint, keep every parameter.
- A step-0 seed checkpoint in the folder cannot be loaded and raises: it holds the initial weights, which would override the base. The base supplies the initial weights.
- Do not change `model_param_checkpoint_type_map` within one checkpoint folder: a parameter moved from `CHECKPOINT` to `BASE` takes the base value, and its trained value is ignored.
- Building the checkpointer raises if a trainable parameter is in `BASE`, since its training would be lost on resume, or if there is no base.
- State that changes without gradients must be a buffer, or a `CHECKPOINT` or `NEW` parameter.

## Creating a seed checkpoint
Sometimes one needs to create a seed checkpoint to initialize a model from step 0.
E.g. it is hard, if not impossible, for meta initialization on multiple devices to reproduce the initialization on a single device.
A seed checkpoint does initialization of the model on a single CPU, and can be loaded from another job on an arbitrary number of GPUs via DCP resharding.

To create a seed checkpoint, define a recipe with
`create_seed_checkpoint=True`, a non-`None` `checkpointer`, and every
parallelism degree set to 1. Then run that configuration on one device.

## Conversion support

### HuggingFace
`torchtitan` offers two ways to work with Hugging Face models: either by directly saving and loading a Hugging Face checkpoint during training, or by using an example conversion script to directly reformat the model weights on cpu.

1. You can directly save Hugging Face model weights during training by setting `checkpointer.last_save_in_hf` and `checkpointer.last_save_model_only` in the recipe. The final save is written to `<checkpointer.folder>/exports/step-<N>`. To directly load a `torchtitan` training session from a Hugging Face safetensors file, set `checkpointer.initial_load_in_hf`, and set either `hf_assets_path` or `checkpointer.initial_load_path` to the directory containing the Hugging Face checkpoint. `checkpointer.initial_load_path` overrides `hf_assets_path` if both are set. If `checkpointer.folder` already contains a valid checkpoint, training resumes from that folder and ignores `initial_load_in_hf` / `initial_load_path` (fault-tolerance restart), except for the `BASE` parameters of `checkpointer.model_param_checkpoint_type_map`. The first run (empty folder) uses the initial load.

2. To directly reformat the weights without the need to run a training loop, run the corresponding conversion script. The naming scheme is `torchtitan`-centric, e.g. convert_from_hf means convert hf->tt. `convert_ema_to_hf` exports the EMA weights instead of the trained ones, from the same checkpoint; it takes the same arguments plus `--ema_key` to pick one EMA copy (e.g. `--ema_key half_life_0p05`; optional when the checkpoint holds a single copy), and errors out if the checkpoint holds no EMA state. Note that `last_save_model_only` (the default) writes only model weights at the last step, so export the EMA from an interval checkpoint, or set it to `False`.

```bash
python ./scripts/checkpoint_conversion/convert_from_hf.py <input_dir> <output_dir> --model_name <model_name> --model_flavor <model_flavor>
python ./scripts/checkpoint_conversion/convert_to_hf.py <input_dir> <output_dir> --hf_assets_path ./assets/hf/Llama-3.1-8B --model_name <model_name> --model_flavor <model_flavor>
python ./scripts/checkpoint_conversion/convert_ema_to_hf.py <input_dir> <output_dir> --hf_assets_path ./assets/hf/Llama-3.1-8B --model_name <model_name> --model_flavor <model_flavor> --ema_key <ema_key>
# e.g.
python ./scripts/checkpoint_conversion/convert_from_hf.py ~/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-8B/snapshots/8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920/ ./initial_load_path/ --model_name llama3 --model_flavor 8B
```

### Torch

This guide will walk you through the steps required to convert a checkpoint from `torchtitan` so that it can be loaded into pt format.

1. CHECKPOINT CONFIGURATION
```python
checkpointer=CheckpointManager.Config(
    interval=10,
    last_save_model_only=True,
    export_dtype="bfloat16",
),
```

2. SAVE THE FINAL CHECKPOINT\
Once the above have been set, the final checkpoint at the end of the training step will consist of model only with the desired export dtype. However, if the final step has not been reached yet, full checkpoints will still be saved so that training can be resumed.

3. CONVERT SHARDED CHECKPOINTS TO A SINGLE FILE\
Finally, once you have obtained the last checkpoint, you can use the following command to convert the sharded checkpoints to a single .pt file.

```bash
python -m torch.distributed.checkpoint.format_utils dcp_to_torch torchtitan/outputs/checkpoint/exports/step-1000 checkpoint.pt
```


That's it. You have now successfully converted a sharded `torchtitan` checkpoint for use with pytorch formats.
