# Native MoE router replay

Enable `config.generator.engine.return_routed_experts = True` in the native RL
controller recipe. The controller passes the same setting to its batcher. With
replay disabled and no route IDs, model forwards and loss math are unchanged.

The generator returns the IDs of the experts that processed each **input** token,
not of the sampled label. For prompt length P and completion length N, the first
turn returns `[P + N - 1, num_layers, top_k]` rows. The last sampled token was never
forwarded. A later turn starts at `max(prompt_prefix_len - 1, 0)` and returns only
its new rows; the builder copies an unchanged branch prefix when necessary.

```text
prompt + completion      p0 p1 p2 | c0 c1
trainer input            p0 p1 p2 | c0
trainer label            p1 p2 c0 | c1
routes                   r0 r1 r2 | r3
```

`FinishedRequest -> Completion -> RolloutTurn -> TrainingSample -> model_kwargs`
carries the rows. Packing aligns them with unshifted trainer inputs, including
per-sample and rank padding, while logprobs/advantages follow shifted labels.
RDMA transports the nested tensor using the existing microbatch pytree path.
IDs are uint8 for up to 256 experts; uint16 generator arrays use int32 transport
to remain pickleable without signed overflow. Padding-only rank microbatches
retain the same route shape. Only a fixed shape/dtype descriptor persists in the
batcher; no token routes are stored in a new cache.

Each decoder layer receives its slice. Its router saves the **overridden**
selection in the non-recomputed `routing_decision` region, then gathers fresh,
differentiable trainer gate scores at those IDs. Padding keeps native distinct
top-k IDs, not the zero-filled transport sentinel. Routing statistics exclude
padding and are accumulated only once, not again during activation recompute.

## Generator runtime contract

The TorchTitan wrapper exposes each router's `layer_id` and `capture_fn` to
vLLM's `RoutedExpertsCaptureSource` protocol. The installed V1 worker initializes
and binds `RoutedExpertsCapturer` after KV allocation and **before** CUDA graph
capture. Forward hooks write IDs into that preallocated device buffer, so graph
replay records new decisions without Python-hook execution or new allocations.
V1 sync/async output paths return only scheduled (unpadded) rows and their physical
KV slots. vLLM's slot-indexed manager preserves prefix-cache routes, combines full
prefill and decode input rows, and attaches them to the final completion.

The installed x86/ARM SDKs have matching capture, runner, worker, scheduler and
output-processor source. Its V1 API supports this flow; a SDK without the V1
capture methods fails at generator setup rather than returning empty routes.
A nonempty completion without routes, a replay sample missing routes, malformed
row counts, mixed layer/top-k shapes, or duplicate top-k IDs raises a clear error.
There is no fallback to the trainer's own route selection.

## Scope and validation

This implementation supports the **native** generation/rollout path. HTTP and
Verifiers route transport is not implemented. MTP replay is rejected because the
generator does not capture routes for the trainer's auxiliary MTP forwards.
Routed-expert IDs are deliberately not expanded into rollout JSON logs.

CPU tests cover forced routing and fresh gate gradients, bitwise self-replay with
`torch_remat`, per-layer Qwen decoding, randomized multi-turn/branch alignment,
packing and padding, pickle/RDMA transport, and the installed V1 capture,
slot-cache, output and metadata APIs. CUDA FULL-graph execution, EP collectives,
and training loss convergence still require a GPU run; CPU API tests do not
claim those measurements.

## Source provenance

Recreated from Felipe Mello's author recut
`3dbd045c3e5b09c997b12dc7d8f1a1d93d857093`, whose message identifies
[PR #5255](https://github.com/pytorch/torchtitan/pull/5255) at
`40c12cdf1604f8678b69d95d10a8188e693759f3`. The literal PR-head object is not
available locally. This is an adaptation to the existing native stack, **not** a
literal head transplant or bulk merge of the recut's HTTP parent stack. The
Muse Spark TP-shard consumer fix follows author follow-up
`fa0a1f4703475a02f5beadd12d707586f316c831`.

The existing policy losses (PR #6376), masking and BF16 stochastic-copy controls
are preserved. No sequence-clipping integration (PR #6378) or router-statistics
migration is included.
