# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan-owned vLLM worker and model runner customizations."""

from copy import copy

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from vllm.compilation.backends import set_model_tag
from vllm.config import CUDAGraphMode, replace
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    ModelCudaGraphManager,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config
from vllm.v1.worker.gpu_worker import Worker as GPUWorker

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode


class TorchTitanCudaGraphManager(ModelCudaGraphManager):
    """Give decode batches their own FULL graphs, apart from prefill and mixed batches.

    vLLM's FULL mode keys every graph by token count: four one-token decodes replay
    the mixed graph captured with ``max_query_len = 4``. Decode needs its own graph:
      - Attention Gym linear attention (GDN/KDA) runs different decode kernels.
      - FA4 sizes its grid from ``max_query_len``: decode attention runs 1.3-2.0x
        longer from 32 sequences at head dim 64 and from 64 at head dim 128
        (GB300, 16-token pages).

    Under FULL, this manager also captures FULL_DECODE_ONLY's decode graphs, keyed by
    request count. vLLM's ``dispatch`` tries them first for uniform decode batches:

      uniform decode, n requests <= largest decode graph    -> decode graph
      larger (DP padding, or a capture-size gap)            -> mixed graph, as in FULL
      larger, batch-invariant                               -> eager on the decode kernels
      any other batch                                       -> mixed graph

    Native capture, replay and graph ownership stay intact. This costs one more graph
    capture per decode size (83 at max_num_seqs 1024).

    TODO: drop this class once vLLM has a CUDA-graph mode with FULL graphs for both
    mixed and decode batches (FULL has no separate decode routine today), or once
    FULL_AND_PIECEWISE with breakable graphs is as fast on RL steps.
    """

    def _init_candidates(self) -> None:
        super()._init_candidates()
        if self.cudagraph_mode != CUDAGraphMode.FULL:
            return
        # vLLM builds decode graphs only for modes with a separate decode routine.
        decode_only_manager = CudaGraphManager(
            self.vllm_config,
            self.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens=self.decode_max_reqs,
            lora_capture_cases=self.lora_capture_cases,
            varlen_decode=self.varlen_decode,
            ubatch_runner=self.ubatch_runner,
        )
        self._decode_descs = decode_only_manager._decode_descs
        # Widest first, as vLLM captures: narrower graphs reuse the pool's blocks.
        self._capture_descs[CUDAGraphMode.FULL] = sorted(
            decode_only_manager._capture_descs.get(CUDAGraphMode.FULL, [])
            + self._capture_descs.get(CUDAGraphMode.FULL, []),
            key=lambda descriptor: descriptor.num_tokens,
            reverse=True,
        )

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        descriptor = super().dispatch(
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            uniform_token_count=uniform_token_count,
            num_active_loras=num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )
        if (
            uniform_token_count is not None
            and descriptor.cg_mode == CUDAGraphMode.FULL
            and descriptor.uniform_token_count is None
            and is_in_batch_invariant_mode()
        ):
            # GDN/KDA's packed kernels in the mixed graph don't match decode bitwise.
            descriptor = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=descriptor.num_active_loras,
                num_ubatches=num_ubatches,
            )
        return descriptor


class TorchTitanGPUModelRunner(GPUModelRunner):
    """vLLM's V2 runner with FULL decode graphs next to FULL mixed graphs."""

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, is_profiling: bool = False, **kwargs
    ) -> None:
        """Let vLLM build its state, then swap in `TorchTitanCudaGraphManager`.

            is_profiling=True    graph-memory estimate: keep vLLM's manager (mixed graphs only)
            is_profiling=False   real build: TorchTitanCudaGraphManager (mixed + decode graphs)

        The estimate runs only with vLLM's extensible KV cache off (vLLM's default is on, and
        measures the graphs after warmup instead). It leaves out decode graphs on purpose:
        vLLM charges every FULL graph like the second widest, but decode graphs take far less
        (Qwen3-8B TP2: 11 decode graphs added 0.03 GiB to 1.57).
        """
        super().initialize_kv_cache(kv_cache_config, is_profiling, **kwargs)
        # TODO: Only Flash-Next's VLLMPLELayer defines allocate_request_states: it
        # keeps PLE history in model-owned buffers sized from the GDN state slots
        # bound here, to work around vLLM's one-layer-per-group KV-cache limit (see
        # the TODO in torchtitan/rl/generator/vllm/model/ple.py). Delete this loop
        # once PLE can use a vLLM KV-cache state again.
        for module in self.model.modules():
            allocate_request_states = getattr(module, "allocate_request_states", None)
            if allocate_request_states is not None:
                allocate_request_states()
        # TODO: swap before the estimate too (drop this return) once vLLM's
        # _extrapolate_full_graph_memory charges each FULL graph at its own size.
        if is_profiling:
            return

        # TODO: drop the rebuild once GPUModelRunner builds its manager through a method
        # a subclass can override. Until then, copy the arguments vLLM passed off its manager.
        vllm_manager = self.cudagraph_manager
        self.cudagraph_manager = TorchTitanCudaGraphManager(
            vllm_manager.vllm_config,
            vllm_manager.device,
            vllm_manager.cudagraph_mode,
            # The decode_query_lens vLLM passed, capped at max_num_seqs (capping again is a no-op).
            decode_query_lens=vllm_manager.decode_max_reqs,
            lora_capture_cases=vllm_manager.lora_capture_cases,
            varlen_decode=vllm_manager.varlen_decode,
            ubatch_runner=vllm_manager.ubatch_runner,
        )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        """Build a FULL mixed-graph replay's attention metadata for the query length the
        graph was captured with.

        GDN/KDA builders pick their kernels from ``max_query_len``, and vLLM captures each
        FULL graph with its widest query (``prepare_inputs_to_capture`` in vLLM's
        ``cudagraph_utils.py``):

            replayed graph               captured max_query_len    GDN/KDA path
            decode graph, n requests     1                         single-token
            mixed graph, 1 token         1                         single-token
            mixed graph, n > 1 tokens    n                         packed

        Example: 3 decodes padded into the 8-token mixed graph have their own
        ``max_query_len`` 1, which would build single-token metadata for a graph that
        runs the packed kernels. Setting ``InputBatch.max_query_len`` (vLLM's field for a
        graph that promises a longer query than the batch has) to 8 builds the packed
        metadata. Limited to hybrid models, so other models keep vLLM's metadata.

        TODO: drop once vLLM sets ``max_query_len`` for FULL mixed-graph replays itself
        (today only for adaptive verification).
        """
        input_batch = super().prepare_inputs(
            scheduler_output, batch_req_state, batch_desc, num_active_loras
        )
        if (
            self.model_config.is_hybrid
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and batch_desc.uniform_token_count is None
        ):
            # The value vLLM captures a mixed graph with.
            input_batch.max_query_len = (
                batch_desc.max_query_len or batch_desc.num_tokens
            )
        return input_batch


class TorchTitanGPUWorker(GPUWorker):
    """vLLM worker that builds :class:`TorchTitanGPUModelRunner`."""

    def _make_model_runner(self) -> TorchTitanGPUModelRunner:
        return TorchTitanGPUModelRunner(self.vllm_config, self.device)


class TorchTitanMTPSpeculatorConfig(MTPSpeculatorConfig):
    """vLLM's MTP setup, drafting with `TorchTitanMTPSpeculator`. Registered as the speculative
    method `TORCHTITAN_MTP_METHOD` (`register_to_vllm`)."""

    speculator_class = "torchtitan.rl.generator.vllm.worker.TorchTitanMTPSpeculator"


class TorchTitanMTPSpeculator(MTPSpeculator):
    """vLLM's MTP drafter, built next to a TorchTitan target.

    model config      the draft's own: the target's is TorchTitan's HF-shaped config
    embed_tokens      shares storage with the target's `tok_embeddings.weight`
    lm_head           shares storage with the target's `lm_head.weight`
    mtp.* layers      the checkpoint's weights: model state dict loads leave them alone
    """

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        """vLLM's `load_eagle_model`, with the draft's model config and TorchTitan's
        embedding and lm_head."""
        speculative_config = self.vllm_config.speculative_config
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        # The aliasing below assumes Qwen3.5's draft layout: `model.embed_tokens` and one
        # top-level `lm_head`. DeepSeek-style drafts keep a head per MTP layer.
        if draft_model_config.architecture not in ("Qwen3_5MTP", "Qwen3_5MoeMTP"):
            raise ValueError(
                "num_speculative_tokens supports Qwen3.5-architecture MTP drafts, got "
                f"{draft_model_config.architecture}"
            )
        # vLLM's MTP models read their HF config from `vllm_config.model_config`.
        submodel_config = copy(draft_model_config)
        submodel_config.is_submodel_config = True
        vllm_config = replace(
            speculative_config.apply_draft_overrides(self.vllm_config),
            model_config=submodel_config,
        )
        vllm_config = replace(
            vllm_config,
            load_config=get_pp_safe_draft_load_config(
                get_draft_load_config(vllm_config)
            ),
        )
        with set_model_tag("eagle_head"):
            draft_model = get_model(
                vllm_config=vllm_config, model_config=draft_model_config
            )
        # TODO: drop the aliasing once vLLM's drafter can ask the target for its embedding
        # and lm_head, as SGLang's `get_embed_and_head` does. vLLM finds them by HF
        # attribute names (`maybe_share_target_embed`, `get_target_lm_head`), which
        # TorchTitan's model doesn't have.
        target_decoder = target_model.model
        _alias_draft_weight(
            draft_weight=draft_model.model.embed_tokens.weight,
            target_weight=target_decoder.tok_embeddings.weight,
        )
        _alias_draft_weight(
            draft_weight=draft_model.lm_head.weight,
            target_weight=target_decoder.lm_head.weight,
        )
        return draft_model


def _alias_draft_weight(
    draft_weight: nn.Parameter, target_weight: torch.Tensor
) -> None:
    """Point `draft_weight` at the target's storage, which model state dict loads update in place."""
    if isinstance(target_weight, DTensor):
        target_weight = target_weight.to_local()
    if (
        target_weight.shape != draft_weight.shape
        or target_weight.dtype != draft_weight.dtype
    ):
        raise ValueError(
            f"MTP draft weight {tuple(draft_weight.shape)} {draft_weight.dtype} does not "
            f"match the target's {tuple(target_weight.shape)} {target_weight.dtype}"
        )
    draft_weight.data = target_weight.detach()
