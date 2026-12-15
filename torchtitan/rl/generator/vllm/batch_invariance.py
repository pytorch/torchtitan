# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime helper for bitwise trainer/generator numerics parity."""

import logging

import torch

logger = logging.getLogger(__name__)


# TODO: delete once vLLM's batch-invariant mode runs the V2 sampler's logprob and
# temperature kernels as PyTorch ops.
def force_trainer_logprobs_for_batch_invariance() -> None:
    """Replace two Triton kernels of vLLM's V2 sampler with PyTorch ops, so generator
    logprobs match the trainer's bit for bit.

        vLLM function            replaced by
        compute_token_logprobs   the trainer's ``compute_logprobs`` for the sampled token,
                                 ``compute_topk_logprobs`` for the top-k; with
                                 top-k/top-p, ``compute_kept_set_logprobs`` for both
        apply_temperature        ``logits.div_(temperature)``, the trainer's division

    Batch-invariant mode overrides aten ops only, and these Triton kernels never call aten.
    """
    import vllm.v1.worker.gpu.sample.gumbel as vllm_gumbel
    import vllm.v1.worker.gpu.sample.logprob as vllm_logprob
    import vllm.v1.worker.gpu.sample.prompt_logprob as vllm_prompt_logprob
    import vllm.v1.worker.gpu.sample.states as vllm_sampling_states

    from torchtitan.components.loss import (
        compute_kept_set_logprobs,
        compute_logprobs,
        compute_topk_logprobs,
    )

    def generator_compute_token_logprobs(
        logits: torch.Tensor, token_ids: torch.Tensor
    ) -> torch.Tensor:
        """Per-token logprobs for vLLM's v2 sampler (replaces its fused kernel).

        Args:
            logits: Full-vocabulary ``[N, V]`` next-token logits for N sampled
                positions, already gathered by the vLLM model wrapper and divided by
                the temperature (``processed_logprobs``).
            token_ids: ``[N, K]`` the K token ids to score per position: the sampled
                token, then the top-k a request asked for (score centering, or the kept set
                with top-k/top-p sampling).

        Returns:
            ``[N, K]`` logprob of each of the K token ids at each position.
        """
        # The trainer's functions for each column: compute_logprobs for the sampled
        # token, compute_topk_logprobs for the top-k. vLLM's kernel warmup probes this
        # function with K > 1 too, so handle any K.
        token_ids = token_ids.to(torch.int64)
        sampled = compute_logprobs(logits, token_ids[:, 0], vocab_parallel_group=None)
        if token_ids.shape[1] == 1:
            return sampled.unsqueeze(-1)
        # vLLM already divided the logits; dividing by 1 is exact.
        temperature = torch.ones(logits.shape[0], device=logits.device)
        topk = compute_topk_logprobs(
            logits,
            token_ids[:, 1:],
            labels=token_ids[:, 0],
            label_logprobs=sampled,
            vocab_parallel_group=None,
            global_vocab_size=None,
            temperature=temperature,
        )
        full_vocab = torch.cat([sampled.unsqueeze(-1), topk], dim=-1)  # [N, K]
        # A row sampled with top-k/top-p has -inf logits outside its kept set, and its top-k
        # is the kept set padded with -inf. The trainer replays it with
        # compute_kept_set_logprobs over these ids, in this order, so score it the same way.
        # Both are computed for every row: picking rows on the host would sync.
        kept_token_ids = token_ids[:, 1:]
        kept_sampled, kept = compute_kept_set_logprobs(
            logits,
            kept_token_ids,
            logits.gather(-1, kept_token_ids) != -torch.inf,
            labels=token_ids[:, 0],
            vocab_parallel_group=None,
            global_vocab_size=None,
            temperature=temperature,
        )
        kept_set = torch.cat([kept_sampled.unsqueeze(-1), kept], dim=-1)
        filtered = (logits == -torch.inf).any(dim=-1, keepdim=True)
        return torch.where(filtered, kept_set, full_vocab)

    # vLLM's Triton kernel rounds fp32 division less precisely than PyTorch: at
    # temperature 0.8, 15% of logits differ by up to 1 ulp (GB300), so generator
    # logprobs would not match the trainer's.
    def generator_apply_temperature(
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
    ) -> None:
        """In place, divide each row of ``[N, V]`` fp32 logits by its request's temperature.

        Example:

            temperature = [0.0, 0.8, 0.7]     # one per request; 0.0 = greedy
            expanded_idx_mapping = [1, 0, 2]  # row -> request
            # rows are divided by [0.8, 1.0, 0.7]: greedy rows stay unchanged, as in vLLM's kernel
        """
        row_temperature = temperature[expanded_idx_mapping]
        row_temperature = torch.where(row_temperature == 0.0, 1.0, row_temperature)
        logits.div_(row_temperature.unsqueeze(-1))

    # Rebind each module-level name that holds a kernel: the defining modules
    # (logprob.py, gumbel.py) and the modules that import them by name
    # (prompt_logprob.py, states.py).
    vllm_logprob.compute_token_logprobs = generator_compute_token_logprobs
    vllm_prompt_logprob.compute_token_logprobs = generator_compute_token_logprobs
    vllm_gumbel.apply_temperature = generator_apply_temperature
    vllm_sampling_states.apply_temperature = generator_apply_temperature
    logger.info(
        "Patched vLLM compute_token_logprobs and apply_temperature with PyTorch ops "
        "so generator and trainer share one logprob code path"
    )
