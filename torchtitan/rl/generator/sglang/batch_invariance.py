# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generator-side patches that make SGLang's logprobs match the trainer's bitwise."""

import functools
import logging

import torch

logger = logging.getLogger(__name__)


@functools.cache
def force_trainer_logprobs_for_batch_invariance() -> None:
    """Return the sampled, top-k and kept-set tokens' logprobs from the trainer's functions.

    SGLang's sampler returns ``log(probs)`` from its fused temperature-softmax kernel
    or, in its deterministic mode (on with ``DebugConfig.seed``), ``log_softmax`` of
    ``logits / T`` with its own ops. Either differs from the trainer's
    ``compute_logprobs(logits / T)`` in the last bits. This registers a sampler, for
    every built-in sampling backend, that recomputes the returned logprobs with the
    trainer's operation on the same full-vocabulary logits. Sampling itself is
    unchanged. Process-wide; runs once.
    """
    from sglang.srt.arg_groups.choices import BUILT_IN_SAMPLING_BACKENDS
    from sglang.srt.layers.sampler import register_sampler_backend, Sampler

    from torchtitan.components.loss import (
        compute_kept_set_logprobs,
        compute_logprobs,
        compute_topk_logprobs,
    )

    class TrainerLogprobsSampler(Sampler):
        def forward(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            positions,
            **kwargs,
        ) -> torch.Tensor:
            args = (
                logits_output,
                sampling_info,
                return_logprob,
                top_logprobs_nums,
                token_ids_logprobs,
                positions,
            )
            if not return_logprob or sampling_info.facts.all_greedy:
                return super().forward(*args, **kwargs)
            # A copy: the sampler overwrites the logits with probabilities in place.
            logits = logits_output.next_token_logits / sampling_info.temperatures
            next_token_ids = super().forward(*args, **kwargs)
            logits_output.next_token_logprobs = compute_logprobs(
                logits, next_token_ids.long(), vocab_parallel_group=None
            )
            # Score centering's top-k (top_logprobs_num > 0): the trainer's
            # compute_topk_logprobs of the ids SGLang chose. SGLang keeps one row per request,
            # each a device view of one [B, max_k] tensor, and copies the rows to the host
            # after the sampler. A request with top_logprobs_num=0 (validation) in the same
            # batch has an empty row.
            topk_token_ids = logits_output.next_token_top_logprobs_idx
            if topk_token_ids is not None:
                rows = [i for i, ids in enumerate(topk_token_ids) if len(ids)]
                if rows:
                    topk_logprobs = compute_topk_logprobs(
                        logits[rows],
                        torch.stack([topk_token_ids[i] for i in rows]),
                        labels=next_token_ids[rows].long(),
                        label_logprobs=logits_output.next_token_logprobs[rows],
                        vocab_parallel_group=None,
                        global_vocab_size=None,
                        # The logits are already divided by the temperature.
                        temperature=torch.ones(len(rows), device=logits.device),
                    )
                    topk_values = list(logits_output.next_token_top_logprobs_val)
                    for i, values in zip(rows, topk_logprobs.unbind(), strict=True):
                        topk_values[i] = values
                    logits_output.next_token_top_logprobs_val = topk_values
            # Top-k/top-p rows that ask for their kept sets ("support" logprobs): the
            # trainer's compute_kept_set_logprobs over SGLang's kept ids, which it sorts by
            # probability. The trainer replays them in rows of top_k columns, so score them
            # over the same columns: a wider logsumexp could round differently.
            sampling_mask = logits_output.sampling_mask_output
            if sampling_mask is not None and sampling_mask.support_logprobs is not None:
                support_rows = sampling_info.sampling_support_logprobs_capture_indices
                batch_rows = sampling_info.sampling_mask_batch_indices.index_select(
                    0, support_rows
                )
                # A host sync, on this debug-only path.
                width = int(sampling_info.top_ks.index_select(0, batch_rows).max())
                kept_token_ids = sampling_mask.token_ids.index_select(0, support_rows)[
                    :, :width
                ].long()
                kept_mask = torch.arange(
                    width, device=logits.device
                ) < sampling_mask.lengths.index_select(0, support_rows).unsqueeze(-1)
                _, kept_logprobs = compute_kept_set_logprobs(
                    logits.index_select(0, batch_rows),
                    kept_token_ids,
                    kept_mask,
                    labels=next_token_ids.index_select(0, batch_rows).long(),
                    vocab_parallel_group=None,
                    global_vocab_size=None,
                    temperature=torch.ones(len(batch_rows), device=logits.device),
                )
                support_logprobs = sampling_mask.support_logprobs.clone()
                support_logprobs[:, :width] = kept_logprobs
                sampling_mask.support_logprobs = support_logprobs
            return next_token_ids

    for backend in BUILT_IN_SAMPLING_BACKENDS:
        register_sampler_backend(backend, TrainerLogprobsSampler)
    logger.info(
        "Registered a sampler that returns the trainer's compute_logprobs, so "
        "generator and trainer share one logprob code path"
    )
