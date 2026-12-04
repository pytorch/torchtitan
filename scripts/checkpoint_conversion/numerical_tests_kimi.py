# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Full text+image e2e logit parity: torchtitan Kimi-VL vs the released HF model.

Runs the released HF Kimi-VL (``trust_remote_code``) and torchtitan in ONE
process on the same text+image prompt and compares last-token logits. torchtitan
does its OWN Kimi image processing (``VisionProcessor`` with
``KIMI_K2_5_VISION_PROCESSOR_KWARGS``, raster order), so the full pipeline is exercised (preprocessing + vision +
projector + scatter + DeepSeek-V3 text tower), not just the forward.

The released remote code targets transformers ~4.50.x and does NOT import on 5.x,
so run this in an env with ``transformers==4.50.3`` + ``tiktoken`` + ``blobfile``.

Precision: the HF reference runs at ``--hf_dtype`` (default float32, the model's
"true" output); torchtitan runs at ``--dtype`` (text) with ``--vision_dtype``
overriding only its vision encoder. ``--dtype float32`` is the correctness gate;
``--dtype bfloat16 --vision_dtype float16`` is the realistic config (~1e-2 KL).

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m \\
        scripts.checkpoint_conversion.numerical_tests_kimi \\
        --hf_model_path ~/hf_assets/moonshotai/Kimi-VL-A3B-Instruct \\
        --tt_checkpoint_path outputs/kimi/kimi_vl_a3b_dcp --dtype float32

Add ``--force-hf-routing`` to make titan use HF's exact per-token expert
selections (diagnostic: removes the MoE routing-flip divergence).
"""

import argparse
import os
from contextlib import nullcontext
from dataclasses import replace

import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from PIL import Image
from torch.nn.attention import sdpa_kernel, SDPBackend
from torchtitan.components.checkpointer import ModelWrapper
from torchtitan.components.data.multimodal.vision_processor import (
    NaViTPatchGridResize,
    VisionProcessor,
)

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import FullPrecisionLinearTransform
from torchtitan.models.common.attention import InnerAttention
from torchtitan.models.common.moe import MoE
from torchtitan.models.kimi_k2_7 import (
    build_model_config,
    KIMI_K2_5_VISION_PROCESSOR_KWARGS,
)
from transformers import AutoModelForCausalLM, AutoProcessor

_MEDIA_TOKEN_ID = 163605
_MERGE_SIZE = 2
_PROMPT = "<|media_pad|>\nWhat is shown in this image? Describe it briefly."


class _SDPA(InnerAttention):
    """SDPA for a single text document or an unpadded image."""

    def __init__(self, *, is_causal):
        super().__init__()
        self.is_causal = is_causal

    def forward(self, q_BLHK, k_BLHK, v_BLHV, **kwargs):
        if self.is_causal and kwargs.get("attention_metadata") is not None:
            raise ValueError(
                "The checkpoint SDPA reference requires a single document."
            )
        backend_context = (
            sdpa_kernel(
                [
                    SDPBackend.CUDNN_ATTENTION,
                    SDPBackend.FLASH_ATTENTION,
                    SDPBackend.MATH,
                ],
                set_priority=True,
            )
            if self.is_causal
            else nullcontext()
        )
        with backend_context:
            out_BHLV = F.scaled_dot_product_attention(
                q_BLHK.transpose(1, 2),
                k_BLHK.transpose(1, 2),
                v_BLHV.transpose(1, 2),
                is_causal=self.is_causal,
                scale=kwargs.get("scale"),
                enable_gqa=kwargs.get("enable_gqa", False),
            )
        return out_BHLV.transpose(1, 2)


@torch.no_grad()
def run_hf(hf_model_path, image_size, dtype, device):
    """Released HF Kimi-VL (trust_remote_code) on a text+image prompt.

    Returns the raw image, tokenized input_ids, last-token logits, the projector
    output (scattered vision features), and per-MoE-layer top-k expert indices.
    """
    print(f"Loading released HF Kimi-VL on {device} ...")
    proc = AutoProcessor.from_pretrained(hf_model_path, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            hf_model_path, trust_remote_code=True, torch_dtype=dtype
        )
        .to(device)
        .eval()
    )

    raw_image = (
        torch.linspace(0, 255, image_size * image_size * 3)
        .reshape(image_size, image_size, 3)
        .to(torch.uint8)
    )
    # pyrefly: ignore [not-callable]
    batch = proc(
        text=[_PROMPT], images=[Image.fromarray(raw_image.numpy())], return_tensors="pt"
    )

    vis = {}
    model.multi_modal_projector.register_forward_hook(
        lambda m, i, o: vis.__setitem__("f", o.detach().float().cpu())
    )
    # MoE layers have a ``gate`` (MoEGate) whose forward returns
    # (topk_idx, topk_weight, aux_loss); ``experts`` is a ModuleList (never
    # called directly). Hook the gate to record the per-token expert selection.
    expert_indices: dict[int, torch.Tensor] = {}
    for i, layer in enumerate(model.language_model.model.layers):
        if hasattr(layer.mlp, "gate"):
            layer.mlp.gate.register_forward_hook(
                lambda m, inp, out, i=i: expert_indices.__setitem__(
                    i, out[0].detach().cpu()
                )
            )

    inputs = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
    out = model(**inputs)
    ref = {
        "input_ids": batch["input_ids"].cpu(),
        "raw_image": raw_image,
        "last_logits": out.logits[:, -1, :].float().cpu(),
        "vision_features": vis["f"],
        "expert_indices": expert_indices,
    }
    del model
    torch.cuda.empty_cache()
    return ref


def _force_hf_routing(model, expert_indices, device):
    """Monkeypatch each MoE router to use HF's recorded top-k experts.

    Diagnostic: titan routes every token to exactly the experts HF chose (still
    computing its own gating weights at those experts via the real scores), so the
    discrete routing-flip divergence is removed and any residual is the non-routing
    math (attention / expert FFN / fp). ``expert_indices`` maps the HF layer index
    to a ``(num_tokens, top_k)`` LongTensor.
    """
    forced = 0
    for key, layer in model.layers.items():
        if not isinstance(layer.feed_forward, MoE) or int(key) not in expert_indices:
            continue
        ids = expert_indices[int(key)]
        ids = ids.view(1, ids.shape[0], ids.shape[-1]).to(device)  # (1, L, K)
        router = layer.feed_forward.router
        orig = router.forward

        def forced_forward(x_BLD, expert_bias_E=None, _r=router, _o=orig, _ids=ids):
            # Reuse the real score computation; override only the selection.
            _, _, scores_BLE = _o(x_BLD, expert_bias_E)
            topk = scores_BLE.gather(dim=-1, index=_ids)
            if _r.route_norm:
                topk = topk / (topk.sum(dim=-1, keepdim=True) + 1e-20)
            topk = topk * _r.route_scale
            return topk, _ids, scores_BLE

        router.forward = forced_forward
        forced += 1
    return forced


@torch.no_grad()
def run_tt(model_flavor, checkpoint_path, ref, dtype, vision_dtype, force_hf_routing):
    """torchtitan Kimi-VL: its own image processing + forward on the same image."""
    device = torch.device("cuda")
    print(f"Loading torchtitan Kimi-VL ({model_flavor}) on {device} ...")
    model_config = build_model_config(model_flavor, parallelism=ParallelismConfig())
    # HiMidLoLinear (the router gates) computes with bf16 weights; match HF's fp32 gates.
    if dtype == torch.float32:
        model_config = FullPrecisionLinearTransform(param_dtype="float32").transform(
            model_config
        )
    with torch.device("meta"):
        model = model_config.build()
    # Set both precisions before materializing and initializing buffers.
    model.to(dtype)
    model.vision_encoder.to(vision_dtype)
    model.to_empty(device="cpu")
    model.init_states(buffer_device=torch.device("cpu"))
    state_dict = ModelWrapper(model)._get_state_dict()
    dcp.load(state_dict, checkpoint_id=checkpoint_path)
    model.to(device)

    for layer in model.layers.values():
        layer.attention.inner_attention.inner_attention = _SDPA(is_causal=True)
    for layer in model.vision_encoder.layers.values():
        layer.attn.inner_attention = _SDPA(is_causal=False)
    model.eval()

    if force_hf_routing:
        n = _force_hf_routing(model, ref["expert_indices"], device)
        print(f"forced HF routing on {n} MoE layers")

    # titan's OWN Kimi image processing on the raw image (the real data path).
    vision_processor = replace(
        VisionProcessor.Config(**KIMI_K2_5_VISION_PROCESSOR_KWARGS),
        resize=NaViTPatchGridResize.Config(max_patches=4096, max_patches_per_side=512),
    ).build()
    pixels, _ = vision_processor.resize_and_normalize(
        Image.fromarray(ref["raw_image"].numpy())
    )
    patches, grid_thw = vision_processor.patchify(pixels)
    grid_thw = grid_thw.unsqueeze(0)
    pixel_values = patches.unsqueeze(0).to(device=device, dtype=vision_dtype)
    grid_thw = grid_thw.to(device)
    tokens = ref["input_ids"].to(device)

    # Sanity: titan's grid must yield the same vision-token count as HF produced
    # (the placeholder run in input_ids), else the scatter compares different seqs.
    n_titan = ((grid_thw[0, 1] // _MERGE_SIZE) * (grid_thw[0, 2] // _MERGE_SIZE)).item()
    n_placeholders = (tokens == _MEDIA_TOKEN_ID).sum().item()
    print(
        f"tokens={tuple(tokens.shape)}  pixel_values={tuple(pixel_values.shape)}  "
        f"grid_thw={grid_thw.tolist()}  titan_vis_tokens={n_titan}  "
        f"hf_placeholders={n_placeholders}"
    )
    assert n_titan == n_placeholders, (
        f"titan produced {n_titan} vision tokens but HF input_ids has "
        f"{n_placeholders} placeholders -- preprocessing grids differ"
    )

    # Localize: titan's vision features (projector output) vs HF's, pre-scatter.
    tt_feats = model.vision_encoder(pixel_values, grid_thw=grid_thw)
    ref_feats = ref["vision_features"].float().reshape(-1, tt_feats.shape[-1])
    tt_feats = tt_feats.float().cpu().reshape(-1, tt_feats.shape[-1])
    vcos = F.cosine_similarity(ref_feats.flatten(), tt_feats.flatten(), dim=0).item()
    vmax = (ref_feats - tt_feats).abs().max().item()
    print(
        f"vision features (pre-scatter): shape={tuple(tt_feats.shape)}  "
        f"cos={vcos:.6f}  max_diff={vmax:.3e}"
    )

    logits = model(
        tokens,
        pixel_values=pixel_values,
        grid_thw=grid_thw,
        special_tokens={"image_id": _MEDIA_TOKEN_ID, "video_id": _MEDIA_TOKEN_ID},
    )
    return logits[:, -1, :].float().cpu().squeeze()


def compare(ref_logits, tt_logits) -> bool:
    ref, tt = ref_logits.squeeze(), tt_logits.squeeze()
    pq = F.log_softmax(ref, dim=-1)
    qq = F.log_softmax(tt, dim=-1)
    kl = F.kl_div(qq, pq, log_target=True, reduction="sum").item()
    cos = F.cosine_similarity(ref, tt, dim=-1).item()
    max_diff = (ref - tt).abs().max().item()
    top1 = (ref.argmax() == tt.argmax()).item()
    ov5 = len(set(ref.topk(5).indices.tolist()) & set(tt.topk(5).indices.tolist())) / 5
    print(f"\n{'=' * 60}\nFull MM logit parity (torchtitan vs HF Kimi-VL)\n{'=' * 60}")
    print(
        f"  KL={kl:.4e}  cos={cos:.6f}  max_diff={max_diff:.4e}  "
        f"top1={'Y' if top1 else 'N'}  top5={ov5:.0%}"
    )
    passed = abs(kl) < 1e-3  # pyrefly: ignore [bad-argument-type]
    print(
        "RESULT: PASS (KL < 1e-3 -- fp noise)."
        if passed
        else "RESULT: FAIL (KL >= 1e-3)."
    )
    return passed


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--hf_model_path",
        default=os.path.expanduser("~/hf_assets/moonshotai/Kimi-VL-A3B-Instruct"),
    )
    p.add_argument("--tt_checkpoint_path", default="outputs/kimi/kimi_vl_a3b_dcp")
    p.add_argument("--model_flavor", default="Kimi-VL-A3B")
    p.add_argument("--image_size", type=int, default=336)
    p.add_argument(
        "--hf_dtype", default="float32", choices=["float32", "bfloat16", "float16"]
    )
    # The router gates run bf16 (HiMidLoLinear) or fp32 (FullPrecisionLinear) weights.
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    # Mixed precision: bf16 is poor for the ViT's high-dynamic-range activations,
    # so fp16 is the usual choice. Defaults to --dtype. (titan side only.)
    p.add_argument(
        "--vision_dtype", default=None, choices=["float32", "bfloat16", "float16"]
    )
    p.add_argument(
        "--force-hf-routing",
        action="store_true",
        help="Force titan MoE routers to use HF's recorded expert selections "
        "(diagnostic: removes routing-flip divergence to isolate the rest).",
    )
    args = p.parse_args()
    device, dtype = torch.device("cuda"), getattr(torch, args.dtype)
    vision_dtype = getattr(torch, args.vision_dtype) if args.vision_dtype else dtype
    hf_dtype = getattr(torch, args.hf_dtype)
    print(
        f"hf_dtype={args.hf_dtype}  titan text={args.dtype}  "
        f"titan vision={args.vision_dtype or args.dtype}"
    )

    ref = run_hf(args.hf_model_path, args.image_size, hf_dtype, device)
    tt_logits = run_tt(
        args.model_flavor,
        args.tt_checkpoint_path,
        ref,
        dtype,
        vision_dtype,
        args.force_hf_routing,
    )
    if not compare(ref["last_logits"], tt_logits):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
