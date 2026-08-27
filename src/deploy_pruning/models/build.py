"""Model construction.

We use `timm` to get pretrained DeiT-Small (and a hybrid baseline such as
LeViT). timm's VisionTransformer stores blocks in `model.blocks`, each block
has `.attn` whose forward we can wrap to (a) capture the attention matrix for
importance scoring and (b) drop tokens.

The pruning logic lives in `deploy_pruning.pruning`; here we only build the
network and expose a couple of conveniences:

  * `build_model(name, num_classes, pretrained)`  -> nn.Module
  * `num_patch_tokens(model)`                      -> int (excludes CLS/DIST)
  * `special_token_count(model)`                   -> 1 (CLS) or 2 (CLS+DIST)

Why DeiT-Small: 384-dim, 6 heads, 12 blocks, 22M params, the de-facto
efficient-ViT reference; it is the model used by ToMe and the GPU-tail-effect
paper, so reproducing their numbers requires it.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

try:
    import timm
    _HAS_TIMM = True
except Exception:  # pragma: no cover
    _HAS_TIMM = False


SUPPORTED = {
    # name -> (timm_id, img_size, has_dist_token)
    "deit_small": ("deit_small_distilled_patch16_224", 224, True),
    "deit_small_nodist": ("deit_small_patch16_224", 224, False),
    "vit_base": ("vit_base_patch16_224", 224, False),
    "vit_small": ("vit_small_patch16_224", 224, False),
    "levit_128": ("levit_128.fb_dist_in1k", 224, False),   # hybrid baseline
    "mobilevit_s": ("mobilevit_s.cvnets_in1k", 256, False),  # hybrid baseline
}


def build_model(
    name: str = "deit_small",
    num_classes: int = 100,
    pretrained: bool = True,
) -> nn.Module:
    if name not in SUPPORTED:
        raise ValueError(f"Unknown model {name!r}. Options: {list(SUPPORTED)}")
    timm_id, _img, _dist = SUPPORTED[name]
    if not _HAS_TIMM:
        raise RuntimeError(
            "timm not installed. `pip install timm`. "
            "timm provides the pretrained DeiT/LeViT/MobileViT checkpoints."
        )
    # num_classes=0 keeps the backbone head-less; we re-attach a fresh head
    # for 100-class fine-tuning. For pure latency studies pretrained 1k head
    # is fine, but for ImageNet-100 accuracy you fine-tune the head.
    model = timm.create_model(timm_id, pretrained=pretrained, num_classes=num_classes)
    return model


def img_size_for(name: str) -> int:
    return SUPPORTED[name][1]


def has_dist_token(name: str) -> bool:
    return SUPPORTED[name][2]


def special_token_count(name: str) -> int:
    """Number of non-patch tokens that must never be pruned."""
    return 2 if has_dist_token(name) else 1


def num_patch_tokens(name: str, img_size: int = None) -> int:
    """For a patch16 model at 224 -> (224/16)^2 = 196 patch tokens."""
    if img_size is None:
        img_size = img_size_for(name)
    patch = 16
    return (img_size // patch) ** 2


def is_vit(name: str) -> bool:
    """Token pruning hooks assume a plain ViT block structure (model.blocks)."""
    return name.startswith("deit")


def load_finetuned(model, ckpt_path: str):
    """Load a fine-tuned checkpoint saved by finetune_imagenet100.py into model.

    Expects {'state_dict': ..., 'num_classes': ...}. Must be called on the
    UNPRUNED model (pruning wrappers change module paths). Returns the model.
    """
    import torch
    ck = torch.load(ckpt_path, map_location="cpu")
    sd = ck["state_dict"] if "state_dict" in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=True)
    return model
