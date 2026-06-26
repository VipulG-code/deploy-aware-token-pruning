"""Token pruning mechanisms.

Two pruners, both training-free, both wrapping a timm VisionTransformer:

1. ToMe (bipartite soft matching merge) -- progressive, merges r tokens per
   block. Reference: Bolya et al., "Token Merging: Your ViT But Faster",
   ICLR 2023. We implement the core bipartite soft-matching; for the canonical
   implementation you may instead `pip install tome` and patch, but a
   self-contained version keeps the repo dependency-light and lets us control
   exactly where merging happens for the latency study.

2. SingleLayerPrune -- prunes ALL R tokens at ONE early layer using an
   attention-received + value-magnitude importance score, aggregating dropped
   tokens into one "inattentive" token (EViT-style). This reproduces the
   mechanism of Eliopoulos et al. 2024 ("Reducing ViT Latency via GPU Tail
   Effect"). The *schedule* (which R, which layer) is decided separately in
   `deploy_pruning.schedule`; this class just executes a given (layer, R).

Both pruners never drop CLS / DIST tokens.

Design note for the deployment study: progressive per-layer pruning (ToMe)
produces a DIFFERENT token count at every block, which is hostile to
TensorRT static shapes. Single-layer pruning changes the token count exactly
once, which is far more export-friendly -- this asymmetry is part of what the
project measures.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# ToMe: bipartite soft matching                                               #
# --------------------------------------------------------------------------- #
def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int,
    protected: int = 1,
):
    """Return (merge, unmerge) callables that merge r tokens.

    metric: [B, N, C] key/feature used for similarity (we use mean of K).
    protected: number of leading tokens never merged (CLS/DIST).
    Implementation follows the ToMe bipartite scheme: split tokens into two
    sets A (even) / B (odd), each A token points to its most similar B token,
    keep the r least-confident edges unmerged.
    """
    with torch.no_grad():
        m = metric / metric.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # protect leading tokens by separating them out
        prot = m[:, :protected]
        rest = m[:, protected:]
        a, b = rest[:, ::2], rest[:, 1::2]
        scores = a @ b.transpose(-1, -2)  # [B, |A|, |B|]
        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)
        r = min(r, a.shape[1])
        unm_idx = edge_idx[..., r:]   # tokens that stay (unmerged As)
        src_idx = edge_idx[..., :r]   # As that get merged into B
        dst_idx = node_idx.gather(dim=-1, index=src_idx)

    def merge(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        xp = x[:, :protected]
        xr = x[:, protected:]
        a, b = xr[:, ::2], xr[:, 1::2]
        B, _, C = a.shape
        unm = a.gather(dim=1, index=unm_idx.unsqueeze(-1).expand(-1, -1, C))
        src = a.gather(dim=1, index=src_idx.unsqueeze(-1).expand(-1, -1, C))
        b = b.scatter_reduce(
            dim=1,
            index=dst_idx.unsqueeze(-1).expand(-1, -1, C),
            src=src,
            reduce=mode,
            include_self=True,
        )
        return torch.cat([xp, unm, b], dim=1)

    return merge


class ToMeBlockWrapper(nn.Module):
    """Wrap a timm Block to merge r tokens after attention each forward."""

    def __init__(self, block: nn.Module, r: int, protected: int = 1):
        super().__init__()
        self.block = block
        self.r = r
        self.protected = protected
        self._last_metric: Optional[torch.Tensor] = None
        self._patch_attn()

    def _patch_attn(self):
        attn = self.block.attn
        orig_forward = attn.forward
        store = self

        def fwd(x, *a, **kw):
            # capture mean-key as the merge metric
            B, N, C = x.shape
            qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, C // attn.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            k = qkv[1]  # [B, H, N, c]
            store._last_metric = k.mean(dim=1)  # [B, N, c]
            return orig_forward(x, *a, **kw)

        attn.forward = fwd

    def forward(self, x):
        x = self.block(x)
        if self.r > 0 and self._last_metric is not None:
            merge = bipartite_soft_matching(self._last_metric, self.r, self.protected)
            x = merge(x, mode="mean")
        return x


def apply_tome(model: nn.Module, r: int, protected: int = 1) -> nn.Module:
    """Wrap every block of a timm ViT with ToMe merging of r tokens/block."""
    if not hasattr(model, "blocks"):
        raise ValueError("apply_tome expects a timm ViT with .blocks")
    model.blocks = nn.Sequential(
        *[ToMeBlockWrapper(b, r, protected) for b in model.blocks]
    )
    return model


# --------------------------------------------------------------------------- #
# Single-layer prune (Eliopoulos et al. mechanism)                            #
# --------------------------------------------------------------------------- #
class SingleLayerPrune(nn.Module):
    """Prune R tokens at one chosen block index using attn+value importance.

    importance[i] = sum_j A[i_received] + softmax(sum_c V'[i,c])
    Dropped tokens are averaged into one appended 'inattentive' token.
    """

    def __init__(self, model: nn.Module, prune_layer: int, R: int, protected: int = 1):
        super().__init__()
        if not hasattr(model, "blocks"):
            raise ValueError("SingleLayerPrune expects a timm ViT with .blocks")
        self.model = model
        self.prune_layer = prune_layer
        self.R = R
        self.protected = protected
        self._install_hook()

    def _install_hook(self):
        target = self.model.blocks[self.prune_layer]
        attn = target.attn
        store = self

        def block_forward_with_prune(x):
            # standard block forward but capture attention + value
            B, N, C = x.shape
            h = attn.num_heads
            qkv = attn.qkv(target.norm1(x)).reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            scale = (C // h) ** -0.5
            att = (q @ k.transpose(-2, -1)) * scale
            att = att.softmax(dim=-1)  # [B, h, N, N]
            attn_out = (att @ v).transpose(1, 2).reshape(B, N, C)
            attn_out = attn.proj(attn_out)
            x = x + attn_out
            x = x + target.mlp(target.norm2(x))

            # importance scoring
            A = att.amax(dim=1)             # [B, N, N] reduce heads by max
            recv = A.sum(dim=1)             # [B, N] attention received
            vmax = v.amax(dim=1)            # [B, N, c]
            vscore = vmax.sum(dim=-1).softmax(dim=-1)  # [B, N]
            importance = recv + vscore      # [B, N]

            return store._prune(x, importance)

        target.forward = block_forward_with_prune

    def _prune(self, x: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        p = self.protected
        R = min(self.R, N - p - 1)
        if R <= 0:
            return x
        prot = x[:, :p]
        rest = x[:, p:]
        imp = importance[:, p:]
        keep = N - p - R
        order = imp.argsort(dim=-1, descending=True)
        keep_idx = order[:, :keep]
        drop_idx = order[:, keep:]
        kept = rest.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, C))
        dropped = rest.gather(1, drop_idx.unsqueeze(-1).expand(-1, -1, C))
        inattentive = dropped.mean(dim=1, keepdim=True)  # one merged token
        return torch.cat([prot, kept, inattentive], dim=1)

    def forward(self, x):
        return self.model(x)


def apply_single_layer_prune(model, prune_layer: int, R: int, protected: int = 1):
    return SingleLayerPrune(model, prune_layer, R, protected)
