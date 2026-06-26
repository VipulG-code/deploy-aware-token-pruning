"""Pruning-schedule selection via the GPU tail effect.

Reproduces and extends Eliopoulos et al. 2024. The schedule = (prune_layer, R).

Core idea: latency vs. token-count is a non-linear staircase (the GPU tail
effect). We measure L(n) for every kept-token count n, estimate accuracy
degradation A(n) with a cheap proxy (random token drop), then pick the n that
maximizes a utility combining latency-saved and accuracy-kept:

    U(n) = alpha * U_acc(n) + (1 - alpha) * U_lat(n)
    R = N - argmax_n U(n)

THE PROJECT'S KEY MOVE
----------------------
prior work measures L(n) in PyTorch EAGER mode. We provide a `latency_fn`
hook so the SAME selection algorithm can be driven by:

  * eager latency           -> reproduces prior work  ("eager-calibrated")
  * TensorRT FP16/INT8 lat. -> our contribution       ("deploy-calibrated")

If H1 holds, argmax_n differs between the two profiles: the eager-optimal R is
NOT the deploy-optimal R. `select_schedule` returns the full L(n)/A(n)/U(n)
curves so you can plot exactly that.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn


def random_drop_accuracy_proxy(
    model: nn.Module,
    loader,
    n_keep: int,
    prune_layer: int,
    protected: int,
    device: str = "cuda",
    max_batches: int = 8,
) -> float:
    """Cheap, schedule-independent accuracy proxy: randomly keep n_keep tokens
    after `prune_layer`. Any real importance-based pruner should beat this, so
    it conservatively *underestimates* accuracy -> selection stays cautious
    about pruning too hard. Returns top-1 (%)."""
    from ..bench.measure import accuracy

    class _RandDrop(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            tgt = m.blocks[prune_layer]
            orig = tgt.forward

            def fwd(x):
                x = orig(x)
                B, N, C = x.shape
                keep = min(n_keep, N)
                if keep >= N:
                    return x
                prot = x[:, :protected]
                rest = x[:, protected:]
                idx = torch.randperm(rest.shape[1], device=x.device)[: keep - protected]
                return torch.cat([prot, rest[:, idx]], dim=1)

            tgt.forward = fwd

        def forward(self, x):
            return self.m(x)

    wrapped = _RandDrop(model)
    return accuracy(wrapped, loader, device, max_batches=max_batches)["top1"]


def measure_latency_curve(
    latency_fn: Callable[[int], float],
    n_values: List[int],
) -> Dict[int, float]:
    """latency_fn(n_keep) -> latency in ms. Returns {n: latency}."""
    return {n: float(latency_fn(n)) for n in n_values}


def select_schedule(
    latency_curve: Dict[int, float],
    accuracy_curve: Dict[int, float],
    total_tokens: int,
    alpha: float = 0.5,
) -> Dict:
    """Pick N_keep maximizing utility. Returns full curves + chosen R.

    alpha=1 -> prioritize accuracy (prune little); alpha=0 -> prioritize latency.
    Eliopoulos et al. find alpha<=0.5 sensible; expose it as a hyperparameter.
    """
    ns = sorted(set(latency_curve) & set(accuracy_curve))
    if not ns:
        raise ValueError("latency and accuracy curves share no token counts")
    L = {n: latency_curve[n] for n in ns}
    A = {n: accuracy_curve[n] for n in ns}
    Lmax = max(L.values()) or 1.0
    Amax = max(A.values()) or 1.0
    U_lat = {n: 1.0 - L[n] / Lmax for n in ns}     # high = fast
    U_acc = {n: A[n] / Amax for n in ns}            # high = accurate
    U = {n: alpha * U_acc[n] + (1 - alpha) * U_lat[n] for n in ns}
    n_keep = max(ns, key=lambda n: U[n])
    return {
        "n_keep": n_keep,
        "R": total_tokens - n_keep,
        "alpha": alpha,
        "n_values": ns,
        "latency": L,
        "accuracy": A,
        "utility": U,
    }


def bucketize(n_keep: int, buckets: List[int]) -> int:
    """Snap a desired token count to the nearest pre-compiled TensorRT bucket.

    This is the export-friendliness move: instead of an arbitrary token count
    (which forces dynamic shapes TRT dislikes), snap to one of a few fixed
    counts for which we built static engines. Used by the adaptive Phase-2
    schedule. Returns the smallest bucket >= n_keep, else the largest bucket."""
    feasible = [b for b in sorted(buckets) if b >= n_keep]
    return feasible[0] if feasible else max(buckets)
