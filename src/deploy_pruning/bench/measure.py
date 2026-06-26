"""Measurement harness.

Three independent measurements that together define the study's axes:

  * flops(model, input)         -> GFLOPs (theoretical)
  * eager_latency(model, input) -> dict of ms stats (PyTorch eager, the axis
                                   prior work optimizes against)
  * accuracy(model, loader)     -> top-1 / top-5

Latency is measured with CUDA events + explicit warmup + synchronize, the
standard correct way; we report median and IQR, not mean, because the GPU
tail effect makes the distribution non-Gaussian.
"""
from __future__ import annotations

import statistics
import time
from typing import Dict, Optional

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# FLOPs                                                                       #
# --------------------------------------------------------------------------- #
def flops(model: nn.Module, sample: torch.Tensor) -> Optional[float]:
    """Return GFLOPs for one forward pass, or None if no counter available."""
    model.eval()
    try:
        from fvcore.nn import FlopCountAnalysis
        with torch.no_grad():
            fca = FlopCountAnalysis(model, sample)
            fca.unsupported_ops_warnings(False)
            fca.uncalled_modules_warnings(False)
            return fca.total() / 1e9
    except Exception:
        pass
    try:
        from ptflops import get_model_complexity_info
        c, h, w = sample.shape[1:]
        macs, _ = get_model_complexity_info(
            model, (c, h, w), as_strings=False,
            print_per_layer_stat=False, verbose=False,
        )
        return 2 * macs / 1e9  # MACs -> FLOPs
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Eager latency                                                               #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def eager_latency(
    model: nn.Module,
    sample: torch.Tensor,
    warmup: int = 30,
    iters: int = 200,
    device: str = "cuda",
) -> Dict[str, float]:
    """Median/IQR forward latency in milliseconds."""
    model = model.to(device).eval()
    sample = sample.to(device)
    use_cuda = device == "cuda" and torch.cuda.is_available()

    for _ in range(warmup):
        model(sample)
    if use_cuda:
        torch.cuda.synchronize()

    times = []
    if use_cuda:
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            starter.record()
            model(sample)
            ender.record()
            torch.cuda.synchronize()
            times.append(starter.elapsed_time(ender))  # ms
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            model(sample)
            times.append((time.perf_counter() - t0) * 1e3)

    times.sort()
    q1 = times[len(times) // 4]
    q3 = times[(3 * len(times)) // 4]
    return {
        "median_ms": statistics.median(times),
        "mean_ms": statistics.fmean(times),
        "iqr_ms": q3 - q1,
        "min_ms": times[0],
        "p95_ms": times[int(0.95 * len(times)) - 1],
        "iters": iters,
        "batch": sample.shape[0],
    }


# --------------------------------------------------------------------------- #
# Accuracy                                                                    #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def accuracy(model: nn.Module, loader, device: str = "cuda", max_batches: int = None) -> Dict[str, float]:
    model = model.to(device).eval()
    top1 = top5 = total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        _, pred = out.topk(5, dim=1)
        correct = pred.eq(y.view(-1, 1))
        top1 += correct[:, :1].sum().item()
        top5 += correct.sum().item()
        total += y.size(0)
    return {
        "top1": 100.0 * top1 / max(total, 1),
        "top5": 100.0 * top5 / max(total, 1),
        "n": total,
    }
