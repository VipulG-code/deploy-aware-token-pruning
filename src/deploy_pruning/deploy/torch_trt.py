"""Deployment path B: torch-tensorrt (direct torch.compile-style TRT).

Simpler than the ONNX route when it works: compiles an nn.Module straight to a
TRT-backed module, no ONNX in between. Useful as a cross-check against path A
-- if the two backends disagree on the latency staircase, that itself is worth
a paragraph in the paper (compiler-dependence of the tail effect).

Local imports throughout so the package loads without torch-tensorrt present.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


def _import_torch_trt():
    try:
        import torch_tensorrt  # noqa
        return torch_tensorrt
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "torch_tensorrt not importable. Install matching your torch/CUDA: "
            "`pip install torch-tensorrt`."
        ) from e


def compile_torch_trt(
    model: nn.Module,
    sample: torch.Tensor,
    precision: str = "fp16",
    calib_loader=None,
):
    """Compile an nn.Module to a TRT-backed module.

    precision: fp16 | int8 | fp32. INT8 needs a calibration dataloader.
    """
    ttrt = _import_torch_trt()
    model = model.eval().cuda()
    sample = sample.cuda()

    enabled = {torch.float32}
    if precision == "fp16":
        enabled.add(torch.float16)
    elif precision == "int8":
        enabled.add(torch.int8)

    kwargs = dict(
        inputs=[ttrt.Input(sample.shape, dtype=torch.float32)],
        enabled_precisions=enabled,
        truncate_long_and_double=True,
    )
    if precision == "int8":
        if calib_loader is None:
            raise ValueError("INT8 requires calib_loader")
        cache = ttrt.ptq.DataLoaderCalibrator(
            calib_loader,
            algo_type=ttrt.ptq.CalibrationAlgo.ENTROPY_CALIBRATION_2,
            device=torch.device("cuda:0"),
        )
        kwargs["calibrator"] = cache

    return ttrt.compile(model, **kwargs)


@torch.no_grad()
def torch_trt_latency(
    compiled, sample: torch.Tensor, warmup: int = 30, iters: int = 200
) -> Dict[str, float]:
    sample = sample.cuda()
    for _ in range(warmup):
        compiled(sample)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        compiled(sample)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return {
        "median_ms": times[len(times) // 2],
        "min_ms": times[0],
        "p95_ms": times[int(0.95 * len(times)) - 1],
        "iters": iters,
        "batch": int(sample.shape[0]),
    }
