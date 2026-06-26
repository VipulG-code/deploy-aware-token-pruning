#!/usr/bin/env python
"""Test H1: does the eager-optimal token count differ from the deploy-optimal one?

Procedure:
  1. Measure latency staircase L_eager(n) by timing the model with n kept
     tokens in PyTorch eager mode, for n in a sweep.
  2. Measure L_trt(n) by building a static TRT engine per n and timing it.
  3. Estimate A(n) once with the random-drop accuracy proxy.
  4. Run the SAME utility-based selector on (L_eager, A) and (L_trt, A).
  5. Report both chosen n_keep. If they differ -> H1 supported.

This is the experiment that produces the project's headline finding.

Smoke test (no GPU/TRT; uses eager curve for both, so they trivially match):
  python scripts/compare_schedules.py --model deit_small --synthetic \
      --device cpu --n-values 196 160 128 96 64 --eager-only --out results/sched_smoke.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from deploy_pruning.models import build as M
from deploy_pruning.pruning import pruners
from deploy_pruning.bench import measure
from deploy_pruning.schedule import selector
from deploy_pruning.data import datasets

PRETRAINED = True  # toggled by --no-pretrained
CKPT = None


def eager_latency_for_n(model_name, num_classes, n_keep, total_tokens,
                        prune_layer, protected, sample, device, warmup, iters):
    R = total_tokens - n_keep
    model = M.build_model(model_name, num_classes=num_classes, pretrained=PRETRAINED)
    if CKPT is not None:
        model = M.load_finetuned(model, CKPT)
    if R > 0:
        model = pruners.apply_single_layer_prune(model, prune_layer, R, protected)
    if device == "cuda":
        model, s = model.half().cuda(), sample.half().cuda()
    else:
        s = sample
    return measure.eager_latency(model, s, warmup, iters, device)["median_ms"]


def trt_latency_for_n(model_name, num_classes, n_keep, total_tokens,
                      prune_layer, protected, sample, precision,
                      data_root, img_size, warmup, iters):
    from deploy_pruning.deploy import tensorrt_onnx as T
    R = total_tokens - n_keep
    model = M.build_model(model_name, num_classes=num_classes, pretrained=PRETRAINED)
    if CKPT is not None:
        model = M.load_finetuned(model, CKPT)
    if R > 0:
        model = pruners.apply_single_layer_prune(model, prune_layer, R, protected)
    os.makedirs("engines", exist_ok=True)
    onnx_path = f"engines/sched_n{n_keep}.onnx"
    eng = f"engines/sched_n{n_keep}_{precision}.engine"
    T.export_onnx(model, sample, onnx_path)
    calib = None
    if precision == "int8":
        calib = list(datasets.calibration_batches(
            data_root, n_batches=16, batch_size=sample.shape[0],
            img_size=img_size, num_classes=num_classes))
    T.build_engine_api(onnx_path, eng, precision, calib_batches=calib,
                       calib_cache=f"engines/sched_n{n_keep}.cache")
    return T.TRTRunner(eng).latency_ms(sample, warmup, iters)["median_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deit_small")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--num-classes", type=int, default=100)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n-values", nargs="+", type=int,
                    default=[196, 176, 160, 144, 128, 112, 96, 80, 64, 48])
    ap.add_argument("--prune-layer", type=int, default=3)
    ap.add_argument("--protected", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--precision", default="int8", choices=["fp16", "int8"])
    ap.add_argument("--eager-only", action="store_true",
                    help="skip TRT; use eager curve for both (smoke test)")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--acc-batches", type=int, default=8)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    global PRETRAINED, CKPT
    PRETRAINED = not args.no_pretrained
    CKPT = args.ckpt

    data_root = None if args.synthetic else args.data_root
    img_size = M.img_size_for(args.model)
    protected = args.protected if args.protected is not None else M.special_token_count(args.model)
    total_tokens = M.num_patch_tokens(args.model, img_size) + protected
    sample = torch.randn(args.batch, 3, img_size, img_size)

    loader, _ = datasets.get_loader(
        data_root, "val", batch_size=32, img_size=img_size,
        num_classes=args.num_classes)

    base = M.build_model(args.model, num_classes=args.num_classes, pretrained=PRETRAINED)
    if CKPT is not None:
        base = M.load_finetuned(base, CKPT)

    L_eager, L_trt, A = {}, {}, {}
    for n in args.n_values:
        print(f"-- n_keep={n}")
        L_eager[n] = eager_latency_for_n(
            args.model, args.num_classes, n, total_tokens, args.prune_layer,
            protected, sample, args.device, args.warmup, args.iters)
        A[n] = selector.random_drop_accuracy_proxy(
            (M.load_finetuned(M.build_model(args.model, num_classes=args.num_classes, pretrained=PRETRAINED), CKPT) if CKPT else M.build_model(args.model, num_classes=args.num_classes, pretrained=PRETRAINED)),
            loader, n, args.prune_layer, protected, args.device, args.acc_batches)
        if args.eager_only:
            L_trt[n] = L_eager[n]
        else:
            L_trt[n] = trt_latency_for_n(
                args.model, args.num_classes, n, total_tokens, args.prune_layer,
                protected, sample, args.precision, data_root, img_size,
                args.warmup, args.iters)

    sched_eager = selector.select_schedule(L_eager, A, total_tokens, args.alpha)
    sched_trt = selector.select_schedule(L_trt, A, total_tokens, args.alpha)

    h1_supported = sched_eager["n_keep"] != sched_trt["n_keep"]
    out = {
        "model": args.model, "batch": args.batch, "precision": args.precision,
        "alpha": args.alpha, "total_tokens": total_tokens,
        "eager_calibrated": sched_eager,
        "deploy_calibrated": sched_trt,
        "H1_schedules_differ": h1_supported,
        "summary": (
            f"eager picks n_keep={sched_eager['n_keep']} (R={sched_eager['R']}); "
            f"deploy picks n_keep={sched_trt['n_keep']} (R={sched_trt['R']}); "
            f"H1 {'SUPPORTED' if h1_supported else 'NOT supported'}"
        ),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\n" + out["summary"])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
