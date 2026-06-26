#!/usr/bin/env python
"""Run the full measurement matrix for one model and write results JSON.

For each pruning configuration (method x token-count), records:
  theoretical FLOPs, eager FP16 latency, TensorRT FP16 latency,
  TensorRT INT8 latency, accuracy.

This is the table behind the headline Pareto plot (accuracy vs. real latency).

Examples
--------
# Full pipeline on real data with both TRT paths:
python scripts/run_sweep.py --model deit_small --data-root /data/imagenet100 \
    --batch 1 --backends eager trt_onnx --precisions fp16 int8 \
    --out results/deit_small_b1.json

# Smoke test with synthetic data, eager only (works anywhere, no GPU needed):
python scripts/run_sweep.py --model deit_small --backends eager \
    --precisions fp16 --device cpu --synthetic --out results/smoke.json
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
from deploy_pruning.data import datasets


PRETRAINED = True  # toggled by --no-pretrained for offline pipeline tests
CKPT = None  # path to fine-tuned checkpoint, set by --ckpt


def make_pruned(model_name, num_classes, method, r_or_R, prune_layer, protected):
    model = M.build_model(model_name, num_classes=num_classes, pretrained=PRETRAINED)
    if CKPT is not None:
        model = M.load_finetuned(model, CKPT)
    if method == "none":
        return model
    if method == "tome":
        return pruners.apply_tome(model, r=r_or_R, protected=protected)
    if method == "single_layer":
        return pruners.apply_single_layer_prune(model, prune_layer, r_or_R, protected)
    raise ValueError(f"unknown method {method}")


def build_configs(args, total_tokens):
    cfgs = [{"method": "none", "param": 0, "label": "baseline"}]
    for r in args.tome_r:
        cfgs.append({"method": "tome", "param": r, "label": f"tome_r{r}"})
    for R in args.single_R:
        cfgs.append({"method": "single_layer", "param": R, "label": f"single_R{R}"})
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deit_small")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--num-classes", type=int, default=100)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--synthetic", action="store_true",
                    help="force synthetic data (pipeline test)")
    ap.add_argument("--backends", nargs="+", default=["eager"],
                    choices=["eager", "trt_onnx", "trt_torch"])
    ap.add_argument("--precisions", nargs="+", default=["fp16"],
                    choices=["fp32", "fp16", "int8"])
    ap.add_argument("--prune-layer", type=int, default=3,
                    help="layer index for single-layer pruning (~25% depth)")
    ap.add_argument("--protected", type=int, default=None,
                    help="num special tokens; default inferred from model")
    ap.add_argument("--tome-r", nargs="*", type=int, default=[8, 12, 16])
    ap.add_argument("--single-R", nargs="*", type=int, default=[60, 100, 140])
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--acc-batches", type=int, default=None,
                    help="limit accuracy eval batches (None = full val)")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="skip pretrained download (offline pipeline test)")
    ap.add_argument("--ckpt", default=None,
                    help="path to fine-tuned checkpoint to load before pruning")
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
        data_root, "val", batch_size=max(args.batch, 32),
        img_size=img_size, num_classes=args.num_classes,
    )

    configs = build_configs(args, total_tokens)
    results = {
        "model": args.model, "batch": args.batch, "img_size": img_size,
        "total_tokens": total_tokens, "protected": protected,
        "prune_layer": args.prune_layer, "device": args.device,
        "configs": [],
    }

    for cfg in configs:
        print(f"\n=== {cfg['label']} ===")
        entry = {"label": cfg["label"], "method": cfg["method"], "param": cfg["param"]}

        # FLOPs + accuracy (device-independent; measure once in eager)
        model = make_pruned(args.model, args.num_classes, cfg["method"],
                            cfg["param"], args.prune_layer, protected)
        entry["gflops"] = measure.flops(model, sample)
        try:
            entry["accuracy"] = measure.accuracy(
                model, loader, args.device, max_batches=args.acc_batches)
        except Exception as e:
            entry["accuracy"] = {"error": str(e)}

        # Eager latency
        if "eager" in args.backends:
            try:
                entry["eager_fp16"] = measure.eager_latency(
                    model.half() if args.device == "cuda" else model,
                    sample.half() if args.device == "cuda" else sample,
                    args.warmup, args.iters, args.device)
            except Exception as e:
                entry["eager_fp16"] = {"error": str(e)}

        # TensorRT (ONNX path)
        if "trt_onnx" in args.backends:
            from deploy_pruning.deploy import tensorrt_onnx as T
            os.makedirs("engines", exist_ok=True)
            onnx_path = f"engines/{cfg['label']}.onnx"
            try:
                T.export_onnx(make_pruned(args.model, args.num_classes, cfg["method"],
                                          cfg["param"], args.prune_layer, protected),
                              sample, onnx_path)
                for prec in args.precisions:
                    eng = f"engines/{cfg['label']}_{prec}.engine"
                    calib = None
                    if prec == "int8":
                        calib = list(datasets.calibration_batches(
                            data_root, n_batches=16, batch_size=args.batch,
                            img_size=img_size, num_classes=args.num_classes))
                    T.build_engine_api(onnx_path, eng, prec, calib_batches=calib,
                                       calib_cache=f"engines/{cfg['label']}.cache")
                    runner = T.TRTRunner(eng)
                    entry[f"trt_onnx_{prec}"] = runner.latency_ms(
                        sample, args.warmup, args.iters)
                    if prec == "int8":
                        entry[f"trt_onnx_{prec}_layers"] = T.verify_int8_layers(eng)
            except Exception as e:
                entry["trt_onnx_error"] = str(e)

        # TensorRT (torch-tensorrt path)
        if "trt_torch" in args.backends:
            from deploy_pruning.deploy import torch_trt as TT
            try:
                for prec in args.precisions:
                    compiled = TT.compile_torch_trt(
                        make_pruned(args.model, args.num_classes, cfg["method"],
                                    cfg["param"], args.prune_layer, protected),
                        sample, precision=prec)
                    entry[f"trt_torch_{prec}"] = TT.torch_trt_latency(
                        compiled, sample, args.warmup, args.iters)
            except Exception as e:
                entry["trt_torch_error"] = str(e)

        results["configs"].append(entry)
        print(json.dumps(entry, indent=2, default=str))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
