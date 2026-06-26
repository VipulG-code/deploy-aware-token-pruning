# Does Hardware-Aware Token Pruning Survive Deployment?

An empirical study of whether GPU-tail-effect token-pruning schedules — which
prior work calibrates in **PyTorch eager mode** — still hold after the model is
compiled to **TensorRT** and quantized to **INT8**, on a single RTX 3060.

## The research question (and why it's open)

- **Eliopoulos et al. 2024** ("Reducing ViT Latency via GPU Tail Effect") choose
  a token-pruning schedule by measuring the latency staircase `L(n)` and picking
  the token count that best trades latency vs. accuracy. **All their latency is
  PyTorch eager.** They never export to TensorRT and never quantize. Both are
  listed as future work.
- **SqueezeBits 2025** show native TensorRT INT8 often leaves ViT attention in
  floating point → no speedup, because TRT can't fuse attention into INT8 kernels.
- **Nobody** checks whether the eager-calibrated schedule is still optimal after
  TRT+INT8. That's this project.

**Hypotheses**
- **H1** The eager-optimal token count `N_keep*` ≠ the deploy-optimal one.
- **H2** A schedule calibrated on TRT-INT8 latency beats the eager-calibrated
  schedule on the accuracy-vs-*real*-latency Pareto frontier.
- **H3** (stretch) An input-adaptive schedule that snaps each image to one of a
  few pre-compiled TRT token-count "buckets" beats the single static schedule.

This is a **systems + empirical** contribution: not a new pruning algorithm, but
a measured deployment finding plus a corrected schedule. That's the defensible
delta over a crowded field.

## What's in here

```
src/deploy_pruning/
  models/build.py        DeiT-Small / LeViT / MobileViT via timm
  pruning/pruners.py     ToMe (progressive merge) + single-layer prune (EViT-style)
  bench/measure.py       FLOPs, eager latency (CUDA-event timed), accuracy
  schedule/selector.py   tail-effect schedule selection (eager OR deploy-driven)
  deploy/tensorrt_onnx.py  ONNX export -> TRT engine (fp16/int8) + INT8 layer check
  deploy/torch_trt.py      torch-tensorrt direct-compile path (cross-check)
  data/datasets.py       ImageNet-100 loader + synthetic fallback + INT8 calib
scripts/
  run_sweep.py           full FLOPs/eager/TRT/accuracy matrix -> JSON
  compare_schedules.py   builds eager- vs deploy-calibrated schedules (tests H1)
  finetune_imagenet100.py  adapt head to ImageNet-100 for reportable accuracy
  plot_results.py        Pareto + FLOPs-vs-latency figures
configs/                 ready-to-edit experiment configs
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
# Deployment extras — match these to YOUR CUDA/TensorRT (see requirements-deploy.txt):
pip install -r requirements-deploy.txt
```

## Quick smoke test (no GPU, no TensorRT, no dataset)

Verifies the whole pipeline wiring with synthetic data on CPU:

```bash
python scripts/run_sweep.py --model deit_small --synthetic --device cpu \
    --backends eager --precisions fp16 --tome-r 8 --single-R 100 \
    --acc-batches 2 --warmup 2 --iters 5 --out results/smoke.json
```

Accuracy from synthetic data is meaningless (the code warns); this only proves
the harness runs.

## Real experiments (RTX 3060)

1. **Fine-tune head on ImageNet-100** (once):
   ```bash
   python scripts/finetune_imagenet100.py --model deit_small \
       --data-root /data/imagenet100 --epochs 5 --out ckpt/deit_small_in100.pth
   ```

2. **Full sweep, batch 1, eager + TensorRT FP16/INT8:**
   ```bash
   python scripts/run_sweep.py --model deit_small --data-root /data/imagenet100 \
       --batch 1 --backends eager trt_onnx --precisions fp16 int8 \
       --out results/deit_small_b1.json
   ```

3. **Test H1 (the headline experiment):**
   ```bash
   python scripts/compare_schedules.py --model deit_small \
       --data-root /data/imagenet100 --batch 1 --precision int8 \
       --out results/schedule_b1_int8.json
   ```
   Prints e.g. `eager picks n_keep=96; deploy picks n_keep=128; H1 SUPPORTED`.

4. **Figures:**
   ```bash
   python scripts/plot_results.py --in results/deit_small_b1.json \
       --backend trt_onnx --precision int8 --outdir results/figs
   ```

## Notes for writing the paper

- Report **median + IQR** latency, not mean — the tail effect makes it non-Gaussian.
- The `verify_int8_layers()` output (how much of attention TRT actually ran in
  INT8) is itself a result; include the table.
- Single-layer pruning changes token count once → export-friendly. ToMe changes
  it every block → hostile to static TRT shapes. That asymmetry is a finding,
  not an inconvenience; measure and report it.
- Keep `prune_layer` consistent (≈25% depth) across configs for fair comparison.
- If H1 fails (schedules match), that's still publishable: "eager schedules
  transfer to TRT" is non-obvious and useful.

## Primary reference being reproduced/extended
Eliopoulos, Jajal, Davis, Liu, Thiravathukal, Lu. *Reducing Vision Transformer
Latency on Edge Devices via GPU Tail Effect and Training-free Token Pruning.*
arXiv:2407.05941, 2024.
