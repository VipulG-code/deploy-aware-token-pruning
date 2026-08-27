#!/usr/bin/env python3
"""
Fine-grained TRT latency sweep for ViT-Base (and optionally DeiT-Small).

PURPOSE
-------
Validate the observed 16 ms spike at n_keep=196 for ViT-Base.
Run this BEFORE committing to any research narrative about discontinuities.

METHODOLOGY DECISIONS
---------------------
1. Engine build is completely separated from timing.
   All engines are built first, then all engines are timed.
   Timing never includes build time.

2. We measure 5 independent runs per token count and report
   min / median / p10 / p90 and inter-run coefficient of variation.
   A real discontinuity will have consistent min and median across runs.
   A measurement artifact will show high inter-run variance.

3. Timing uses CUDA events wrapping execute_async_v3 only.
   Host-device transfer is excluded (same as existing experiments).
   Token selection overhead is ALSO excluded (consistent with prior runs).
   We note this explicitly so results are comparable.

4. We delete any existing cached engine before each build to ensure
   each measurement comes from a freshly compiled engine.

5. We report the raw numbers. We do NOT interpret them here.

USAGE
-----
cd ~/deploy_aware_pruning && source .venv/bin/activate

# Validate ViT-Base spike (primary experiment):
python fine_sweep.py \
    --model vit_base \
    --ckpt ckpt/vit_base_in100.pth \
    --batch 4 \
    --n-values 196 192 188 184 180 176 172 168 164 160 152 144 136 128 120 112 104 96 88 80 72 64 \
    --runs 3 \
    --warmup 50 --iters 1000 \
    --out results/vit_base_fine_sweep.json

# Cross-check DeiT-Small (does it also have structure?):
python fine_sweep.py \
    --model deit_small \
    --ckpt ckpt/deit_small_in100.pth \
    --batch 4 \
    --n-values 196 192 188 184 180 176 172 168 164 160 152 144 136 128 120 112 104 96 88 80 72 64 \
    --runs 3 \
    --warmup 50 --iters 1000 \
    --out results/deit_small_fine_sweep.json

EXPECTED RUNTIME
----------------
~35 min for ViT-Base (22 token counts x 3 runs, each run ~30s engine build + ~40s timing)
~25 min for DeiT-Small (lighter model, faster build)

INTERPRETING RESULTS
--------------------
Look at the output JSON:
- If spike is real: median at n_keep=196 will be 3-5x higher than n_keep=160,
  consistently across all 3 runs, with low inter-run CV.
- If spike is an artifact: median will vary substantially between runs,
  or the spike will not appear in all 3 runs.
"""
from __future__ import annotations
import argparse, json, os, sys, time, statistics
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from deploy_pruning.models import build as M
from deploy_pruning.pruning import pruners
from deploy_pruning.deploy import tensorrt_onnx as T

# ── helpers ──────────────────────────────────────────────────────────────────

def build_pruned_model(model_name, num_classes, n_keep, total_tokens,
                       prune_layer, protected, ckpt_path):
    """Build a fresh model+pruner for a given n_keep."""
    model = M.build_model(model_name, num_classes=num_classes, pretrained=True)
    if ckpt_path:
        model = M.load_finetuned(model, ckpt_path)
    R = total_tokens - n_keep
    if R > 0:
        model = pruners.apply_single_layer_prune(model, prune_layer, R, protected)
    return model


def build_engine(model, sample, n_keep, precision, engine_dir):
    """
    Build a TRT engine for a given (model, n_keep).
    Deletes any existing engine first to avoid cache hits.
    Returns engine path.
    """
    os.makedirs(engine_dir, exist_ok=True)
    onnx_path = os.path.join(engine_dir, f"n{n_keep}.onnx")
    eng_path  = os.path.join(engine_dir, f"n{n_keep}_{precision}.engine")

    # Delete existing engine to force fresh build
    if os.path.exists(eng_path):
        os.remove(eng_path)

    # ONNX export
    T.export_onnx(model, sample, onnx_path)

    # Build
    t0 = time.time()
    T.build_engine_api(onnx_path, eng_path, precision)
    build_sec = time.time() - t0
    print(f"    engine build: {build_sec:.1f}s  →  {eng_path}")
    return eng_path


def time_engine(eng_path, sample, warmup, iters):
    """
    Time a pre-built engine. Returns sorted list of per-iteration ms values.
    Engine build is NOT included — we load the serialised engine directly.
    """
    runner = T.TRTRunner(eng_path)
    # We call the internal timing loop but capture raw times for statistics
    # Patch: replicate latency_ms internals to get full distribution
    from cuda.bindings import runtime as cudart
    arr = sample.contiguous().cpu().numpy().astype(np.float32)

    cudart_ok = True
    try:
        in_name  = runner.engine.get_tensor_name(0)
        out_name = runner.engine.get_tensor_name(runner.engine.num_io_tensors - 1)
        runner.context.set_input_shape(in_name, arr.shape)
        out_shape = tuple(runner.context.get_tensor_shape(out_name))
        h_out = np.empty(out_shape, dtype=np.float32)
        err, d_in  = cudart.cudaMalloc(arr.nbytes);  assert int(err) == 0
        err, d_out = cudart.cudaMalloc(h_out.nbytes); assert int(err) == 0
        runner.context.set_tensor_address(in_name,  int(d_in))
        runner.context.set_tensor_address(out_name, int(d_out))
    except Exception as e:
        print(f"  IO setup failed: {e}"); raise

    H2D = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
    err, stream = cudart.cudaStreamCreate(); assert int(err) == 0

    # Warmup
    for _ in range(warmup):
        cudart.cudaMemcpyAsync(d_in, arr.ctypes.data, arr.nbytes, H2D, stream)
        runner.context.execute_async_v3(int(stream))
        cudart.cudaStreamSynchronize(stream)

    # Timed iterations
    err, ev_start = cudart.cudaEventCreate(); assert int(err) == 0
    err, ev_end   = cudart.cudaEventCreate(); assert int(err) == 0
    times = []
    for _ in range(iters):
        cudart.cudaMemcpyAsync(d_in, arr.ctypes.data, arr.nbytes, H2D, stream)
        cudart.cudaEventRecord(ev_start, stream)
        runner.context.execute_async_v3(int(stream))
        cudart.cudaEventRecord(ev_end, stream)
        cudart.cudaEventSynchronize(ev_end)
        err, ms = cudart.cudaEventElapsedTime(ev_start, ev_end)
        times.append(float(ms))

    cudart.cudaFree(d_in); cudart.cudaFree(d_out)
    return sorted(times)


def summarise(times):
    n = len(times)
    return {
        "min_ms":    times[0],
        "p10_ms":    times[int(0.10 * n)],
        "median_ms": times[n // 2],
        "p90_ms":    times[int(0.90 * n)],
        "p95_ms":    times[int(0.95 * n)],
        "mean_ms":   statistics.fmean(times),
        "std_ms":    statistics.stdev(times),
        "iters":     n,
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Fine-grained TRT latency sweep")
    ap.add_argument("--model",       default="vit_base")
    ap.add_argument("--ckpt",        default=None)
    ap.add_argument("--num-classes", type=int, default=100)
    ap.add_argument("--batch",       type=int, default=4)
    ap.add_argument("--precision",   default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--n-values",    nargs="+", type=int,
                    default=[196,192,188,184,180,176,172,168,164,160,
                             152,144,136,128,120,112,104,96,88,80,72,64])
    ap.add_argument("--prune-layer", type=int, default=3)
    ap.add_argument("--runs",        type=int, default=3,
                    help="independent timing runs per token count")
    ap.add_argument("--warmup",      type=int, default=50)
    ap.add_argument("--iters",       type=int, default=1000)
    ap.add_argument("--engine-dir",  default="engines/fine_sweep")
    ap.add_argument("--out",         required=True)
    args = ap.parse_args()

    img_size   = M.img_size_for(args.model)
    protected  = M.special_token_count(args.model)
    total_toks = M.num_patch_tokens(args.model, img_size) + protected
    sample     = torch.randn(args.batch, 3, img_size, img_size)

    print(f"\nModel: {args.model}  |  batch={args.batch}  |  precision={args.precision}")
    print(f"Token counts: {args.n_values}")
    print(f"Runs per token count: {args.runs}  |  iters per run: {args.iters}")
    print(f"\n{'='*60}")
    print("PHASE 1: Building all engines first (excluded from timing)")
    print('='*60)

    engine_paths = {}
    for n in args.n_values:
        print(f"\n  n_keep={n}  (R={total_toks - n})")
        model = build_pruned_model(args.model, args.num_classes, n,
                                   total_toks, args.prune_layer,
                                   protected, args.ckpt)
        eng = build_engine(model, sample, n, args.precision, args.engine_dir)
        engine_paths[n] = eng

    print(f"\n{'='*60}")
    print("PHASE 2: Timing all engines (build time completely excluded)")
    print('='*60)

    results = {}
    for n in args.n_values:
        print(f"\n  n_keep={n}")
        run_summaries = []
        all_times = []
        for run_idx in range(args.runs):
            print(f"    run {run_idx+1}/{args.runs} ...", end=" ", flush=True)
            times = time_engine(engine_paths[n], sample, args.warmup, args.iters)
            s = summarise(times)
            run_summaries.append(s)
            all_times.extend(times)
            print(f"min={s['min_ms']:.3f}ms  median={s['median_ms']:.3f}ms")

        # Cross-run statistics: how stable is the median across runs?
        medians = [s["median_ms"] for s in run_summaries]
        mins    = [s["min_ms"]    for s in run_summaries]
        cv_median = (statistics.stdev(medians) / statistics.fmean(medians) * 100
                     if len(medians) > 1 else 0.0)

        results[n] = {
            "n_keep": n,
            "R": total_toks - n,
            "runs": run_summaries,
            "pooled": summarise(sorted(all_times)),
            "cross_run": {
                "median_of_medians": statistics.median(medians),
                "median_of_mins":    statistics.median(mins),
                "cv_median_pct":     cv_median,   # <5% = stable, >20% = noisy
                "range_ms":          max(medians) - min(medians),
            },
        }
        print(f"    → pooled median={results[n]['pooled']['median_ms']:.3f}ms  "
              f"  CV={cv_median:.1f}%")

    # Summary table
    print(f"\n{'='*60}")
    print("SUMMARY TABLE (pooled across all runs)")
    print(f"{'='*60}")
    print(f"{'n_keep':>8}  {'R':>5}  {'min_ms':>8}  {'median_ms':>10}  {'CV%':>6}")
    print("-" * 50)
    for n in args.n_values:
        r = results[n]
        cr = r["cross_run"]
        print(f"{n:>8}  {r['R']:>5}  "
              f"{cr['median_of_mins']:>8.3f}  "
              f"{cr['median_of_medians']:>10.3f}  "
              f"{cr['cv_median_pct']:>6.1f}%")

    # Save
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    output = {
        "model": args.model, "batch": args.batch,
        "precision": args.precision,
        "warmup": args.warmup, "iters_per_run": args.iters,
        "runs_per_n": args.runs,
        "methodology": (
            "CUDA-event timing of execute_async_v3 only. "
            "Engine build excluded: all engines built in Phase 1, "
            "then timed in Phase 2. "
            "Token selection overhead excluded (consistent with prior runs). "
            "Multiple independent runs to assess measurement stability."
        ),
        "results": {str(n): results[n] for n in args.n_values},
    }
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote {args.out}")
    print("\nINTERPRETATION GUIDE:")
    print("  CV% < 5%  : measurement is stable (real phenomenon)")
    print("  CV% 5-15% : moderate variance (possible real, possibly noise)")
    print("  CV% > 20% : high variance (likely measurement artifact)")
    print("\nSpike validation:")
    n196 = results[196]["cross_run"]["median_of_medians"]
    n160 = results[160]["cross_run"]["median_of_medians"]
    ratio = n196 / n160
    cv196 = results[196]["cross_run"]["cv_median_pct"]
    print(f"  n=196 median: {n196:.3f} ms  (CV={cv196:.1f}%)")
    print(f"  n=160 median: {n160:.3f} ms")
    print(f"  Ratio 196/160: {ratio:.2f}x")
    if ratio > 1.5 and cv196 < 15:
        print("  → SPIKE IS REAL AND STABLE")
    elif ratio > 1.5 and cv196 >= 15:
        print("  → Large ratio but high variance — UNRELIABLE, rerun on bare Linux")
    else:
        print("  → No significant spike at n=196")


if __name__ == "__main__":
    main()
