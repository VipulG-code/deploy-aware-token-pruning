#!/usr/bin/env python
"""Generate the project's figures from a results JSON produced by run_sweep.py.

Figures:
  1. pareto_<backend>.png  -- accuracy (y) vs measured latency (x), one point
     per pruning config, per backend. THE headline figure: shows whether the
     eager-optimal config sits off the deployed Pareto frontier.
  2. flops_vs_latency.png  -- per-config: theoretical FLOPs reduction vs actual
     measured latency reduction. The gap between the diagonal and the points is
     the project's core empirical message.

Usage:
  python scripts/plot_results.py --in results/deit_small_b1.json --outdir results/figs
"""
from __future__ import annotations

import argparse
import json
import os


def latency_of(entry, backend, precision):
    key = f"{backend}_{precision}"
    v = entry.get(key)
    if isinstance(v, dict) and "median_ms" in v:
        return v["median_ms"]
    # eager stored as eager_fp16
    v = entry.get(f"eager_{precision}")
    if isinstance(v, dict) and "median_ms" in v:
        return v["median_ms"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--outdir", default="results/figs")
    ap.add_argument("--backend", default="trt_onnx",
                    help="which latency axis to plot (trt_onnx|eager|trt_torch)")
    ap.add_argument("--precision", default="int8")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(args.inp) as f:
        data = json.load(f)
    os.makedirs(args.outdir, exist_ok=True)

    cfgs = data["configs"]
    base = next((c for c in cfgs if c["method"] == "none"), None)

    # ---- Figure 1: Pareto (accuracy vs measured latency) ----
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in cfgs:
        lat = latency_of(c, args.backend, args.precision)
        acc = c.get("accuracy", {})
        top1 = acc.get("top1") if isinstance(acc, dict) else None
        if lat is None or top1 is None:
            continue
        marker = {"none": "*", "tome": "o", "single_layer": "s"}.get(c["method"], "x")
        ax.scatter(lat, top1, marker=marker, s=90, label=c["label"])
        ax.annotate(c["label"], (lat, top1), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel(f"measured latency [ms] ({args.backend} {args.precision})")
    ax.set_ylabel("Top-1 accuracy [%]")
    ax.set_title(f"{data['model']} (batch {data['batch']}): accuracy vs real latency")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(args.outdir, f"pareto_{args.backend}_{args.precision}.png")
    fig.savefig(p1, dpi=150)
    print("wrote", p1)

    # ---- Figure 2: FLOPs reduction vs latency reduction ----
    if base is not None:
        base_flops = base.get("gflops")
        base_lat = latency_of(base, args.backend, args.precision)
        if base_flops and base_lat:
            fig2, ax2 = plt.subplots(figsize=(6, 6))
            xs, ys, labels = [], [], []
            for c in cfgs:
                if c["method"] == "none":
                    continue
                g = c.get("gflops")
                lat = latency_of(c, args.backend, args.precision)
                if not g or not lat:
                    continue
                flop_red = 100 * (1 - g / base_flops)
                lat_red = 100 * (1 - lat / base_lat)
                xs.append(flop_red)
                ys.append(lat_red)
                labels.append(c["label"])
            ax2.scatter(xs, ys, s=80)
            for x, y, l in zip(xs, ys, labels):
                ax2.annotate(l, (x, y), fontsize=7, xytext=(4, 4),
                             textcoords="offset points")
            lim = max([abs(v) for v in xs + ys] + [1]) * 1.1
            ax2.plot([0, lim], [0, lim], "k--", alpha=0.5,
                     label="ideal (FLOPs cut = latency cut)")
            ax2.set_xlabel("theoretical FLOPs reduction [%]")
            ax2.set_ylabel("measured latency reduction [%]")
            ax2.set_title("Where do FLOPs savings actually go?")
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            fig2.tight_layout()
            p2 = os.path.join(args.outdir, "flops_vs_latency.png")
            fig2.savefig(p2, dpi=150)
            print("wrote", p2)


if __name__ == "__main__":
    main()
