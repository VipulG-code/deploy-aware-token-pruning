#!/usr/bin/env python
"""Fine-tune the classifier head (and optionally backbone) on ImageNet-100.

The pretrained timm checkpoints are ImageNet-1K. For reportable ImageNet-100
accuracy you adapt the head. A few epochs of head-only fine-tuning is enough
for a credible study; full fine-tuning is optional.

Note: pruning is training-free in this project, so you fine-tune the UNPRUNED
model once, save the checkpoint, then load it for all pruned-inference configs.

Usage:
  python scripts/finetune_imagenet100.py --model deit_small \
      --data-root /data/imagenet100 --epochs 5 --out ckpt/deit_small_in100.pth
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from deploy_pruning.models import build as M
from deploy_pruning.data import datasets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deit_small")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--num-classes", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--full-finetune", action="store_true",
                    help="train whole backbone, not just head")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    img_size = M.img_size_for(args.model)
    model = M.build_model(args.model, num_classes=args.num_classes, pretrained=True)
    model = model.to(args.device)

    if not args.full_finetune:
        for n, p in model.named_parameters():
            p.requires_grad = ("head" in n)

    train_loader, _ = datasets.get_loader(
        args.data_root, "train", batch_size=args.batch, img_size=img_size,
        num_classes=args.num_classes, shuffle=True)
    val_loader, _ = datasets.get_loader(
        args.data_root, "val", batch_size=args.batch, img_size=img_size,
        num_classes=args.num_classes)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    crit = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(args.device), y.to(args.device)
            opt.zero_grad()
            out = model(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            loss = crit(out, y)
            loss.backward()
            opt.step()
            running += loss.item()
            if i % 50 == 0:
                print(f"epoch {epoch} it {i} loss {running / (i + 1):.4f}")
        sched.step()

        # quick val
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(args.device), y.to(args.device)
                out = model(x)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                correct += out.argmax(1).eq(y).sum().item()
                total += y.size(0)
        print(f"epoch {epoch} val top1 {100 * correct / max(total,1):.2f}%")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"model": args.model, "state_dict": model.state_dict(),
                "num_classes": args.num_classes}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
