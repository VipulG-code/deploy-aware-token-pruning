"""Dataset utilities.

Primary target: ImageNet-100 (a 100-class subset of ImageNet-1K).
We deliberately support a synthetic fallback so the *entire* harness
(latency measurement, FLOPs, export, schedule selection) can be exercised
end-to-end on a machine without the gated dataset. Accuracy numbers from
the synthetic set are meaningless and the code warns loudly about this.

ImageNet-100 directory layout expected (standard ImageFolder):

    <root>/
        train/
            n01440764/ *.JPEG
            ...
        val/
            n01440764/ *.JPEG
            ...

The list of 100 class wnids used in most ImageNet-100 papers is in
`imagenet100_classes.txt` (you provide it; a common version ships with the
DeiT / ToMe community repos). If absent we just take the first 100 folders
sorted, which is fine for a self-consistent study as long as you are
consistent across runs.
"""
from __future__ import annotations

import os
import warnings
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

try:
    import torchvision.transforms as T
    from torchvision.datasets import ImageFolder
    _HAS_TV = True
except Exception:  # pragma: no cover
    _HAS_TV = False


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(img_size: int = 224, train: bool = False):
    if not _HAS_TV:
        raise RuntimeError("torchvision is required for real-data transforms")
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    resize = int(img_size / 0.875)
    return T.Compose([
        T.Resize(resize),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class SyntheticImageNet(Dataset):
    """Random tensors shaped like ImageNet. For pipeline testing only."""

    def __init__(self, n: int = 512, img_size: int = 224, num_classes: int = 100):
        self.n = n
        self.img_size = img_size
        self.num_classes = num_classes
        warnings.warn(
            "Using SyntheticImageNet: accuracy numbers are MEANINGLESS. "
            "Point --data-root at real ImageNet-100 for reportable accuracy.",
            stacklevel=2,
        )

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        g = torch.Generator().manual_seed(idx)
        x = torch.randn(3, self.img_size, self.img_size, generator=g)
        y = int(torch.randint(0, self.num_classes, (1,), generator=g).item())
        return x, y


def get_dataset(
    data_root: Optional[str],
    split: str = "val",
    img_size: int = 224,
    synthetic_n: int = 512,
    num_classes: int = 100,
) -> Dataset:
    """Return a dataset. Falls back to synthetic if data_root is None/missing."""
    if data_root is None or not os.path.isdir(os.path.join(data_root, split)):
        if data_root is not None:
            warnings.warn(
                f"data_root/{split} not found at {data_root!r}; using synthetic.",
                stacklevel=2,
            )
        return SyntheticImageNet(synthetic_n, img_size, num_classes)
    if not _HAS_TV:
        raise RuntimeError("torchvision required to load real ImageFolder data")
    tfm = build_transforms(img_size, train=(split == "train"))
    return ImageFolder(os.path.join(data_root, split), transform=tfm)


def get_loader(
    data_root: Optional[str],
    split: str = "val",
    batch_size: int = 64,
    img_size: int = 224,
    num_workers: int = 4,
    synthetic_n: int = 512,
    num_classes: int = 100,
    shuffle: bool = False,
) -> Tuple[DataLoader, Dataset]:
    ds = get_dataset(data_root, split, img_size, synthetic_n, num_classes)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return loader, ds


def calibration_batches(
    data_root: Optional[str],
    n_batches: int = 16,
    batch_size: int = 8,
    img_size: int = 224,
    num_classes: int = 100,
):
    """Yield tensors for INT8 calibration (no labels needed)."""
    loader, _ = get_loader(
        data_root,
        split="val",
        batch_size=batch_size,
        img_size=img_size,
        synthetic_n=n_batches * batch_size,
        num_classes=num_classes,
    )
    for i, (x, _) in enumerate(loader):
        if i >= n_batches:
            break
        yield x
