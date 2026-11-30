"""Datasets and loaders for the processed dataset made by scripts/build_dataset.py."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


class LabeledFolder(Dataset):
    """root/<class>/*.jpg with a FIXED class list, so every split uses the same
    label indices even if a class happens to be missing from one split."""

    def __init__(self, root: Path, classes: list[str], transform):
        self.classes = list(classes)
        self.transform = transform
        self.samples = []
        for idx, cls in enumerate(self.classes):
            d = Path(root) / cls
            if d.is_dir():
                self.samples += [(p, idx) for p in _images(d)]
        if not self.samples:
            raise FileNotFoundError(f"no images under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return self.transform(Image.open(path).convert("RGB")), y


class UnlabeledFolder(Dataset):
    """Flat folder of target images. Returns images only: no labels exist here."""

    def __init__(self, root: Path, transform):
        self.paths = _images(Path(root))
        self.transform = transform
        if not self.paths:
            raise FileNotFoundError(f"no images under {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def discover_classes(data_dir: Path) -> list[str]:
    return sorted(d.name for d in (Path(data_dir) / "source_train").iterdir() if d.is_dir())


def train_transform(size: int):
    # no Normalize: models normalise internally so FFT ops see raw [0, 1] pixels
    return T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
                      T.RandomHorizontalFlip(), T.ToTensor()])


def eval_transform(size: int):
    return T.Compose([T.Resize((size, size)), T.ToTensor()])


def make_loaders(data_dir, image_size: int, batch_size: int, num_workers: int, seed: int):
    data_dir = Path(data_dir)
    classes = discover_classes(data_dir)
    g = torch.Generator().manual_seed(seed)
    src_train = LabeledFolder(data_dir / "source_train", classes, train_transform(image_size))
    tgt_train = UnlabeledFolder(data_dir / "target_train", train_transform(image_size))
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=num_workers > 0)
    loaders = {
        "source_train": DataLoader(src_train, batch_size, shuffle=True, generator=g,
                                   drop_last=len(src_train) > batch_size, **kw),
        "target_train": DataLoader(tgt_train, batch_size, shuffle=True, generator=g,
                                   drop_last=len(tgt_train) > batch_size, **kw),
        "source_val": DataLoader(LabeledFolder(data_dir / "source_val", classes, eval_transform(image_size)),
                                 batch_size, shuffle=False, **kw),
        "target_test": DataLoader(LabeledFolder(data_dir / "target_test", classes, eval_transform(image_size)),
                                  batch_size, shuffle=False, **kw),
    }
    return loaders, classes


def forever(loader):
    """Cycle a loader endlessly (the target loader is usually shorter or longer
    than the source one; we pair batches by step)."""
    while True:
        yield from loader
