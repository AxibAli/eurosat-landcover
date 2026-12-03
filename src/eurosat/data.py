"""EuroSAT RGB data: download, deterministic stratified splits, and transforms."""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

# Official Zenodo record (Helber et al., 2019). The HF mirror is a fallback.
URLS = [
    "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
    "https://huggingface.co/datasets/torchgeo/eurosat/resolve/main/EuroSAT.zip",
]


def channel_stats(base: datasets.ImageFolder, indices: list[int], max_images: int = 3000, seed: int = 0):
    """Per-channel mean/std from TRAINING images only, so nothing leaks from val/test."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(indices, size=min(max_images, len(indices)), replace=False)
    to_t = transforms.ToTensor()
    x = torch.stack([to_t(base[i][0]) for i in pick])  # N,3,H,W
    return tuple(x.mean(dim=(0, 2, 3)).tolist()), tuple(x.std(dim=(0, 2, 3)).tolist())


def find_image_root(root: Path) -> Path | None:
    """Return the directory whose subfolders are the 10 class folders."""
    for p in [root, *root.rglob("*")]:
        if p.is_dir() and (p / "AnnualCrop").is_dir() and (p / "SeaLake").is_dir():
            return p
    return None


def download(root: str | Path = "data") -> Path:
    root = Path(root)
    found = find_image_root(root) if root.exists() else None
    if found:
        return found
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / "EuroSAT_RGB.zip"
    last_err = None
    for url in URLS:
        try:
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, zpath)
            break
        except Exception as e:  # try the next mirror
            last_err = e
    else:
        raise RuntimeError(f"Could not download EuroSAT: {last_err}")
    print("md5:", hashlib.md5(zpath.read_bytes()).hexdigest())
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    found = find_image_root(root)
    if not found:
        raise RuntimeError("Extracted archive but could not find class folders")
    return found


def stratified_split(targets: list[int], val_frac: float, test_frac: float, seed: int):
    """Per-class shuffle so every split keeps the class balance. Deterministic for a seed."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    train, val, test = [], [], []
    for c in np.unique(targets):
        idx = np.flatnonzero(targets == c)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_frac))
        n_val = int(round(len(idx) * val_frac))
        test += idx[:n_test].tolist()
        val += idx[n_test:n_test + n_val].tolist()
        train += idx[n_test + n_val:].tolist()
    return sorted(train), sorted(val), sorted(test)


def build_transforms(mean, std, image_size: int = 64, augment: bool = True):
    norm = transforms.Normalize(mean, std)
    if not augment:
        return transforms.Compose([transforms.Resize(image_size), transforms.ToTensor(), norm])
    # Satellite tiles have no canonical "up": flips and 90-degree rotations are label-preserving.
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        norm,
    ])


class _WithTransform(Dataset):
    def __init__(self, subset: Subset, tf):
        self.subset, self.tf = subset, tf

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        img, y = self.subset[i]
        return self.tf(img), y


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: list[str]
    test_paths: list[str]
    mean: tuple
    std: tuple


def make_loaders(image_root: str | Path, batch_size: int = 128, image_size: int = 64,
                 val_frac: float = 0.1, test_frac: float = 0.2, seed: int = 42,
                 num_workers: int = 2, augment: bool = True) -> Loaders:
    base = datasets.ImageFolder(str(image_root))  # PIL images, no transform
    tr, va, te = stratified_split(base.targets, val_frac, test_frac, seed)
    mean, std = channel_stats(base, tr, seed=seed)
    train_tf = build_transforms(mean, std, image_size, augment)
    eval_tf = build_transforms(mean, std, image_size, augment=False)
    g = torch.Generator().manual_seed(seed)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return Loaders(
        train=DataLoader(_WithTransform(Subset(base, tr), train_tf), shuffle=True, generator=g, **kw),
        val=DataLoader(_WithTransform(Subset(base, va), eval_tf), shuffle=False, **kw),
        test=DataLoader(_WithTransform(Subset(base, te), eval_tf), shuffle=False, **kw),
        classes=base.classes,
        test_paths=[base.samples[i][0] for i in te],
        mean=mean, std=std,
    )
