"""Train a land-cover classifier on EuroSAT RGB.

    python -m eurosat.train --model resnet18 --epochs 10
    python -m eurosat.train --model smallcnn --epochs 20      # from-scratch baseline
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import download, make_loaders
from .model import build_model


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None, max_batches=None):
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for b, (x, y) in enumerate(loader):
            if max_batches and b >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data", help="download/extract directory, or an existing image root")
    p.add_argument("--model", default="resnet18", choices=["resnet18", "smallcnn"])
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--train-frac", type=float, default=1.0, help="use only this fraction of training data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="runs")
    p.add_argument("--max-batches", type=int, default=None, help="debug: cap batches per epoch")
    a = p.parse_args(argv)

    seed_everything(a.seed)
    device = pick_device(a.device)
    root = download(a.data)
    L = make_loaders(root, a.batch_size, seed=a.seed, num_workers=a.workers, augment=not a.no_augment)

    if a.train_frac < 1.0:  # learning-curve experiments: same val/test, less training data
        from torch.utils.data import DataLoader, Subset
        ds = L.train.dataset
        n = max(len(L.classes), int(len(ds) * a.train_frac))
        idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.seed))[:n].tolist()
        L.train = DataLoader(Subset(ds, idx), batch_size=a.batch_size, shuffle=True, num_workers=a.workers)

    model = build_model(a.model, len(L.classes), pretrained=not a.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs * (min(len(L.train), a.max_batches) if a.max_batches else len(L.train))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=a.lr, total_steps=max(steps, 1))

    run_name = f"{a.model}{'' if a.model == 'smallcnn' or not a.no_pretrained else '-scratch'}" \
               f"{'-noaug' if a.no_augment else ''}{f'-frac{a.train_frac}' if a.train_frac < 1 else ''}-s{a.seed}"
    out = Path(a.out) / run_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  train={len(L.train.dataset)}  val={len(L.val.dataset)}  test={len(L.test.dataset)}")

    history, best = [], -1.0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, L.train, device, criterion, optimizer, scheduler, a.max_batches)
        va_loss, va_acc = run_epoch(model, L.val, device, criterion, max_batches=a.max_batches)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc,
                            seconds=round(time.time() - t0, 1)))
        print(f"epoch {epoch:2d}  train {tr_loss:.3f}/{tr_acc:.4f}  val {va_loss:.3f}/{va_acc:.4f}  "
              f"({history[-1]['seconds']}s)")
        if va_acc > best:  # model selection on VAL only; test is touched once, in evaluate.py
            best = va_acc
            torch.save(dict(state_dict=model.state_dict(), model=a.model, classes=L.classes,
                            mean=L.mean, std=L.std, seed=a.seed, epoch=epoch, args=vars(a)), out / "best.pt")

    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"best val acc {best:.4f}  ->  {out / 'best.pt'}")
    return out


if __name__ == "__main__":
    main()
