"""Train all three models on CIFAR-10 with a uniform loop, save the
loss/accuracy history JSON + the best CNN checkpoint.

Run from this directory:
    python train.py --epochs 8

CIFAR-10 will be downloaded to ./data on first run (~170 MB).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import build

SEED = 42
DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def loaders(batch_size: int) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, test_loader)."""
    norm = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        norm,
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), norm])
    train = datasets.CIFAR10(DATA, train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10(DATA, train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=False)
    test_loader = DataLoader(test, batch_size=512, shuffle=False,
                             num_workers=2, pin_memory=False)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    n, n_correct, total_loss = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = crit(logits, yb)
        total_loss += loss.item()
        n_correct += (logits.argmax(dim=1) == yb).sum().item()
        n += yb.size(0)
    return total_loss / n, n_correct / n


def train_one(name: str, epochs: int, batch_size: int, lr: float,
              history_path: Path, ckpt_path: Path | None) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = pick_device()
    print(f"[{name}] device = {device}")
    model = build(name).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] params = {n_params:,}")
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    train_loader, test_loader = loaders(batch_size)
    hist = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "wall_sec": []}
    best_acc = 0.0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        sum_loss, n, n_correct = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            sum_loss += loss.item() * yb.size(0)
            n_correct += (logits.argmax(dim=1) == yb).sum().item()
            n += yb.size(0)
        train_loss, train_acc = sum_loss / n, n_correct / n
        test_loss, test_acc = evaluate(model, test_loader, device)
        wall = time.time() - t0
        hist["train_loss"].append(train_loss)
        hist["train_acc"].append(train_acc)
        hist["test_loss"].append(test_loss)
        hist["test_acc"].append(test_acc)
        hist["wall_sec"].append(wall)
        print(f"  ep {epoch:>2d}/{epochs}  "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f}  "
              f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}  "
              f"({wall:.0f}s)")
        if ckpt_path is not None and test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), ckpt_path)
            hist["best_epoch"] = epoch
    hist["n_params"] = n_params
    hist["final_test_acc"] = hist["test_acc"][-1]
    hist["best_test_acc"] = best_acc if ckpt_path is not None else hist["test_acc"][-1]
    history_path.write_text(json.dumps(hist, indent=2))
    print(f"[{name}] done. best test acc = {hist['best_test_acc']:.3f}")
    return hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    out = Path(__file__).parent
    for name in ["mlp", "cnn", "cnn_dropout"]:
        train_one(
            name=name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            history_path=out / f"history_{name}.json",
            ckpt_path=(out / f"best_{name}.pt") if name == "cnn" else None,
        )


if __name__ == "__main__":
    main()
