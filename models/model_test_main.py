from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sfl.models.deit_tiny_model import deit_tiny_patch16_224, load_official_deit_tiny_weights


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DeiT-Tiny on CIFAR-10")
    parser.add_argument("--data-dir", default="data", help="CIFAR-10 root directory")
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if missing")
    parser.add_argument("--output-dir", default="runs/deit_tiny_cifar10", help="Output directory")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--img-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--drop-rate", type=float, default=0.0)
    parser.add_argument("--attn-drop-rate", type=float, default=0.0)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--pretrained", action="store_true", help="Load official DeiT-Tiny weights")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=0, help="Save checkpoint every N epochs; 0 disables")
    parser.add_argument("--resume", default="", help="Path to checkpoint to resume from")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_transforms(img_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    if img_size == 32:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
    else:
        padding = max(img_size // 8, 1)
        train_transform = transforms.Compose(
            [
                transforms.Resize(img_size),
                transforms.RandomCrop(img_size, padding=padding),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )

    test_transform = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_transform, test_transform


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    train_transform, test_transform = build_transforms(args.img_size)
    train_set = datasets.CIFAR10(
        root=args.data_dir,
        train=True,
        download=args.download,
        transform=train_transform,
    )
    test_set = datasets.CIFAR10(
        root=args.data_dir,
        train=False,
        download=args.download,
        transform=test_transform,
    )

    if args.max_train_samples is not None:
        train_set = Subset(train_set, range(min(args.max_train_samples, len(train_set))))
    if args.max_test_samples is not None:
        test_set = Subset(test_set, range(min(args.max_test_samples, len(test_set))))

    pin_memory = args.device.startswith("cuda")
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def build_model(args: argparse.Namespace) -> nn.Module:
    model = deit_tiny_patch16_224(
        img_size=args.img_size,
        patch_size=args.patch_size,
        num_classes=10,
        drop_rate=args.drop_rate,
        attn_drop_rate=args.attn_drop_rate,
        drop_path_rate=args.drop_path_rate,
    )
    if args.pretrained:
        info = load_official_deit_tiny_weights(model, strict=False)
        print(f"Loaded official DeiT-Tiny weights: {info}")
    return model


def accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    pred = output.argmax(dim=1)
    return pred.eq(target).float().mean().item() * 100.0


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        output = model(images)
        loss = criterion(output, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += output.argmax(dim=1).eq(targets).sum().item()
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples * 100.0


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        output = model(images)
        loss = criterion(output, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += output.argmax(dim=1).eq(targets).sum().item()
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples * 100.0


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_acc: float,
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_acc": best_acc,
            "args": vars(args),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> tuple[int, float]:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return int(checkpoint["epoch"]) + 1, float(checkpoint.get("best_acc", 0.0))


def append_log(path: Path, row: dict[str, float | int]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "metrics.csv"

    device = torch.device(args.device)
    train_loader, test_loader = build_loaders(args)
    model = build_model(args).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 1
    best_acc = 0.0
    if args.resume:
        start_epoch, best_acc = load_checkpoint(
            Path(args.resume),
            model,
            optimizer,
            scheduler,
            device,
        )

    print(f"Device: {device}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Model: DeiT-Tiny img_size={args.img_size}, patch_size={args.patch_size}")

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - start
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "seconds": elapsed,
        }
        append_log(log_path, row)

        if test_acc > best_acc:
            best_acc = test_acc
            save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, epoch, best_acc, args)

        save_checkpoint(output_dir / "last.pt", model, optimizer, scheduler, epoch, best_acc, args)
        if args.save_every and epoch % args.save_every == 0:
            save_checkpoint(
                output_dir / f"epoch_{epoch:04d}.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_acc,
                args,
            )

        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"lr={lr:.6g} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.2f} "
            f"best={best_acc:.2f} time={elapsed:.1f}s"
        )


if __name__ == "__main__":
    main()
