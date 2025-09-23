#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from torchvision import datasets, models
from tqdm import tqdm


def build_loaders(root: Path, size: int = 128, batch: int = 64, augment: bool = False):
    if augment:
        transform = T.Compose([
            T.RandomResizedCrop(size, scale=(0.8, 1.0)),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.RandomHorizontalFlip(p=0.3),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        transform = T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    dataset = datasets.ImageFolder(root=str(root), transform=transform)
    total = len(dataset)
    train_size = int(total * 0.9)
    val_size = total - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch // 2 or 1, shuffle=False, num_workers=2)
    return dataset.classes, train_loader, val_loader


def create_model(arch: str, num_classes: int, pretrained: bool = True):
    arch = arch.lower()
    try:
        if arch == "resnet18":
            model = models.resnet18(weights=(models.ResNet18_Weights.DEFAULT if pretrained else None))
        elif arch == "resnet50":
            model = models.resnet50(weights=(models.ResNet50_Weights.DEFAULT if pretrained else None))
        else:
            model = models.resnet101(weights=(models.ResNet101_Weights.DEFAULT if pretrained else None))
    except Exception as e:
        # 网络受限或证书问题时，回退为不加载预训练
        print("加载预训练权重失败，回退为随机初始化：", e)
        if arch == "resnet18":
            model = models.resnet18(weights=None)
        elif arch == "resnet50":
            model = models.resnet50(weights=None)
        else:
            model = models.resnet101(weights=None)
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, num_classes)
    return model


def main():
    parser = argparse.ArgumentParser(description="训练图标分类模型（ResNet）")
    parser.add_argument("--data", default="classify_images", type=Path)
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50", "resnet101"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="models", type=Path)
    parser.add_argument("--no-onnx", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true", help="不加载预训练权重（离线/无网环境建议开启）")
    parser.add_argument("--augment", action="store_true", help="启用数据增强（建议合成或样本少时使用）")
    parser.add_argument("--export-only", action="store_true", help="仅加载最优权重并导出 ONNX，不进行训练")
    args = parser.parse_args()
    # 解析设备：避免在默认值处引用 torch（函数内有 import torch.onnx 会导致局部遮蔽）
    if args.device is None:
        if torch.cuda.is_available():
            args.device = "cuda:0"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"

    classes, train_loader, val_loader = build_loaders(args.data, batch=args.batch, augment=args.augment)
    model = create_model(args.arch, num_classes=len(classes), pretrained=not args.no_pretrained).to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.export_only:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
        loss_fn = nn.CrossEntropyLoss()

        best_acc = 0.0
        for epoch in range(args.epochs):
            model.train()
            total, correct, total_loss = 0, 0, 0.0
            for x, y in tqdm(train_loader, desc=f"Train {epoch}"):
                x, y = x.to(args.device), y.to(args.device)
                out = model(x)
                loss = loss_fn(out, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * x.size(0)
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                total += x.size(0)
            train_acc = correct / max(1, total)

            model.eval()
            v_total, v_correct, v_loss = 0, 0, 0.0
            with torch.no_grad():
                for x, y in tqdm(val_loader, desc=f"Eval  {epoch}"):
                    x, y = x.to(args.device), y.to(args.device)
                    out = model(x)
                    loss = loss_fn(out, y)
                    v_loss += float(loss.item()) * x.size(0)
                    pred = out.argmax(1)
                    v_correct += (pred == y).sum().item()
                    v_total += x.size(0)
            val_acc = v_correct / max(1, v_total)
            scheduler.step()
            print(f"epoch {epoch}: train_acc={train_acc:.3f} val_acc={val_acc:.3f}")

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), args.out / "best_classifier.pt")

    # 保存类别名称
    with open(args.out / "classes.txt", "w", encoding="utf-8") as f:
        for name in classes:
            f.write(name + "\n")

    # 在导出之前始终优先加载最佳权重（若存在）
    best_pt = args.out / "best_classifier.pt"
    if best_pt.exists():
        try:
            state = torch.load(best_pt, map_location=args.device)
            if isinstance(state, dict) and "state_dict" in state:
                model.load_state_dict(state["state_dict"])  # 兼容旧式checkpoint
            else:
                model.load_state_dict(state)
            print("已加载最佳权重进行导出：", best_pt)
        except Exception as e:
            print("加载最佳权重失败，继续使用当前模型：", e)

    if not args.no_onnx:
        try:
            import importlib
            torch_onnx = importlib.import_module("torch.onnx")
            dummy = torch.randn(1, 3, 128, 128).to(args.device)
            torch_onnx.export(
                model,
                dummy,
                str(args.out / "best_classifier.onnx"),
                opset_version=17,
                input_names=["input"],
                output_names=["output"],
            )
            print(f"ONNX 已导出到 {args.out / 'best_classifier.onnx'}")
        except Exception as e:
            print("ONNX 导出失败：", e)


if __name__ == "__main__":
    main()
