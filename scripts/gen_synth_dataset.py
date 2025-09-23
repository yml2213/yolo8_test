#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List

import cv2
import numpy as np


def imread(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def to_rgb3(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        alpha = (a.astype(np.float32) / 255.0)[..., None]
        rgb = cv2.merge([b, g, r]).astype(np.float32)
        bg = np.full_like(rgb, 255, dtype=np.uint8).astype(np.float32)
        comp = rgb * alpha + bg * (1.0 - alpha)
        return comp.astype(np.uint8)
    return img[:, :, :3]


def rand_bg_crop(big: np.ndarray, size: int) -> np.ndarray:
    h, w = big.shape[:2]
    if min(h, w) < size:
        scale = size / min(h, w)
        big = cv2.resize(big, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        h, w = big.shape[:2]
    y = random.randint(0, h - size)
    x = random.randint(0, w - size)
    patch = big[y : y + size, x : x + size]
    # 轻微模糊，模拟景深
    if random.random() < 0.5:
        k = random.choice([3, 5])
        patch = cv2.GaussianBlur(patch, (k, k), 0)
    return patch


def paste_icon(bg: np.ndarray, icon_rgba: np.ndarray, scale_range=(0.5, 0.8), angle_range=(-15, 15)) -> np.ndarray:
    out = bg.copy()
    H, W = out.shape[:2]
    icon = icon_rgba.copy()
    if icon.ndim == 2:
        icon = cv2.cvtColor(icon, cv2.COLOR_GRAY2BGRA)
    if icon.shape[2] == 3:
        # 合成 alpha
        a = np.full((icon.shape[0], icon.shape[1], 1), 255, np.uint8)
        icon = np.concatenate([icon, a], axis=2)

    # 缩放
    s = random.uniform(*scale_range)
    ih, iw = icon.shape[:2]
    # 既考虑宽也考虑高，确保缩放后能放得下
    scale_w = (W * s) / max(1, iw)
    scale_h = (H * s) / max(1, ih)
    scale = min(scale_w, scale_h, 0.9)  # 不超过背景的 90%
    new_w = max(8, int(iw * scale))
    new_h = max(8, int(ih * scale))
    icon = cv2.resize(icon, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 旋转
    ang = random.uniform(*angle_range)
    M = cv2.getRotationMatrix2D((new_w / 2, new_h / 2), ang, 1.0)
    icon = cv2.warpAffine(icon, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # 位置
    dx = max(0, W - new_w)
    dy = max(0, H - new_h)
    x = random.randint(0, dx) if dx > 0 else 0
    y = random.randint(0, dy) if dy > 0 else 0

    b, g, r, a = cv2.split(icon)
    rgb = cv2.merge([b, g, r]).astype(np.float32)
    alpha = (a.astype(np.float32) / 255.0)[..., None]
    roi = out[y : y + new_h, x : x + new_w].astype(np.float32)
    comp = rgb * alpha + roi * (1.0 - alpha)
    out[y : y + new_h, x : x + new_w] = comp.astype(np.uint8)

    # 颜色扰动
    if random.random() < 0.5:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v = np.clip(v.astype(np.int16) + random.randint(-20, 20), 0, 255).astype(np.uint8)
        s = np.clip(s.astype(np.int16) + random.randint(-10, 10), 0, 255).astype(np.uint8)
        hsv = cv2.merge([h, s, v])
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return out


def build_synth(geetest_root: Path, bank_root: Path, out_dir: Path, per_class: int = 50, size: int = 128) -> None:
    clusters = json.load(open(bank_root / "clusters.json", "r", encoding="utf-8"))
    classes = json.load(open(bank_root / "classes.json", "r", encoding="utf-8"))

    # 背景候选：所有大图
    bigs: List[np.ndarray] = []
    for sample in sorted(p for p in geetest_root.iterdir() if p.is_dir()):
        meta = json.load(open(sample / "meta.json", "r", encoding="utf-8"))
        big_name = meta.get("imgs", "imgs.jpg")
        big_img = to_rgb3(imread(sample / big_name))
        bigs.append(big_img)
    if not bigs:
        raise RuntimeError("未找到任何大图作为背景")

    # 每个簇生成合成样本
    icon_dir = bank_root / "clusters"
    total = 0
    for cid, info in clusters.items():
        label = classes.get(cid, "") or "_unknown"
        out_cls = out_dir / label
        out_cls.mkdir(parents=True, exist_ok=True)
        # 读取代表图（png）
        icon = imread(icon_dir / f"{cid}.png")
        for i in range(per_class):
            bg = random.choice(bigs)
            patch = rand_bg_crop(bg, size)
            comp = paste_icon(patch, icon)
            comp = cv2.resize(comp, (size, size), interpolation=cv2.INTER_AREA)
            name = f"{cid}_{i:04d}.jpg"
            cv2.imwrite(str(out_cls / name), comp)
            total += 1
    print(f"已生成合成训练集：{out_dir}（共 {total} 张，每类 {per_class}）")


def main():
    parser = argparse.ArgumentParser(description="从题库PNG与大图背景合成分类训练集")
    parser.add_argument("--geetest-root", type=Path, default=Path("data/geetest_icon"))
    parser.add_argument("--bank", type=Path, default=Path("data/ques_bank"))
    parser.add_argument("--out", type=Path, default=Path("classify_images_synth"))
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()

    build_synth(args.geetest_root, args.bank, args.out, per_class=args.per_class, size=args.size)


if __name__ == "__main__":
    main()
