#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


def imread(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def to_rgb3(img: np.ndarray, bg=(255, 255, 255)) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        return img
    if img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        alpha = (a.astype(np.float32) / 255.0)[..., None]
        bgc = np.array(bg, dtype=np.float32).reshape(1, 1, 3)
        rgb = cv2.merge([b, g, r]).astype(np.float32)
        comp = rgb * alpha + bgc * (1.0 - alpha)
        return comp.astype(np.uint8)
    return img[:, :, :3]


def build_dataset(geetest_root: Path, bank_root: Path, out_dir: Path, size: int = 128) -> None:
    clusters: Dict[str, dict] = json.load(open(bank_root / "clusters.json", "r", encoding="utf-8"))
    classes: Dict[str, str] = json.load(open(bank_root / "classes.json", "r", encoding="utf-8"))

    count = 0
    for cid, info in clusters.items():
        label = classes.get(cid, "") or "_unknown"
        out_cls = out_dir / label
        out_cls.mkdir(parents=True, exist_ok=True)
        for sample_id, qname in info.get("members", []):
            src = geetest_root / sample_id / qname
            if not src.exists():
                continue
            img = imread(src)
            img = to_rgb3(img)
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            dst = out_cls / f"{cid}__{sample_id}__{qname}"
            cv2.imwrite(str(dst), img)
            count += 1

    print(f"数据集已生成：{out_dir}（总计 {count} 张）")


def main():
    parser = argparse.ArgumentParser(description="从 ques 题库构建分类训练数据集（ImageFolder 结构）")
    parser.add_argument("--geetest-root", default="data/geetest_icon", type=Path)
    parser.add_argument("--bank", default="data/ques_bank", type=Path)
    parser.add_argument("--out", default="classify_images", type=Path)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()

    build_dataset(args.geetest_root, args.bank, args.out, size=args.size)


if __name__ == "__main__":
    main()

