#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np


def load_images(dir_path: Path) -> List[tuple[str, np.ndarray]]:
    items = []
    for p in sorted(dir_path.glob("*.png")):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            b, g, r, a = cv2.split(img)
            rgb = cv2.merge([b, g, r])
            alpha = (a.astype(np.float32) / 255.0)[..., None]
            bg = np.full_like(rgb, 255, dtype=np.uint8)
            img = (rgb.astype(np.float32) * alpha + bg.astype(np.float32) * (1 - alpha)).astype(np.uint8)
        items.append((p.stem, img))
    return items


def make_sheet(items: List[tuple[str, np.ndarray]], cols=16, cell=72, pad=6) -> np.ndarray:
    if not items:
        return np.zeros((cell, cell, 3), np.uint8) + 255
    rows = (len(items) + cols - 1) // cols
    H = rows * cell + (rows + 1) * pad
    W = cols * cell + (cols + 1) * pad
    canvas = np.zeros((H, W, 3), np.uint8) + 255
    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, (cid, img) in enumerate(items):
        r, c = divmod(idx, cols)
        y = pad + r * (cell) + pad
        x = pad + c * (cell) + pad
        icon = cv2.resize(img, (cell - 2 * pad, cell - 2 * pad - 16), interpolation=cv2.INTER_AREA)
        canvas[y : y + icon.shape[0], x : x + icon.shape[1]] = icon
        cv2.putText(canvas, cid[-6:], (x, y + cell - 6), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="为题库生成拼贴预览，便于人工标注")
    parser.add_argument("--bank", default="data/ques_bank", type=Path)
    parser.add_argument("--out", default="data/ques_bank/preview.jpg", type=Path)
    parser.add_argument("--cols", type=int, default=16)
    parser.add_argument("--cell", type=int, default=72)
    args = parser.parse_args()

    clusters_dir = args.bank / "clusters"
    items = load_images(clusters_dir)
    sheet = make_sheet(items, cols=args.cols, cell=args.cell)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet)
    print(f"预览已生成：{args.out}")


if __name__ == "__main__":
    main()

