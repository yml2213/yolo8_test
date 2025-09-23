#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os


def _find_zh_font(explicit: str | None = None) -> str | None:
    # 优先使用显式传入
    if explicit and Path(explicit).exists():
        return str(explicit)
    # 环境变量
    env = os.environ.get("CHS_FONT")
    if env and Path(env).exists():
        return env
    # 常见系统路径
    candidates = [
        # macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        # Linux (Noto)
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        # Windows
        r"C:\\Windows\\Fonts\\msyh.ttc",
        r"C:\\Windows\\Fonts\\simhei.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return None


def load_clusters(bank: Path) -> List[Tuple[str, np.ndarray]]:
    items: List[Tuple[str, np.ndarray]] = []
    p = bank / "clusters"
    for f in sorted(p.glob("*.png")):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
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
        items.append((f.stem, img))
    return items


def build_sheet(items: List[Tuple[str, np.ndarray]], names: Dict[str, str], cols=16, cell=86, pad=6,
                font_path: str | None = None, font_size: int = 16) -> np.ndarray:
    if not items:
        return np.zeros((cell, cell, 3), np.uint8) + 255
    rows = (len(items) + cols - 1) // cols
    H = rows * cell + (rows + 1) * pad
    W = cols * cell + (cols + 1) * pad
    canvas = np.zeros((H, W, 3), np.uint8) + 255
    for idx, (cid, img) in enumerate(items):
        r, c = divmod(idx, cols)
        y = pad + r * (cell) + pad
        x = pad + c * (cell) + pad
        icon_h = cell - 2 * pad - 18
        icon = cv2.resize(img, (cell - 2 * pad, icon_h), interpolation=cv2.INTER_AREA)
        canvas[y : y + icon.shape[0], x : x + icon.shape[1]] = icon

    # 用 PIL 绘制中文
    font_path = _find_zh_font(font_path)
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    for idx, (cid, _img) in enumerate(items):
        r, c = divmod(idx, cols)
        y = pad + r * (cell) + pad
        x = pad + c * (cell) + pad
        icon_h = cell - 2 * pad - 18
        name = names.get(cid, "")
        if not name:
            name = cid[-6:]
            color = (255, 0, 0)  # red for unknown (RGB)
        else:
            color = (0, 128, 0)
        text = name[:10]
        draw.text((x, y + icon_h + 2), text, fill=color, font=font)

    canvas = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return canvas


def build_preview(bank: Path | str, out_img: Path | str, font_path: str | None = None) -> None:
    bank = Path(bank)
    out_img = Path(out_img)
    items = load_clusters(bank)
    classes = {}
    jf = bank / "classes.json"
    if jf.exists():
        try:
            classes = json.load(open(jf, "r", encoding="utf-8"))
        except Exception:
            classes = {}
    sheet = build_sheet(items, classes, font_path=font_path)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), sheet)


def main():
    parser = argparse.ArgumentParser(description="为题库生成带中文名的拼贴预览图")
    parser.add_argument("--bank", type=Path, default=Path("data/ques_bank"))
    parser.add_argument("--out", type=Path, default=Path("data/ques_bank/preview_labeled.jpg"))
    parser.add_argument("--cols", type=int, default=16)
    parser.add_argument("--cell", type=int, default=86)
    args = parser.parse_args()

    # 简单调用固定版
    build_preview(args.bank, args.out)
    print("预览已生成：", args.out)


if __name__ == "__main__":
    main()
