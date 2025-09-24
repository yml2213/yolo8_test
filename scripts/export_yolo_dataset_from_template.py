#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2


def _icon_id_from_url(url: str) -> str:
    u = url.split("?")[0]
    stem = Path(u).name.rsplit(".", 1)[0]
    m = re.search(r"([0-9a-fA-F]{16,})$", stem)
    return (m.group(1).lower() if m else stem)


def _yolo_line(x1: int, y1: int, x2: int, y2: int, W: int, H: int, cid: int) -> str:
    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main():
    parser = argparse.ArgumentParser(description="将 template 匹配结果导出为 YOLO 数据集")
    parser.add_argument("--results-root", type=Path, default=Path("runs/geetest_infer"))
    parser.add_argument("--data-root", type=Path, default=Path("data/geetest_icon"))
    parser.add_argument("--bank", type=Path, default=Path("data/ques_bank"))
    parser.add_argument("--out", type=Path, default=Path("yolo_icon_dataset"))
    parser.add_argument("--split", type=float, default=0.9, help="训练集占比")
    parser.add_argument("--min-matches", type=int, default=1, help="仅导出匹配数不少于该值的样本")
    parser.add_argument("--mode-filter", type=str, default="template", help="仅导出 result.json 中 det_mode 等于该值的样本，空字符串表示不过滤")
    parser.add_argument("--min-score", type=float, default=0.0, help="仅保留单个框 score≥该阈值的匹配，其他丢弃")
    parser.add_argument("--class-mode", choices=["one", "per-class"], default="one", help="one=单类icon，per-class=按题库中文类名")
    args = parser.parse_args()

    # 收集所有样本 result.json
    samples: List[Path] = []
    for p in sorted(args.results_root.iterdir()):
        f = p / "result.json"
        if f.exists():
            samples.append(f)
    if not samples:
        raise RuntimeError("未在 results-root 下找到任何 result.json，请先用 --det-mode template 生成")

    # 类别映射
    class_names: List[str] = ["icon"]
    name_to_idx: Dict[str, int] = {"icon": 0}
    if args.class_mode == "per-class":
        bank_classes = json.load(open(args.bank / "classes.json", "r", encoding="utf-8"))
        # 预构建 id->中文名
        id2name: Dict[str, str] = {cid: name or f"cls_{cid[-6:]}" for cid, name in bank_classes.items()}
        class_names = []
        name_to_idx = {}

    # 目录结构
    img_tr = args.out / "images" / "train"
    img_va = args.out / "images" / "val"
    lb_tr = args.out / "labels" / "train"
    lb_va = args.out / "labels" / "val"
    for d in (img_tr, img_va, lb_tr, lb_va):
        d.mkdir(parents=True, exist_ok=True)

    # 遍历样本
    n_train = int(len(samples) * args.split)
    kept = 0
    for i, f in enumerate(samples):
        data = json.load(open(f, "r", encoding="utf-8"))
        sid = data.get("sample_id")
        meta = data.get("meta", {})
        mode = data.get("det_mode", "")
        if args.mode_filter and mode != args.mode_filter:
            continue
        imgs_name = meta.get("imgs", "imgs.jpg")
        ques_urls = meta.get("ques_urls", [])
        img_src = args.data_root / sid / imgs_name
        if not img_src.exists():
            print("[WARN] 缺少原图：", img_src)
            continue

        # 读取尺寸
        im = cv2.imread(str(img_src))
        if im is None:
            print("[WARN] 无法读取原图：", img_src)
            continue
        H, W = im.shape[:2]

        # 目标输出路径
        is_train = i < n_train
        img_dst = (img_tr if is_train else img_va) / f"{sid}.jpg"
        lb_dst = (lb_tr if is_train else lb_va) / f"{sid}.txt"
        # 拷贝图片
        shutil.copyfile(img_src, img_dst)

        # 写标签
        matches = [m for m in data.get("matches", []) if float(m.get("score", 0.0)) >= args.min_score]
        if len(matches) < args.min_matches:
            continue
        lines: List[str] = []
        for j, m in enumerate(matches):
            x1, y1, x2, y2 = m.get("bbox", [0, 0, 0, 0])
            if args.class_mode == "one":
                cid = 0
            else:
                # 根据 ques_urls 映射到中文类名
                if j < len(ques_urls):
                    icon_id = _icon_id_from_url(ques_urls[j])
                    cname = id2name.get(icon_id, f"cls_{icon_id[-6:]}")
                    # 建立/复用索引
                    if cname not in name_to_idx:
                        name_to_idx[cname] = len(name_to_idx)
                        class_names.append(cname)
                    cid = name_to_idx[cname]
                else:
                    cid = 0
            lines.append(_yolo_line(int(x1), int(y1), int(x2), int(y2), W, H, cid))
        lb_dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        kept += 1

    # 写 data.yaml 与 classes.txt
    data_yaml = args.out / ("yolo_icon.yaml" if args.class_mode == "one" else "yolo_icon_multi.yaml")
    yaml_text = (
        f"path: {args.out}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(class_names)}\n"
        f"names: [{', '.join([repr(n) for n in class_names])}]\n"
    )
    data_yaml.write_text(yaml_text, encoding="utf-8")
    (args.out / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    print("导出完成：")
    print(" - 过滤条件：min_matches=", args.min_matches)
    print(" - 保留样本：", kept)
    print(" - 训练图片：", len(list(img_tr.glob('*.jpg'))))
    print(" - 验证图片：", len(list(img_va.glob('*.jpg'))))
    print(" - 类别数：", len(class_names))
    print(" - 配置文件：", data_yaml)


if __name__ == "__main__":
    main()
