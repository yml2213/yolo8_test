#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def load_clusters(bank_dir: Path) -> List[str]:
    p = bank_dir / "clusters"
    return sorted([x.stem for x in p.glob("*.png")])


def load_classes(bank_dir: Path) -> Dict[str, str]:
    jf = bank_dir / "classes.json"
    if jf.exists():
        try:
            return json.load(open(jf, "r", encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_classes(bank_dir: Path, data: Dict[str, str]) -> None:
    jf = bank_dir / "classes.json"
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="交互式为 clusters 标注中文类名（终端版）")
    parser.add_argument("--bank", type=Path, default=Path("data/ques_bank"))
    parser.add_argument("--start", type=int, default=0, help="从第 N 个开始（按文件名排序）")
    parser.add_argument("--prefix", type=str, default="", help="给未命名的类添加统一前缀（可为空）")
    args = parser.parse_args()

    clusters = load_clusters(args.bank)
    classes = load_classes(args.bank)

    print(f"共 {len(clusters)} 个簇，将从第 {args.start} 个开始。\n")
    print("操作：输入中文名并回车；直接回车跳过；输入 '.' 使用文件名后 6 位；输入 'q' 退出保存。\n")

    for i, cid in enumerate(clusters[args.start :], start=args.start):
        cur = classes.get(cid, "")
        tail = cid[-6:]
        print(f"[{i+1}/{len(clusters)}] {cid} 当前: '{cur}' → ", end="")
        try:
            name = input().strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出并保存…")
            break
        if name.lower() == "q":
            print("手动退出…")
            break
        if name == ".":
            name = args.prefix + tail
        if name:
            classes[cid] = name
        else:
            # 跳过不变
            pass

    save_classes(args.bank, classes)
    print("已保存到:", args.bank / "classes.json")


if __name__ == "__main__":
    main()

