#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


def load_clusters(bank: Path) -> List[str]:
    return sorted([p.stem for p in (bank / "clusters").glob("*.png")])


def load_json(path: Path) -> Dict[str, str]:
    if path.exists():
        try:
            return json.load(open(path, "r", encoding="utf-8"))
        except Exception:
            return {}
    return {}


def parse_txt(path: Path) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    if not path.exists():
        return pairs
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):  # comment / empty
            continue
        # 支持: id name  或  id=name  或  尾号 name
        if "=" in ln:
            k, v = ln.split("=", 1)
        else:
            parts = ln.split()
            if len(parts) < 2:
                continue
            k, v = parts[0], " ".join(parts[1:])
        k = k.strip()
        v = v.strip()
        if not k or not v:
            continue
        pairs.append((k, v))
    return pairs


def resolve_key(k: str, all_ids: List[str]) -> Tuple[str | None, str]:
    # 返回 (resolved_full_id or None, error_message)
    k = k.strip()
    hex_re = re.compile(r"^[0-9a-fA-F]+$")
    if len(k) >= 32 and k in all_ids:
        return k, ""
    if hex_re.match(k):
        # 按后缀匹配，默认 6~32 位均可
        cand = [cid for cid in all_ids if cid.endswith(k.lower())]
        if len(cand) == 1:
            return cand[0], ""
        if len(cand) == 0:
            return None, f"无匹配: {k}"
        return None, f"后缀 {k} 匹配到 {len(cand)} 个ID，歧义"
    return None, f"非法ID: {k}"


def main():
    parser = argparse.ArgumentParser(description="将 classes.txt 合并到 classes.json，并生成带中文名预览图")
    parser.add_argument("--bank", type=Path, default=Path("data/ques_bank"))
    parser.add_argument("--txt", type=Path, default=Path("data/ques_bank/classes.txt"))
    parser.add_argument("--out-preview", type=Path, default=Path("data/ques_bank/preview_labeled.jpg"))
    parser.add_argument("--font", type=str, default="", help="中文字体路径（ttf/ttc），为空则自动探测或退回默认字体")
    parser.add_argument("--interactive", action="store_true", help="合并后进入交互式修订（终端输入中文名）")
    args = parser.parse_args()

    all_ids = load_clusters(args.bank)
    classes_json = args.bank / "classes.json"
    mapping = load_json(classes_json)
    pairs = parse_txt(args.txt)

    errors: List[str] = []
    applied = 0
    for k, name in pairs:
        rid, err = resolve_key(k, all_ids)
        if rid is None:
            errors.append(err)
            continue
        mapping[rid] = name
        applied += 1

    classes_json.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    total = len(all_ids)
    labeled = sum(1 for k in all_ids if mapping.get(k, "").strip())
    print(f"已写入 {applied} 条到 {classes_json}，当前标注 {labeled}/{total}")
    if errors:
        print("存在未应用的条目：")
        for e in errors:
            print(" -", e)

    # 生成带名称的预览图
    try:
        from preview_bank_with_names import build_preview  # type: ignore
        build_preview(args.bank, args.out_preview, font_path=args.font if args.font else None)
        print("已生成预览：", args.out_preview)
    except Exception as e:
        print("生成预览失败（可忽略）：", e)

    if args.interactive:
        try:
            import subprocess, sys
            subprocess.run([sys.executable, str(Path(__file__).with_name("label_classes.py")), "--bank", str(args.bank)])
        except Exception as e:
            print("启动交互式修订失败（可手动运行 label_classes.py）：", e)


if __name__ == "__main__":
    main()
