#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple


def load_results(root: Path) -> List[dict]:
    items = []
    for p in sorted(root.iterdir()):
        f = p / "result.json"
        if f.exists():
            try:
                items.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                pass
    return items


def main():
    parser = argparse.ArgumentParser(description="统计 geetest_infer 结果与问题样本")
    parser.add_argument("--root", type=Path, default=Path("runs/geetest_infer"))
    parser.add_argument("--topk", type=int, default=20, help="打印前多少个问题样本")
    args = parser.parse_args()

    items = load_results(args.root)
    if not items:
        print("未发现任何 result.json")
        return

    total = len(items)
    perfect = sum(1 for x in items if len(x.get("matches", [])) >= 3)
    avg_match = sum(len(x.get("matches", [])) for x in items) / total
    # 统计分数
    scores = [m.get("score", 0.0) for x in items for m in x.get("matches", [])]
    avg_score = sum(scores) / max(1, len(scores))

    print(f"样本总数: {total}")
    print(f"三命中样本: {perfect} ({perfect/total:.1%})")
    print(f"平均命中数: {avg_match:.2f}")
    print(f"平均匹配分数: {avg_score:.3f}")

    # 列出问题样本（按命中数升序、再按平均分数升序）
    def mean_score(x):
        ms = x.get("matches", [])
        return sum(m.get("score", 0.0) for m in ms) / max(1, len(ms))

    items_sorted = sorted(items, key=lambda x: (len(x.get("matches", [])), mean_score(x)))
    print("\n问题样本（前k）:")
    for x in items_sorted[: args.topk]:
        sid = x.get("sample_id")
        nm = len(x.get("matches", []))
        ms = ", ".join(f"{m.get('ques')}:{m.get('score',0):.2f}" for m in x.get("matches", []))
        print(f" - {sid}: n={nm}; {ms}")


if __name__ == "__main__":
    main()

