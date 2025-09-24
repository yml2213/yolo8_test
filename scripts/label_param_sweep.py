#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


def run(cmd: List[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_list(s: str) -> List[str]:
    # 输入: "0.7,0.8,0.9,1.0,1.1" → ["0.7,0.8,0.9,1.0,1.1"]
    # 或   "A;B" → ["A", "B"]
    if ";" in s:
        parts = [p.strip() for p in s.split(";") if p.strip()]
    else:
        parts = [s.strip()]
    return parts


def load_summary(out_dir: Path) -> List[dict]:
    f = out_dir / "summary.json"
    if not f.exists():
        return []
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return []


@dataclass
class Combo:
    min_score: float
    scales: str
    angles: str
    fallback: str

    def id(self) -> str:
        sc = self.scales.replace(",", "_").replace(" ", "")
        ag = self.angles.replace(",", "_").replace(" ", "")
        fb = (self.fallback or "none").replace(",", "_")
        return f"ms{self.min_score:.2f}_sc{sc}_ag{ag}_fb{fb}"


def main():
    parser = argparse.ArgumentParser(description="模板标注参数小样本网格搜索（前N张）")
    parser.add_argument("--root", type=Path, default=Path("data/geetest_icon"))
    parser.add_argument("--out-base", type=Path, default=Path("runs/label_sweep"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--min-scores", default="0.45,0.50,0.55")
    parser.add_argument("--scales-list", default="0.7,0.8,0.9,1.0,1.1;0.6,0.7,0.8,0.9,1.0,1.1,1.2")
    parser.add_argument("--angles-list", default="-10,-5,0,5,10;-15,-10,-5,0,5,10,15")
    parser.add_argument("--fallback", default="union", help="后备检测策略，空字符串表示不用")
    args = parser.parse_args()

    mins = [float(x) for x in args.min_scores.split(",") if x.strip()]
    scales_set = parse_list(args.scales_list)
    angles_set = parse_list(args.angles_list)

    py = sys.executable
    args.out_base.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for ms in mins:
        for sc in scales_set:
            for ag in angles_set:
                combo = Combo(min_score=ms, scales=sc, angles=ag, fallback=args.fallback)
                out_dir = args.out_base / combo.id()
                cmd = [
                    py,
                    "scripts/geetest_pipeline.py",
                    "--root",
                    str(args.root),
                    "--out",
                    str(out_dir),
                    "--det-mode",
                    "template",
                    f"--tpl-min-score={ms}",
                    f"--tpl-scales={sc}",
                    f"--tpl-angles={ag}",
                    "--save-cands",
                    "--limit",
                    str(args.limit),
                ]
                if args.fallback:
                    cmd += ["--fallback", args.fallback]
                run(cmd)

                # 统计
                summary = load_summary(out_dir)
                if not summary:
                    continue
                total = len(summary)
                three = sum(1 for r in summary if int(r.get("n_matches", 0)) >= 3)
                avg_m = sum(int(r.get("n_matches", 0)) for r in summary) / total
                avg_s = sum(float(r.get("avg_score", 0)) for r in summary) / total
                row = {
                    "combo": combo.id(),
                    "min_score": ms,
                    "scales": sc,
                    "angles": ag,
                    "fallback": args.fallback,
                    "samples": total,
                    "three_hit": three,
                    "three_rate": round(three / total, 3),
                    "avg_matches": round(avg_m, 3),
                    "avg_score": round(avg_s, 3),
                    "out": str(out_dir),
                }
                print("=>", row)
                all_rows.append(row)

    # 汇总CSV
    csv_path = args.out_base / "sweep_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "combo",
                "min_score",
                "scales",
                "angles",
                "fallback",
                "samples",
                "three_hit",
                "three_rate",
                "avg_matches",
                "avg_score",
                "out",
            ],
        )
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print("汇总已写入：", csv_path)


if __name__ == "__main__":
    main()

