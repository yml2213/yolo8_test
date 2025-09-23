#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def count_groups(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for p in root.iterdir() if p.is_dir())


def count_clusters(bank_root: Path) -> int:
    clusters_dir = bank_root / "clusters"
    if not clusters_dir.exists():
        return 0
    return sum(1 for p in clusters_dir.iterdir() if p.is_file())


def run_get_img(py: Path, out_dir: Path, count: int, sleep: float, load_url: str, ua: str, cookie: str) -> None:
    cmd = [
        sys.executable,
        str(py),
        "--count",
        str(count),
        "--out",
        str(out_dir),
        "--sleep",
        str(sleep),
        "--load-url",
        load_url,
        "--ua",
        ua,
        "--cookie",
        cookie,
    ]
    subprocess.run(cmd, check=False)


def run_collect_bank(py: Path, root: Path, out_dir: Path, thr: int) -> None:
    cmd = [
        sys.executable,
        str(py),
        "--root",
        str(root),
        "--out",
        str(out_dir),
        "--thr",
        str(thr),
    ]
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="一键收集样本+去重聚类，直到数量稳定")
    parser.add_argument("--geetest-out", type=Path, default=Path("data/geetest_icon"), help="样本输出目录")
    parser.add_argument("--bank-out", type=Path, default=Path("data/ques_bank"), help="题库输出目录")
    parser.add_argument("--batch", type=int, default=10, help="每轮抓取组数")
    parser.add_argument("--sleep", type=float, default=0.6, help="单次抓取内部的睡眠秒数（透传给 get_img）")
    parser.add_argument("--round-sleep", type=float, default=1.0, help="轮与轮之间暂停秒数")
    parser.add_argument("--max-rounds", type=int, default=100, help="最多轮数，防止无限循环")
    parser.add_argument("--patience", type=int, default=5, help="簇数量未增长的容忍轮数")
    parser.add_argument("--target-clusters", type=int, default=0, help="期望最少簇数，达到即停止，0 表示不设")
    parser.add_argument("--phash-thr", type=int, default=4, help="去重 pHash 汉明距离阈值")
    # 透传给 data/get_img.py 的网络参数
    parser.add_argument("--load-url", type=str, default=(
        "https://gcaptcha4.geetest.com/load?callback=geetest_1758463218954&captcha_id=78fa06349f6e1043d3e58849785657bc&challenge=cbbea3bf-4247-4c20-8c91-a897def00b7a&client_type=h5&lang=zh-cn"
    ))
    parser.add_argument("--ua", type=str, default=(
        "Mozilla/5.0 (iPhone; CPU iPhone OS 19_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148 "
        "MicroMessenger/8.0.54(0x1800363a) NetType/WIFI Language/zh_CN miniProgram/wx6a9b43dd784dcb4b"
    ))
    parser.add_argument("--cookie", type=str, default="captcha_v4_user=907222eb531e4b9d8a92c1bccc1bf443")
    args = parser.parse_args()

    get_img_py = Path("data/get_img.py").resolve()
    collect_py = Path("scripts/collect_ques_bank.py").resolve()
    if not get_img_py.exists():
        raise FileNotFoundError(f"未找到: {get_img_py}")
    if not collect_py.exists():
        raise FileNotFoundError(f"未找到: {collect_py}")

    args.geetest_out.mkdir(parents=True, exist_ok=True)
    args.bank_out.mkdir(parents=True, exist_ok=True)

    last_clusters = count_clusters(args.bank_out)
    last_groups = count_groups(args.geetest_out)
    no_gain_rounds = 0

    print(f"初始 groups={last_groups}, clusters={last_clusters}")

    for r in range(1, args.max_rounds + 1):
        print(f"\n[Round {r}] 抓取 {args.batch} 组…")
        run_get_img(get_img_py, args.geetest_out, args.batch, args.sleep, args.load_url, args.ua, args.cookie)

        # 更新题库
        print("去重聚类（pHash）…")
        run_collect_bank(collect_py, args.geetest_out, args.bank_out, args.phash_thr)

        g = count_groups(args.geetest_out)
        c = count_clusters(args.bank_out)
        gain_g = g - last_groups
        gain_c = c - last_clusters
        print(f"当前 groups={g} (+{gain_g}), clusters={c} (+{gain_c})")

        if args.target_clusters and c >= args.target_clusters:
            print(f"达到目标簇数 {args.target_clusters}，停止。")
            break

        if gain_c <= 0:
            no_gain_rounds += 1
        else:
            no_gain_rounds = 0

        last_groups, last_clusters = g, c

        if no_gain_rounds >= args.patience:
            print(f"簇数量连续 {no_gain_rounds} 轮未增长，停止。")
            break

        time.sleep(max(0.0, args.round_sleep))

    print("\n采集完成。题库位于:", args.bank_out)


if __name__ == "__main__":
    main()

