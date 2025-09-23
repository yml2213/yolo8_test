#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def imread(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def trim_transparent(img: np.ndarray, alpha_thr: int = 5) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[:, :, 3]
        ys, xs = np.where(a > alpha_thr)
        if len(xs) and len(ys):
            x1, x2 = xs.min(), xs.max() + 1
            y1, y2 = ys.min(), ys.max() + 1
            return img[y1:y2, x1:x2]
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        rgb = cv2.merge([b, g, r])
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        a_norm = a.astype(np.float32) / 255.0
        gray = (gray.astype(np.float32) * a_norm).astype(np.uint8)
        return gray
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def phash64(img: np.ndarray) -> int:
    g = to_gray(img)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32)
    dct = cv2.dct(g)
    dct_low = dct[:8, :8]
    dct_flat = dct_low.flatten()
    dct_mean = dct_flat[1:].mean() if dct_flat.size > 1 else 0.0
    bits = (dct_flat > dct_mean).astype(np.uint8)
    val = 0
    for i, b in enumerate(bits[:64]):
        if b:
            val |= 1 << i
    return int(val)


def hamming64(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


@dataclass
class Cluster:
    rep_hash: int
    rep_img: np.ndarray
    id_hex: str
    members: List[Tuple[str, str]]  # (sample_id, ques_filename)


def _icon_id_from_url(url: str) -> str:
    # 提取 URL 中的文件名（去掉查询串）
    u = url.split("?")[0]
    base = Path(u).name  # e.g. 5eba5786b2e146dfb49cd0e7de0fa93b.png
    stem = base.rsplit(".", 1)[0]
    # 匹配明显的 hex id
    m = re.search(r"([0-9a-fA-F]{16,})$", stem)
    if m:
        return m.group(1).lower()
    # 回退：用 URL 的 md5 作为 id
    return hashlib.md5(u.encode("utf-8")).hexdigest()


def collect_bank(root: Path, bank_dir: Path, thr: int = 4) -> Dict[str, Cluster]:
    bank_dir.mkdir(parents=True, exist_ok=True)
    clusters: Dict[str, Cluster] = {}
    order: List[str] = []

    for sample in sorted(p for p in root.iterdir() if p.is_dir()):
        sample_id = sample.name
        meta_path = sample / "meta.json"
        ques_files: List[str] = []
        ques_urls: List[str] = []
        if meta_path.exists():
            try:
                meta = json.load(open(meta_path, "r", encoding="utf-8"))
                ques_files = [str(x) for x in (meta.get("ques") or [])]
                ques_urls = [str(x) for x in (meta.get("ques_urls") or [])]
            except Exception:
                pass
        # 回退：依旧尝试常见文件名
        if not ques_files:
            ques_files = [f"ques_{i}.png" for i in (1, 2, 3)]
        # 与 URL 对齐（若存在）
        pairs: List[Tuple[str, str | None]] = []
        if ques_urls and len(ques_urls) == len(ques_files):
            pairs = list(zip(ques_files, ques_urls))
        else:
            pairs = [(qf, None) for qf in ques_files]

        for qname, qurl in pairs:
            qp = sample / qname
            if not qp.exists():
                continue
            img = trim_transparent(imread(qp))

            # 优先使用 URL 提取的稳定 ID 聚类
            if qurl:
                cid = _icon_id_from_url(qurl)
                if cid not in clusters:
                    order.append(cid)
                    clusters[cid] = Cluster(rep_hash=phash64(img), rep_img=img, id_hex=cid, members=[])
                clusters[cid].members.append((sample_id, qp.name))
            else:
                h = phash64(img)
                matched = None
                for cid in order:
                    c = clusters[cid]
                    if hamming64(h, c.rep_hash) <= thr:
                        matched = cid
                        break
                if matched is None:
                    cid = f"{h:016x}"
                    order.append(cid)
                    clusters[cid] = Cluster(rep_hash=h, rep_img=img, id_hex=cid, members=[])
                clusters[matched or cid].members.append((sample_id, qp.name))

    # 保存代表图与簇信息
    clusters_dir = bank_dir / "clusters"
    clusters_dir.mkdir(parents=True, exist_ok=True)
    for cid, c in clusters.items():
        rep_path = clusters_dir / f"{cid}.png"
        vis = c.rep_img
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(rep_path), vis)

    # 索引与成员
    index_csv = bank_dir / "index.csv"
    with open(index_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "ques_file", "cluster_id"])
        for cid, c in clusters.items():
            for sid, q in c.members:
                w.writerow([sid, q, cid])

    clusters_json = bank_dir / "clusters.json"
    with open(clusters_json, "w", encoding="utf-8") as f:
        json.dump({cid: {"members": c.members} for cid, c in clusters.items()}, f, ensure_ascii=False, indent=2)

    # 初始化/合并分类标签
    classes_path = bank_dir / "classes.json"
    old = {}
    if classes_path.exists():
        old = json.load(open(classes_path, "r", encoding="utf-8"))
    merged = {**{cid: old.get(cid, "") for cid in clusters.keys()}}
    json.dump(merged, open(classes_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    return clusters


def main():
    parser = argparse.ArgumentParser(description="收集并去重 ques_*，构建题库（pHash 聚类）")
    parser.add_argument("--root", default="data/geetest_icon", type=Path)
    parser.add_argument("--out", default="data/ques_bank", type=Path)
    parser.add_argument("--thr", type=int, default=4, help="pHash 汉明距离阈值（越小越严格）")
    args = parser.parse_args()

    clusters = collect_bank(args.root, args.out, thr=args.thr)
    print(f"完成：题库簇数 {len(clusters)}，输出在 {args.out}")


if __name__ == "__main__":
    main()
