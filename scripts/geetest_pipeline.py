#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
不拼接方案的端到端基线：
 - 读取 data/geetest_icon 下的样本
 - 检测大图中的彩色小图标（优先 YOLO，回退为颜色阈值+连通域）
 - 使用模板相似度（余弦相似度）在候选框与 ques_* 之间做匹配
 - 导出 result.json 与可视化图

依赖：opencv-python, numpy, pillow, ultralytics(可选)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
try:
    import onnxruntime as ort  # 可选
except Exception:  # noqa: BLE001
    ort = None


@dataclass
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int

    def clip(self, w: int, h: int) -> "BBox":
        return BBox(
            max(0, self.x1),
            max(0, self.y1),
            min(w - 1, self.x2),
            min(h - 1, self.y2),
        )

    def as_list(self) -> List[int]:
        return [int(self.x1), int(self.y1), int(self.x2), int(self.y2)]

    def cxcy(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


def imread(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        # 处理带 alpha 的 PNG：用 alpha 做权重，融合到灰度
        b, g, r, a = cv2.split(img)
        rgb = cv2.merge([b, g, r])
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        a_norm = a.astype(np.float32) / 255.0
        gray = (gray.astype(np.float32) * a_norm).astype(np.uint8)
        return gray
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).reshape(-1)
    b = b.astype(np.float32).reshape(-1)
    # 标准化到零均值/单位范数，增强形状相似性
    a = a - a.mean()
    b = b - b.mean()
    na = np.linalg.norm(a) + 1e-6
    nb = np.linalg.norm(b) + 1e-6
    return float(np.dot(a, b) / (na * nb))


def yolo_detect(image_bgr: np.ndarray, weights: str, device: str = "cpu", conf: float = 0.25) -> List[BBox]:
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError("未安装 ultralytics，或导入失败：" + str(e))

    model = YOLO(weights)
    results = model(image_bgr, device=device, conf=conf)
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    bboxes: List[BBox] = []
    for x1, y1, x2, y2 in boxes:
        bboxes.append(BBox(int(x1), int(y1), int(x2), int(y2)))
    return bboxes


def color_detect(image_bgr: np.ndarray, expect_n: int = 3) -> List[BBox]:
    """颜色阈值 + 连通域的简单检测回退。
    思路：图标为高饱和/纯色块，背景复杂，先用 HSV 过滤高 S/V，再形态学处理，取面积较大的连通域。
    """
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    # 高饱和 & 亮度阈值（放宽一些）
    mask = ((S > 60) & (V > 60)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands: List[Tuple[BBox, int]] = []
    img_area = h * w
    for c in cnts:
        x, y, w0, h0 = cv2.boundingRect(c)
        bbox = BBox(x, y, x + w0, y + h0)
        area = bbox.area()
        # 面积约束：过滤太小或过大的块（过大多为背景合并导致）
        if area < 400 or area > 0.08 * img_area:
            continue
        # 形状约束：极端细长/扁平的区域剔除
        aspect = w0 / max(1, h0)
        if aspect < 0.5 or aspect > 1.8:
            continue
        # 填充率过滤
        rect_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(rect_mask, [c], -1, color=255, thickness=-1)
        fill = rect_mask[y : y + h0, x : x + w0].sum() / 255
        fill_ratio = fill / max(1, area)
        if fill_ratio < 0.15:
            continue
        cands.append((bbox, area))

    # 取面积前若干个
    cands.sort(key=lambda t: t[1], reverse=True)
    bboxes = [b for b, _ in cands[: max(6, expect_n * 3)]]

    # 若数量过多，尝试基于位置去重（中心点之间的最小距离）
    dedup: List[BBox] = []
    min_dist = max(10, int(0.05 * max(h, w)))
    for b in bboxes:
        cx, cy = b.cxcy()
        if all(math.hypot(cx - bx, cy - by) > min_dist for bx, by in (bb.cxcy() for bb in dedup)):
            dedup.append(b)
        if len(dedup) >= expect_n:
            break
    return [bb.clip(w, h) for bb in dedup]


def edge_detect(image_bgr: np.ndarray, expect_n: int = 3) -> List[BBox]:
    """基于边缘的回退：适配黑白图标。"""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.dilate(edges, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands: List[Tuple[BBox, int]] = []
    img_area = h * w
    for c in cnts:
        x, y, w0, h0 = cv2.boundingRect(c)
        bb = BBox(x, y, x + w0, y + h0)
        area = bb.area()
        if area < 300 or area > 0.2 * img_area:
            continue
        aspect = w0 / max(1, h0)
        if aspect < 0.4 or aspect > 2.5:
            continue
        cands.append((bb, area))

    cands.sort(key=lambda t: t[1], reverse=True)
    bboxes = [b for b, _ in cands[: max(6, expect_n * 3)]]

    dedup: List[BBox] = []
    min_dist = max(10, int(0.05 * max(h, w)))
    for b in bboxes:
        cx, cy = b.cxcy()
        if all(math.hypot(cx - bx, cy - by) > min_dist for bx, by in (bb.cxcy() for bb in dedup)):
            dedup.append(b)
        if len(dedup) >= expect_n:
            break
    return [bb.clip(w, h) for bb in dedup]


def union_detect(image_bgr: np.ndarray, expect_n: int = 3) -> List[BBox]:
    """颜色与边缘并联，提升鲁棒性。"""
    boxes = color_detect(image_bgr, expect_n=expect_n * 2) + edge_detect(image_bgr, expect_n=expect_n * 2)
    # 简易合并：基于中心点去重
    h, w = image_bgr.shape[:2]
    dedup: List[BBox] = []
    min_dist = max(10, int(0.05 * max(h, w)))
    for b in boxes:
        cx, cy = b.cxcy()
        if all(math.hypot(cx - bx, cy - by) > min_dist for bx, by in (bb.cxcy() for bb in dedup)):
            dedup.append(b)
        if len(dedup) >= expect_n:
            break
    return dedup


def _extract_alpha_mask(img: np.ndarray) -> np.ndarray:
    # 返回与 img 同尺寸的 0/255 掩码；无 alpha 时返回非零区域估计
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[:, :, 3]
        return (a > 10).astype(np.uint8) * 255
    # 退化为强边缘作为掩码
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 60, 150)
    return (e > 0).astype(np.uint8) * 255


def template_match_one(big_bgr: np.ndarray, tpl_rgba_or_bgr: np.ndarray,
                       scales: List[float] | None = None,
                       angles: List[float] | None = None) -> Tuple[BBox | None, float]:
    """基于边缘+alpha 掩码的多尺度多角度模板匹配，返回最佳框与得分。"""
    if scales is None:
        scales = [0.7, 0.8, 0.9, 1.0, 1.1]
    if angles is None:
        angles = [-10, -5, 0, 5, 10]

    H, W = big_bgr.shape[:2]
    big_gray = cv2.cvtColor(big_bgr, cv2.COLOR_BGR2GRAY)
    big_edge = cv2.Canny(cv2.GaussianBlur(big_gray, (5, 5), 0), 60, 150)

    best_score = -1.0
    best_box: Optional[BBox] = None

    # 保留原图（可能含 alpha）用于掩码
    tpl_src = tpl_rgba_or_bgr
    if tpl_src.ndim == 2:
        tpl_src = cv2.cvtColor(tpl_src, cv2.COLOR_GRAY2BGRA)
    if tpl_src.shape[2] == 3:
        # 合成 alpha
        a = np.full((tpl_src.shape[0], tpl_src.shape[1], 1), 255, np.uint8)
        tpl_src = np.concatenate([tpl_src, a], axis=2)

    h0, w0 = tpl_src.shape[:2]

    for ang in angles:
        # 旋转模板与掩码
        M = cv2.getRotationMatrix2D((w0 / 2, h0 / 2), ang, 1.0)
        tpl_rot = cv2.warpAffine(tpl_src, M, (w0, h0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        mask_rot = _extract_alpha_mask(tpl_rot)
        tpl_rgb = cv2.cvtColor(tpl_rot, cv2.COLOR_BGRA2BGR)
        tpl_gray0 = cv2.cvtColor(tpl_rgb, cv2.COLOR_BGR2GRAY)
        tpl_edge0 = cv2.Canny(cv2.GaussianBlur(tpl_gray0, (3, 3), 0), 60, 150)

        for s in scales:
            tw, th = int(w0 * s), int(h0 * s)
            if tw < 8 or th < 8:
                continue
            tpl_edge = cv2.resize(tpl_edge0, (tw, th), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask_rot, (tw, th), interpolation=cv2.INTER_NEAREST)
            # 限制模板在图像范围内
            if big_edge.shape[0] < tpl_edge.shape[0] or big_edge.shape[1] < tpl_edge.shape[1]:
                continue
            # 使用带掩码的 CCORR_NORMED，更鲁棒
            res = cv2.matchTemplate(big_edge, tpl_edge, cv2.TM_CCORR_NORMED, mask=mask)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                x1, y1 = max_loc[0], max_loc[1]
                x2, y2 = x1 + tpl_edge.shape[1], y1 + tpl_edge.shape[0]
                # 过滤异常过大/过小区域
                area = (x2 - x1) * (y2 - y1)
                if area < 0.001 * (W * H) or area > 0.25 * (W * H):
                    continue
                best_score = float(max_val)
                best_box = BBox(x1, y1, x2, y2)

    return best_box, best_score


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def orb_match_one(big_bgr: np.ndarray, tpl_rgba_or_bgr: np.ndarray, nfeatures: int = 800) -> Tuple[BBox | None, float]:
    # 基于 ORB + BFMatcher + RANSAC 估计单应性，返回透视变换后的包围框与内点比作为分数
    tpl = tpl_rgba_or_bgr
    if tpl.ndim == 2:
        tpl = cv2.cvtColor(tpl, cv2.COLOR_GRAY2BGRA)
    if tpl.shape[2] == 3:
        a = np.full((tpl.shape[0], tpl.shape[1], 1), 255, np.uint8)
        tpl = np.concatenate([tpl, a], axis=2)
    mask = _extract_alpha_mask(tpl)
    tpl_bgr = cv2.cvtColor(tpl, cv2.COLOR_BGRA2BGR)

    g_big = _to_gray(big_bgr)
    g_tpl = _to_gray(tpl_bgr)
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp1, des1 = orb.detectAndCompute(g_tpl, mask)
    kp2, des2 = orb.detectAndCompute(g_big, None)
    if des1 is None or des2 is None or len(kp1) < 6 or len(kp2) < 6:
        return None, 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 6:
        return None, 0.0
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask_inl = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None or mask_inl is None or mask_inl.sum() < 6:
        return None, 0.0
    h0, w0 = g_tpl.shape[:2]
    corners = np.float32([[0, 0], [w0, 0], [w0, h0], [0, h0]]).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    x1 = int(np.clip(proj[:, 0].min(), 0, g_big.shape[1] - 1))
    y1 = int(np.clip(proj[:, 1].min(), 0, g_big.shape[0] - 1))
    x2 = int(np.clip(proj[:, 0].max(), 0, g_big.shape[1] - 1))
    y2 = int(np.clip(proj[:, 1].max(), 0, g_big.shape[0] - 1))
    bb = BBox(x1, y1, x2, y2)
    score = float(mask_inl.mean())  # 内点比例作为粗略分数
    return bb, score


def crop(image: np.ndarray, bbox: BBox) -> np.ndarray:
    return image[bbox.y1 : bbox.y2, bbox.x1 : bbox.x2]


def match_icon(crop_img: np.ndarray, ques_img: np.ndarray, size: int = 64) -> float:
    g1 = to_gray(crop_img)
    g2 = to_gray(ques_img)
    g1 = cv2.resize(g1, (size, size), interpolation=cv2.INTER_AREA)
    g2 = cv2.resize(g2, (size, size), interpolation=cv2.INTER_AREA)
    return cosine_similarity(g1, g2)


def to_rgb3(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        alpha = (a.astype(np.float32) / 255.0)[..., None]
        rgb = cv2.merge([b, g, r]).astype(np.float32)
        white = np.full_like(rgb, 255, dtype=np.float32)
        out = rgb * alpha + white * (1.0 - alpha)
        return out.astype(np.uint8)
    return img[:, :, :3]


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / (ex.sum(axis=1, keepdims=True) + 1e-9)


class OnnxClassifier:
    def __init__(self, onnx_path: str, classes_file: str):
        if ort is None:
            raise RuntimeError("未安装 onnxruntime，无法使用 ONNX 分类器")
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])  # 兼容性优先
        with open(classes_file, "r", encoding="utf-8") as f:
            self.classes = [ln.strip() for ln in f if ln.strip()]
        self.in_name = self.sess.get_inputs()[0].name

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        img = to_rgb3(img)
        img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
        x = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        x = x.transpose(2, 0, 1)[None, ...]
        return x

    def predict(self, img: np.ndarray) -> tuple[int, float]:
        x = self.preprocess(img)
        out = self.sess.run(None, {self.in_name: x})[0]
        prob = softmax(out).astype(np.float32)
        idx = int(prob.argmax(axis=1)[0])
        p = float(prob[0, idx])
        return idx, p


def visualize(image_bgr: np.ndarray, matches: List[dict]) -> np.ndarray:
    vis = image_bgr.copy()
    for m in matches:
        x1, y1, x2, y2 = m["bbox"]
        cx, cy = m["center"]
        label = m["ques"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)
        cv2.putText(vis, label, (x1, max(10, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return vis


def process_sample(sample_dir: Path, out_dir: Path, det_weights: Optional[str], device: str,
                   cls: Optional[OnnxClassifier] = None,
                   det_mode: str = "union", cand_k: int = 6, save_cands: bool = False,
                   tpl_min_score: float = 0.5, cls_min_prob: float = 0.4,
                   tpl_scales: Optional[List[float]] = None,
                   tpl_angles: Optional[List[float]] = None) -> dict:
    meta_path = sample_dir / "meta.json"
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if meta_path.exists() else {}

    # 兼容不同扩展名：优先读取 meta.json 中的文件名
    imgs_name = meta.get("imgs", "imgs.jpg") if isinstance(meta, dict) else "imgs.jpg"
    ques_names = meta.get("ques", []) if isinstance(meta, dict) else []
    if not ques_names:
        ques_names = [f"ques_{i}.png" for i in (1, 2, 3)]

    big = imread(sample_dir / imgs_name)
    ques_list = [sample_dir / q for q in ques_names]
    ques_imgs = [imread(p) for p in ques_list]

    # 检测
    if det_weights:
        try:
            boxes = yolo_detect(big, det_weights, device=device)
        except Exception as e:
            print(f"[WARN] YOLO 检测失败，回退颜色检测：{e}")
            boxes = union_detect(big, expect_n=3)
    else:
        if det_mode == "template":
            boxes = []  # 模板匹配逐个 ques 直接生成 matches
        elif det_mode == "orb":
            boxes = []
        elif det_mode == "hsv":
            boxes = color_detect(big, expect_n=3)
        elif det_mode == "edge":
            boxes = edge_detect(big, expect_n=3)
        else:
            boxes = union_detect(big, expect_n=3)

    if not boxes:
        print(f"[WARN] {sample_dir.name}: 未找到候选框")
        boxes = []

    matches: List[dict] = []
    # 模板匹配模式：逐个 ques 直接定位
    if det_mode == "template":
        for q_path, q_img in zip(ques_list, ques_imgs):
            b, score = template_match_one(big, to_rgb3(q_img), scales=tpl_scales, angles=tpl_angles)
            if b is None or score < tpl_min_score:
                continue
            matches.append({
                "ques": q_path.name,
                "center": list(b.cxcy()),
                "bbox": b.as_list(),
                "score": float(score),
            })
    elif det_mode == "orb":
        for q_path, q_img in zip(ques_list, ques_imgs):
            b, score = orb_match_one(big, to_rgb3(q_img), nfeatures=args.orb_nfeatures if 'args' in globals() else 800)
            if b is None:
                continue
            matches.append({
                "ques": q_path.name,
                "center": list(b.cxcy()),
                "bbox": b.as_list(),
                "score": float(score),
            })
    else:
        crops = [crop(big, b) for b in boxes]
        if cls is None:
        # 模板相似度匹配
            scores = np.zeros((len(ques_imgs), len(crops)), dtype=np.float32)
            for i, q in enumerate(ques_imgs):
                for j, c in enumerate(crops):
                    scores[i, j] = match_icon(c, q)
            used = set()
            for i, q_path in enumerate(ques_list):
                if len(crops) == 0:
                    break
                j_best = int(np.argmax(scores[i]))
                order = list(np.argsort(-scores[i]))
                j_sel = next((j for j in order if j not in used), j_best)
                used.add(j_sel)
                b = boxes[j_sel]
                matches.append({
                    "ques": q_path.name,
                    "center": list(b.cxcy()),
                    "bbox": b.as_list(),
                    "score": float(scores[i, j_sel]),
                })
        else:
            # ONNX 分类：先分类 ques 与 crops，再按类别名匹配
            ques_pred = [cls.predict(q)[0] for q in ques_imgs]
            crop_pred = [cls.predict(c) for c in crops]  # (idx, prob)
            for i, q_path in enumerate(ques_list):
                label_idx = ques_pred[i]
                best = (-1.0, None, None)
                for j, (idx, prob) in enumerate(crop_pred):
                    if idx != label_idx:
                        continue
                    if prob > best[0]:
                        best = (prob, j, boxes[j])
                if best[1] is None:
                    continue
                prob, j_sel, b = best
                if prob < cls_min_prob:
                    continue
                matches.append({
                    "ques": q_path.name,
                    "center": list(b.cxcy()),
                    "bbox": b.as_list(),
                    "score": float(prob),
                    "class": cls.classes[label_idx],
                })

    # 输出目录
    out_dir.mkdir(parents=True, exist_ok=True)

    # 可选保存候选框调试图
    if save_cands:
        if boxes:
            dbg = big.copy()
            for b in boxes:
                x1, y1, x2, y2 = b.as_list()
                cv2.rectangle(dbg, (x1, y1), (x2, y2), (255, 0, 0), 2)
            ok = cv2.imwrite(str(out_dir / "cands.jpg"), dbg)
            if not ok:
                print(f"[WARN] {sample_dir.name}: 保存 cands.jpg 失败")
        else:
            cv2.imwrite(str(out_dir / "cands_none.jpg"), big)
    vis = visualize(big, matches)
    cv2.imwrite(str(out_dir / "vis.jpg"), vis)
    result = {
        "sample_id": sample_dir.name,
        "ques": [p.name for p in ques_list],
        "matches": matches,
        "meta": meta,
        "det_mode": det_mode,
    }
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description="Geetest icon 验证码 - 不拼接管线（检测+匹配）")
    parser.add_argument("--root", default="data/geetest_icon", help="样本根目录")
    parser.add_argument("--out", default="runs/geetest_infer", help="输出目录")
    parser.add_argument("--det-weights", default="", help="YOLO 权重路径，留空则使用颜色阈值回退")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cls-onnx", default="", help="可选：分类器 ONNX 文件路径")
    parser.add_argument("--cls-classes", default="", help="可选：分类器 classes.txt 路径")
    parser.add_argument("--det-mode", default="union", choices=["hsv", "edge", "union", "template", "orb"], help="无YOLO时的检测模式：候选/模板/特征点")
    parser.add_argument("--cand-k", type=int, default=6, help="保存候选数量上限（调试用）")
    parser.add_argument("--save-cands", action="store_true", help="保存候选框调试图 cands.jpg")
    parser.add_argument("--tpl-min-score", type=float, default=0.5, help="模板匹配最小分数阈值")
    parser.add_argument("--cls-min-prob", type=float, default=0.4, help="分类匹配最小概率阈值")
    parser.add_argument("--fallback", default="", help="逗号分隔的后备检测模式列表，如 'template,union'，当命中少于3时逐个尝试")
    parser.add_argument("--tpl-scales", default="", help="模板匹配的缩放列表，如 '0.7,0.8,0.9,1.0,1.1'，留空用默认")
    parser.add_argument("--tpl-angles", default="", help="模板匹配的角度列表（度），如 '-10,-5,0,5,10'，留空用默认")
    parser.add_argument("--orb-nfeatures", type=int, default=800, help="ORB 特征点数量（越多越稳也越慢）")
    parser.add_argument("--limit", type=int, default=0, help="最多处理的样本数，0 表示全部")
    args = parser.parse_args()

    root = Path(args.root)
    out_root = Path(args.out)
    det_weights = args.det_weights or None

    # 遍历子目录
    items = sorted([p for p in root.iterdir() if p.is_dir()])
    if args.limit:
        items = items[: args.limit]

    # 构建分类器（可选）
    cls = None
    if args.cls_onnx:
        if not ort:
            raise RuntimeError("未安装 onnxruntime，无法使用 --cls-onnx")
        if not args.cls_classes:
            raise ValueError("使用 --cls-onnx 时需同时提供 --cls-classes")
        cls = OnnxClassifier(args.cls_onnx, args.cls_classes)

    # 解析模板 scales/angles
    def _parse_floats(s: str) -> Optional[List[float]]:
        if not s:
            return None
        vals: List[float] = []
        for part in s.split(','):
            part = part.strip()
            if not part:
                continue
            try:
                vals.append(float(part))
            except ValueError:
                pass
        return vals or None

    tpl_scales = _parse_floats(args.tpl_scales)
    tpl_angles = _parse_floats(args.tpl_angles)

    summaries = []
    for p in items:
        out_dir = out_root / p.name
        try:
            res = process_sample(p, out_dir, det_weights, args.device, cls=cls,
                                 det_mode=args.det_mode, cand_k=args.cand_k, save_cands=args.save_cands,
                                 tpl_min_score=args.tpl_min_score, cls_min_prob=args.cls_min_prob,
                                 tpl_scales=tpl_scales, tpl_angles=tpl_angles)
            # 后备尝试
            if len(res.get("matches", [])) < 3 and not det_weights and args.fallback:
                for fm in [m.strip() for m in args.fallback.split(',') if m.strip()]:
                    if fm == res.get("det_mode"):
                        continue
                    res = process_sample(p, out_dir, det_weights, args.device, cls=cls,
                                         det_mode=fm, cand_k=args.cand_k, save_cands=args.save_cands,
                                         tpl_min_score=args.tpl_min_score, cls_min_prob=args.cls_min_prob,
                                         tpl_scales=tpl_scales, tpl_angles=tpl_angles)
                    if len(res.get("matches", [])) >= 3:
                        break
            # 汇总信息
            avg_score = 0.0
            ms = res.get("matches", [])
            if ms:
                avg_score = sum(float(m.get("score", 0.0)) for m in ms) / len(ms)
            summaries.append({
                "sample_id": p.name,
                "n_matches": len(ms),
                "avg_score": round(avg_score, 4),
                "mode": res.get("det_mode", args.det_mode),
            })
            print(f"[OK] {p.name}: 输出 -> {out_dir}")
        except Exception as e:
            print(f"[ERR] {p.name}: {e}")
            summaries.append({"sample_id": p.name, "error": str(e)})

    # 写汇总
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    # 追加 CSV，便于表格查看
    try:
        import csv
        with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "n_matches", "avg_score", "mode"])
            for r in summaries:
                w.writerow([r.get("sample_id"), r.get("n_matches"), r.get("avg_score", ""), r.get("mode", "")])
    except Exception:
        pass
    print(f"完成：{len(summaries)} 个样本，详情见 {out_root}")


if __name__ == "__main__":
    main()
