import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    cls: int
    x: int
    y: int
    w: int
    h: int
    score: float


def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def nms(dets: List[Detection], iou_thres: float = 0.3) -> List[Detection]:
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    keep: List[Detection] = []
    for d in dets:
        if all(iou((d.x, d.y, d.w, d.h), (k.x, k.y, k.w, k.h)) < iou_thres for k in keep):
            keep.append(d)
    return keep


def match_one(
    img: np.ndarray,
    tmpl: np.ndarray,
    cls: int,
    scales: List[float],
    thres: float,
    suppress_radius: int,
) -> List[Detection]:
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tmpl_gray = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
    h0, w0 = tmpl_gray.shape[:2]
    found: List[Detection] = []
    for s in scales:
        tw = max(4, int(w0 * s))
        th = max(4, int(h0 * s))
        if tw >= img_gray.shape[1] or th >= img_gray.shape[0]:
            continue
        tmpl_s = cv2.resize(tmpl_gray, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(img_gray, tmpl_s, cv2.TM_CCOEFF_NORMED)

        # 迭代取局部最大，半径抑制，避免密集重复候选
        while True:
            minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(res)
            if maxVal < thres:
                break
            x, y = int(maxLoc[0]), int(maxLoc[1])
            found.append(Detection(cls=cls, x=x, y=y, w=tw, h=th, score=float(maxVal)))

            # 抑制邻域：将匹配图中该目标附近置零
            x1 = max(0, x - suppress_radius)
            y1 = max(0, y - suppress_radius)
            x2 = min(res.shape[1], x + tw + suppress_radius)
            y2 = min(res.shape[0], y + th + suppress_radius)
            res[y1:y2, x1:x2] = 0.0
    return found


def draw_dets(img: np.ndarray, dets: List[Detection]) -> np.ndarray:
    out = img.copy()
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
    ]
    for d in dets:
        color = palette[d.cls % len(palette)]
        cv2.rectangle(out, (d.x, d.y), (d.x + d.w, d.y + d.h), color, 2)
        label = f"q{d.cls}:{d.score:.2f}"
        cv2.putText(out, label, (d.x, max(0, d.y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description="使用模板匹配在 Geetest icon 背景图中定位 ques 图标")
    parser.add_argument("--group", type=Path, required=True, help="单组目录，内含 imgs.* 与 ques_*.png")
    parser.add_argument("--thres", type=float, default=0.82, help="匹配阈值")
    parser.add_argument("--iou", type=float, default=0.3, help="NMS IoU 阈值")
    parser.add_argument(
        "--scales",
        type=str,
        default="0.8,0.9,1.0,1.1,1.2",
        help="模板缩放比例，逗号分隔",
    )
    parser.add_argument("--max-per-cls", type=int, default=3, help="每个模板最多保留的候选数")
    parser.add_argument("--suppress-radius", type=int, default=16, help="匹配热图抑制半径像素")
    parser.add_argument("--save-vis", action="store_true", help="保存可视化结果到 group/detect_vis.jpg")
    args = parser.parse_args()

    img_path = None
    for name in ["imgs.jpg", "imgs.png", "imgs.jpeg", "imgs.webp", "imgs"]:
        p = args.group / name
        if p.exists():
            img_path = p
            break
    if img_path is None:
        raise FileNotFoundError(f"未找到 imgs.* 文件于 {args.group}")

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片: {img_path}")

    tmpl_paths = sorted(args.group.glob("ques_*.png"))
    if not tmpl_paths:
        raise FileNotFoundError(f"未找到模板 ques_*.png 于 {args.group}")

    scales = [float(s.strip()) for s in args.scales.split(",") if s.strip()]

    all_dets: List[Detection] = []
    for cls, tp in enumerate(tmpl_paths):
        tmpl = cv2.imread(str(tp), cv2.IMREAD_COLOR)
        if tmpl is None:
            continue
        dets = match_one(
            img,
            tmpl,
            cls=cls,
            scales=scales,
            thres=args.thres,
            suppress_radius=args.suppress_radius,
        )
        dets = nms(dets, iou_thres=args.iou)
        dets = dets[: args.max_per_cls]
        all_dets.extend(dets)

    # 导出 JSON 结果
    H, W = img.shape[:2]
    results = []
    for d in all_dets:
        cx = d.x + d.w / 2
        cy = d.y + d.h / 2
        results.append(
            {
                "cls": d.cls,  # 0->ques_1, 1->ques_2, 2->ques_3
                "bbox": [d.x, d.y, d.w, d.h],  # 像素
                "center": [cx, cy],
                "bbox_norm": [d.x / W, d.y / H, d.w / W, d.h / H],
                "center_norm": [cx / W, cy / H],
                "score": d.score,
            }
        )

    out_json = args.group / "detect_result.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"detections": results, "image": str(img_path.name), "W": W, "H": H}, f, ensure_ascii=False, indent=2)

    if args.save_vis:
        vis = draw_dets(img, all_dets)
        out_img = args.group / "detect_vis.jpg"
        cv2.imwrite(str(out_img), vis)

    print(f"done. candidates: {len(results)} -> {out_json}")


if __name__ == "__main__":
    main()
