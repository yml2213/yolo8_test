#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="一键：导出YOLO数据→训练检测器→评估(YOLO+分类器+模板兜底)")
    # 数据与结果
    parser.add_argument("--data-root", type=Path, default=Path("data/geetest_icon"))
    parser.add_argument("--bank", type=Path, default=Path("data/ques_bank"))
    parser.add_argument("--results-root", type=Path, default=Path("runs/geetest_infer"), help="模板定位结果所在目录")
    parser.add_argument("--generate-template", action="store_true", help="先用模板模式跑一遍定位，更新 results-root")
    parser.add_argument("--tpl-min-score", type=float, default=0.6)
    parser.add_argument("--tpl-scales", default="", help="模板缩放列表，如 '0.7,0.8,0.9,1.0,1.1'")
    parser.add_argument("--tpl-angles", default="", help="模板角度列表，如 '-10,-5,0,5,10'")
    parser.add_argument("--template-limit", type=int, default=0, help="模板生成时最多处理样本数，0代表全部")

    # 导出与训练
    parser.add_argument("--dataset-out", type=Path, default=Path("yolo_icon_dataset"))
    parser.add_argument("--min-matches", type=int, default=1, help="导出YOLO数据时保留匹配数≥该值的样本")
    parser.add_argument("--class-mode", choices=["one", "per-class"], default="one")
    parser.add_argument("--mode-filter", default="template", help="导出YOLO时筛选 result.json 的 det_mode，默认 template")
    parser.add_argument("--min-score", type=float, default=0.0, help="导出YOLO时保留 score≥该阈值的框")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")

    # 评估
    parser.add_argument("--eval-out", type=Path, default=Path("runs/geetest_infer_yolo"))
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--cls-onnx", type=Path, default=Path("models/best_classifier.onnx"))
    parser.add_argument("--cls-classes", type=Path, default=Path("models/classes.txt"))
    args = parser.parse_args()

    py = sys.executable

    # 0) 可选：用模板模式生成/刷新定位结果
    if args.generate_template:
        cmd = [
            py, "scripts/geetest_pipeline.py",
            "--root", str(args.data_root),
            "--out", str(args.results_root),
            "--det-mode", "template",
            "--tpl-min-score", str(args.tpl_min_score),
        ]
        if args.template_limit:
            cmd += ["--limit", str(args.template_limit)]
        if args.tpl_scales:
            cmd += [f"--tpl-scales={args.tpl_scales}"]
        if args.tpl_angles:
            cmd += [f"--tpl-angles={args.tpl_angles}"]
        # 生成模板时也尝试兜底，提高命中覆盖
        cmd += ["--fallback", "union"]
        run(cmd)

    # 1) 从模板结果导出YOLO数据
    run([
        py, "scripts/export_yolo_dataset_from_template.py",
        "--results-root", str(args.results_root),
        "--data-root", str(args.data_root),
        "--bank", str(args.bank),
        "--out", str(args.dataset_out),
        "--class-mode", args.class_mode,
        "--mode-filter", args.mode_filter,
        "--min-score", str(args.min_score),
        "--min-matches", str(args.min_matches),
    ])

    # 2) 训练YOLO检测器
    run([
        py, "scripts/train_yolo_detector.py",
        "--data", str(args.dataset_out / ("yolo_icon.yaml" if args.class_mode == "one" else "yolo_icon_multi.yaml")),
        "--model", args.weights,
        "--epochs", str(args.epochs),
        "--imgsz", str(args.imgsz),
        "--batch", str(args.batch),
        "--device", args.device,
    ])

    # 3) 评估（YOLO+分类器，模板兜底）
    yolo_best = Path("runs/detect/train/weights/best.pt")
    if not yolo_best.exists():
        yolo_best = Path("runs/detect/train2/weights/best.pt")  # 容错
    eval_cmd = [
        py, "scripts/geetest_pipeline.py",
        "--root", str(args.data_root),
        "--out", str(args.eval_out),
        "--det-weights", str(yolo_best),
        "--fallback", "template",
        "--save-cands",
    ]
    if args.tpl_scales:
        eval_cmd += [f"--tpl-scales={args.tpl_scales}"]
    if args.tpl_angles:
        eval_cmd += [f"--tpl-angles={args.tpl_angles}"]
    if args.eval_limit:
        eval_cmd += ["--limit", str(args.eval_limit)]
    # 分类器（若存在）
    if args.cls_onnx.exists() and args.cls_classes.exists():
        eval_cmd += ["--cls-onnx", str(args.cls_onnx), "--cls-classes", str(args.cls_classes)]
    run(eval_cmd)

    # 4) 汇总统计
    run([py, "scripts/analyze_infer_results.py", "--root", str(args.eval_out)])


if __name__ == "__main__":
    main()
