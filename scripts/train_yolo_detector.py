#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser(description="训练 YOLO 检测器（用于 icon 定位）")
    parser.add_argument("--data", default="yolo_icon_dataset/yolo_icon.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device)


if __name__ == "__main__":
    main()

