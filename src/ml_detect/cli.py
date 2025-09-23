import argparse
import os
from pathlib import Path


def _device_default() -> str:
    try:
        import torch  # lazy import，避免导入副作用

        return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    except Exception:
        return "cpu"


def train():
    parser = argparse.ArgumentParser(description="训练 YOLO 检测模型")
    parser.add_argument("--data", default="data.yaml", help="数据集配置 data.yaml 路径")
    parser.add_argument("--model", default="yolov8n.pt", help="预训练权重或模型配置")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=_device_default())
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        msg = (
            f"未找到数据集配置文件: {data_path}\n"
            "请创建一个 YOLO 数据集配置 YAML，例如:\n"
            "path: data/dataset\ntrain: images/train\nval: images/val\n"
            "names: ['class0', 'class1']\n"
            f"或通过 --data 指向你已有的 data.yaml"
        )
        raise FileNotFoundError(msg)

    print(f"Using device: {args.device}")

    # 惰性导入，减少导入时副作用和网络访问
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        batch=args.batch,
    )


def infer():
    parser = argparse.ArgumentParser(description="使用 YOLO 权重进行推理")
    parser.add_argument(
        "--weights",
        default="runs/detect/train/weights/best.pt",
        help="权重文件路径或模型名（如 yolov8n.pt）",
    )
    parser.add_argument("--source", default="assets", help="图片/视频/目录")
    parser.add_argument("--device", default=_device_default())
    args = parser.parse_args()

    # 如果提供的是本地路径但不存在，给出更友好的提示
    w = args.weights
    is_local_path = os.sep in w or w.endswith(".pt")
    if is_local_path and not Path(w).exists():
        raise FileNotFoundError(
            f"未找到权重文件: {w}\n"
            "- 若你尚未训练，请先运行: train --data <your_data.yaml>\n"
            "- 或者使用官方预训练权重: --weights yolov8n.pt（需网络可用）"
        )

    print(f"Using device: {args.device}")

    # 惰性导入
    from ultralytics import YOLO

    model = YOLO(args.weights)

    src = args.source
    if isinstance(src, str) and Path(src).exists() is False and not src.startswith(("http://", "https://")):
        print(f"警告: source '{src}' 似乎并不存在，Ultralytics 将尝试继续解析。")

    model.predict(source=src, device=args.device, save=True)
