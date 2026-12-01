# -*- coding: utf-8 -*-
"""YOLOv8 安全帽检测模型训练脚本。

用法示例：
    python train.py --data datasets/helmet.yaml --epochs 100 --batch 16 --device 0
训练完成后将 runs/train/helmet/weights/best.pt 复制到 weights/ 目录，
即可在界面中通过“浏览”按钮选择使用。
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="训练安全帽佩戴检测模型（YOLOv8）")
    parser.add_argument("--model", default="yolov8n.pt", help="预训练权重，如 yolov8n.pt / yolov8s.pt")
    parser.add_argument("--data", default=str(BASE_DIR / "datasets" / "helmet.yaml"), help="数据集配置文件")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="GPU 编号，cpu 表示使用 CPU")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="helmet", help="训练任务名称")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(BASE_DIR / "runs" / "train"),
        name=args.name,
        pretrained=True,
    )
    print(f"训练完成，最优权重：runs/train/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
