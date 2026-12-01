# -*- coding: utf-8 -*-
"""YOLOv8 安全帽佩戴检测核心。

封装模型加载、单帧推理、结果绘制与佩戴统计，供 PyQt5 界面调用。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# 绘制颜色（BGR）
SAFE_COLOR = (90, 200, 90)       # 绿色：已佩戴
UNSAFE_COLOR = (60, 60, 235)     # 红色：未佩戴
UNKNOWN_COLOR = (200, 160, 40)   # 蓝色：未知类别


def classify_name(name: str) -> str:
    """根据类别名判断佩戴状态：safe / unsafe / unknown。"""
    key = re.sub(r"[\s_\-]", "", str(name)).lower()
    if not key:
        return "unknown"
    if key.startswith("no") or key in {"none", "withouthelmet", "without"}:
        return "unsafe"
    if "hardhat" in key or "helmet" in key or key == "hat" or "安全帽" in key:
        return "safe" if "no" not in key else "unsafe"
    return "unknown"


def display_label(box: "Box") -> str:
    """画面上的英文标签（cv2 不支持中文渲染）。"""
    if box.status == "safe":
        return f"Helmet {box.conf:.2f}"
    if box.status == "unsafe":
        return f"No Helmet {box.conf:.2f}"
    return f"{box.name} {box.conf:.2f}"


def draw_boxes(frame: np.ndarray, boxes: List["Box"]) -> None:
    """在图像上绘制检测框与标签，原地修改。"""
    if not boxes:
        return
    h, w = frame.shape[:2]
    scale = 0.55 if min(h, w) < 900 else 0.7
    font = cv2.FONT_HERSHEY_SIMPLEX

    for box in boxes:
        color = {"safe": SAFE_COLOR, "unsafe": UNSAFE_COLOR}.get(box.status, UNKNOWN_COLOR)
        thickness = 3 if box.status == "unsafe" else 2
        x1, y1, x2, y2 = box.xyxy
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = display_label(box)
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, 1)
        y_text = y1 - 8
        if y_text - text_h < 0:
            y_text = y1 + text_h + 8
        cv2.rectangle(
            frame,
            (x1, y_text - text_h - 4),
            (x1 + text_w + 8, y_text + baseline),
            color,
            -1,
        )
        cv2.putText(
            frame, label, (x1 + 4, y_text), font, scale,
            (255, 255, 255), 1, cv2.LINE_AA,
        )


@dataclass
class Box:
    """单个检测框。"""
    xyxy: Tuple[int, int, int, int]
    conf: float
    name: str
    status: str  # safe / unsafe / unknown


@dataclass
class DetectionResult:
    """单帧检测结果。"""
    frame: np.ndarray
    boxes: List[Box] = field(default_factory=list)
    safe: int = 0
    unsafe: int = 0
    unknown: int = 0
    cost_ms: float = 0.0

    @property
    def total(self) -> int:
        return self.safe + self.unsafe + self.unknown

    @property
    def wear_rate(self) -> float:
        checked = self.safe + self.unsafe
        return self.safe / checked if checked else 0.0


def imread_unicode(path) -> np.ndarray | None:
    """读取含中文路径的图片。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path, image: np.ndarray) -> bool:
    """保存图片，兼容中文路径。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok, buf = cv2.imencode(path.suffix or ".jpg", image)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


class HelmetDetector:
    """YOLOv8 安全帽检测器。"""

    def __init__(self, weights, conf: float = 0.35, iou: float = 0.45,
                 device: str = "cpu", imgsz: int = 640):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device
        self.imgsz = int(imgsz)
        self.model = YOLO(self.weights)
        names = self.model.names
        self.class_names = [str(names[i]) for i in sorted(names)] if isinstance(names, dict) else list(names)

    def predict(self, frame: np.ndarray) -> DetectionResult:
        """对 BGR 图像做一次检测，返回绘制好框的结果。"""
        t0 = time.perf_counter()
        result = DetectionResult(frame=frame)
        if frame is None or frame.size == 0:
            return result

        predictions = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        annotated = frame.copy()
        pred = predictions[0]
        boxes = pred.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clses = boxes.cls.cpu().numpy().astype(int)
            for coords, score, cls_id in zip(xyxy, confs, clses):
                name = self.class_names[cls_id] if 0 <= cls_id < len(self.class_names) else str(cls_id)
                status = classify_name(name)
                box = Box(
                    xyxy=tuple(int(v) for v in coords),
                    conf=float(score),
                    name=name,
                    status=status,
                )
                result.boxes.append(box)
                if status == "safe":
                    result.safe += 1
                elif status == "unsafe":
                    result.unsafe += 1
                else:
                    result.unknown += 1

        draw_boxes(annotated, result.boxes)
        result.frame = annotated
        result.cost_ms = (time.perf_counter() - t0) * 1000
        return result
