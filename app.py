# -*- coding: utf-8 -*-
"""安全帽佩戴检测系统 —— PyQt5 可视化界面。

支持图片、视频文件与摄像头实时检测，实时统计佩戴情况，
发现未佩戴安全帽时进行声音报警并自动抓拍。
"""

from __future__ import annotations

import os
# 抑制 OpenCV 摄像头枚举时的 DSHOW / obsensor 警告
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
    QFrame,
)

from detector import HelmetDetector, imread_unicode, imwrite_unicode

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
RESULTS_DIR = BASE_DIR / "results"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "hardhat_yolov8n.pt"


def enumerate_cameras(max_check: int = 8) -> list[int]:
    """枚举本机可用的 USB/虚拟摄像头索引。

    通过快速 VideoCapture 尝试 index 0..max_check-1，能打开并成功读一帧
    即视为可用。返回可用索引列表。
    """
    available: list[int] = []
    for idx in range(max_check):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened() and sys.platform == "win32":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        try:
            ok, frame = cap.read()
            if ok and frame is not None:
                available.append(idx)
        finally:
            cap.release()
    return available


class CameraDialog(QDialog):
    """选择摄像头来源：USB 索引或 IP/RTSP URL。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择摄像头")
        self.setModal(True)
        self.resize(460, 260)
        self.chosen: int | str | None = None

        layout = QVBoxLayout(self)

        self.radio_usb = QRadioButton("USB / 本地摄像头")
        self.radio_usb.setChecked(True)
        self.radio_url = QRadioButton("IP 摄像头 / RTSP / HTTP 流")
        layout.addWidget(self.radio_usb)
        layout.addWidget(self.radio_url)

        grid = QGridLayout()
        grid.addWidget(QLabel("摄像头"), 0, 0)
        self.usb_combo = QComboBox()
        grid.addWidget(self.usb_combo, 0, 1)

        self.btn_refresh = QPushButton("刷新")
        self.btn_refresh.setFixedWidth(60)
        grid.addWidget(self.btn_refresh, 0, 2)

        grid.addWidget(QLabel("URL"), 1, 0)
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("rtsp://user:pass@ip:port/stream  或  http://ip/shot.jpg")
        self.url_edit.setEnabled(False)
        grid.addWidget(self.url_edit, 1, 1, 1, 2)
        layout.addLayout(grid)

        self.tip = QLabel("RTSP 示例：rtsp://admin:123456@192.168.1.64:554/stream1")
        self.tip.setStyleSheet("color: #8b95a5; font-size: 12px;")
        layout.addWidget(self.tip)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("确定")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.radio_usb.toggled.connect(self._on_mode)
        self.btn_refresh.clicked.connect(self._refresh)
        self._refresh()

    def _on_mode(self, usb_checked: bool):
        self.usb_combo.setEnabled(usb_checked)
        self.btn_refresh.setEnabled(usb_checked)
        self.url_edit.setEnabled(not usb_checked)

    def _refresh(self):
        self.usb_combo.clear()
        self.usb_combo.addItem("正在扫描…", -1)
        QApplication.processEvents()
        indices = enumerate_cameras()
        self.usb_combo.clear()
        if indices:
            for idx in indices:
                self.usb_combo.addItem(f"摄像头 {idx}", idx)
        else:
            self.usb_combo.addItem("未检测到本地摄像头", -1)

    def accept(self):
        if self.radio_usb.isChecked():
            idx = self.usb_combo.currentData()
            if idx is None or idx < 0:
                QMessageBox.information(self, "提示", "未检测到本地摄像头，可切换到 URL 模式")
                return
            self.chosen = int(idx)
        else:
            url = self.url_edit.text().strip()
            if not url:
                QMessageBox.warning(self, "提示", "请输入摄像头 URL")
                return
            self.chosen = url
        super().accept()


class WarmupThread(QThread):
    """后台预热推理引擎，absorb 首次推理的初始化耗时。"""

    done = pyqtSignal(bool, str)

    def __init__(self, weights, parent=None):
        super().__init__(parent)
        self.weights = str(weights)

    def run(self):
        try:
            detector = HelmetDetector(self.weights, device="cpu")
            detector.predict(np.zeros((480, 640, 3), dtype=np.uint8))
            self.done.emit(True, "ok")
        except Exception as exc:
            self.done.emit(False, str(exc))


class DetectionWorker(QThread):
    """后台检测线程：逐帧读取视频源并推理，避免阻塞界面。"""

    frame_ready = pyqtSignal(object)
    stats_ready = pyqtSignal(dict)
    log = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, detector: HelmetDetector, kind: str, source, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.kind = kind          # image / video / camera
        self.source = source
        self._running = True

    def stop(self):
        self._running = False

    def _process(self, frame: np.ndarray):
        result = self.detector.predict(frame)
        self.frame_ready.emit(result.frame)
        self.stats_ready.emit({
            "safe": result.safe,
            "unsafe": result.unsafe,
            "unknown": result.unknown,
            "total": result.total,
            "cost_ms": result.cost_ms,
        })

    def run(self):
        try:
            if self.kind == "image":
                frame = imread_unicode(self.source)
                if frame is None:
                    self.failed.emit(f"无法读取图片：{self.source}")
                    return
                self._process(frame)
                return

            # Windows USB 摄像头默认后端打开失败时，回退到 DSHOW
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened() and isinstance(self.source, int) and sys.platform == "win32":
                cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)

            if not cap.isOpened():
                self.failed.emit("无法打开视频源，请检查摄像头是否被占用或 URL 是否有效")
                return

            is_network = isinstance(self.source, str)
            retry_left = 3 if is_network else 0
            fail_streak = 0
            fps = cap.get(cv2.CAP_PROP_FPS)
            interval = 1.0 / fps if fps and 1 < fps < 240 else 0.0

            try:
                while self._running:
                    t0 = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        fail_streak += 1
                        # 网络流：连续读失败触发重连
                        if is_network and fail_streak >= 5 and retry_left > 0:
                            retry_left -= 1
                            self.log.emit(f"视频流中断，尝试重连（剩 {retry_left} 次）…")
                            cap.release()
                            self.msleep(1500)
                            cap.open(self.source)
                            fail_streak = 0
                            if not cap.isOpened():
                                break
                            continue
                        break
                    fail_streak = 0
                    self._process(frame)
                    if interval:
                        wait = interval - (time.perf_counter() - t0)
                        if wait > 0:
                            self.msleep(int(wait * 1000))
            finally:
                cap.release()

            if self.kind == "video" and self._running:
                self.log.emit("视频播放结束")
        except Exception as exc:  # 防止线程异常直接崩溃
            self.failed.emit(f"检测过程出错：{exc}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.detector: HelmetDetector | None = None
        self.detector_key = None
        self.worker: DetectionWorker | None = None
        self.last_frame: np.ndarray | None = None
        self.fps_ema = 0.0
        self.last_alarm_ts = 0.0
        self.last_snapshot_ts = 0.0
        self._loading = False
        self.warmup: WarmupThread | None = None
        self.pending_source = None

        self._build_ui()
        self._apply_style()
        self.statusBar().showMessage(f"模型：{Path(self.model_edit.text()).name}")
        self.log("系统就绪，可打开图片 / 视频或启动摄像头")
        self._start_warmup()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self.setWindowTitle("安全帽佩戴检测系统 · YOLOv8")
        self.resize(1280, 800)
        self.setMinimumSize(1080, 680)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # 左侧：操作栏 + 画面
        left = QVBoxLayout()
        left.setSpacing(10)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.btn_image = QPushButton("打开图片")
        self.btn_video = QPushButton("打开视频")
        self.btn_camera = QPushButton("打开摄像头")
        self.btn_snapshot = QPushButton("保存截图")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("danger")
        self.btn_stop.setEnabled(False)
        for btn in (self.btn_image, self.btn_video, self.btn_camera, self.btn_snapshot, self.btn_stop):
            bar.addWidget(btn)
        bar.addStretch(1)
        left.addLayout(bar)

        self.video_label = QLabel("等待输入：打开图片 / 视频，或启动摄像头")
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(760, 500)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left.addWidget(self.video_label, 1)
        root.addLayout(left, 1)

        # 右侧：统计 + 设置 + 日志
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(340)
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(16, 16, 16, 16)
        pv.setSpacing(12)

        title = QLabel("检测结果")
        title.setObjectName("panelTitle")
        pv.addWidget(title)

        stats_grid = QGridLayout()
        stats_grid.setHorizontalSpacing(8)
        stats_grid.setVerticalSpacing(10)
        self.lbl_total = self._stat_row(stats_grid, 0, "检测目标", "#d8dee9")
        self.lbl_safe = self._stat_row(stats_grid, 1, "已佩戴安全帽", "#5cd65c")
        self.lbl_unsafe = self._stat_row(stats_grid, 2, "未佩戴安全帽", "#ff5f56")
        self.lbl_rate = self._stat_row(stats_grid, 3, "佩戴率", "#4da3ff")
        self.lbl_fps = self._stat_row(stats_grid, 4, "推理帧率 (FPS)", "#9aa4b2")
        pv.addLayout(stats_grid)

        self.banner = QLabel("等待检测")
        self.banner.setObjectName("banner")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setFixedHeight(46)
        self._set_banner("idle", "等待检测")
        pv.addWidget(self.banner)

        # 参数设置
        settings = QGroupBox("参数设置")
        sg = QGridLayout(settings)
        sg.setHorizontalSpacing(8)
        sg.setVerticalSpacing(6)

        sg.addWidget(QLabel("模型"), 0, 0)
        self.model_edit = QLineEdit(str(DEFAULT_WEIGHTS if DEFAULT_WEIGHTS.exists() else "yolov8n.pt"))
        self.model_edit.setReadOnly(True)
        self.model_edit.setCursorPosition(0)
        self.model_edit.setToolTip(self.model_edit.text())
        self.btn_browse = QPushButton("浏览")
        self.btn_browse.setFixedWidth(58)
        sg.addWidget(self.model_edit, 0, 1)
        sg.addWidget(self.btn_browse, 0, 2)

        sg.addWidget(QLabel("置信度"), 1, 0)
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(35)
        self.conf_value = QLabel("0.35")
        self.conf_value.setFixedWidth(38)
        sg.addWidget(self.conf_slider, 1, 1)
        sg.addWidget(self.conf_value, 1, 2)

        sg.addWidget(QLabel("IoU"), 2, 0)
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(10, 90)
        self.iou_slider.setValue(45)
        self.iou_value = QLabel("0.45")
        self.iou_value.setFixedWidth(38)
        sg.addWidget(self.iou_slider, 2, 1)
        sg.addWidget(self.iou_value, 2, 2)

        sg.addWidget(QLabel("设备"), 3, 0)
        self.device_combo = QComboBox()
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("GPU (CUDA)", "cuda")
        sg.addWidget(self.device_combo, 3, 1, 1, 2)

        self.sound_check = QCheckBox("未佩戴时声音报警")
        self.sound_check.setChecked(True)
        self.snapshot_check = QCheckBox("违规自动抓拍")
        self.snapshot_check.setChecked(True)
        sg.addWidget(self.sound_check, 4, 0, 1, 3)
        sg.addWidget(self.snapshot_check, 5, 0, 1, 3)
        pv.addWidget(settings)

        pv.addWidget(QLabel("操作日志"))
        self.log_list = QListWidget()
        self.log_list.setObjectName("logList")
        self.log_list.setWordWrap(True)
        self.log_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        pv.addWidget(self.log_list, 1)

        root.addWidget(panel)

        # 信号绑定
        self.btn_image.clicked.connect(self.open_image)
        self.btn_video.clicked.connect(self.open_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_snapshot.clicked.connect(self.save_snapshot)
        self.btn_browse.clicked.connect(self.browse_model)
        self.conf_slider.valueChanged.connect(self.on_conf_changed)
        self.iou_slider.valueChanged.connect(self.on_iou_changed)
        self.device_combo.currentIndexChanged.connect(self.on_device_changed)

    def _stat_row(self, grid: QGridLayout, row: int, name: str, color: str) -> QLabel:
        name_label = QLabel(name)
        name_label.setObjectName("statName")
        value_label = QLabel("--")
        value_label.setObjectName("statValue")
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        value_label.setStyleSheet(f"color: {color};")
        grid.addWidget(name_label, row, 0)
        grid.addWidget(value_label, row, 1)
        return value_label

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1b1e24;
                color: #d8dee9;
                font-family: "Microsoft YaHei", "Segoe UI";
                font-size: 13px;
            }
            QLabel#videoLabel {
                background-color: #101216;
                border: 1px solid #2c313a;
                border-radius: 10px;
                color: #6b7280;
                font-size: 15px;
            }
            QFrame#panel {
                background-color: #23272f;
                border-radius: 10px;
            }
            QLabel#panelTitle { font-size: 16px; font-weight: bold; color: #ffffff; }
            QLabel#statName { color: #9aa4b2; }
            QLabel#statValue { font-size: 20px; font-weight: bold; }
            QGroupBox {
                border: 1px solid #2c313a;
                border-radius: 8px;
                margin-top: 14px;
                padding-top: 10px;
                font-weight: bold;
                color: #9aa4b2;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton {
                background-color: #2d3340;
                border: 1px solid #3a4150;
                border-radius: 6px;
                padding: 7px 14px;
                color: #d8dee9;
            }
            QPushButton:hover { background-color: #37404f; border-color: #4c586b; }
            QPushButton:pressed { background-color: #232a35; }
            QPushButton:disabled { color: #5b6472; background-color: #262b34; border-color: #2c313a; }
            QPushButton#danger { border-color: #7a3a3a; color: #ff8f88; }
            QPushButton#danger:hover { background-color: #3a2b2e; }
            QLineEdit {
                background-color: #1b1e24;
                border: 1px solid #3a4150;
                border-radius: 6px;
                padding: 6px;
                color: #cfd6e0;
            }
            QComboBox {
                background-color: #1b1e24;
                border: 1px solid #3a4150;
                border-radius: 6px;
                padding: 5px 8px;
            }
            QComboBox QAbstractItemView {
                background-color: #23272f;
                selection-background-color: #2f80ed;
                border: 1px solid #3a4150;
            }
            QSlider::groove:horizontal {
                height: 4px; background: #3a4150; border-radius: 2px;
            }
            QSlider::sub-page:horizontal { background: #2f80ed; border-radius: 2px; }
            QSlider::handle:horizontal {
                background: #4da3ff; width: 14px; margin: -6px 0; border-radius: 7px;
            }
            QCheckBox { spacing: 6px; color: #b9c2cf; }
            QListWidget#logList {
                background-color: #1b1e24;
                border: 1px solid #2c313a;
                border-radius: 6px;
                color: #aab3c0;
            }
            QListWidget#logList::item { padding: 3px 4px; }
            QStatusBar { background-color: #23272f; color: #8b95a5; }
        """)

    # -------------------------------------------------------------- actions
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", str(BASE_DIR),
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if path:
            self.start_source("image", path)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", str(BASE_DIR),
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.flv *.wmv)",
        )
        if path:
            self.start_source("video", path)

    def open_camera(self):
        dlg = CameraDialog(self)
        if dlg.exec_() != QDialog.Accepted or dlg.chosen is None:
            return
        self.start_source("camera", dlg.chosen)

    def _describe_camera_source(self, source) -> str:
        if isinstance(source, int):
            return f"本地摄像头 #{source}"
        if isinstance(source, str):
            return f"网络流：{source}"
        return str(source)

    def start_source(self, kind: str, source):
        self.stop_detection(silent=True)

        if self.warmup is not None and self.warmup.isRunning():
            self.pending_source = (kind, source)
            self.video_label.setText("模型预热中，完成后自动开始检测…")
            self.log("模型预热中，完成后将自动开始检测")
            return

        detector = self._ensure_detector()
        if detector is None:
            return

        self.last_frame = None
        self.fps_ema = 0.0
        self.video_label.setText("正在检测…")

        worker = DetectionWorker(detector, kind, source)
        worker.frame_ready.connect(self.on_frame)
        worker.stats_ready.connect(self.on_stats)
        worker.log.connect(self.log)
        worker.failed.connect(self.on_failed)
        self.worker = worker
        worker.start()

        self.btn_stop.setEnabled(True)
        if kind == "image":
            self.log(f"开始检测图片：{Path(source).name}")
        elif kind == "video":
            self.log(f"开始检测视频：{Path(source).name}")
        else:
            self.log(f"已启动摄像头检测（{self._describe_camera_source(source)}）")

    def stop_detection(self, silent: bool = False):
        self.pending_source = None
        if self.worker is not None:
            self.worker.stop()
            if not self.worker.wait(3000):
                self.worker.terminate()
                self.worker.wait()
            self.worker = None
            if not silent:
                self.log("已停止检测")
        self.btn_stop.setEnabled(False)

    def browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型权重", str(WEIGHTS_DIR), "PyTorch 权重 (*.pt)",
        )
        if not path:
            return
        self.detector = None
        self.detector_key = None
        self.model_edit.setText(path)
        self.model_edit.setCursorPosition(0)
        self.model_edit.setToolTip(path)
        self.statusBar().showMessage(f"模型：{Path(path).name}")
        self.log(f"已选择模型：{Path(path).name}")

    def _start_warmup(self):
        weights = self.model_edit.text().strip()
        if not weights or not Path(weights).exists():
            return
        self.warmup = WarmupThread(weights, self)
        self.warmup.done.connect(self._on_warmup_done)
        self.warmup.start()
        self.statusBar().showMessage("正在后台初始化推理引擎…")
        self.log("正在后台初始化推理引擎，首次启动约需十几秒，请稍候")

    def _on_warmup_done(self, ok: bool, message: str):
        self.warmup = None
        if ok:
            self.log("推理引擎准备就绪")
            self.statusBar().showMessage(f"模型：{Path(self.model_edit.text()).name}")
        else:
            self.log(f"模型预热失败：{message}")
        if self.pending_source is not None:
            kind, source = self.pending_source
            self.pending_source = None
            self.start_source(kind, source)

    def save_snapshot(self):
        if self.last_frame is None:
            self.log("暂无可保存的画面")
            return
        path = self._save_frame(self.last_frame, "shot")
        if path:
            self.log(f"截图已保存：{path.name}")

    # -------------------------------------------------------------- params
    def on_conf_changed(self, value: int):
        self.conf_value.setText(f"{value / 100:.2f}")
        if self.detector is not None:
            self.detector.conf = value / 100

    def on_iou_changed(self, value: int):
        self.iou_value.setText(f"{value / 100:.2f}")
        if self.detector is not None:
            self.detector.iou = value / 100

    def on_device_changed(self):
        self.detector = None
        self.detector_key = None
        self.log(f"推理设备已切换为：{self.device_combo.currentText()}")

    def _ensure_detector(self) -> HelmetDetector | None:
        if self._loading:
            return None
        weights = self.model_edit.text().strip()
        if not weights or not Path(weights).exists():
            QMessageBox.warning(self, "模型文件不存在", "请先选择有效的 YOLOv8 权重文件（.pt）")
            return None

        device = "cuda:0" if self.device_combo.currentData() == "cuda" else "cpu"
        if device.startswith("cuda"):
            try:
                import torch
                if not torch.cuda.is_available():
                    device = "cpu"
                    self.log("未检测到可用 CUDA，已自动切换到 CPU")
            except Exception:
                device = "cpu"

        key = (weights, device)
        if self.detector is not None and self.detector_key == key:
            return self.detector

        self._loading = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.statusBar().showMessage("正在加载模型…")
        QApplication.processEvents()
        try:
            detector = HelmetDetector(
                weights,
                conf=self.conf_slider.value() / 100,
                iou=self.iou_slider.value() / 100,
                device=device,
            )
        except Exception as exc:
            QMessageBox.critical(self, "模型加载失败", f"无法加载模型：\n{exc}")
            return None
        finally:
            QApplication.restoreOverrideCursor()
            self._loading = False

        self.detector = detector
        self.detector_key = key
        classes = "、".join(detector.class_names)
        self.statusBar().showMessage(f"模型：{Path(weights).name}（{device}）类别：{classes}")
        self.log(f"模型加载完成，类别：{classes}")
        return detector

    # -------------------------------------------------------------- signals
    def on_frame(self, frame: np.ndarray):
        self.last_frame = frame
        self._show_frame(frame)

    def on_stats(self, stats: dict):
        self.lbl_total.setText(str(stats["total"]))
        self.lbl_safe.setText(str(stats["safe"]))
        self.lbl_unsafe.setText(str(stats["unsafe"]))

        checked = stats["safe"] + stats["unsafe"]
        self.lbl_rate.setText(f"{stats['safe'] / checked * 100:.0f}%" if checked else "--")

        cost = max(stats["cost_ms"], 1e-3)
        fps = 1000.0 / cost
        self.fps_ema = fps if self.fps_ema <= 0 else self.fps_ema * 0.85 + fps * 0.15
        self.lbl_fps.setText(f"{self.fps_ema:.1f}")

        if stats["unsafe"] > 0:
            self._set_banner("bad", f"警告：{stats['unsafe']} 人未佩戴安全帽")
            now = time.time()
            if self.sound_check.isChecked() and now - self.last_alarm_ts > 2.5:
                self.last_alarm_ts = now
                self._play_alarm()
            if (
                self.snapshot_check.isChecked()
                and self.last_frame is not None
                and now - self.last_snapshot_ts > 5
            ):
                self.last_snapshot_ts = now
                path = self._save_frame(self.last_frame, "alert")
                if path:
                    self.log(f"违规抓拍已保存：{path.name}")
        elif stats["total"] > 0:
            self._set_banner("ok", "检测正常：均已佩戴安全帽")
        else:
            self._set_banner("idle", "未检测到安全帽目标")

    def on_failed(self, message: str):
        self.log(message)
        self._set_banner("idle", "检测异常，请检查输入源")
        self.statusBar().showMessage(message)

    # -------------------------------------------------------------- helpers
    def _show_frame(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        area = self.video_label.size()
        if area.width() > 10 and area.height() > 10:
            pixmap = pixmap.scaled(area, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

    def _set_banner(self, state: str, text: str):
        styles = {
            "ok": "background-color: rgba(46, 160, 67, 0.18); color: #5cd65c;"
                  " border: 1px solid #2f7d3b; border-radius: 8px; font-weight: bold;",
            "bad": "background-color: rgba(200, 50, 50, 0.20); color: #ff6b63;"
                   " border: 1px solid #a83a35; border-radius: 8px; font-weight: bold;",
            "idle": "background-color: rgba(120, 130, 145, 0.12); color: #9aa4b2;"
                    " border: 1px solid #3a4150; border-radius: 8px; font-weight: bold;",
        }
        self.banner.setStyleSheet(styles.get(state, styles["idle"]))
        self.banner.setText(text)

    def _save_frame(self, frame: np.ndarray, prefix: str) -> Path | None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
        return path if imwrite_unicode(path, frame) else None

    @staticmethod
    def _play_alarm():
        if sys.platform == "win32":
            try:
                import winsound
                winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
                return
            except Exception:
                pass
        QApplication.beep()

    def log(self, text: str):
        self.log_list.addItem(f"[{datetime.now():%H:%M:%S}] {text}")
        self.log_list.scrollToBottom()
        while self.log_list.count() > 200:
            self.log_list.takeItem(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.last_frame is not None:
            self._show_frame(self.last_frame)

    def closeEvent(self, event):
        self.stop_detection(silent=True)
        if self.warmup is not None and self.warmup.isRunning():
            self.warmup.terminate()
            self.warmup.wait(1000)
        super().closeEvent(event)


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
