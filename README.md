# 🪖 Helmet Detection · YOLOv8 + PyQt5

基于 **YOLOv8** 的安全帽佩戴实时检测系统，带 **PyQt5** 可视化界面，支持图片、视频文件、USB 摄像头与 IP/RTSP 网络摄像头多种输入源。

![demo](./docs/demo.png)

## ✨ 功能一览

| 功能 | 说明 |
|---|---|
| 🎯 目标检测 | YOLOv8-Nano 模型，检测 `Hardhat` / `NO-Hardhat` |
| 🖼️ 多源输入 | 本地图片 / 视频文件 / USB 摄像头 / RTSP/HTTP 网络流 |
| 📊 实时统计 | 检测目标数、佩戴数、未佩戴数、佩戴率、推理帧率 |
| 🚨 违规报警 | 检测到未佩戴时红色告警横幅 + 系统声音（Windows 系统提示音） |
| 📸 自动抓拍 | 违规帧每隔 5 秒自动保存到 `results/` |
| ⚙️ 可调参数 | 置信度、IoU 滑杆实时生效；CPU/GPU 切换；可替换任意 YOLOv8 权重 |
| 🔌 断线重连 | 网络摄像头流异常时自动重试 3 次 |
| 🌐 多摄像头 | USB 索引自动枚举 / RTSP URL 手动填写 |

## 📁 目录结构

```
helmet-detection/
├── app.py                  # PyQt5 可视化界面（主入口）
├── detector.py             # YOLOv8 检测核心（推理/绘制/统计）
├── train.py                # 自有数据微调脚本
├── datasets/helmet.yaml   # 数据集配置模板
├── requirements.txt        # Python 依赖清单
├── weights/                # 模型权重存放目录（自行下载 .pt）
├── samples/                # 示例图片
├── results/                # 运行产物（抓拍、日志，已被 .gitignore 排除）
└── docs/                   # 文档与截图
```

## 🚀 快速开始

### 1. 环境准备

- Python ≥ 3.8
- PyTorch（按本机显卡选择 CPU 版或 CUDA 版）

```bash
# 先装 PyTorch（CPU 版）
pip install torch torchvision

# 或 CUDA 12.1 版（有独显推荐）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 再装项目依赖
pip install -r requirements.txt
```

### 2. 获取模型权重

首次使用可直接下载公开数据集训练好的权重（类别：`Hardhat` / `NO-Hardhat`）：

```bash
# 放到 weights/ 目录下
curl -L -o weights/hardhat_yolov8n.pt \
  "https://huggingface.co/keremberke/yolov8n-hard-hat-detection/resolve/main/best.pt"
```

也可以自己训练（见下方「训练自有模型」）。

### 3. 启动界面

```bash
python app.py
```

界面操作：

- **打开图片 / 打开视频**：选择本地文件检测
- **打开摄像头**：在对话框中选择本地 USB 摄像头索引，或粘贴 RTSP/HTTP URL
- **保存截图**：将当前画面（带检测框）保存到 `results/shot_*.jpg`
- **停止**：结束当前检测任务

参数面板：

| 参数 | 说明 |
|---|---|
| 置信度 | 低于此阈值的检测框会被过滤掉，默认 0.35 |
| IoU | 非极大值抑制阈值，默认 0.45 |
| 设备 | CPU / GPU（需要 CUDA 版 PyTorch） |
| 声音报警 | 检测到未佩戴时播放系统提示音 |
| 违规自动抓拍 | 违规帧定时保存到 `results/` |

## 📷 接入摄像头

### USB / 笔记本自带摄像头

点击「打开摄像头」→ 自动枚举本机所有摄像头索引 → 选中后点「确定」。

### 网络摄像头（RTSP）

切换到「IP 摄像头 / RTSP / HTTP 流」，填入 URL：

| 厂商 | URL 模板 |
|---|---|
| 海康主码流 | `rtsp://admin:密码@IP:554/Streaming/Channels/101` |
| 海康子码流（轻量） | `rtsp://admin:密码@IP:554/Streaming/Channels/102` |
| 大华 | `rtsp://admin:密码@IP:554/cam/realstream` |
| HTTP 静态抓拍 | `http://IP/shot.jpg` |

> 💡 先在 VLC 播放器或浏览器测试 URL 是否能正常拉流。

### 常见问题

| 现象 | 解决 |
|---|---|
| 提示「无法打开视频源」 | 关闭微信/QQ/OBS 等占用摄像头的程序；系统设置→隐私→摄像头 |
| RTSP 画面很卡 | 改用子码流（102）；或把推理设备切到 CPU |
| 识别速度慢 | 装 CUDA 版 PyTorch；或把 `imgsz` 改小（见 [detector.py](./detector.py)） |

## 🏋️ 训练自有模型

准备 YOLO 格式数据集（每张图对应一个同名 `.txt` 标签文件，格式：`class_id cx cy w h`），目录结构：

```
datasets/helmet/
├── images/train/*.jpg
├── images/val/*.jpg
├── labels/train/*.txt
└── labels/val/*.txt
```

修改 `datasets/helmet.yaml` 的 `path` 为绝对路径，然后：

```bash
python train.py --model yolov8n.pt --epochs 100 --batch 16 --device 0
```

训练完成后把 `runs/train/helmet/weights/best.pt` 复制到 `weights/`，在界面里点「浏览」选中即可。

## 🧪 无界面推理脚本

不启动 PyQt，直接对一批图片跑检测并保存结果：

```python
from detector import HelmetDetector, imread_unicode, imwrite_unicode

det = HelmetDetector("weights/hardhat_yolov8n.pt", conf=0.35)
frame = imread_unicode("samples/sample_02.jpg")
result = det.predict(frame)
print(f"已佩戴: {result.safe}, 未佩戴: {result.unsafe}")
imwrite_unicode("output.jpg", result.frame)
```

## 🧱 技术栈

- **检测框架**：[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **深度学习**：PyTorch
- **GUI**：PyQt5（深色主题）
- **视频 IO**：OpenCV

## 📄 License

本项目代码采用 **MIT License** 开源，但请自行确认所使用的预训练权重（来自 keremberke/yolov8n-hard-hat-detection）和第三方数据集的各自授权条款。
