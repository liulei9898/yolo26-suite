# YOLO26 Suite

[English](README.md) | **简体中文** | [日本語](README.ja.md)

基于 PyQt5 的 **YOLO26 / Ultralytics** 桌面工作台：把可视化训练、模型验证与实时推理集中在一个程序里，面向 Windows + NVIDIA GPU 与工业视频监控场景。

## 下载

[**Windows 免安装版（CPU 构建）**](https://github.com/liulei9898/yolo26-suite/releases/latest) —— 解压后双击 `YOLO26-Suite.exe` 即可，无需安装 Python（约 267 MB）。该包不含 CUDA：界面、权重下载、数据集向导、模型验证都能正常使用，但训练与实时推理在 CPU 上运行、速度较慢；需要 GPU 全速运行请按下面的源码 + conda 方式部署。

![训练控制台](docs/images/training-console.zh-CN.png)

## 功能特性

### 可视化训练控制台

- 数据集 YAML 选择并自动校验（类别数、训练/验证图片数）
- 模型下拉自动扫描 `weights/*.pt`，也可手动选择任意 `.pt`
- 常用超参数：轮数、推理尺寸、批大小、设备、线程、优化器、初始学习率、早停
- 开关项：缓存数据、混合精度（AMP）、生成图表、断点续训
- 实时损失曲线（box / cls / dfl）与精度曲线（mAP50、mAP50-95）
- 单轮指标卡、训练进度条，支持一键停止（优雅收尾当前 epoch）
- 实时日志控制台，完整保留 Ultralytics 原始输出（警告黄色、错误红色）
- GPU 显存 / 利用率监控，一键打开结果目录
- 深色主题 + 矢量 SVG 线性图标，不依赖外部图片资源
- 多语言界面（9 种语言）：简体中文 / English / 日本語 / 한국어 / Русский / Español / Français / Deutsch / Italiano，标题栏一键切换并自动记忆
- 数据集向导：只需选择数据集根目录，自动识别 `images/train` + `images/val`（或 `train` + `valid`）结构和标签里的类别数量，一键生成 `data.yaml`

### 界面语言 —— 内置 9 种

简体中文 · English · 日本語 · 한국어 · Русский · Español · Français · Deutsch · Italiano

在标题栏下拉框随时切换，选择保存在 `%APPDATA%/YOLO26Suite/settings.json`，下次启动自动沿用；标签、按钮、弹窗、数据集向导、托盘菜单与日志提示全部跟随所选语言。

![训练进行中](docs/images/training-running.zh-CN.png)

### 模型验证

- 输入源：USB 摄像头、视频文件、单张图片、RTSP / HTTP 流
- USB 摄像头可手工设置采集分辨率（最高 3840×2160）与帧率，并回显驱动实际生效值
- 实时检测画面（带检测框），FPS / 目标数 / 画面尺寸 / 单帧耗时指标卡
- 检测结果表：类别 / 置信度 / 坐标，按置信度排序
- 一键保存当前检测画面到 `runs/verify/`
- 摄像头或网络流取帧失败时 2 秒自动重连

![模型验证窗口](docs/images/verification.zh-CN.png)

### 命令行推理

`main.py` 支持在摄像头、视频文件、RTSP 流上做无界面或窗口化的实时检测。

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Windows 10 / 11（已实测） |
| Python | 3.10（3.9–3.12 预期可用） |
| 桌面界面 | PyQt5 5.15 |
| 深度学习 | PyTorch（建议 CUDA 版本）+ Ultralytics 8.4.251（已内置于 `ultralytics/`） |
| GPU | NVIDIA 显卡；RTX 50 系列必须使用 CUDA 12.8 版 PyTorch |

## 安装

```bash
# 1. 创建 Python 3.10 环境
conda create -n yolov26 python=3.10 -y
conda activate yolov26

# 2. 安装 PyTorch（CUDA 12.8 版本，RTX 50 系列 sm_120 必须）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. 安装本项目（Ultralytics 源码已内置在 ./ultralytics）
pip install -e .

# 4. 可选：桌面界面依赖
pip install PyQt5
```

> 仓库**不包含**模型权重（`weights/` 已在 `.gitignore` 中）。训练或验证前请把 `yolo26n.pt`、`yolo26s.pt` 等权重放入 `weights/`。

## 使用说明

### 1. 训练

```bash
python train_gui.py
```

1. 选择数据集 YAML（`data.yaml`）、模型权重、输出目录
2. 调整轮数 / 尺寸 / 批大小 / 设备等参数
3. 点击「开始训练」，实时查看损失曲线、mAP 曲线与日志
4. 结果写入 `runs/train/train_YYYYMMDD_HHMMSS/`（含 `weights/best.pt`、`results.csv`、图表）

数据集 YAML 示例：

```yaml
path: datasets/my_dataset
train: images/train
val: images/val
names:
  0: person
  1: helmet
```

### 2. 验证

在训练控制台点击「验证模型（图片 / 视频 / RTSP / 摄像头）」，程序会自动填入本次训练的 `best.pt`。

- USB 摄像头：填写序号（0 为默认），可选采集分辨率与帧率
- 视频 / 图片：浏览本地文件
- RTSP / HTTP：粘贴流地址（RTSP 使用 TCP 传输）

### 3. 命令行推理

```bash
python main.py                                   # 默认 USB 摄像头
python main.py --source 1                        # 第二个摄像头
python main.py --source video.mp4 --save         # 保存检测结果视频
python main.py --source rtsp://user:pwd@ip:554/Streaming/Channels/101 --no-show --save
python main.py --model weights/yolo26s.pt --conf 0.4 --device 0
```

预览窗口快捷键：`q` / `ESC` 退出，`s` 截图，`p` 暂停 / 继续。

## 目录结构

```
.
├── main.py                 # 命令行推理（摄像头 / 视频 / RTSP）
├── train_gui.py            # YOLO26 Suite 桌面工作台（训练 + 验证）
├── i18n.py                 # 界面多语言文案（9 种语言）
├── weights/                # 本地模型权重（不入库）
├── runs/                   # 训练与验证输出（不入库）
├── ultralytics/            # 内置 Ultralytics 8.4.251 源码（支持 YOLO26）
└── docs/images/            # README 截图（en / .zh-CN / .ja 各一套）
```

## 说明

- 训练在 Qt 工作线程中调用 Ultralytics `model.train()`；停止请求通过 trainer 的 `stop` 标志实现，当前 epoch 会正常收尾，`best.pt` 不会损坏。
- 验证与命令行推理共用同一套检测流程，结果与 `main.py` 一致。
- RTSP 流以 `rtsp_transport;tcp` 打开，取帧失败后自动重连。

## 许可

内置 Ultralytics 源码与本项目均遵循 **AGPL-3.0** 协议，详见 [LICENSE](LICENSE)。