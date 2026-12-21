# YOLO26 Suite

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

A PyQt5 desktop workbench for **YOLO26 / Ultralytics**: visual training, model verification and real-time inference in one place. Built for Windows + NVIDIA GPU, designed for industrial video-surveillance style workflows.

## Download

[**Windows portable build (CPU)**](https://github.com/liulei9898/yolo26-suite/releases/latest) — unzip and run `YOLO26-Suite.exe`, no Python required (~267 MB). It ships without CUDA: the UI, weight downloads, dataset wizard and verification all work, but training and live inference run on CPU and are slow. For full GPU speed use the source + conda setup below.

![Training console](docs/images/training-console.png)

## Features

### Visual training console

- Dataset YAML selection with automatic validation (class count, image count)
- Model picker that scans `weights/*.pt`, plus any custom `.pt`
- Hyper-parameters: epochs, imgsz, batch, device, workers, optimizer, lr0, patience
- Options: cache, AMP, plotting, resume from checkpoint
- Live loss curves (box / cls / dfl) and accuracy curves (mAP50, mAP50-95)
- Per-epoch stat cards, progress bar, and one-click stop (finishes the current epoch gracefully)
- Real-time log console with the raw Ultralytics output (warnings in amber, errors in red)
- GPU memory / utilization monitor, result directory shortcut
- Dark, icon-driven UI with vector SVG icons — no extra image assets required
- Multilingual UI (9 languages): 简体中文 / English / 日本語 / 한국어 / Русский / Español / Français / Deutsch / Italiano — switch in the header, the choice is remembered
- Dataset wizard: pick the dataset root and it detects the `images/train` + `images/val` (or `train` + `valid`) layout and class count from your labels, then writes `data.yaml` for you

### UI languages — 9 built in

简体中文 · English · 日本語 · 한국어 · Русский · Español · Français · Deutsch · Italiano

Switch any time from the header dropdown. The choice is stored in `%APPDATA%/YOLO26Suite/settings.json` and restored on the next launch; labels, buttons, dialogs, the dataset wizard, the tray menu and log messages all follow the selected language.

![Training running](docs/images/training-running.png)

### Model verification

- Inputs: USB camera, video file, single image, RTSP / HTTP stream
- Manual capture settings for USB cameras: resolution (up to 3840×2160) and frame rate, with the actual negotiated values reported back
- Annotated live preview, plus FPS, object count, frame size and per-frame latency cards
- Detection table (class / confidence / bounding box), sorted by confidence
- Save the current annotated frame to `runs/verify/`
- Automatic reconnection (2 s) on camera / stream frame failures

![Verification window](docs/images/verification.png)

### Command-line inference

`main.py` runs headless or windowed inference on camera, video, or RTSP sources.

## Requirements

| Item | Requirement |
| --- | --- |
| OS | Windows 10 / 11 (tested) |
| Python | 3.10 (3.9–3.12 should work) |
| Desktop UI | PyQt5 5.15 |
| Deep learning | PyTorch (CUDA build recommended) + Ultralytics 8.4.251 (bundled in `ultralytics/`) |
| GPU | NVIDIA GPU, CUDA 12.8 build required for RTX 50 series |

## Installation

```bash
# 1. Create a Python 3.10 environment
conda create -n yolov26 python=3.10 -y
conda activate yolov26

# 2. Install PyTorch (CUDA 12.8 build; required for RTX 50 / sm_120)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install this project (Ultralytics is bundled in ./ultralytics)
pip install -e .

# 4. Optional: desktop UI dependency
pip install PyQt5
```

> Model weights are **not** included in this repository (`weights/` is git-ignored). Put `yolo26n.pt`, `yolo26s.pt`, … into `weights/` before training or verification.

## Usage

### 1. Training

```bash
python train_gui.py
```

1. Select the dataset YAML (`data.yaml`), model weights and output directory
2. Adjust epochs / imgsz / batch / device and other hyper-parameters
3. Click **开始训练 (Start training)**; watch loss & mAP curves and logs in real time
4. Results are written to `runs/train/train_YYYYMMDD_HHMMSS/` (`weights/best.pt`, `results.csv`, plots)

Dataset YAML example:

```yaml
path: datasets/my_dataset
train: images/train
val: images/val
names:
  0: person
  1: helmet
```

### 2. Verification

Click **验证模型 (Verify model)** in the training console. The latest `best.pt` is filled in automatically.

- USB camera: pick the index (0 = default), capture resolution and frame rate
- Video / image: browse to a local file
- RTSP / HTTP: paste the stream URL (RTSP uses TCP transport)

### 3. Command-line inference

```bash
python main.py                                   # default USB camera
python main.py --source 1                        # second camera
python main.py --source video.mp4 --save         # save annotated video
python main.py --source rtsp://user:pwd@ip:554/Streaming/Channels/101 --no-show --save
python main.py --model weights/yolo26s.pt --conf 0.4 --device 0
```

Hotkeys in the preview window: `q`/`ESC` quit, `s` snapshot, `p` pause / resume.

## Project structure

```
.
├── main.py                 # command-line inference (camera / video / RTSP)
├── train_gui.py            # YOLO26 Suite desktop workbench (training + verification)
├── i18n.py                 # UI translations (9 languages)
├── weights/                # local model weights (git-ignored)
├── runs/                   # training & verification outputs (git-ignored)
├── ultralytics/            # bundled Ultralytics 8.4.251 source (YOLO26 support)
└── docs/images/            # README screenshots (en / .zh-CN / .ja)
```

## Notes

- Training calls Ultralytics `model.train()` inside a Qt worker thread; stopping is requested through the trainer's `stop` flag, so the current epoch finishes cleanly and `best.pt` stays valid.
- Verification and inference reuse the same detection pipeline, so results match `main.py`.
- RTSP streams are opened with `rtsp_transport;tcp` and reconnected automatically after frame-read failures.

## License

The bundled Ultralytics source and this project are distributed under **AGPL-3.0**. See [LICENSE](LICENSE).