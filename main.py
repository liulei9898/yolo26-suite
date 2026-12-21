"""YOLO26 Suite 实时检测程序（摄像头 / 视频文件 / RTSP 流）

运行环境：conda 环境 yolov26
用法示例：
    python main.py                          # 默认使用摄像头 0
    python main.py --source 1               # 指定第 2 个摄像头
    python main.py --source video.mp4       # 本地视频文件
    python main.py --source rtsp://user:pwd@192.168.1.64:554/Streaming/Channels/101
    python main.py --model weights/yolo26s.pt --conf 0.4 --save
    python main.py --no-show --save         # 无人值守运行，只保存结果视频

快捷键（显示窗口时）：
    q / ESC  退出
    s        保存当前帧截图
    p        暂停 / 继续
"""

import argparse
import os
import sys
import time
from pathlib import Path

# RTSP 使用 TCP 传输，减少丢包导致的花屏 / 断流
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "weights" / "yolo26n.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO26 实时检测（摄像头 / 视频 / RTSP）")
    parser.add_argument("--source", default="0", help="视频源：摄像头序号、视频文件路径或 RTSP 地址，默认 0")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="模型权重路径，默认 weights/yolo26n.pt")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值，默认 0.25")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值，默认 0.45")
    parser.add_argument("--imgsz", type=int, default=640, help="推理尺寸，默认 640")
    parser.add_argument("--device", default="0", help="推理设备：0 表示 GPU，cpu 表示 CPU，默认 0")
    parser.add_argument("--classes", default="", help="只检测指定类别，逗号分隔，例如 0,2")
    parser.add_argument("--save", action="store_true", help="保存检测结果视频")
    parser.add_argument("--outdir", default=str(ROOT / "runs" / "detect"), help="结果保存目录")
    parser.add_argument("--no-show", action="store_true", help="不弹出显示窗口（无人值守模式）")
    parser.add_argument("--reconnect", type=int, default=5, help="断流后重连间隔秒数，默认 5")
    return parser.parse_args()


def normalize_source(source: str):
    """摄像头序号返回 int，其余（视频文件 / RTSP / RTMP / HTTP 流）返回字符串。"""
    return int(source) if source.isdigit() else source


def open_capture(source):
    """打开视频源；Windows 下优先使用 DirectShow 打开本地摄像头，降低启动延迟。"""
    if sys.platform == "win32" and isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(source)


def main():
    args = parse_args()
    source = normalize_source(args.source)
    classes = [int(c) for c in args.classes.split(",") if c.strip()] or None

    if not Path(args.model).exists():
        sys.exit(f"模型文件不存在：{args.model}")

    print(f"[信息] 加载模型：{args.model}")
    model = YOLO(args.model)
    print(f"[信息] 推理设备：{args.device}，视频源：{args.source}")

    cap = open_capture(source)
    if not cap.isOpened():
        sys.exit(f"无法打开视频源：{args.source}")

    is_stream = isinstance(source, str) and source.lower().startswith(("rtsp", "rtmp", "http"))
    # 网络流读取超时（毫秒），避免断流时卡死
    if is_stream:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)

    fps_src = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    fps_src = fps_src if fps_src and fps_src > 1 else 25.0

    writer = None
    out_path = None
    if args.save:
        out_dir = Path(args.outdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        name = f"camera{source}" if isinstance(source, int) else Path(str(source).split("?")[0]).stem or "stream"
        out_path = out_dir / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (width, height))

    window = "YOLO26 Detection"
    if not args.no_show:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    print("[信息] 开始检测，按 q 或 ESC 退出")
    paused = False
    frame = None
    fps_show = 0.0
    t_prev = time.time()
    frame_idx = 0
    try:
        while True:
            if not paused:
                ok, new_frame = cap.read()
                if not ok or new_frame is None:
                    if isinstance(source, int) or is_stream:
                        print(f"[警告] 取帧失败，{args.reconnect}s 后重连……")
                        cap.release()
                        time.sleep(args.reconnect)
                        cap = open_capture(source)
                        continue
                    print("[信息] 视频播放结束")
                    break
                frame = new_frame

                results = model.predict(
                    frame,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    device=args.device,
                    classes=classes,
                    verbose=False,
                )
                annotated = results[0].plot()

                now = time.time()
                fps_show = 1.0 / max(now - t_prev, 1e-6)
                t_prev = now

                count = len(results[0].boxes) if results[0].boxes is not None else 0
                cv2.putText(annotated, f"FPS: {fps_show:.1f}  Objects: {count}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

                if writer is not None:
                    writer.write(annotated)

                if args.no_show:
                    frame_idx += 1
                    if frame_idx % 30 == 0:
                        print(f"[信息] 已处理 {frame_idx} 帧，FPS {fps_show:.1f}，检测目标 {count} 个")
                else:
                    cv2.imshow(window, annotated)

            if not args.no_show:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s") and frame is not None:
                    shot_dir = Path(args.outdir) / "snapshots"
                    shot_dir.mkdir(parents=True, exist_ok=True)
                    shot_path = shot_dir / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(shot_path), frame)
                    print(f"[信息] 截图已保存：{shot_path}")
                if key == ord("p"):
                    paused = not paused
                    print("[信息] 已暂停" if paused else "[信息] 已继续")
    except KeyboardInterrupt:
        print("\n[信息] 已手动中断")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[信息] 结果视频已保存：{out_path}")
        if not args.no_show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()