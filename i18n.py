"""YOLO26 Suite 多语言支持

支持简体中文 / English / 日本語 / 한국어 四种界面语言：
    - tr(key, **kwargs)          取当前语言的文本
    - bind(widget, key, kind=...) 把控件文字与翻译键绑定，切换语言时自动刷新
    - set_language(code)         切换语言（会持久化到用户配置并通知所有界面）
"""

import json
import os
from pathlib import Path

LANGUAGES = (
    ("zh", "简体中文"),
    ("en", "English"),
    ("ja", "日本語"),
    ("ko", "한국어"),
)
DEFAULT_LANGUAGE = "zh"

STRINGS = {
    # ------------------------------------------------------------ 主界面 ----
    "main.window_title": {
        "zh": "YOLO26 Suite · 训练控制台",
        "en": "YOLO26 Suite · Training Console",
        "ja": "YOLO26 Suite · 学習コンソール",
        "ko": "YOLO26 Suite · 학습 콘솔",
    },
    "main.subtitle": {
        "zh": "训练 · 验证 · 实时推理一体工作台 | Ultralytics 本地 GPU",
        "en": "Train · Validate · Real-time Inference Workbench | Ultralytics on Local GPU",
        "ja": "学習・検証・リアルタイム推論ワークベンチ | Ultralytics ローカル GPU",
        "ko": "학습 · 검증 · 실시간 추론 워크벤치 | Ultralytics 로컬 GPU",
    },
    "status.ready": {"zh": "就绪", "en": "Ready", "ja": "準備完了", "ko": "준비 완료"},
    "status.training": {"zh": "训练中", "en": "Training", "ja": "学習中", "ko": "학습 중"},
    "status.done": {"zh": "已完成", "en": "Completed", "ja": "完了", "ko": "완료"},
    "status.error": {"zh": "异常", "en": "Error", "ja": "エラー", "ko": "오류"},
    "status.idle": {"zh": "未运行", "en": "Idle", "ja": "未実行", "ko": "대기"},
    "status.verifying": {"zh": "验证中", "en": "Verifying", "ja": "検証中", "ko": "검증 중"},
    "lang.tooltip": {
        "zh": "切换界面语言",
        "en": "Switch interface language",
        "ja": "表示言語を切り替え",
        "ko": "인터페이스 언어 전환",
    },
    # ---------------------------------------------------------------- GPU ----
    "gpu.detecting": {"zh": "GPU 检测中…", "en": "Detecting GPU…", "ja": "GPU 検出中…", "ko": "GPU 감지 중…"},
    "gpu.none": {
        "zh": "未检测到 NVIDIA GPU",
        "en": "No NVIDIA GPU detected",
        "ja": "NVIDIA GPU が見つかりません",
        "ko": "NVIDIA GPU를 찾을 수 없음",
    },
    "gpu.cpu_mode": {"zh": "CPU 训练模式", "en": "CPU training mode", "ja": "CPU 学習モード", "ko": "CPU 학습 모드"},
    "gpu.util": {"zh": "利用率 {value}%", "en": "Utilization {value}%", "ja": "使用率 {value}%", "ko": "사용률 {value}%"},
    # -------------------------------------------------------------- 卡片标题 ----
    "card.data_model": {"zh": "数据与模型", "en": "Data & Model", "ja": "データとモデル", "ko": "데이터 및 모델"},
    "card.train_params": {
        "zh": "训练参数",
        "en": "Training Parameters",
        "ja": "学習パラメータ",
        "ko": "학습 파라미터",
    },
    "card.actions": {"zh": "操作", "en": "Actions", "ja": "操作", "ko": "작업"},
    "card.weights": {"zh": "模型权重", "en": "Model Weights", "ja": "モデルの重み", "ko": "모델 가중치"},
    "card.source": {"zh": "输入源", "en": "Input Source", "ja": "入力ソース", "ko": "입력 소스"},
    "card.infer_params": {
        "zh": "推理参数",
        "en": "Inference Parameters",
        "ja": "推論パラメータ",
        "ko": "추론 파라미터",
    },
    "card.loss_curve": {"zh": "损失曲线", "en": "Loss Curves", "ja": "損失曲線", "ko": "손실 곡선"},
    "card.map_curve": {"zh": "精度曲线", "en": "Accuracy Curves", "ja": "精度曲線", "ko": "정확도 곡선"},
    "card.train_log": {"zh": "训练日志", "en": "Training Log", "ja": "学習ログ", "ko": "학습 로그"},
    "card.preview": {"zh": "检测画面", "en": "Detection View", "ja": "検出画面", "ko": "검출 화면"},
    "card.detections": {"zh": "检测结果", "en": "Detections", "ja": "検出結果", "ko": "검출 결과"},
    # ------------------------------------------------------------ 字段 / 标签 ----
    "field.dataset": {"zh": "数据集", "en": "Dataset", "ja": "データセット", "ko": "데이터셋"},
    "field.model": {"zh": "模型", "en": "Model", "ja": "モデル", "ko": "모델"},
    "field.outdir": {"zh": "输出目录", "en": "Output Dir", "ja": "出力先", "ko": "출력 폴더"},
    "field.epochs": {"zh": "轮数", "en": "Epochs", "ja": "エポック", "ko": "에폭"},
    "field.imgsz": {"zh": "尺寸", "en": "Size", "ja": "サイズ", "ko": "크기"},
    "field.batch": {"zh": "批大小", "en": "Batch", "ja": "バッチ", "ko": "배치"},
    "field.device": {"zh": "设备", "en": "Device", "ja": "デバイス", "ko": "장치"},
    "field.workers": {"zh": "线程", "en": "Workers", "ja": "ワーカー", "ko": "워커"},
    "field.optimizer": {"zh": "优化器", "en": "Optimizer", "ja": "最適化", "ko": "옵티마이저"},
    "field.lr0": {"zh": "学习率", "en": "Learn Rate", "ja": "学習率", "ko": "학습률"},
    "field.patience": {"zh": "早停", "en": "Patience", "ja": "早期終了", "ko": "조기 종료"},
    "field.weights": {"zh": "权重", "en": "Weights", "ja": "重み", "ko": "가중치"},
    "field.kind": {"zh": "类型", "en": "Type", "ja": "種類", "ko": "유형"},
    "field.source": {"zh": "来源", "en": "Source", "ja": "ソース", "ko": "소스"},
    "field.resolution": {"zh": "分辨率", "en": "Resolution", "ja": "解像度", "ko": "해상도"},
    "field.capture_fps": {"zh": "采集帧率", "en": "Capture FPS", "ja": "取得 FPS", "ko": "캡처 FPS"},
    "field.conf": {"zh": "置信度", "en": "Confidence", "ja": "信頼度", "ko": "신뢰도"},
    "field.iou": {"zh": "IoU", "en": "IoU", "ja": "IoU", "ko": "IoU"},
    # ------------------------------------------------------------- 复选框 ----
    "chk.cache": {"zh": "缓存数据", "en": "Cache Data", "ja": "データをキャッシュ", "ko": "데이터 캐시"},
    "chk.amp": {"zh": "混合精度", "en": "Mixed Precision", "ja": "混合精度", "ko": "혼합 정밀도"},
    "chk.plots": {"zh": "生成图表", "en": "Save Plots", "ja": "グラフ生成", "ko": "그래프 생성"},
    "chk.resume": {"zh": "断点续训", "en": "Resume", "ja": "学習を再開", "ko": "이어서 학습"},
    "chk.autoscroll": {"zh": "自动滚动", "en": "Auto Scroll", "ja": "自動スクロール", "ko": "자동 스크롤"},
    # --------------------------------------------------------------- 按钮 ----
    "btn.start_train": {"zh": "开始训练", "en": "Start Training", "ja": "学習開始", "ko": "학습 시작"},
    "btn.stop_train": {"zh": "停止训练", "en": "Stop Training", "ja": "学習停止", "ko": "학습 중지"},
    "btn.open_outdir": {
        "zh": "打开结果目录",
        "en": "Open Results Folder",
        "ja": "結果フォルダを開く",
        "ko": "결과 폴더 열기",
    },
    "btn.open_verify": {
        "zh": "验证模型（图片 / 视频 / RTSP / 摄像头）",
        "en": "Verify Model (Image / Video / RTSP / Camera)",
        "ja": "モデル検証（画像 / 動画 / RTSP / カメラ）",
        "ko": "모델 검증 (이미지 / 영상 / RTSP / 카메라)",
    },
    "btn.start_verify": {"zh": "开始验证", "en": "Start Verification", "ja": "検証開始", "ko": "검증 시작"},
    "btn.stop": {"zh": "停止", "en": "Stop", "ja": "停止", "ko": "중지"},
    "btn.snapshot": {"zh": "保存当前画面", "en": "Save Frame", "ja": "現在の画面を保存", "ko": "현재 화면 저장"},
    # ------------------------------------------------------------- 指标卡 ----
    "stat.epoch": {"zh": "当前 Epoch", "en": "Current Epoch", "ja": "現在のエポック", "ko": "현재 에포크"},
    "stat.train_progress": {
        "zh": "训练进度",
        "en": "Training Progress",
        "ja": "学習の進捗",
        "ko": "학습 진행률",
    },
    "stat.map50": {"zh": "mAP50", "en": "mAP50", "ja": "mAP50", "ko": "mAP50"},
    "stat.vram": {"zh": "显存占用", "en": "VRAM Usage", "ja": "ビデオメモリ", "ko": "VRAM 사용량"},
    "stat.fps": {"zh": "实时 FPS", "en": "Real-time FPS", "ja": "リアルタイム FPS", "ko": "실시간 FPS"},
    "stat.count": {"zh": "目标数量", "en": "Object Count", "ja": "物体数", "ko": "객체 수"},
    "stat.size": {"zh": "画面尺寸", "en": "Frame Size", "ja": "画面サイズ", "ko": "화면 크기"},
    "stat.infer": {"zh": "单帧耗时", "en": "Latency", "ja": "1 フレーム処理時間", "ko": "프레임 처리 시간"},
    # ----------------------------------------------------------- 占位提示 ----
    "ph.data_yaml": {"zh": "选择 data.yaml", "en": "Choose data.yaml", "ja": "data.yaml を選択", "ko": "data.yaml 선택"},
    "ph.log_console": {
        "zh": "训练日志将实时显示在这里…",
        "en": "Training logs stream here in real time…",
        "ja": "学習ログがここにリアルタイム表示されます…",
        "ko": "학습 로그가 실시간으로 표시됩니다…",
    },
    "ph.weights": {
        "zh": "选择 .pt 权重（默认使用训练产出的 best.pt）",
        "en": "Choose .pt weights (defaults to best.pt from training)",
        "ja": ".pt 重みを選択（既定は学習で生成した best.pt）",
        "ko": ".pt 가중치 선택 (기본값은 학습 결과 best.pt)",
    },
    "ph.camera_index": {
        "zh": "摄像头序号，0 为默认摄像头",
        "en": "Camera index, 0 = default camera",
        "ja": "カメラ番号、0 が既定カメラ",
        "ko": "카메라 번호, 0은 기본 카메라",
    },
    "ph.video": {
        "zh": "选择本地视频文件",
        "en": "Choose a local video file",
        "ja": "ローカル動画ファイルを選択",
        "ko": "로컬 영상 파일 선택",
    },
    "ph.image": {
        "zh": "选择本地图片",
        "en": "Choose a local image",
        "ja": "ローカル画像を選択",
        "ko": "로컬 이미지 선택",
    },
    "ph.preview": {
        "zh": "选择输入源后点击“开始验证”",
        "en": "Choose an input source, then click “Start Verification”",
        "ja": "入力ソースを選び「検証開始」をクリック",
        "ko": "입력 소스를 선택한 뒤 “검증 시작”을 클릭하세요",
    },
    # ------------------------------------------------------------- 悬停提示 ----
    "tip.browse_dataset": {
        "zh": "浏览数据集 yaml",
        "en": "Browse dataset yaml",
        "ja": "データセット yaml を参照",
        "ko": "데이터셋 yaml 찾아보기",
    },
    "tip.pick_model": {
        "zh": "选择自定义权重",
        "en": "Choose custom weights",
        "ja": "カスタム重みを選択",
        "ko": "사용자 가중치 선택",
    },
    "tip.pick_outdir": {
        "zh": "选择输出目录",
        "en": "Choose output directory",
        "ja": "出力先を選択",
        "ko": "출력 폴더 선택",
    },
    "tip.pick_file": {
        "zh": "选择本地文件",
        "en": "Choose a local file",
        "ja": "ローカルファイルを選択",
        "ko": "로컬 파일 선택",
    },
    "tip.clear_log": {"zh": "清空日志", "en": "Clear log", "ja": "ログを消去", "ko": "로그 지우기"},
    "tip.batch_auto": {
        "zh": "-1 表示自动选择 batch（需 GPU）",
        "en": "-1 auto-selects batch size (requires GPU)",
        "ja": "-1 でバッチを自動選択（GPU 必須）",
        "ko": "-1은 배치 자동 선택 (GPU 필요)",
    },
    "tip.fps": {
        "zh": "仅部分相机驱动支持帧率设置",
        "en": "Only some camera drivers support FPS control",
        "ja": "一部のカメラドライバのみ FPS 設定に対応",
        "ko": "일부 카메라 드라이버만 FPS 설정 지원",
    },
    # --------------------------------------------------------- 验证窗口选项 ----
    "kind.camera": {"zh": "USB 摄像头", "en": "USB Camera", "ja": "USB カメラ", "ko": "USB 카메라"},
    "kind.video": {"zh": "视频文件", "en": "Video File", "ja": "動画ファイル", "ko": "영상 파일"},
    "kind.image": {"zh": "图片文件", "en": "Image File", "ja": "画像ファイル", "ko": "이미지 파일"},
    "kind.stream": {
        "zh": "RTSP / HTTP 流",
        "en": "RTSP / HTTP Stream",
        "ja": "RTSP / HTTP ストリーム",
        "ko": "RTSP / HTTP 스트림",
    },
    "capture.default": {"zh": "相机默认", "en": "Camera default", "ja": "カメラ既定", "ko": "카메라 기본값"},
    "verify.window_title": {
        "zh": "YOLO26 Suite · 模型验证",
        "en": "YOLO26 Suite · Model Verification",
        "ja": "YOLO26 Suite · モデル検証",
        "ko": "YOLO26 Suite · 모델 검증",
    },
    "verify.heading": {"zh": "模型验证", "en": "Model Verification", "ja": "モデル検証", "ko": "모델 검증"},
    "verify.subtitle": {
        "zh": "图片 / 视频文件 / RTSP 流 / USB 摄像头 推理",
        "en": "Inference on Image / Video / RTSP Stream / USB Camera",
        "ja": "画像 / 動画 / RTSP ストリーム / USB カメラ 推論",
        "ko": "이미지 / 영상 / RTSP 스트림 / USB 카메라 추론",
    },
    "col.class": {"zh": "类别", "en": "Class", "ja": "クラス", "ko": "클래스"},
    "col.conf": {"zh": "置信度", "en": "Confidence", "ja": "信頼度", "ko": "신뢰도"},
    "col.bbox": {
        "zh": "位置 (x1, y1, x2, y2)",
        "en": "Box (x1, y1, x2, y2)",
        "ja": "座標 (x1, y1, x2, y2)",
        "ko": "위치 (x1, y1, x2, y2)",
    },
    # --------------------------------------------------------- 指标卡副标题 ----
    "info.no_dataset": {
        "zh": "尚未选择数据集",
        "en": "No dataset selected yet",
        "ja": "データセット未選択",
        "ko": "데이터셋 미선택",
    },
    "info.classes": {"zh": "类别 {count}", "en": "Classes {count}", "ja": "クラス {count}", "ko": "클래스 {count}"},
    "info.train_images": {
        "zh": "训练 {count} 张",
        "en": "Train {count}",
        "ja": "学習 {count} 枚",
        "ko": "학습 {count}장",
    },
    "info.val_images": {"zh": "验证 {count} 张", "en": "Val {count}", "ja": "検証 {count} 枚", "ko": "검증 {count}장"},
    "info.dataset_error": {
        "zh": "数据集解析失败：{error}",
        "en": "Failed to parse dataset: {error}",
        "ja": "データセットの解析に失敗：{error}",
        "ko": "데이터셋 분석 실패: {error}",
    },
    "sub.dataset_brief": {
        "zh": "类别 {nc} · 训练图 {images}",
        "en": "Classes {nc} · Train images {images}",
        "ja": "クラス {nc} · 学習画像 {images}",
        "ko": "클래스 {nc} · 학습 이미지 {images}",
    },
    "sub.epoch_time": {
        "zh": "单轮耗时 {value}s",
        "en": "Epoch time {value}s",
        "ja": "1 エポック {value}s",
        "ko": "에포크당 {value}s",
    },
    "sub.map5095": {
        "zh": "mAP50-95：{value}",
        "en": "mAP50-95: {value}",
        "ja": "mAP50-95: {value}",
        "ko": "mAP50-95: {value}",
    },
    "sub.batches": {
        "zh": "{current} / {total} 批次",
        "en": "{current} / {total} batches",
        "ja": "{current} / {total} バッチ",
        "ko": "{current} / {total} 배치",
    },
    "sub.fps": {"zh": "帧 / 秒", "en": "frames / sec", "ja": "フレーム / 秒", "ko": "프레임 / 초"},
    "sub.count": {
        "zh": "当前画面目标数",
        "en": "objects in current frame",
        "ja": "現在の画面の物体数",
        "ko": "현재 화면 객체 수",
    },
    "sub.pixels": {"zh": "像素", "en": "pixels", "ja": "ピクセル", "ko": "픽셀"},
    "sub.infer_ms": {
        "zh": "含预处理与后处理",
        "en": "incl. pre/post-processing",
        "ja": "前処理・後処理を含む",
        "ko": "전처리·후처리 포함",
    },
    "sub.waiting": {"zh": "等待数据", "en": "Waiting for data", "ja": "データ待ち", "ko": "데이터 대기"},
    "chart.waiting": {
        "zh": "等待训练数据…",
        "en": "Waiting for training data…",
        "ja": "学習データを待機中…",
        "ko": "학습 데이터 대기 중…",
    },
    # --------------------------------------------------------------- 日志 ----
    "log.train_start": {
        "zh": "开始训练：{model}",
        "en": "Training started: {model}",
        "ja": "学習を開始：{model}",
        "ko": "학습 시작: {model}",
    },
    "log.params": {"zh": "参数：{params}", "en": "Parameters: {params}", "ja": "パラメータ：{params}", "ko": "파라미터: {params}"},
    "log.stop_requested": {
        "zh": "已请求停止，将在当前 epoch 结束后终止训练",
        "en": "Stop requested; training ends after the current epoch",
        "ja": "停止を要求しました。現在のエポック終了後に停止します",
        "ko": "중지를 요청했습니다. 현재 에포크가 끝나면 종료됩니다",
    },
    "log.device_epochs": {
        "zh": "设备 {device} · 共 {epochs} 轮",
        "en": "Device {device} · {epochs} epochs",
        "ja": "デバイス {device} · 全 {epochs} エポック",
        "ko": "장치 {device} · 총 {epochs} 에포크",
    },
    "log.epoch_done": {
        "zh": "第 {epoch}/{epochs} 轮完成 · box={box} cls={cls} dfl={dfl} mAP50={map50} mAP50-95={map5095}",
        "en": "Epoch {epoch}/{epochs} done · box={box} cls={cls} dfl={dfl} mAP50={map50} mAP50-95={map5095}",
        "ja": "エポック {epoch}/{epochs} 完了 · box={box} cls={cls} dfl={dfl} mAP50={map50} mAP50-95={map5095}",
        "ko": "에포크 {epoch}/{epochs} 완료 · box={box} cls={cls} dfl={dfl} mAP50={map50} mAP50-95={map5095}",
    },
    "log.best_weight": {
        "zh": "最佳权重：{path}",
        "en": "Best weights: {path}",
        "ja": "最良の重み：{path}",
        "ko": "최적 가중치: {path}",
    },
    "log.capture_info": {
        "zh": "摄像头采集：{width}×{height} @ {fps} fps（驱动实际生效值）",
        "en": "Camera capture: {width}×{height} @ {fps} fps (actual driver values)",
        "ja": "カメラ取得：{width}×{height} @ {fps} fps（ドライバの実効値）",
        "ko": "카메라 캡처: {width}×{height} @ {fps} fps (드라이버 실제값)",
    },
    "log.load_model": {
        "zh": "加载模型：{path}",
        "en": "Loading model: {path}",
        "ja": "モデルを読み込み：{path}",
        "ko": "모델 로드: {path}",
    },
    "log.load_weights": {
        "zh": "加载权重：{path}",
        "en": "Loading weights: {path}",
        "ja": "重みを読み込み：{path}",
        "ko": "가중치 로드: {path}",
    },
    "log.reframe_retry": {
        "zh": "取帧失败，2 秒后重连…",
        "en": "Frame read failed, reconnecting in 2s…",
        "ja": "フレーム取得に失敗、2 秒後に再接続…",
        "ko": "프레임 읽기 실패, 2초 후 재연결…",
    },
    # ------------------------------------------------------- 状态栏 / 对话框 ----
    "msg.dir_missing": {
        "zh": "目录不存在：{path}",
        "en": "Folder not found: {path}",
        "ja": "フォルダが存在しません：{path}",
        "ko": "폴더가 없습니다: {path}",
    },
    "msg.training_started": {
        "zh": "训练已启动",
        "en": "Training started",
        "ja": "学習を開始しました",
        "ko": "학습을 시작했습니다",
    },
    "msg.stopping": {"zh": "正在停止训练…", "en": "Stopping training…", "ja": "学習を停止中…", "ko": "학습 중지 중…"},
    "msg.train_done": {"zh": "训练完成", "en": "Training completed", "ja": "学習が完了しました", "ko": "학습 완료"},
    "msg.train_stopped_early": {
        "zh": "训练已提前停止",
        "en": "Training stopped early",
        "ja": "学習を早期停止しました",
        "ko": "학습이 조기 중지됨",
    },
    "msg.done_with_dir": {
        "zh": "{message}，结果目录：{path}",
        "en": "{message}. Results: {path}",
        "ja": "{message}。結果フォルダ：{path}",
        "ko": "{message}. 결과 폴더: {path}",
    },
    "msg.train_failed": {
        "zh": "训练失败，请查看日志",
        "en": "Training failed, check the log",
        "ja": "学習に失敗しました。ログを確認してください",
        "ko": "학습 실패, 로그를 확인하세요",
    },
    "msg.exit_title": {"zh": "训练进行中", "en": "Training in Progress", "ja": "学習中", "ko": "학습 진행 중"},
    "msg.exit_body": {
        "zh": "训练仍在进行，确定要退出吗？\n退出将请求停止训练。",
        "en": "Training is still running. Quit anyway?\nTraining will be stopped.",
        "ja": "学習が進行中です。終了しますか？\n終了すると学習の停止を要求します。",
        "ko": "학습이 진행 중입니다. 종료할까요?\n종료하면 학습 중지를 요청합니다.",
    },
    "msg.no_dataset_title": {"zh": "缺少数据集", "en": "Dataset Missing", "ja": "データセット未指定", "ko": "데이터셋 없음"},
    "msg.no_dataset_body": {
        "zh": "请先选择有效的数据集 yaml 文件。",
        "en": "Please select a valid dataset yaml file first.",
        "ja": "有効なデータセット yaml を選択してください。",
        "ko": "유효한 데이터셋 yaml 파일을 먼저 선택하세요.",
    },
    "msg.no_model_title": {"zh": "缺少模型", "en": "Model Missing", "ja": "モデル未指定", "ko": "모델 없음"},
    "msg.no_train_model": {
        "zh": "请选择预训练模型权重。",
        "en": "Please choose pretrained weights.",
        "ja": "事前学習済み重みを選択してください。",
        "ko": "사전 학습된 가중치를 선택하세요.",
    },
    "msg.no_model_body": {
        "zh": "请选择有效的模型权重（.pt）。",
        "en": "Please choose valid model weights (.pt).",
        "ja": "有効なモデルの重み（.pt）を選択してください。",
        "ko": "유효한 모델 가중치(.pt)를 선택하세요.",
    },
    "msg.param_title": {"zh": "参数错误", "en": "Invalid Parameter", "ja": "パラメータエラー", "ko": "잘못된 매개변수"},
    "msg.imgsz_int": {
        "zh": "推理尺寸必须是整数。",
        "en": "Inference size must be an integer.",
        "ja": "推論サイズは整数で指定してください。",
        "ko": "추론 크기는 정수여야 합니다.",
    },
    "msg.camera_index": {
        "zh": "USB 摄像头请输入摄像头序号，例如 0。",
        "en": "For USB cameras, enter the camera index, e.g. 0.",
        "ja": "USB カメラはカメラ番号（例：0）を入力してください。",
        "ko": "USB 카메라는 카메라 번호(예: 0)를 입력하세요.",
    },
    "msg.stream_url": {
        "zh": "流地址需以 rtsp:// 或 http:// 开头。",
        "en": "Stream URL must start with rtsp:// or http://.",
        "ja": "ストリーム URL は rtsp:// または http:// で始まる必要があります。",
        "ko": "스트림 주소는 rtsp:// 또는 http:// 로 시작해야 합니다.",
    },
    "msg.file_missing_title": {
        "zh": "找不到文件",
        "en": "File Not Found",
        "ja": "ファイルが見つかりません",
        "ko": "파일 없음",
    },
    "msg.file_missing_body": {
        "zh": "输入文件不存在：{path}",
        "en": "Input file does not exist: {path}",
        "ja": "入力ファイルが存在しません：{path}",
        "ko": "입력 파일이 없습니다: {path}",
    },
    "msg.verifying": {"zh": "验证中：{source}", "en": "Verifying: {source}", "ja": "検証中：{source}", "ko": "검증 중: {source}"},
    "msg.video_done": {
        "zh": "视频验证完成",
        "en": "Video verification finished",
        "ja": "動画の検証が完了しました",
        "ko": "영상 검증 완료",
    },
    "msg.image_done": {
        "zh": "图片验证完成",
        "en": "Image verification finished",
        "ja": "画像の検証が完了しました",
        "ko": "이미지 검증 완료",
    },
    "msg.verify_stopped": {"zh": "验证已停止", "en": "Verification stopped", "ja": "検証を停止しました", "ko": "검증 중지됨"},
    "msg.verify_end": {"zh": "验证结束", "en": "Verification ended", "ja": "検証終了", "ko": "검증 종료"},
    "msg.verify_failed": {
        "zh": "验证失败：{error}",
        "en": "Verification failed: {error}",
        "ja": "検証に失敗：{error}",
        "ko": "검증 실패: {error}",
    },
    "msg.verify_failed_title": {"zh": "验证失败", "en": "Verification Failed", "ja": "検証失敗", "ko": "검증 실패"},
    "msg.unknown_error": {"zh": "未知错误", "en": "Unknown error", "ja": "不明なエラー", "ko": "알 수 없는 오류"},
    "msg.no_frame": {
        "zh": "当前没有可保存的画面",
        "en": "No frame available to save",
        "ja": "保存できる画面がありません",
        "ko": "저장할 화면이 없습니다",
    },
    "msg.snapshot_saved": {
        "zh": "截图已保存：{path}",
        "en": "Snapshot saved: {path}",
        "ja": "スクリーンショットを保存：{path}",
        "ko": "스냅샷 저장됨: {path}",
    },
    # ------------------------------------------------------- 文件对话框 ----
    "dlg.dataset": {
        "zh": "选择数据集配置",
        "en": "Select Dataset Config",
        "ja": "データセット設定を選択",
        "ko": "데이터셋 설정 선택",
    },
    "flt.dataset": {
        "zh": "数据集配置 (*.yaml *.yml)",
        "en": "Dataset config (*.yaml *.yml)",
        "ja": "データセット設定 (*.yaml *.yml)",
        "ko": "데이터셋 설정 (*.yaml *.yml)",
    },
    "dlg.model": {"zh": "选择模型权重", "en": "Select Model Weights", "ja": "モデルの重みを選択", "ko": "모델 가중치 선택"},
    "flt.pt": {
        "zh": "PyTorch 权重 (*.pt)",
        "en": "PyTorch weights (*.pt)",
        "ja": "PyTorch 重み (*.pt)",
        "ko": "PyTorch 가중치 (*.pt)",
    },
    "dlg.outdir": {"zh": "选择输出目录", "en": "Select Output Directory", "ja": "出力先を選択", "ko": "출력 폴더 선택"},
    "dlg.video": {"zh": "选择视频", "en": "Select Video", "ja": "動画を選択", "ko": "영상 선택"},
    "flt.video": {
        "zh": "视频文件 (*.mp4 *.avi *.mkv *.mov *.flv *.ts);;所有文件 (*)",
        "en": "Video files (*.mp4 *.avi *.mkv *.mov *.flv *.ts);;All files (*)",
        "ja": "動画ファイル (*.mp4 *.avi *.mkv *.mov *.flv *.ts);;すべてのファイル (*)",
        "ko": "영상 파일 (*.mp4 *.avi *.mkv *.mov *.flv *.ts);;모든 파일 (*)",
    },
    "dlg.image": {"zh": "选择图片", "en": "Select Image", "ja": "画像を選択", "ko": "이미지 선택"},
    "flt.image": {
        "zh": "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp);;所有文件 (*)",
        "en": "Image files (*.jpg *.jpeg *.png *.bmp *.webp);;All files (*)",
        "ja": "画像ファイル (*.jpg *.jpeg *.png *.bmp *.webp);;すべてのファイル (*)",
        "ko": "이미지 파일 (*.jpg *.jpeg *.png *.bmp *.webp);;모든 파일 (*)",
    },
    # --------------------------------------------------------------- 错误 ----
    "err.read_image": {
        "zh": "无法读取图片：{source}",
        "en": "Cannot read image: {source}",
        "ja": "画像を読み込めません：{source}",
        "ko": "이미지를 읽을 수 없습니다: {source}",
    },
    "err.open_source": {
        "zh": "无法打开视频源：{source}",
        "en": "Cannot open video source: {source}",
        "ja": "映像ソースを開けません：{source}",
        "ko": "비디오 소스를 열 수 없습니다: {source}",
    },
}


_current = DEFAULT_LANGUAGE
_listeners = []
_bindings = []


def current_language() -> str:
    return _current


def _lookup(key: str) -> str:
    entry = STRINGS.get(key)
    if entry is None:
        return key
    return entry.get(_current) or entry.get(DEFAULT_LANGUAGE) or key


def tr(key: str, **kwargs) -> str:
    """取当前语言文本，支持 {name} 形式的占位符。"""
    text = _lookup(key)
    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            pass
    return text


def is_translation_of(text: str, key: str) -> bool:
    """判断 text 是否是某个翻译键在任一语言下的文本。"""
    return bool(text) and text in (STRINGS.get(key) or {}).values()


def _apply(widget, key, kind, prefix, fmt):
    text = prefix + tr(key, **fmt)
    if kind == "text":
        widget.setText(text)
    elif kind == "placeholder":
        widget.setPlaceholderText(text)
    elif kind == "tooltip":
        widget.setToolTip(text)
    elif kind == "window_title":
        widget.setWindowTitle(text)


def bind(widget, key: str, kind: str = "text", prefix: str = "", **fmt):
    """把控件文字与翻译键绑定；切换语言时自动重新套用。"""
    fmt = {k: str(v) for k, v in fmt.items()}
    _bindings.append((widget, key, kind, prefix, fmt))
    _apply(widget, key, kind, prefix, fmt)


def on_language_change(callback):
    """注册语言切换回调（用于刷新非绑定文字，例如状态标签）。"""
    _listeners.append(callback)


def retranslate():
    alive = []
    for widget, key, kind, prefix, fmt in _bindings:
        try:
            _apply(widget, key, kind, prefix, fmt)
        except RuntimeError:
            # 控件已销毁
            continue
        alive.append((widget, key, kind, prefix, fmt))
    _bindings[:] = alive
    for callback in list(_listeners):
        try:
            callback()
        except RuntimeError:
            continue


def settings_path() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "YOLO26Suite" / "settings.json"


def load_language() -> str:
    """读取上次选择的语言（失败则保持默认）。"""
    global _current
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
        code = str(data.get("language") or "")
        if code in dict(LANGUAGES):
            _current = code
    except Exception:
        pass
    return _current


def save_language(code: str):
    try:
        path = settings_path()
        data = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8")) or {}
            except Exception:
                data = {}
        data["language"] = code
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def set_language(code: str):
    """切换界面语言：持久化并刷新所有已绑定控件。"""
    global _current
    if code not in dict(LANGUAGES) or code == _current:
        return
    _current = code
    save_language(code)
    retranslate()