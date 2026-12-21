# YOLO26 Suite

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

**YOLO26 / Ultralytics** のための PyQt5 デスクトップワークベンチです。可視化トレーニング、モデル検証、リアルタイム推論を 1 つのアプリに統合し、Windows + NVIDIA GPU と産業向け映像監視のワークフローを想定しています。

## ダウンロード

[**Windows ポータブル版（CPU ビルド）**](https://github.com/liulei9898/yolo26-suite/releases/latest) —— 解凍して `YOLO26-Suite.exe` を実行するだけで、Python のインストールは不要です（約 267 MB）。CUDA は含まれないため、UI・重みのダウンロード・データセットウィザード・検証は利用できますが、学習とリアルタイム推論は CPU 実行となり遅くなります。GPU でフル速度を出す場合は、下記のソース + conda 手順をご利用ください。

![トレーニングコンソール](docs/images/training-console.ja.png)

## 主な機能

### 可視化トレーニングコンソール

- データセット YAML の選択と自動検証（クラス数、学習/検証画像数）
- `weights/*.pt` を自動スキャンするモデル選択（任意の `.pt` も指定可）
- ハイパーパラメータ：epochs、imgsz、batch、device、workers、optimizer、lr0、patience
- オプション：データキャッシュ、混合精度（AMP）、グラフ生成、チェックポイントからの再開
- リアルタイム損失曲線（box / cls / dfl）と精度曲線（mAP50、mAP50-95）
- エポック指標カード、進捗バー、ワンクリック停止（現在のエポックを安全に終了）
- リアルタイムログコンソール（Ultralytics の生ログを保持、警告は黄、エラーは赤）
- GPU メモリ／使用率の監視、結果ディレクトリを開くボタン
- ダークテーマ + ベクター SVG アイコン（外部画像アセット不要）
- 多言語 UI（9 言語）：簡体字中国語 / English / 日本語 / 한국어 / Русский / Español / Français / Deutsch / Italiano をヘッダーで切り替え（選択は保存されます）
- データセットウィザード：ルートを選ぶだけで `images/train` + `images/val`（または `train` + `valid`）構成とラベルからクラス数を自動判定し、`data.yaml` を生成します

### UI 言語 —— 9 言語を内蔵

簡体字中国語 · English · 日本語 · 한국어 · Русский · Español · Français · Deutsch · Italiano

ヘッダーのドロップダウンでいつでも切り替え可能。選択は `%APPDATA%/YOLO26Suite/settings.json` に保存され、次回起動時に復元されます。ラベル・ボタン・ダイアログ・データセットウィザード・トレイメニュー・ログ表示まですべて選択した言語に切り替わります。

![トレーニング実行中](docs/images/training-running.ja.png)

### モデル検証

- 入力：USB カメラ、動画ファイル、静止画像、RTSP / HTTP ストリーム
- USB カメラのキャプチャ設定を手動指定：解像度（最大 3840×2160）とフレームレート（ドライバの実際の値を表示）
- 検出枠付きのライブプレビュー、FPS／検出数／画面サイズ／1 フレーム処理時間のカード
- 検出結果テーブル（クラス／信頼度／座標、信頼度順）
- 現在の注釈付きフレームを `runs/verify/` に保存
- カメラ／ストリームのフレーム取得失敗時は 2 秒後に自動再接続

![モデル検証ウィンドウ](docs/images/verification.ja.png)

### コマンドライン推論

`main.py` はカメラ、動画ファイル、RTSP ストリームに対して GUI なし／ウィンドウ付きのリアルタイム検出を実行します。

## 動作環境

| 項目 | 要件 |
| --- | --- |
| OS | Windows 10 / 11（動作確認済み） |
| Python | 3.10（3.9–3.12 でも動作見込み） |
| デスクトップ UI | PyQt5 5.15 |
| 深層学習 | PyTorch（CUDA 版推奨）+ Ultralytics 8.4.251（`ultralytics/` に同梱） |
| GPU | NVIDIA GPU。RTX 50 シリーズは CUDA 12.8 版 PyTorch が必須 |

## インストール

```bash
# 1. Python 3.10 環境を作成
conda create -n yolov26 python=3.10 -y
conda activate yolov26

# 2. PyTorch をインストール（CUDA 12.8 版。RTX 50 / sm_120 は必須）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. 本プロジェクトをインストール（Ultralytics は ./ultralytics に同梱）
pip install -e .

# 4. 任意：デスクトップ UI の依存関係
pip install PyQt5
```

> モデル重みはリポジトリに**含まれません**（`weights/` は `.gitignore` 対象）。学習・検証の前に `yolo26n.pt`、`yolo26s.pt` などを `weights/` に配置してください。

## 使い方

### 1. トレーニング

```bash
python train_gui.py
```

1. データセット YAML（`data.yaml`）、モデル重み、出力ディレクトリを選択
2. epochs / imgsz / batch / device などを調整
3. 「開始」をクリックし、損失・mAP 曲線とログをリアルタイムで確認
4. 結果は `runs/train/train_YYYYMMDD_HHMMSS/` に保存（`weights/best.pt`、`results.csv`、グラフ）

データセット YAML の例：

```yaml
path: datasets/my_dataset
train: images/train
val: images/val
names:
  0: person
  1: helmet
```

### 2. 検証

トレーニングコンソールの「モデルを検証」ボタンから開きます。直近の学習で生成された `best.pt` が自動入力されます。

- USB カメラ：インデックス（0 = 既定）、キャプチャ解像度とフレームレートを指定
- 動画 / 画像：ローカルファイルを選択
- RTSP / HTTP：ストリーム URL を貼り付け（RTSP は TCP を使用）

### 3. コマンドライン推論

```bash
python main.py                                   # 既定の USB カメラ
python main.py --source 1                        # 2 台目のカメラ
python main.py --source video.mp4 --save         # 注釈付き動画を保存
python main.py --source rtsp://user:pwd@ip:554/Streaming/Channels/101 --no-show --save
python main.py --model weights/yolo26s.pt --conf 0.4 --device 0
```

プレビュー画面のショートカット：`q` / `ESC` 終了、`s` スクリーンショット、`p` 一時停止／再開。

## ディレクトリ構成

```
.
├── main.py                 # コマンドライン推論（カメラ / 動画 / RTSP）
├── train_gui.py            # YOLO26 Suite デスクトップワークベンチ（学習 + 検証）
├── i18n.py                 # UI 翻訳（9 言語）
├── weights/                # ローカルのモデル重み（コミット対象外）
├── runs/                   # 学習・検証の出力（コミット対象外）
├── ultralytics/            # 同梱の Ultralytics 8.4.251 ソース（YOLO26 対応）
└── docs/images/            # README 用スクリーンショット（en / .zh-CN / .ja）
```

## 補足

- 学習は Qt ワーカースレッド内で Ultralytics の `model.train()` を呼び出します。停止は trainer の `stop` フラグ経由なので、現在のエポックが正常に終了し `best.pt` は破損しません。
- 検証とコマンドライン推論は同一の検出パイプラインを共有するため、結果は `main.py` と一致します。
- RTSP は `rtsp_transport;tcp` で開き、フレーム取得失敗後は自動再接続します。

## ライセンス

同梱の Ultralytics ソースおよび本プロジェクトは **AGPL-3.0** に従います。詳細は [LICENSE](LICENSE) を参照してください。