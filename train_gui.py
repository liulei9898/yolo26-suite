"""YOLO26 Suite —— 可视化训练与验证工作台

运行环境：conda 环境 yolov26
启动方式：
    python train_gui.py

功能：
    - 数据集 / 预训练模型 / 输出目录可视化选择
    - 常用训练超参数配置（epochs、imgsz、batch、device、optimizer、lr0、patience 等）
    - 实时损失曲线、mAP 曲线、进度条、epoch 统计卡
    - 实时训练日志（含 ultralytics 原始输出）
    - GPU 显存 / 利用率监控
    - 一键开始 / 停止训练、打开结果目录
"""

import html
import logging
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

from PyQt5.QtCore import QEvent, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSystemTrayIcon,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import numpy as np

from i18n import (
    LANGUAGES,
    bind,
    current_language,
    is_translation_of,
    load_language,
    load_setting,
    on_language_change,
    save_setting,
    set_language,
    tr,
)

if getattr(sys, "frozen", False):
    # PyInstaller 打包后，weights / runs / datasets 放在 exe 同级目录
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent

# 官方 YOLO26 权重：启动时从官方发布列表动态获取，未下载的会以暗色列在模型下拉框中，点击即下载到 weights/
OFFICIAL_REPO = "ultralytics/assets"
OFFICIAL_RELEASE = "v8.4.0"
# 网络不可用时的兜底列表
WEIGHT_CATALOG = ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt")
# 只保留 Ultralytics 支持训练的标准任务族：检测、分割、姿态、旋转框、分类
WEIGHT_PATTERN = re.compile(r"^yolo26([nsmlx])(?:-(seg|pose|obb|cls))?\.pt$")
_TASK_ORDER = {"": 0, "seg": 1, "pose": 2, "obb": 3, "cls": 4}
_SIZE_ORDER = {key: index for index, key in enumerate("nsmlx")}


def sort_weight_names(names):
    """按任务族（检测 → 分割 → 姿态 → 旋转框 → 分类）、再按模型尺寸排序。"""
    def key(name):
        match = WEIGHT_PATTERN.match(name)
        if not match:
            return (9, 9, name)
        size, task = match.group(1), match.group(2) or ""
        return (_TASK_ORDER.get(task, 9), _SIZE_ORDER.get(size, 9), name)
    return sorted(names, key=key)

# RTSP 走 TCP 传输，减少丢包导致的花屏 / 断流
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

# ---------------------------------------------------------------- 配色 ----
BG = "#0c1017"
CARD = "#121822"
CARD2 = "#0d131b"
BORDER = "#1e2734"
TEXT = "#e8eef8"
MUTED = "#8692a6"
DIM = "#6d788a"
ACCENT = "#2f6df6"
CYAN = "#22d3ee"
OK = "#22c55e"
WARN = "#f59e0b"
DANGER = "#ef4444"

# ------------------------------------------------------------ 线性图标 ----
_ICON_SVG = {
    "logo": '<path d="M12 2.6 20.4 7.4v9.2L12 21.4 3.6 16.6V7.4z"/><circle cx="12" cy="12" r="3.1"/>',
    "play": '<path d="M8 5.4v13.2l11-6.6z"/>',
    "stop": '<rect x="6.5" y="6.5" width="11" height="11" rx="2.2"/>',
    "folder": '<path d="M3.5 7.6a2 2 0 0 1 2-2h4.1l1.9 2h7.1a2 2 0 0 1 2 2v7.4a2 2 0 0 1-2 2H5.5a2 2 0 0 1-2-2z"/>',
    "chart": '<path d="M4 19V5"/><path d="M4 19h16"/><path d="M7.5 15.2l3.6-4.6 3 2.4 4.4-6"/>',
    "terminal": '<rect x="3.2" y="4.6" width="17.6" height="14.8" rx="2.4"/><path d="M7 10l2.4 2.2L7 14.4"/><path d="M12.4 14.6h4.2"/>',
    "chip": '<rect x="7.2" y="7.2" width="9.6" height="9.6" rx="2"/><path d="M10 3.4v3M14 3.4v3M10 17.6v3M14 17.6v3M3.4 10h3M3.4 14h3M17.6 10h3M17.6 14h3"/>',
    "refresh": '<path d="M19.4 12a7.4 7.4 0 1 1-2.3-5.3"/><path d="M19.6 4.6v4.2h-4.2"/>',
    "broom": '<path d="M6.4 17.6h6.2L11 21H6.4z"/><path d="M9.2 17.6 15.6 6.4l2.6 1.5-4.4 9.7z"/><path d="M13.6 13.6l2.6 1.5"/>',
    "file": '<path d="M6.2 3.6h7.2l4.4 4.4v12.4H6.2z"/><path d="M13.4 3.6v4.4h4.4"/>',
    "target": '<circle cx="12" cy="12" r="7.6"/><circle cx="12" cy="12" r="2.6"/><path d="M12 2.4v3M12 18.6v3M2.4 12h3M18.6 12h3"/>',
    "layers": '<path d="M12 3.4 21 8.2 12 13 3 8.2z"/><path d="M3 12.6l9 4.8 9-4.8"/><path d="M3 16.6l9 4.8 9-4.8"/>',
    "camera": '<path d="M3.4 8.8a2 2 0 0 1 2-2h2.1l1.3-2h6.4l1.3 2h2.1a2 2 0 0 1 2 2v7.8a2 2 0 0 1-2 2H5.4a2 2 0 0 1-2-2z"/><circle cx="12" cy="12.6" r="3.2"/>',
    "image": '<rect x="3.4" y="4.8" width="17.2" height="14.4" rx="2.2"/><circle cx="8.6" cy="9.8" r="1.6"/><path d="M4.6 17.2l4.6-4.4 3.2 3 3-2.6 4 4"/>',
    "link": '<path d="M10.4 13.6a3.6 3.6 0 0 0 5.1 0l2.3-2.3a3.6 3.6 0 0 0-5.1-5.1l-1 1"/><path d="M13.6 10.4a3.6 3.6 0 0 0-5.1 0l-2.3 2.3a3.6 3.6 0 0 0 5.1 5.1l1-1"/>',
    "video": '<rect x="3.2" y="6.2" width="12.4" height="11.6" rx="2.2"/><path d="M15.6 11.2l5-2.9v7.4l-5-2.9z"/>',
    "snapshot": '<circle cx="12" cy="12" r="3.4"/><path d="M4.6 8.4a2 2 0 0 1 2-2h1.9l1.2-1.9h4.6l1.2 1.9h1.9a2 2 0 0 1 2 2v7.2a2 2 0 0 1-2 2H6.6a2 2 0 0 1-2-2z"/>',
    "wand": '<path d="M4.8 19.2 12.6 11.4"/><path d="M15.4 4l1 2.2 2.2 1-2.2 1-1 2.2-1-2.2-2.2-1 2.2-1z"/><path d="M8.6 4.6l.8 1.7 1.7.8-1.7.8-.8 1.7-.8-1.7-1.7-.8 1.7-.8z"/>',
}


def svg_icon(name: str, color: str = TEXT, size: int = 20) -> QIcon:
    """把内置线性 SVG 渲染成指定颜色的 QIcon。"""
    body = _ICON_SVG.get(name, _ICON_SVG["logo"])
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )
    renderer = QSvgRenderer(svg.encode("utf-8"))
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()
    return QIcon(pixmap)


def icon_label(name: str, color: str = MUTED, size: int = 16) -> QLabel:
    label = QLabel()
    label.setPixmap(svg_icon(name, color, size).pixmap(size, size))
    label.setFixedSize(size, size)
    return label


# ------------------------------------------------------------- 全局样式 ----
QSS = f"""
* {{ font-family: "Microsoft YaHei UI", "Segoe UI", "Yu Gothic UI", "Meiryo UI", "Malgun Gothic", sans-serif; }}
QMainWindow, QWidget#Root {{ background: {BG}; }}
QDialog {{ background: {BG}; }}
QWidget#LeftPanel {{ background: transparent; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

QFrame#Card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QLabel#CardTitle {{ color: {TEXT}; font-size: 13px; font-weight: 600; }}
QLabel#Muted {{ color: {MUTED}; font-size: 12px; }}
QLabel#StatTitle {{ color: {MUTED}; font-size: 11px; }}
QLabel#StatValue {{ color: #f4f8ff; font-size: 22px; font-weight: 700; }}
QLabel#StatSub {{ color: {DIM}; font-size: 11px; }}
QLabel#Title {{ color: #f4f8ff; font-size: 17px; font-weight: 700; }}
QLabel#SubTitle {{ color: {MUTED}; font-size: 11px; }}
QLabel#Chip {{
    color: #b8c7de; background: #16202e; border: 1px solid #24303f;
    border-radius: 11px; padding: 5px 12px; font-size: 11px;
}}
QLabel#Pill {{
    border-radius: 11px; padding: 5px 14px; font-size: 11px; font-weight: 600;
}}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {CARD2}; border: 1px solid #212b39; border-radius: 8px;
    padding: 5px 9px; color: {TEXT}; min-height: 22px;
    selection-background-color: #2b5fd9;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: #5c6778; }}
QComboBox::drop-down {{ width: 20px; border: none; }}
QComboBox QAbstractItemView {{
    background: #131a24; border: 1px solid #273140; color: {TEXT};
    selection-background-color: #1e3a63; outline: none; padding: 4px;
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 16px; background: #172030; border: none;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ border-top-right-radius: 7px; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ border-bottom-right-radius: 7px; }}

QPushButton#Primary {{
    background: {ACCENT}; color: #ffffff; border: none; border-radius: 9px;
    padding: 9px 14px; font-size: 13px; font-weight: 600;
}}
QPushButton#Primary:hover {{ background: #3f7cff; }}
QPushButton#Primary:pressed {{ background: #2559cf; }}
QPushButton#Primary:disabled {{ background: #1d2b45; color: #6c7a92; }}
QPushButton#Danger {{
    background: #d94343; color: #ffffff; border: none; border-radius: 9px;
    padding: 9px 14px; font-size: 13px; font-weight: 600;
}}
QPushButton#Danger:hover {{ background: #ef5350; }}
QPushButton#Danger:disabled {{ background: #3a2028; color: #7c5b63; }}
QPushButton#Ghost {{
    background: transparent; border: 1px solid #263141; color: #c3cddd;
    border-radius: 9px; padding: 8px 12px; font-size: 12px;
}}
QPushButton#Ghost:hover {{ border-color: {ACCENT}; color: #ffffff; }}
QPushButton#Ghost:disabled {{ color: #5c6778; border-color: #1c2431; }}
QPushButton#IconOnly {{
    background: transparent; border: 1px solid #212b39; border-radius: 8px; padding: 5px;
}}
QPushButton#IconOnly:hover {{ border-color: {ACCENT}; }}

QCheckBox {{ color: #b9c4d6; font-size: 12px; spacing: 7px; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border-radius: 4px;
    border: 1px solid #2b3648; background: {CARD2};
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

QProgressBar {{
    background: #101722; border: 1px solid {BORDER}; border-radius: 6px;
    min-height: 10px; max-height: 10px; text-align: center; color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 5px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT}, stop:1 {CYAN});
}}

QPlainTextEdit#Console {{
    background: #0a0f16; border: 1px solid #1b2431; border-radius: 10px;
    color: #c8d4e6; font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 12px; padding: 8px;
}}

QLabel#Preview {{
    background: #05080d; border: 1px solid #1b2431; border-radius: 10px;
    color: #5c6778; font-size: 12px;
}}

QTableWidget {{
    background: #0a0f16; border: 1px solid #1b2431; border-radius: 10px;
    color: #c8d4e6; font-size: 12px; gridline-color: #161f2b;
    selection-background-color: #1e3a63; outline: none;
}}
QTableWidget::item {{ padding: 3px 8px; }}
QHeaderView::section {{
    background: #121822; color: {MUTED}; border: none;
    border-bottom: 1px solid #1b2431; padding: 6px 8px; font-size: 11px;
}}
QTableCornerButton::section {{ background: #121822; border: none; }}

QMenu {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 6px; color: {TEXT}; font-size: 12px;
}}
QMenu::item {{ padding: 7px 16px; border-radius: 7px; }}
QMenu::item:selected {{ background: #1e3a63; }}
QMenu::separator {{ height: 1px; background: #1b2431; margin: 5px 8px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #2a3547; border-radius: 5px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: #3a4860; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #2a3547; border-radius: 5px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QStatusBar {{ background: {BG}; color: {MUTED}; border-top: 1px solid #161e29; font-size: 12px; }}
QToolTip {{ background: #131a24; color: {TEXT}; border: 1px solid #273140; padding: 5px; }}
"""


# ------------------------------------------------------------ 组件封装 ----
class StatCard(QFrame):
    """指标卡：标题 + 大号数值 + 小字说明。"""

    def __init__(self, title_key: str, icon_name: str, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(88)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 13, 16, 13)
        layout.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(7)
        head.addWidget(icon_label(icon_name, MUTED, 14))
        self.title_label = QLabel()
        self.title_label.setObjectName("StatTitle")
        bind(self.title_label, title_key)
        head.addWidget(self.title_label)
        head.addStretch(1)
        layout.addLayout(head)

        self.value_label = QLabel("—")
        self.value_label.setObjectName("StatValue")
        layout.addWidget(self.value_label)

        self.sub_label = QLabel("")
        self.sub_label.setObjectName("StatSub")
        layout.addWidget(self.sub_label)

    def set_value(self, value: str, sub: str = ""):
        self.value_label.setText(value)
        if sub:
            self.sub_label.setText(sub)


class ChartWidget(QWidget):
    """轻量折线图：无第三方依赖，支持多条曲线与图例。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._series = []
        # 语言切换后重绘，刷新“等待训练数据”等提示文字
        on_language_change(self.update)

    def configure(self, spec):
        """spec: [(名称, 颜色)]"""
        self._series = [{"name": n, "color": c, "values": [], "x_max": 0} for n, c in spec]
        self.update()

    def set_data(self, mapping: dict, x_max: int = 0):
        for item in self._series:
            item["values"] = list(mapping.get(item["name"], []))
            item["x_max"] = x_max
        self.update()

    def clear(self):
        for item in self._series:
            item["values"] = []
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        plot = self.rect().adjusted(40, 12, -12, -22)
        if plot.width() <= 10 or plot.height() <= 10:
            return

        values_all = [v for item in self._series for v in item["values"]]
        y_max = max(values_all) if values_all else 0.0
        y_max = max(y_max * 1.15, 0.1) if y_max > 0 else 0.1
        x_max = max([item["x_max"] for item in self._series] + [len(values_all)]) or 1

        # 网格
        grid_pen = QPen(QColor(255, 255, 255, 16))
        grid_pen.setWidth(1)
        painter.setPen(grid_pen)
        for i in range(5):
            y = plot.top() + plot.height() * i / 4
            painter.drawLine(plot.left(), int(y), plot.right(), int(y))
        for i in range(5):
            x = plot.left() + plot.width() * i / 4
            painter.drawLine(int(x), plot.top(), int(x), plot.bottom())

        # 坐标刻度
        painter.setPen(QColor(DIM))
        font = QFont(self.font())
        font.setPointSize(7)
        painter.setFont(font)
        for i in range(5):
            y = plot.top() + plot.height() * i / 4
            painter.drawText(QRectF(0, y - 7, plot.left() - 6, 14),
                             Qt.AlignRight | Qt.AlignVCenter, f"{y_max * (1 - i / 4):.2f}")
        painter.drawText(QRectF(plot.left(), plot.bottom() + 4, 40, 14), Qt.AlignLeft, "1")
        painter.drawText(QRectF(plot.right() - 40, plot.bottom() + 4, 40, 14),
                         Qt.AlignRight, str(x_max))

        # 曲线
        for item in self._series:
            vals = item["values"]
            if len(vals) < 1:
                continue
            pen = QPen(QColor(item["color"]))
            pen.setWidthF(2.0)
            painter.setPen(pen)
            points = []
            for idx, vv in enumerate(vals):
                px = plot.left() + (plot.width() * idx / max(x_max - 1, 1))
                py = plot.bottom() - plot.height() * min(vv / y_max, 1.0)
                points.append((px, py))
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                painter.drawLine(int(x1), int(y1), int(x2), int(y2))
            painter.setBrush(QColor(item["color"]))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QRectF(points[-1][0] - 2.4, points[-1][1] - 2.4, 4.8, 4.8))
            painter.setBrush(Qt.NoBrush)

        if not values_all:
            painter.setPen(QColor(DIM))
            font.setPointSize(9)
            painter.setFont(font)
            painter.drawText(plot, Qt.AlignCenter, tr("chart.waiting"))

        # 图例
        legend_x = plot.left() + 6
        font.setPointSize(8)
        painter.setFont(font)
        for item in self._series:
            painter.setPen(QColor(item["color"]))
            painter.setBrush(QColor(item["color"]))
            painter.drawEllipse(QRectF(legend_x, plot.top() + 1, 6, 6))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QColor(MUTED))
            painter.drawText(QRectF(legend_x + 10, plot.top() - 5, 90, 16), Qt.AlignLeft | Qt.AlignVCenter, item["name"])
            legend_x += 16 + painter.fontMetrics().width(item["name"])


def make_card(title_key: str, icon_name: str):
    """创建带标题的卡片，返回 (卡片, 内容布局)。标题按翻译键绑定。"""
    card = QFrame()
    card.setObjectName("Card")
    outer = QVBoxLayout(card)
    outer.setContentsMargins(16, 14, 16, 16)
    outer.setSpacing(12)

    head = QHBoxLayout()
    head.setSpacing(8)
    head.addWidget(icon_label(icon_name, ACCENT, 15))
    title_label = QLabel()
    title_label.setObjectName("CardTitle")
    bind(title_label, title_key)
    head.addWidget(title_label)
    head.addStretch(1)
    outer.addLayout(head)

    body = QVBoxLayout()
    body.setSpacing(9)
    outer.addLayout(body)
    return card, body


def field_row(text_key: str, *widgets, label_width: int = 92):
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    label = QLabel()
    label.setObjectName("Muted")
    label.setFixedWidth(label_width)
    bind(label, text_key)
    layout.addWidget(label)
    for widget in widgets:
        layout.addWidget(widget, 1)
    return row


class LanguageSelector(QComboBox):
    """语言选择下拉框：切换后持久化并即时刷新所有窗口文字。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(118)
        for code, name in LANGUAGES:
            self.addItem(name, code)
        bind(self, "lang.tooltip", "tooltip")
        self.setCurrentIndex(max(self.findData(current_language()), 0))
        self.currentIndexChanged.connect(self._on_changed)
        on_language_change(self._sync)

    def _on_changed(self):
        code = self.currentData()
        if code and code != current_language():
            set_language(code)

    def _sync(self):
        index = self.findData(current_language())
        if index >= 0 and index != self.currentIndex():
            self.blockSignals(True)
            self.setCurrentIndex(index)
            self.blockSignals(False)


# ------------------------------------------------------- 日志 -> Qt 桥接 ----
class _LogBridge(logging.Handler):
    """把 ultralytics LOGGER 的日志转发到界面。"""

    def __init__(self, emitter):
        super().__init__()
        self._emitter = emitter
        self._ansi = re.compile(r"\x1b\[[0-9;]*m")

    def emit(self, record):
        try:
            text = self._ansi.sub("", str(record.getMessage()))
        except Exception:
            return
        level = record.levelname if record.levelname in {"WARNING", "ERROR", "CRITICAL"} else "INFO"
        for line in text.splitlines():
            if line.strip():
                self._emitter(line, level)


# ------------------------------------------------------------ 训练线程 ----
class TrainWorker(QThread):
    sig_log = pyqtSignal(str, str)
    sig_progress = pyqtSignal(int, int)
    sig_started = pyqtSignal(dict)
    sig_epoch = pyqtSignal(dict)
    sig_finished = pyqtSignal(dict)
    sig_failed = pyqtSignal(str)

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self._stop = False
        self._trainer = None
        self._batches = 0
        self._epoch_no = 0

    def request_stop(self):
        """立即置位 trainer.stop：当前批次结束就会跳出，而不是等整轮跑完。"""
        self._stop = True
        trainer = self._trainer
        if trainer is None:
            return
        try:
            trainer.stop = True
            # 停止时不再生成图表，缩短收尾时间
            trainer.args.plots = False
            if self.cfg.get("skip_final_val"):
                self._skip_final_validation(trainer)
        except Exception:
            pass

    def _skip_final_validation(self, trainer):
        """跳过停止后的验证：直接复用上一轮的指标，省掉整轮验证耗时。"""
        cached_metrics = dict(trainer.metrics or {})
        cached_fitness = trainer.fitness

        def fast_validate(*_args, **_kwargs):
            return dict(cached_metrics), cached_fitness

        try:
            trainer.validate = fast_validate
            # final_eval 里是直接调用 validator 对象，需要把 __call__ 换掉才能一并跳过
            base = type(trainer.validator)

            class _SkippedValidator(base):
                def __call__(self, *args, **kwargs):
                    return dict(cached_metrics)

            trainer.validator.__class__ = _SkippedValidator
        except Exception:
            pass

    # ---- 回调：ultralytics 会在训练各阶段调用 ----
    def _on_train_start(self, trainer):
        self._trainer = trainer
        self._epoch_no = int(getattr(trainer, "start_epoch", 0) or 0)
        payload = {"epochs": int(trainer.epochs), "device": str(trainer.device)}
        try:
            payload["nc"] = len(trainer.data.get("names", {}))
        except Exception:
            payload["nc"] = 0
        try:
            payload["train_images"] = len(trainer.train_loader.dataset)
        except Exception:
            payload["train_images"] = 0
        self.sig_started.emit(payload)

    def _on_train_epoch_start(self, trainer):
        # 用自增计数标注轮次：训练结束后最终验证会再次触发 on_fit_epoch_end
        self._epoch_no += 1

    def _on_train_batch_end(self, trainer):
        if self._stop:
            trainer.stop = True
        self._batches += 1
        try:
            batches_per_epoch = len(trainer.train_loader)
        except Exception:
            batches_per_epoch = 0
        if batches_per_epoch:
            total = batches_per_epoch * int(trainer.epochs)
            if self._batches % 5 == 0 or self._batches >= total:
                self.sig_progress.emit(min(self._batches, total), total)

    def _on_val_start(self, validator=None):
        # 停止后 ultralytics 仍会跑一次验证以保存指标，这里给出可见提示，避免看起来像卡死
        if self._stop:
            self.sig_log.emit(tr("log.val_running"), "INFO")

    def _on_fit_epoch_end(self, trainer):
        self._trainer = trainer
        metrics = {}
        for key, value in (trainer.metrics or {}).items():
            try:
                metrics[str(key).split("/")[-1]] = float(value)
            except (TypeError, ValueError):
                continue
        losses = {}
        try:
            for key, value in trainer.label_loss_items(trainer.tloss).items():
                losses[str(key).split("/")[-1]] = float(value)
        except Exception:
            pass
        self.sig_epoch.emit({
            "epoch": self._epoch_no or int(trainer.epoch) + 1,
            "epochs": int(trainer.epochs),
            "metrics": metrics,
            "loss": losses,
            "epoch_time": float(getattr(trainer, "epoch_time", 0.0) or 0.0),
        })
        if self._stop:
            trainer.stop = True

    def run(self):
        from ultralytics.utils import LOGGER

        bridge = _LogBridge(self.sig_log.emit)
        LOGGER.addHandler(bridge)
        try:
            from ultralytics import YOLO

            self.sig_log.emit(tr("log.load_weights", path=self.cfg["model"]), "INFO")
            model = YOLO(self.cfg["model"])
            model.add_callback("on_train_start", self._on_train_start)
            model.add_callback("on_train_epoch_start", self._on_train_epoch_start)
            model.add_callback("on_train_batch_end", self._on_train_batch_end)
            model.add_callback("on_fit_epoch_end", self._on_fit_epoch_end)
            model.add_callback("on_val_start", self._on_val_start)
            model.train(**self.cfg["args"])

            trainer = self._trainer
            save_dir = Path(getattr(trainer, "save_dir", self.cfg["args"].get("project", ROOT)))
            best = save_dir / "weights" / "best.pt"
            fitness = None
            try:
                fitness = float(trainer.best_fitness or 0.0)
            except Exception:
                pass
            self.sig_finished.emit({
                "save_dir": str(save_dir),
                "best": str(best) if best.exists() else "",
                "fitness": fitness,
            })
        except Exception:
            self.sig_failed.emit(traceback.format_exc())
        finally:
            LOGGER.removeHandler(bridge)


# ------------------------------------------------------------ 权重目录 ----
class WeightCatalogWorker(QThread):
    """从官方发布列表读取可用的 YOLO26 权重名，失败时返回空列表由调用方兜底。"""

    sig_ready = pyqtSignal(list)

    def run(self):
        names = []
        try:
            from ultralytics.utils.downloads import get_github_assets

            _, assets = get_github_assets(OFFICIAL_REPO, OFFICIAL_RELEASE)
            names = [name for name in assets if WEIGHT_PATTERN.match(name)]
        except Exception:
            names = []
        self.sig_ready.emit(sort_weight_names(names))


class WeightDownloadWorker(QThread):
    """把官方权重下载到本地 weights 目录，避免阻塞界面。"""

    sig_done = pyqtSignal(str)
    sig_failed = pyqtSignal(str)

    def __init__(self, name: str, target_dir: Path, parent=None):
        super().__init__(parent)
        self.name = name
        self.target_dir = target_dir

    def run(self):
        try:
            from ultralytics.utils.downloads import attempt_download_asset

            self.target_dir.mkdir(parents=True, exist_ok=True)
            path = attempt_download_asset(str(self.target_dir / self.name), progress=False)
            if not Path(path).is_file():
                raise RuntimeError(f"{self.name} download produced no file")
            self.sig_done.emit(str(path))
        except Exception as exc:
            self.sig_failed.emit(str(exc) or exc.__class__.__name__)


# --------------------------------------------------------- GPU 信息查询 ----
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def query_gpu():
    """返回首块 GPU 的名称 / 显存 / 利用率，失败返回 None。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, creationflags=_NO_WINDOW,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        first = result.stdout.strip().splitlines()[0]
        name, used, total, util = [part.strip() for part in first.split(",")]
        return {"name": name, "used": float(used), "total": float(total), "util": float(util)}
    except Exception:
        return None


def query_gpu_count() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=4, creationflags=_NO_WINDOW,
        )
        if result.returncode == 0:
            return len([line for line in result.stdout.splitlines() if line.strip()])
    except Exception:
        pass
    return 0


def dataset_summary(yaml_path: Path):
    """解析数据集 yaml，返回 (类别数, 图片统计文本)。"""
    try:
        import yaml

        data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        names = data.get("names") or []
        if isinstance(names, dict):
            names = list(names.values())
        base = Path(data.get("path") or Path(yaml_path).parent)
        if not base.is_absolute():
            base = (Path(yaml_path).parent / base).resolve()

        def count_images(split):
            value = data.get(split)
            if not value:
                return None
            items = value if isinstance(value, list) else [value]
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dng"}
            total = 0
            for item in items:
                folder = Path(item)
                folder = folder if folder.is_absolute() else base / folder
                if folder.is_dir():
                    total += sum(1 for p in folder.rglob("*") if p.suffix.lower() in exts)
            return total

        train_n, val_n = count_images("train"), count_images("val")
        parts = [tr("info.classes", count=len(names))]
        if train_n is not None:
            parts.append(tr("info.train_images", count=train_n))
        if val_n is not None:
            parts.append(tr("info.val_images", count=val_n))
        return len(names), " · ".join(parts)
    except Exception as exc:
        return None, tr("info.dataset_error", error=exc)


# ------------------------------------------------------ 数据集配置向导 ----
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dng"}

# 常见 YOLO 目录结构：(训练集相对路径, 验证集相对路径, 标签目录相对路径)
DATASET_LAYOUTS = (
    ("images/train", "images/val", "labels/train"),
    ("images/train", "images/valid", "labels/train"),
    ("train/images", "valid/images", "train/labels"),
    ("train/images", "val/images", "train/labels"),
    ("train", "valid", "train"),
    ("train", "val", "train"),
)


def count_split_images(folder: Path) -> int:
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.rglob("*") if path.suffix.lower() in IMAGE_EXTS)


def detect_dataset_layout(root: Path):
    """识别常见 YOLO 目录结构，返回训练 / 验证 / 标签相对路径，识别失败返回 None。"""
    root = Path(root)
    for train_rel, val_rel, labels_rel in DATASET_LAYOUTS:
        if not (root / train_rel).is_dir():
            continue
        has_val = (root / val_rel).is_dir()
        return {
            "train": train_rel,
            "val": val_rel if has_val else train_rel,
            "labels": root / labels_rel,
            "has_val": has_val,
        }
    return None


def count_label_classes(labels_dir: Path, limit: int = 3000) -> int:
    """扫描标签文件里的类别 id，推断类别数量（最大 id + 1）。"""
    labels_dir = Path(labels_dir)
    if not labels_dir.is_dir():
        return 0
    max_id = -1
    for index, path in enumerate(labels_dir.rglob("*.txt")):
        if index >= limit:
            break
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if not parts:
                continue
            try:
                max_id = max(max_id, int(float(parts[0])))
            except ValueError:
                continue
    return max_id + 1


class DatasetWizard(QDialog):
    """可视化生成 data.yaml：选根目录、自动识别划分与类别、一键写入。"""

    def __init__(self, parent=None, start_dir: str = ""):
        super().__init__(parent)
        bind(self, "dlg.wizard_title", "window_title")
        self.setObjectName("Root")  # 套用深色背景
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setModal(True)
        self.resize(700, 600)
        self.result_path = ""
        self._classes = 0
        self._labels_dir = Path()
        self._stats = None
        self._build_ui(start_dir)
        on_language_change(self._refresh_hint)

    def _build_ui(self, start_dir: str):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(12)

        tip = QLabel()
        tip.setObjectName("Muted")
        tip.setWordWrap(True)
        bind(tip, "wizard.layout_tip")
        outer.addWidget(tip)

        card = QFrame()
        card.setObjectName("Card")
        body = QVBoxLayout(card)
        body.setContentsMargins(16, 14, 16, 16)
        body.setSpacing(10)

        self.root_edit = QLineEdit(start_dir)
        root_btn = QPushButton()
        root_btn.setObjectName("IconOnly")
        root_btn.setIcon(svg_icon("folder", MUTED, 17))
        root_btn.setFixedSize(32, 32)
        root_btn.clicked.connect(self._pick_root)
        body.addWidget(field_row("wizard.root", self.root_edit, root_btn, label_width=112))

        self.train_edit = QLineEdit()
        self.val_edit = QLineEdit()
        body.addWidget(field_row("wizard.train_dir", self.train_edit, label_width=112))
        body.addWidget(field_row("wizard.val_dir", self.val_edit, label_width=112))

        self.hint_label = QLabel()
        self.hint_label.setObjectName("StatSub")
        self.hint_label.setWordWrap(True)
        body.addWidget(self.hint_label)

        names_caption = QLabel()
        names_caption.setObjectName("Muted")
        bind(names_caption, "wizard.names")
        body.addWidget(names_caption)

        self.names_edit = QPlainTextEdit()
        self.names_edit.setObjectName("Console")
        self.names_edit.setPlaceholderText(tr("wizard.names_ph"))
        self.names_edit.setFixedHeight(104)
        body.addWidget(self.names_edit)

        self.out_edit = QLineEdit()
        out_btn = QPushButton()
        out_btn.setObjectName("IconOnly")
        out_btn.setIcon(svg_icon("file", MUTED, 17))
        out_btn.setFixedSize(32, 32)
        out_btn.clicked.connect(self._pick_output)
        body.addWidget(field_row("wizard.output", self.out_edit, out_btn, label_width=112))

        outer.addWidget(card)
        outer.addStretch(1)

        buttons = QHBoxLayout()
        buttons.setSpacing(9)
        detect_btn = QPushButton()
        bind(detect_btn, "wizard.detect")
        detect_btn.setObjectName("Ghost")
        detect_btn.setMinimumHeight(34)
        detect_btn.clicked.connect(self._detect)
        buttons.addWidget(detect_btn)
        buttons.addStretch(1)

        cancel_btn = QPushButton()
        bind(cancel_btn, "btn.cancel")
        cancel_btn.setObjectName("Ghost")
        cancel_btn.setMinimumHeight(34)
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)

        generate_btn = QPushButton()
        bind(generate_btn, "wizard.generate", prefix="  ")
        generate_btn.setObjectName("Primary")
        generate_btn.setMinimumHeight(34)
        generate_btn.setIcon(svg_icon("wand", "#ffffff", 16))
        generate_btn.clicked.connect(self._generate)
        buttons.addWidget(generate_btn)
        outer.addLayout(buttons)

        self.root_edit.editingFinished.connect(self._detect)
        self._detect()

    def _pick_root(self):
        path = QFileDialog.getExistingDirectory(
            self, tr("dlg.pick_root"), self.root_edit.text().strip() or str(ROOT))
        if path:
            self.root_edit.setText(path)
            self.out_edit.clear()
            self._detect()

    def _pick_output(self):
        path, _ = QFileDialog.getSaveFileName(
            self, tr("wizard.output"), self.out_edit.text().strip() or str(ROOT), tr("flt.dataset"))
        if path:
            self.out_edit.setText(path)

    def _detect(self):
        text = self.root_edit.text().strip()
        root = Path(text) if text else None
        found = detect_dataset_layout(root) if root and root.is_dir() else None
        if not found:
            self._classes = 0
            self._labels_dir = Path()
            self._stats = None
            self.train_edit.clear()
            self.val_edit.clear()
            self._refresh_hint()
            return
        self.train_edit.setText(found["train"])
        self.val_edit.setText(found["val"])
        self._labels_dir = found["labels"]
        self._classes = count_label_classes(found["labels"])
        train_n = count_split_images(root / found["train"])
        val_n = count_split_images(root / found["val"]) if found["has_val"] else train_n
        self._stats = (train_n, val_n, found["has_val"])
        self._refresh_hint()
        if not self.out_edit.text().strip():
            self.out_edit.setText(str(root / "data.yaml"))

    def _refresh_hint(self):
        """按当前语言重绘识别结果提示（切换语言时也会调用）。"""
        if self._stats is None:
            self.hint_label.setText(tr("wizard.hint_none"))
            self.hint_label.setStyleSheet(f"color:{WARN};")
            return
        train_n, val_n, has_val = self._stats
        hint = tr("wizard.hint", train=train_n, val=val_n, classes=self._classes)
        if not has_val:
            hint += " · " + tr("wizard.no_val")
        self.hint_label.setText(hint)
        self.hint_label.setStyleSheet(f"color:{MUTED};")

    def _generate(self):
        text = self.root_edit.text().strip()
        root = Path(text) if text else None
        if root is None or not root.is_dir():
            QMessageBox.warning(self, tr("dlg.wizard_title"), tr("wizard.need_root"))
            return
        train_rel = (self.train_edit.text().strip() or "images/train").replace("\\", "/")
        val_rel = (self.val_edit.text().strip() or train_rel).replace("\\", "/")
        names = [line.strip() for line in self.names_edit.toPlainText().splitlines() if line.strip()]
        if not names:
            classes = self._classes or count_label_classes(self._labels_dir or root / "labels")
            if classes <= 0:
                QMessageBox.warning(self, tr("dlg.wizard_title"), tr("wizard.need_names"))
                return
            names = [f"class_{index}" for index in range(classes)]
        out = Path(self.out_edit.text().strip() or str(root / "data.yaml"))
        if out.exists():
            answer = QMessageBox.question(
                self, tr("wizard.overwrite_title"), tr("wizard.overwrite_body", path=out),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        try:
            import yaml

            config = {
                "path": root.resolve().as_posix(),
                "train": train_rel,
                "val": val_rel,
                "names": {index: name for index, name in enumerate(names)},
            }
            out.parent.mkdir(parents=True, exist_ok=True)
            header = "# Generated by YOLO26 Suite dataset wizard\n"
            out.write_text(header + yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                           encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, tr("dlg.wizard_title"), tr("wizard.error", error=exc))
            return
        self.result_path = str(out)
        self.accept()


# ------------------------------------------------------------ 主界面 ----
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        bind(self, "main.window_title", "window_title")
        self.setWindowIcon(svg_icon("logo", ACCENT, 64))
        self.resize(1440, 900)
        self.setMinimumSize(1180, 740)

        self.worker = None
        self._download_worker = None
        self._catalog_worker = None
        self._official_weights = list(WEIGHT_CATALOG)
        self.verify_window = None
        self.history = {
            "box_loss": [], "cls_loss": [], "dfl_loss": [],
            "mAP50": [], "mAP50-95": [],
        }
        self.total_epochs = 0
        self.last_epoch_done = 0
        self._state = "idle"
        self._close_when_finished = False

        self._build_ui()
        self._restore_train_state()
        self._apply_state("idle")
        on_language_change(self._retranslate)
        self._init_tray()

        # GPU 监控：只在启动时建立一次
        self.gpu_timer = QTimer(self)
        self.gpu_timer.timeout.connect(self._refresh_gpu)
        self.gpu_timer.start(2500)
        self._refresh_gpu()

        # 后台拉取官方权重列表，成功后刷新模型下拉框
        self._catalog_worker = WeightCatalogWorker(self)
        self._catalog_worker.sig_ready.connect(self._on_catalog_ready)
        self._catalog_worker.start()

    def _retranslate(self):
        """语言切换后刷新非绑定文字：模型列表、状态标签、数据集摘要、空闲状态栏。"""
        self._fill_models()
        self._apply_state(self._state)
        self._refresh_dataset_info()
        if is_translation_of(self.statusBar().currentMessage(), "status.ready"):
            self.statusBar().showMessage(tr("status.ready"))

    # -------------------------------------------------------- 界面构建 ----
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 6)
        outer.setSpacing(12)

        outer.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._build_left_panel())
        body.addWidget(self._build_right_panel(), 1)
        outer.addLayout(body, 1)

        self.statusBar().showMessage(tr("status.ready"))

    def _build_header(self):
        header = QWidget()
        layout = QHBoxLayout(header)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(12)

        logo = QLabel()
        logo.setPixmap(svg_icon("logo", ACCENT, 34).pixmap(34, 34))
        logo.setFixedSize(34, 34)
        layout.addWidget(logo)

        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel("YOLO26 Suite")
        title.setObjectName("Title")
        subtitle = QLabel()
        subtitle.setObjectName("SubTitle")
        bind(subtitle, "main.subtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        layout.addLayout(titles)
        layout.addStretch(1)

        self.gpu_chip = QLabel(tr("gpu.detecting"))
        self.gpu_chip.setObjectName("Chip")
        layout.addWidget(self.gpu_chip)

        layout.addWidget(LanguageSelector())

        self.status_pill = QLabel(tr("status.ready"))
        self.status_pill.setObjectName("Pill")
        layout.addWidget(self.status_pill)
        return header

    def _build_left_panel(self):
        panel = QWidget()
        panel.setObjectName("LeftPanel")
        panel.setFixedWidth(392)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # ---- 数据与模型 ----
        card, body = make_card("card.data_model", "layers")

        self.dataset_edit = QLineEdit()
        bind(self.dataset_edit, "ph.data_yaml", "placeholder")
        browse_dataset = QPushButton()
        browse_dataset.setObjectName("IconOnly")
        browse_dataset.setIcon(svg_icon("folder", MUTED, 17))
        browse_dataset.setFixedSize(32, 32)
        bind(browse_dataset, "tip.browse_dataset", "tooltip")
        browse_dataset.clicked.connect(self._pick_dataset)
        make_dataset = QPushButton()
        make_dataset.setObjectName("IconOnly")
        make_dataset.setIcon(svg_icon("wand", MUTED, 17))
        make_dataset.setFixedSize(32, 32)
        bind(make_dataset, "tip.make_dataset", "tooltip")
        make_dataset.clicked.connect(self._open_dataset_wizard)
        body.addWidget(field_row("field.dataset", self.dataset_edit, browse_dataset, make_dataset))

        self.dataset_info = QLabel(tr("info.no_dataset"))
        self.dataset_info.setObjectName("StatSub")
        self.dataset_info.setWordWrap(True)
        body.addWidget(self.dataset_info)

        self.model_combo = QComboBox()
        self._remote_models = {}
        self._fill_models()
        # 下拉列表比输入框宽一些，避免 “yolo26n-seg.pt · 未下载” 被省略
        self.model_combo.view().setMinimumWidth(280)
        self.model_combo.activated[int].connect(self._on_model_activated)
        browse_model = QPushButton()
        browse_model.setObjectName("IconOnly")
        browse_model.setIcon(svg_icon("file", MUTED, 17))
        browse_model.setFixedSize(32, 32)
        bind(browse_model, "tip.pick_model", "tooltip")
        browse_model.clicked.connect(self._pick_model)
        body.addWidget(field_row("field.model", self.model_combo, browse_model))

        self.outdir_edit = QLineEdit(str(ROOT / "runs" / "train"))
        browse_outdir = QPushButton()
        browse_outdir.setObjectName("IconOnly")
        browse_outdir.setIcon(svg_icon("folder", MUTED, 17))
        browse_outdir.setFixedSize(32, 32)
        bind(browse_outdir, "tip.pick_outdir", "tooltip")
        browse_outdir.clicked.connect(self._pick_outdir)
        body.addWidget(field_row("field.outdir", self.outdir_edit, browse_outdir))

        layout.addWidget(card)

        # ---- 训练参数 ----
        card, body = make_card("card.train_params", "target")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(9)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 2000)
        self.epochs_spin.setValue(100)

        self.imgsz_combo = QComboBox()
        self.imgsz_combo.setEditable(True)
        for size in (320, 416, 512, 640, 768, 960, 1280):
            self.imgsz_combo.addItem(str(size))
        self.imgsz_combo.setCurrentText("640")

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(-1, 512)
        self.batch_spin.setValue(16)
        bind(self.batch_spin, "tip.batch_auto", "tooltip")

        self.device_combo = QComboBox()
        gpu_count = query_gpu_count()
        for idx in range(max(gpu_count, 1)):
            self.device_combo.addItem(f"GPU {idx}", str(idx))
        self.device_combo.addItem("CPU", "cpu")

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(0, 32)
        self.workers_spin.setValue(8)

        self.optimizer_combo = QComboBox()
        self.optimizer_combo.addItems(["auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam"])
        self.optimizer_combo.setEditable(True)

        self.lr0_spin = QDoubleSpinBox()
        self.lr0_spin.setRange(0.0, 1.0)
        self.lr0_spin.setDecimals(5)
        self.lr0_spin.setSingleStep(0.001)
        self.lr0_spin.setValue(0.01)

        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(1, 1000)
        self.patience_spin.setValue(100)

        fields = [
            ("field.epochs", self.epochs_spin), ("field.imgsz", self.imgsz_combo),
            ("field.batch", self.batch_spin), ("field.device", self.device_combo),
            ("field.workers", self.workers_spin), ("field.optimizer", self.optimizer_combo),
            ("field.lr0", self.lr0_spin), ("field.patience", self.patience_spin),
        ]
        for idx, (label, widget) in enumerate(fields):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(4)
            caption = QLabel()
            caption.setObjectName("Muted")
            bind(caption, label)
            cell_layout.addWidget(caption)
            cell_layout.addWidget(widget)
            grid.addWidget(cell, idx // 2, idx % 2)
        body.addLayout(grid)

        checks = QGridLayout()
        checks.setHorizontalSpacing(16)
        checks.setVerticalSpacing(6)
        self.cache_check = QCheckBox()
        bind(self.cache_check, "chk.cache")
        self.amp_check = QCheckBox()
        bind(self.amp_check, "chk.amp")
        self.amp_check.setChecked(True)
        self.plots_check = QCheckBox()
        bind(self.plots_check, "chk.plots")
        self.plots_check.setChecked(True)
        self.resume_check = QCheckBox()
        bind(self.resume_check, "chk.resume")
        self.skip_val_check = QCheckBox()
        bind(self.skip_val_check, "chk.skip_final_val")
        bind(self.skip_val_check, "tip.skip_final_val", "tooltip")
        for idx, box in enumerate((self.cache_check, self.amp_check, self.plots_check,
                                   self.resume_check, self.skip_val_check)):
            checks.addWidget(box, idx // 2, idx % 2)
        body.addLayout(checks)
        layout.addWidget(card)

        # ---- 操作 ----
        card, body = make_card("card.actions", "play")
        self.start_btn = QPushButton()
        bind(self.start_btn, "btn.start_train", prefix="  ")
        self.start_btn.setObjectName("Primary")
        self.start_btn.setIcon(svg_icon("play", "#ffffff", 16))
        self.start_btn.setMinimumHeight(38)
        self.start_btn.clicked.connect(self._start_training)

        self.stop_btn = QPushButton()
        bind(self.stop_btn, "btn.stop_train", prefix="  ")
        self.stop_btn.setObjectName("Danger")
        self.stop_btn.setIcon(svg_icon("stop", "#ffffff", 15))
        self.stop_btn.setMinimumHeight(38)
        self.stop_btn.clicked.connect(self._stop_training)

        buttons = QHBoxLayout()
        buttons.setSpacing(9)
        buttons.addWidget(self.start_btn, 1)
        buttons.addWidget(self.stop_btn, 1)
        body.addLayout(buttons)

        self.open_btn = QPushButton()
        bind(self.open_btn, "btn.open_outdir", prefix="  ")
        self.open_btn.setObjectName("Ghost")
        self.open_btn.setIcon(svg_icon("folder", MUTED, 15))
        self.open_btn.setMinimumHeight(34)
        self.open_btn.clicked.connect(self._open_outdir)
        body.addWidget(self.open_btn)

        self.verify_btn = QPushButton()
        bind(self.verify_btn, "btn.open_verify", prefix="  ")
        self.verify_btn.setObjectName("Ghost")
        self.verify_btn.setIcon(svg_icon("target", MUTED, 15))
        self.verify_btn.setMinimumHeight(34)
        self.verify_btn.clicked.connect(self._open_verify)
        body.addWidget(self.verify_btn)
        layout.addWidget(card)

        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(392 + 12)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return scroll

    def _build_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # 指标卡
        stats = QHBoxLayout()
        stats.setSpacing(12)
        self.stat_epoch = StatCard("stat.epoch", "layers")
        self.stat_progress = StatCard("stat.train_progress", "chart")
        self.stat_map = StatCard("stat.map50", "target")
        self.stat_gpu = StatCard("stat.vram", "chip")
        for card in (self.stat_epoch, self.stat_progress, self.stat_map, self.stat_gpu):
            stats.addWidget(card, 1)
        layout.addLayout(stats)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # 曲线
        charts = QHBoxLayout()
        charts.setSpacing(12)

        card, body = make_card("card.loss_curve", "chart")
        self.loss_chart = ChartWidget()
        self.loss_chart.configure([("box_loss", "#60a5fa"), ("cls_loss", CYAN), ("dfl_loss", "#a78bfa")])
        body.addWidget(self.loss_chart)
        charts.addWidget(card, 1)

        card, body = make_card("card.map_curve", "target")
        self.map_chart = ChartWidget()
        self.map_chart.configure([("mAP50", OK), ("mAP50-95", WARN)])
        body.addWidget(self.map_chart)
        charts.addWidget(card, 1)
        layout.addLayout(charts, 3)

        # 日志
        card, body = make_card("card.train_log", "terminal")
        tools = QHBoxLayout()
        tools.addStretch(1)
        self.autoscroll_check = QCheckBox()
        bind(self.autoscroll_check, "chk.autoscroll")
        self.autoscroll_check.setChecked(True)
        tools.addWidget(self.autoscroll_check)
        clear_btn = QPushButton()
        clear_btn.setObjectName("IconOnly")
        clear_btn.setIcon(svg_icon("broom", MUTED, 16))
        clear_btn.setFixedSize(30, 28)
        bind(clear_btn, "tip.clear_log", "tooltip")
        clear_btn.clicked.connect(lambda: self.console.clear())
        tools.addWidget(clear_btn)
        body.insertLayout(0, tools)

        self.console = QPlainTextEdit()
        self.console.setObjectName("Console")
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(6000)
        self.console.setMinimumHeight(220)
        bind(self.console, "ph.log_console", "placeholder")
        body.addWidget(self.console, 1)
        layout.addWidget(card, 4)
        return panel

    # -------------------------------------------------------- 交互逻辑 ----
    def _fill_models(self, keep_selection: bool = True):
        """先按官方权重列表逐项排列，本地已有的显示大小，未下载的暗色显示、点击即下载。"""
        current = ""
        if keep_selection and self.model_combo.count():
            index = self.model_combo.currentIndex()
            current = self._remote_models.get(index) or str(self.model_combo.itemData(index) or "")
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self._remote_models = {}

        local = {path.name: path for path in (ROOT / "weights").glob("*.pt")}
        for name in self._official_weights:
            path = local.pop(name, None)
            if path is not None:
                size_mb = path.stat().st_size / 1024 / 1024
                self.model_combo.addItem(f"{name}  ·  {size_mb:.0f} MB", str(path))
                continue
            self.model_combo.addItem(tr("model.remote_item", name=name), "")
            index = self.model_combo.count() - 1
            self._remote_models[index] = name
            self.model_combo.setItemData(index, QColor(DIM), Qt.ForegroundRole)
            self.model_combo.setItemData(index, tr("model.remote_tip"), Qt.ToolTipRole)
        # 官方列表之外的本地权重（自定义 / 其它版本）排在最后
        for path in sorted(local.values()):
            size_mb = path.stat().st_size / 1024 / 1024
            self.model_combo.addItem(f"{path.name}  ·  {size_mb:.0f} MB", str(path))

        target = -1
        if current:
            for idx in range(self.model_combo.count()):
                data = self.model_combo.itemData(idx)
                if self._remote_models.get(idx) == current or (data and str(data) == current):
                    target = idx
                    break
        if target < 0 and current and Path(current).is_file():
            # 官方列表之外的权重（自定义路径）也要保留在列表里并重新选中
            path = Path(current)
            size_mb = path.stat().st_size / 1024 / 1024
            self.model_combo.addItem(f"{path.name}  ·  {size_mb:.0f} MB", str(path))
            target = self.model_combo.count() - 1
        if target < 0:
            for idx in range(self.model_combo.count()):
                data = self.model_combo.itemData(idx)
                if data and Path(str(data)).name == "yolo26n.pt":
                    target = idx
                    break
        self.model_combo.setCurrentIndex(max(target, 0))
        self.model_combo.blockSignals(False)

    def _on_catalog_ready(self, names: list):
        if not names:
            return
        self._official_weights = names
        self._fill_models()

    def _on_model_activated(self, index: int):
        """下拉框点选未下载权重时，触发下载。"""
        name = self._remote_models.get(index)
        if name:
            self._download_weight(name)

    def _download_weight(self, name: str):
        if self.worker is not None and self.worker.isRunning():
            return
        if self._download_worker is not None and self._download_worker.isRunning():
            self.statusBar().showMessage(tr("model.downloading_wait", name=name), 5000)
            return
        for index, remote_name in self._remote_models.items():
            if remote_name == name:
                self.model_combo.setItemText(index, tr("model.downloading_item", name=name))
                break
        self._append_log(tr("log.download_start", name=name), "INFO")
        self.statusBar().showMessage(tr("model.downloading_wait", name=name))
        self._download_worker = WeightDownloadWorker(name, ROOT / "weights", self)
        self._download_worker.sig_done.connect(self._on_download_done)
        self._download_worker.sig_failed.connect(self._on_download_failed)
        self._download_worker.start()

    def _on_download_done(self, path: str):
        self._append_log(tr("log.download_done", path=path), "INFO")
        self.statusBar().showMessage(tr("log.download_done", path=path), 10000)
        self._fill_models()
        resolved = Path(path).resolve()
        for idx in range(self.model_combo.count()):
            data = self.model_combo.itemData(idx)
            if data and Path(str(data)).resolve() == resolved:
                self.model_combo.setCurrentIndex(idx)
                break

    def _on_download_failed(self, error: str):
        self._fill_models()
        message = tr("err.download_failed", error=error)
        self._append_log(message, "ERROR")
        self.statusBar().showMessage(message, 15000)
        QMessageBox.warning(self, tr("err.download_failed_title"), message)

    def _pick_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("dlg.dataset"), str(ROOT), tr("flt.dataset"))
        if not path:
            return
        self.dataset_edit.setText(path)
        self._refresh_dataset_info()

    def _open_dataset_wizard(self):
        """打开数据集向导，生成的数据集配置会直接填到当前选择框。"""
        current = self.dataset_edit.text().strip()
        start = str(Path(current).parent) if current and Path(current).parent.is_dir() else str(ROOT)
        dialog = DatasetWizard(self, start)
        accepted = dialog.exec_() == QDialog.Accepted
        result_path = dialog.result_path
        dialog.deleteLater()
        if not accepted or not result_path:
            return
        self.dataset_edit.setText(result_path)
        self._refresh_dataset_info()
        message = tr("wizard.done", path=result_path)
        self._append_log(message, "INFO")
        self.statusBar().showMessage(message, 10000)

    def _refresh_dataset_info(self):
        path = self.dataset_edit.text().strip()
        if not path or not Path(path).is_file():
            self.dataset_info.setText(tr("info.no_dataset"))
            self.dataset_info.setStyleSheet(f"color:{MUTED};")
            return
        count, text = dataset_summary(Path(path))
        self.dataset_info.setText(text)
        if count is None:
            self.dataset_info.setStyleSheet(f"color:{DANGER};")
        elif count == 0:
            self.dataset_info.setStyleSheet(f"color:{WARN};")
        else:
            self.dataset_info.setStyleSheet(f"color:{MUTED};")

    def _pick_model(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("dlg.model"), str(ROOT / "weights"), tr("flt.pt"))
        if not path:
            return
        name = Path(path).name
        size_mb = Path(path).stat().st_size / 1024 / 1024
        self.model_combo.addItem(f"{name}  ·  {size_mb:.0f} MB", path)
        self.model_combo.setCurrentIndex(self.model_combo.count() - 1)

    def _pick_outdir(self):
        path = QFileDialog.getExistingDirectory(self, tr("dlg.outdir"), self.outdir_edit.text())
        if path:
            self.outdir_edit.setText(path)

    def _open_outdir(self):
        folder = Path(self.outdir_edit.text())
        if self.last_save_dir:
            folder = Path(self.last_save_dir)
        if folder.exists():
            os.startfile(str(folder)) if os.name == "nt" else None
        else:
            self.statusBar().showMessage(tr("msg.dir_missing", path=folder), 5000)

    def _open_verify(self):
        """打开验证窗口，默认使用本次训练产出的 best.pt。"""
        model = ""
        if self.last_save_dir:
            best = Path(self.last_save_dir) / "weights" / "best.pt"
            if best.exists():
                model = str(best)
        if not model:
            model = str(self.model_combo.currentData() or "")
        if self.verify_window is None:
            self.verify_window = VerificationWindow(self)
        self.verify_window.set_model(model)
        self.verify_window.show()
        self.verify_window.raise_()
        self.verify_window.activateWindow()

    last_save_dir = ""

    # ------------------------------------------------ 训练参数记忆 ----
    def _collect_train_state(self) -> dict:
        """收集当前界面上的训练配置，用于下次启动回填。"""
        index = self.model_combo.currentIndex()
        data = str(self.model_combo.itemData(index) or "")
        model = self._remote_models.get(index) or (Path(data).name if data else "")
        return {
            "dataset": self.dataset_edit.text().strip(),
            "model": model,
            "outdir": self.outdir_edit.text().strip(),
            "epochs": self.epochs_spin.value(),
            "imgsz": self.imgsz_combo.currentText(),
            "batch": self.batch_spin.value(),
            "device": str(self.device_combo.currentData() or ""),
            "workers": self.workers_spin.value(),
            "optimizer": self.optimizer_combo.currentText(),
            "lr0": self.lr0_spin.value(),
            "patience": self.patience_spin.value(),
            "cache": self.cache_check.isChecked(),
            "amp": self.amp_check.isChecked(),
            "plots": self.plots_check.isChecked(),
            "resume": self.resume_check.isChecked(),
            "skip_final_val": self.skip_val_check.isChecked(),
        }

    def _restore_train_state(self):
        """回填上次的训练配置；数据集文件已不存在时忽略该字段。"""
        state = load_setting("train_state")
        if not isinstance(state, dict):
            return
        dataset = str(state.get("dataset") or "")
        if dataset and Path(dataset).is_file():
            self.dataset_edit.setText(dataset)
            self._refresh_dataset_info()
        outdir = str(state.get("outdir") or "")
        if outdir:
            self.outdir_edit.setText(outdir)
        model = str(state.get("model") or "")
        if model:
            for idx in range(self.model_combo.count()):
                data = self.model_combo.itemData(idx)
                if self._remote_models.get(idx) == model or (data and Path(str(data)).name == model):
                    self.model_combo.setCurrentIndex(idx)
                    break
        for key, spin in (
            ("epochs", self.epochs_spin), ("batch", self.batch_spin),
            ("workers", self.workers_spin), ("patience", self.patience_spin),
        ):
            value = state.get(key)
            if isinstance(value, int):
                spin.setValue(max(spin.minimum(), min(spin.maximum(), value)))
        imgsz = str(state.get("imgsz") or "")
        if imgsz:
            self.imgsz_combo.setCurrentText(imgsz)
        device = str(state.get("device") or "")
        if device:
            idx = self.device_combo.findData(device)
            if idx >= 0:
                self.device_combo.setCurrentIndex(idx)
        optimizer = str(state.get("optimizer") or "")
        if optimizer:
            self.optimizer_combo.setCurrentText(optimizer)
        lr0 = state.get("lr0")
        if isinstance(lr0, (int, float)):
            self.lr0_spin.setValue(float(lr0))
        for key, box in (
            ("cache", self.cache_check), ("amp", self.amp_check),
            ("plots", self.plots_check), ("resume", self.resume_check),
            ("skip_final_val", self.skip_val_check),
        ):
            if isinstance(state.get(key), bool):
                box.setChecked(state[key])

    def _collect_args(self):
        dataset = self.dataset_edit.text().strip()
        if not dataset or not Path(dataset).is_file():
            QMessageBox.warning(self, tr("msg.no_dataset_title"), tr("msg.no_dataset_body"))
            return None
        model_path = self.model_combo.currentData()
        if not model_path:
            index = self.model_combo.currentIndex()
            if index in self._remote_models:
                # 选中了尚未下载的权重：直接开始下载
                self._download_weight(self._remote_models[index])
                return None
            QMessageBox.warning(self, tr("msg.no_model_title"), tr("msg.no_train_model"))
            return None
        outdir = self.outdir_edit.text().strip() or str(ROOT / "runs" / "train")
        try:
            imgsz = int(self.imgsz_combo.currentText())
        except ValueError:
            QMessageBox.warning(self, tr("msg.param_title"), tr("msg.imgsz_int"))
            return None

        name = time.strftime("train_%Y%m%d_%H%M%S")
        args = {
            "data": dataset,
            "epochs": self.epochs_spin.value(),
            "imgsz": imgsz,
            "batch": self.batch_spin.value(),
            "device": self.device_combo.currentData(),
            "workers": self.workers_spin.value(),
            "optimizer": self.optimizer_combo.currentText(),
            "lr0": self.lr0_spin.value(),
            "patience": self.patience_spin.value(),
            "project": outdir,
            "name": name,
            "exist_ok": False,
            "cache": self.cache_check.isChecked(),
            "amp": self.amp_check.isChecked(),
            "plots": self.plots_check.isChecked(),
            "verbose": True,
        }
        if self.resume_check.isChecked():
            args["resume"] = True
        return {"model": model_path, "args": args, "skip_final_val": self.skip_val_check.isChecked()}

    def _start_training(self):
        if self.worker is not None and self.worker.isRunning():
            return
        cfg = self._collect_args()
        if cfg is None:
            return
        save_setting("train_state", self._collect_train_state())

        self.history = {key: [] for key in self.history}
        self.loss_chart.clear()
        self.map_chart.clear()
        self.progress_bar.setValue(0)
        self.stat_epoch.set_value("—", )
        self.stat_map.set_value("—", tr("sub.map5095", value="—"))
        self.total_epochs = 0
        self.last_epoch_done = 0
        self._apply_state("running")
        self._append_log(tr("log.train_start", model=cfg["model"]), "INFO")
        self._append_log(tr("log.params", params=", ".join(f"{k}={v}" for k, v in cfg["args"].items())), "INFO")

        self.worker = TrainWorker(cfg, self)
        self.worker.sig_log.connect(self._append_log)
        self.worker.sig_progress.connect(self._on_progress)
        self.worker.sig_started.connect(self._on_started)
        self.worker.sig_epoch.connect(self._on_epoch)
        self.worker.sig_finished.connect(self._on_finished)
        self.worker.sig_failed.connect(self._on_failed)
        self.worker.start()
        self.statusBar().showMessage(tr("msg.training_started"))

    def _stop_training(self):
        if self.worker is None or not self.worker.isRunning():
            return
        self.worker.request_stop()
        self._append_log(tr("log.stop_requested"), "WARNING")
        self._append_log(
            tr("log.stop_pending_skip") if self.skip_val_check.isChecked() else tr("log.stop_pending"),
            "WARNING",
        )
        self.statusBar().showMessage(tr("msg.stopping"))
        self._apply_state("stopping")

    def _on_started(self, payload: dict):
        self.total_epochs = payload.get("epochs", 0)
        self.stat_epoch.set_value(f"1 / {self.total_epochs}" if self.total_epochs else "—",
                                  tr("sub.dataset_brief", nc=payload.get("nc", 0),
                                     images=payload.get("train_images", 0)))
        self._append_log(tr("log.device_epochs", device=payload.get("device"), epochs=self.total_epochs), "INFO")

    def _on_progress(self, current: int, total: int):
        percent = int(current / total * 100) if total else 0
        self.progress_bar.setValue(percent)
        self.stat_progress.set_value(f"{percent}%", tr("sub.batches", current=current, total=total))

    def _on_epoch(self, payload: dict):
        epoch, epochs = payload["epoch"], payload["epochs"]
        metrics, loss = payload["metrics"], payload["loss"]
        self.total_epochs = epochs or self.total_epochs

        map50 = metrics.get("mAP50(B)") or metrics.get("mAP50(M)") or metrics.get("top1_acc") or 0.0
        map5095 = metrics.get("mAP50-95(B)") or metrics.get("mAP50-95(M)") or metrics.get("top5_acc") or 0.0
        self.stat_epoch.set_value(f"{epoch} / {epochs}",
                                  tr("sub.epoch_time", value=f"{payload.get('epoch_time', 0):.1f}"))
        self.stat_map.set_value(f"{map50:.3f}", tr("sub.map5095", value=f"{map5095:.3f}"))

        # ultralytics 在训练结束后会用 best.pt 再做一次最终验证并重复触发回调，这里按 epoch 覆盖而不是追加
        values = {
            "box_loss": loss.get("box_loss", 0.0),
            "cls_loss": loss.get("cls_loss", 0.0),
            "dfl_loss": loss.get("dfl_loss", 0.0),
            "mAP50": map50,
            "mAP50-95": map5095,
        }
        replace_last = epoch == self.last_epoch_done and self.history["mAP50"]
        for key, value in values.items():
            if replace_last:
                self.history[key][-1] = value
            else:
                self.history[key].append(value)
        self.last_epoch_done = epoch

        self.loss_chart.set_data(self.history, epochs)
        self.map_chart.set_data(self.history, epochs)

        if not replace_last:
            self._append_log(
                tr("log.epoch_done", epoch=epoch, epochs=epochs,
                   box=f"{loss.get('box_loss', 0):.4f}", cls=f"{loss.get('cls_loss', 0):.4f}",
                   dfl=f"{loss.get('dfl_loss', 0):.4f}", map50=f"{map50:.4f}", map5095=f"{map5095:.4f}"),
                "INFO",
            )

    def _on_finished(self, payload: dict):
        self._apply_state("done")
        finished_all = bool(self.total_epochs) and self.last_epoch_done >= self.total_epochs
        if finished_all:
            self.progress_bar.setValue(100)
        self.last_save_dir = payload.get("save_dir", "")
        self._append_log(tr("msg.train_done") if finished_all else tr("msg.train_stopped_early"), "INFO")
        if payload.get("best"):
            self._append_log(tr("log.best_weight", path=payload["best"]), "INFO")
        message = tr("msg.train_done") if finished_all else tr("msg.verify_stopped")
        self.statusBar().showMessage(tr("msg.done_with_dir", message=message, path=self.last_save_dir), 15000)
        if self._close_when_finished:
            self._close_when_finished = False
            QTimer.singleShot(0, self.close)

    def _on_failed(self, message: str):
        self._apply_state("error")
        for line in message.splitlines():
            self._append_log(line, "ERROR")
        self.statusBar().showMessage(tr("msg.train_failed"), 15000)
        if self._close_when_finished:
            self._close_when_finished = False
            QTimer.singleShot(0, self.close)

    def _apply_state(self, state: str):
        self._state = state
        styles = {
            "idle": (tr("status.ready"), f"color:{MUTED}; background:#161d29;"),
            "running": (tr("status.training"), f"color:{CYAN}; background:#0e2b33;"),
            "stopping": (tr("status.stopping"), f"color:{WARN}; background:#2f2410;"),
            "done": (tr("status.done"), f"color:{OK}; background:#0f2b1b;"),
            "error": (tr("status.error"), f"color:{DANGER}; background:#2c1418;"),
        }
        text, style = styles.get(state, styles["idle"])
        self.status_pill.setText(text)
        self.status_pill.setStyleSheet(style)
        busy = state in ("running", "stopping")
        self.start_btn.setEnabled(not busy)
        self.stop_btn.setEnabled(state == "running")
        for widget in (self.dataset_edit, self.model_combo, self.outdir_edit, self.epochs_spin,
                       self.imgsz_combo, self.batch_spin, self.device_combo, self.workers_spin,
                       self.optimizer_combo, self.lr0_spin, self.patience_spin):
            widget.setEnabled(not busy)

    def _append_log(self, text: str, level: str = "INFO"):
        color = {"WARNING": WARN, "ERROR": DANGER}.get(level, "#c8d4e6")
        prefix = "" if level == "INFO" else f"[{level}] "
        self.console.appendHtml(
            f'<span style="color:{color}; white-space:pre-wrap;">{html.escape(prefix + text)}</span>'
        )
        if self.autoscroll_check.isChecked():
            bar = self.console.verticalScrollBar()
            bar.setValue(bar.maximum())

    def _refresh_gpu(self):
        info = query_gpu()
        if not info:
            self.gpu_chip.setText(tr("gpu.none"))
            self.stat_gpu.set_value("—", tr("gpu.cpu_mode"))
            return
        short_name = info["name"].replace("NVIDIA GeForce ", "")
        self.gpu_chip.setText(f"{short_name} · {info['total'] / 1024:.0f}GB")
        self.stat_gpu.set_value(
            f"{info['used'] / 1024:.1f} / {info['total'] / 1024:.1f} GB",
            tr("gpu.util", value=f"{info['util']:.0f}"),
        )

    # ---------------------------------------------------------------- 托盘 ----
    def _init_tray(self):
        self._tray = None
        self._tray_actions = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(svg_icon("logo", ACCENT, 64), self)
        tray.setToolTip("YOLO26 Suite")
        menu = QMenu()
        show_action = menu.addAction(tr("tray.show_window"))
        show_action.triggered.connect(self._restore_from_tray)
        menu.addSeparator()
        exit_action = menu.addAction(tr("tray.exit"))
        exit_action.triggered.connect(self._quit_from_tray)
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self._tray = tray
        self._tray_actions = (show_action, exit_action)
        on_language_change(self._retranslate_tray)

    def _retranslate_tray(self):
        if not self._tray_actions:
            return
        show_action, exit_action = self._tray_actions
        show_action.setText(tr("tray.show_window"))
        exit_action.setText(tr("tray.exit"))

    def _on_tray_activated(self, reason):
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self._restore_from_tray()

    def _restore_from_tray(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _quit_from_tray(self):
        # 先恢复窗口，让“训练中”确认框可见
        self._restore_from_tray()
        self.close()

    def changeEvent(self, event):
        if (event.type() == QEvent.WindowStateChange and self.isMinimized()
                and self._tray is not None):
            # 延迟到状态切换完成后再隐藏，避免被随后的显示流程覆盖
            QTimer.singleShot(0, self._hide_to_tray)
        super().changeEvent(event)

    def _hide_to_tray(self):
        if self.isHidden() or not self.isMinimized():
            return
        self.hide()
        key = "tray.minimized_train" if self._state == "running" else "tray.minimized_idle"
        self._tray.showMessage("YOLO26 Suite", tr(key), QSystemTrayIcon.Information, 4000)

    def closeEvent(self, event):
        save_setting("train_state", self._collect_train_state())
        if self.worker is not None and self.worker.isRunning():
            if self._state != "stopping":
                answer = QMessageBox.question(
                    self, tr("msg.exit_title"), tr("msg.exit_body"),
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    event.ignore()
                    return
                self.worker.request_stop()
                self._append_log(tr("log.stop_requested"), "WARNING")
                self._apply_state("stopping")
            # 收尾要等当前批次 + 最后一次验证，不能在 UI 线程里干等，训练线程结束后自动关窗
            self._close_when_finished = True
            self.statusBar().showMessage(tr("warn.closing_wait"), 8000)
            event.ignore()
            return
        if self._download_worker is not None and self._download_worker.isRunning():
            if not self._download_worker.wait(5000):
                self.statusBar().showMessage(tr("warn.closing_wait"), 8000)
                event.ignore()
                return
        if self._catalog_worker is not None and self._catalog_worker.isRunning():
            # 只是网络请求，来不及结束也不影响退出
            self._catalog_worker.wait(3000)
        if self.verify_window is not None:
            self.verify_window.close()
        if self._tray is not None:
            self._tray.hide()
        event.accept()


# ------------------------------------------------------ 模型验证：预览区 ----
class PreviewLabel(QLabel):
    """等比缩放的检测画面显示区。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Preview")
        self.setAlignment(Qt.AlignCenter)
        self._image = None
        self.setText(tr("ph.preview"))
        self.setMinimumSize(520, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        on_language_change(self._retranslate)

    def _retranslate(self):
        if self._image is None:
            self.setText(tr("ph.preview"))

    def set_image(self, image: QImage):
        self._image = image
        self._rescale()

    def clear_image(self):
        self._image = None
        self.setPixmap(QPixmap())
        self.setText(tr("ph.preview"))

    def _rescale(self):
        if self._image is None or self.width() <= 4 or self.height() <= 4:
            return
        self.setPixmap(
            QPixmap.fromImage(self._image).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


# ------------------------------------------------------ 模型验证：推理线程 ----
class InferenceWorker(QThread):
    """加载模型并对图片 / 视频 / RTSP / USB 摄像头做实时推理。"""

    sig_frame = pyqtSignal(QImage)
    sig_stats = pyqtSignal(dict)
    sig_detections = pyqtSignal(list)
    sig_log = pyqtSignal(str, str)
    sig_finished = pyqtSignal(dict)
    sig_failed = pyqtSignal(str)

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self._run = True
        self._fps = 0.0
        self._t_prev = time.time()

    def stop(self):
        self._run = False

    def _open_capture(self, cv2, kind: str, source):
        if kind == "camera":
            index = int(source)
            cap = None
            if os.name == "nt":
                cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = None
            if cap is None:
                cap = cv2.VideoCapture(index)
            self._apply_capture(cap, cv2)
            return cap
        cap = cv2.VideoCapture(str(source))
        if kind == "stream":
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        return cap

    def _apply_capture(self, cap, cv2):
        """按界面设置调整摄像头采集分辨率与帧率，并回报驱动实际生效值。"""
        capture = self.cfg.get("capture") or {}
        resolution = capture.get("resolution")
        fps = capture.get("fps") or 0
        if resolution:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
        if not cap.isOpened():
            return
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        self.sig_log.emit(tr("log.capture_info", width=width, height=height, fps=f"{actual_fps:.0f}"), "INFO")

    def _predict(self, model, frame):
        start = time.time()
        results = model.predict(
            frame,
            conf=self.cfg["conf"],
            iou=self.cfg["iou"],
            imgsz=self.cfg["imgsz"],
            device=self.cfg["device"],
            verbose=False,
        )
        result = results[0]
        annotated = result.plot()
        elapsed = time.time() - start

        rgb = np.ascontiguousarray(annotated[:, :, ::-1])
        height, width = rgb.shape[:2]
        self.sig_frame.emit(QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy())

        detections = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            names = result.names
            for xyxy, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
                detections.append({
                    "name": names[int(cls)],
                    "conf": float(conf),
                    "xyxy": [round(float(v), 1) for v in xyxy],
                })
            detections.sort(key=lambda item: item["conf"], reverse=True)
        self.sig_detections.emit(detections)

        now = time.time()
        instant = 1.0 / max(now - self._t_prev, 1e-6)
        self._fps = instant if self._fps == 0 else self._fps * 0.85 + instant * 0.15
        self._t_prev = now
        self.sig_stats.emit({
            "fps": self._fps,
            "count": len(detections),
            "size": (width, height),
            "infer_ms": elapsed * 1000,
        })

    def run(self):
        import cv2

        cap = None
        try:
            from ultralytics import YOLO

            self.sig_log.emit(tr("log.load_model", path=self.cfg["model"]), "INFO")
            model = YOLO(self.cfg["model"])
            kind = self.cfg["kind"]
            source = self.cfg["source"]
            self._t_prev = time.time()

            if kind == "image":
                frame = cv2.imread(str(source))
                if frame is None:
                    raise RuntimeError(tr("err.read_image", source=source))
                self._predict(model, frame)
                self.sig_finished.emit({"reason": "image"})
                return

            cap = self._open_capture(cv2, kind, source)
            if not cap.isOpened():
                raise RuntimeError(tr("err.open_source", source=source))

            reason = None
            while self._run:
                ok, frame = cap.read()
                if not ok or frame is None:
                    if kind == "video":
                        reason = "end"
                        break
                    self.sig_log.emit(tr("log.reframe_retry"), "WARNING")
                    cap.release()
                    time.sleep(2)
                    if not self._run:
                        break
                    cap = self._open_capture(cv2, kind, source)
                    continue
                self._predict(model, frame)
            cap.release()
            self.sig_finished.emit({"reason": reason or "stopped"})
        except Exception:
            if cap is not None:
                cap.release()
            self.sig_failed.emit(traceback.format_exc())


# -------------------------------------------------------- 模型验证窗口 ----
class VerificationWindow(QMainWindow):
    """对训练好的权重做图片 / 视频 / RTSP / USB 摄像头验证。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        bind(self, "verify.window_title", "window_title")
        self.setWindowIcon(svg_icon("target", ACCENT, 64))
        self.resize(1260, 840)
        self.setMinimumSize(1060, 720)

        self.worker = None
        self._last_image = None
        self._latest_stats = {}
        self._latest_dets = []
        self._det_signature = None
        self._running = False
        self.snapshot_dir = ROOT / "runs" / "verify"

        self._build_ui()
        self._apply_state(False)
        on_language_change(self._retranslate)

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._refresh_panels)
        self.ui_timer.start(250)

    # -------------------------------------------------------- 界面构建 ----
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 6)
        outer.setSpacing(12)
        outer.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._build_settings())
        body.addWidget(self._build_preview(), 1)
        outer.addLayout(body, 1)
        self.statusBar().showMessage(tr("status.ready"))

    def _build_header(self):
        header = QWidget()
        layout = QHBoxLayout(header)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(12)

        logo = QLabel()
        logo.setPixmap(svg_icon("target", CYAN, 32).pixmap(32, 32))
        logo.setFixedSize(32, 32)
        layout.addWidget(logo)

        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel()
        title.setObjectName("Title")
        bind(title, "verify.heading")
        subtitle = QLabel()
        subtitle.setObjectName("SubTitle")
        bind(subtitle, "verify.subtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        layout.addLayout(titles)
        layout.addStretch(1)

        layout.addWidget(LanguageSelector())

        self.state_chip = QLabel(tr("status.idle"))
        self.state_chip.setObjectName("Pill")
        self.state_chip.setStyleSheet(f"color:{MUTED}; background:#161d29;")
        layout.addWidget(self.state_chip)
        return header

    def _build_settings(self):
        panel = QWidget()
        panel.setObjectName("LeftPanel")
        panel.setFixedWidth(382)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # 模型
        card, body = make_card("card.weights", "layers")
        self.model_edit = QLineEdit()
        bind(self.model_edit, "ph.weights", "placeholder")
        browse_model = QPushButton()
        browse_model.setObjectName("IconOnly")
        browse_model.setIcon(svg_icon("file", MUTED, 17))
        browse_model.setFixedSize(32, 32)
        browse_model.clicked.connect(self._pick_model)
        body.addWidget(field_row("field.weights", self.model_edit, browse_model))
        layout.addWidget(card)

        # 输入源
        card, body = make_card("card.source", "camera")
        self.kind_combo = QComboBox()
        self._kind_keys = ["kind.camera", "kind.video", "kind.image", "kind.stream"]
        for key, code in zip(self._kind_keys, ("camera", "video", "image", "stream")):
            self.kind_combo.addItem(tr(key), code)
        self.kind_combo.currentIndexChanged.connect(self._on_kind_changed)

        self.source_edit = QLineEdit("0")
        self.source_edit.setPlaceholderText(tr("ph.camera_index"))
        self.browse_source = QPushButton()
        self.browse_source.setObjectName("IconOnly")
        self.browse_source.setIcon(svg_icon("folder", MUTED, 17))
        self.browse_source.setFixedSize(32, 32)
        bind(self.browse_source, "tip.pick_file", "tooltip")
        self.browse_source.clicked.connect(self._pick_source)

        body.addWidget(field_row("field.kind", self.kind_combo))
        body.addWidget(field_row("field.source", self.source_edit, self.browse_source))

        # 摄像头采集参数（仅 USB 摄像头生效）
        self.res_combo = QComboBox()
        self.res_combo.addItem(tr("capture.default"), None)
        for width, height in ((640, 480), (800, 600), (1280, 720), (1280, 960),
                              (1920, 1080), (2560, 1440), (3840, 2160)):
            self.res_combo.addItem(f"{width} × {height}", (width, height))

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(0, 120)
        self.fps_spin.setValue(0)
        self.fps_spin.setSpecialValueText(tr("capture.default"))
        self.fps_spin.setSuffix(" fps")
        bind(self.fps_spin, "tip.fps", "tooltip")

        body.addWidget(field_row("field.resolution", self.res_combo))
        body.addWidget(field_row("field.capture_fps", self.fps_spin))
        layout.addWidget(card)

        # 参数
        card, body = make_card("card.infer_params", "target")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(9)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setValue(0.25)

        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.01, 0.99)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setDecimals(2)
        self.iou_spin.setValue(0.45)

        self.imgsz_combo = QComboBox()
        self.imgsz_combo.setEditable(True)
        for size in (320, 416, 512, 640, 768, 960, 1280):
            self.imgsz_combo.addItem(str(size))
        self.imgsz_combo.setCurrentText("640")

        self.device_combo = QComboBox()
        for idx in range(max(query_gpu_count(), 1)):
            self.device_combo.addItem(f"GPU {idx}", str(idx))
        self.device_combo.addItem("CPU", "cpu")

        for idx, (label, widget) in enumerate([("field.conf", self.conf_spin), ("field.iou", self.iou_spin),
                                              ("field.imgsz", self.imgsz_combo), ("field.device", self.device_combo)]):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(4)
            caption = QLabel()
            caption.setObjectName("Muted")
            bind(caption, label)
            cell_layout.addWidget(caption)
            cell_layout.addWidget(widget)
            grid.addWidget(cell, idx // 2, idx % 2)
        body.addLayout(grid)
        layout.addWidget(card)

        # 操作
        card, body = make_card("card.actions", "play")
        self.start_btn = QPushButton()
        bind(self.start_btn, "btn.start_verify", prefix="  ")
        self.start_btn.setObjectName("Primary")
        self.start_btn.setIcon(svg_icon("play", "#ffffff", 16))
        self.start_btn.setMinimumHeight(38)
        self.start_btn.clicked.connect(self._start)

        self.stop_btn = QPushButton()
        bind(self.stop_btn, "btn.stop", prefix="  ")
        self.stop_btn.setObjectName("Danger")
        self.stop_btn.setIcon(svg_icon("stop", "#ffffff", 15))
        self.stop_btn.setMinimumHeight(38)
        self.stop_btn.clicked.connect(self._stop)

        row = QHBoxLayout()
        row.setSpacing(9)
        row.addWidget(self.start_btn, 1)
        row.addWidget(self.stop_btn, 1)
        body.addLayout(row)

        self.snap_btn = QPushButton()
        bind(self.snap_btn, "btn.snapshot", prefix="  ")
        self.snap_btn.setObjectName("Ghost")
        self.snap_btn.setIcon(svg_icon("snapshot", MUTED, 15))
        self.snap_btn.setMinimumHeight(34)
        self.snap_btn.clicked.connect(self._snapshot)
        body.addWidget(self.snap_btn)
        layout.addWidget(card)

        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(382 + 12)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return scroll

    def _build_preview(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        stats = QHBoxLayout()
        stats.setSpacing(12)
        self.stat_fps = StatCard("stat.fps", "chart")
        self.stat_count = StatCard("stat.count", "target")
        self.stat_size = StatCard("stat.size", "image")
        self.stat_infer = StatCard("stat.infer", "chip")
        for card in (self.stat_fps, self.stat_count, self.stat_size, self.stat_infer):
            stats.addWidget(card, 1)
        layout.addLayout(stats)

        card, body = make_card("card.preview", "camera")
        self.preview = PreviewLabel()
        body.addWidget(self.preview, 1)
        layout.addWidget(card, 5)

        card, body = make_card("card.detections", "terminal")
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([tr("col.class"), tr("col.conf"), tr("col.bbox")])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setMinimumHeight(150)
        body.addWidget(self.table, 1)
        layout.addWidget(card, 2)
        return panel

    # -------------------------------------------------------- 交互逻辑 ----
    def _retranslate(self):
        """语言切换后刷新非绑定文字：下拉项、表头、状态标签。"""
        for idx, key in enumerate(self._kind_keys):
            self.kind_combo.setItemText(idx, tr(key))
        self.res_combo.setItemText(0, tr("capture.default"))
        self.fps_spin.setSpecialValueText(tr("capture.default"))
        self.table.setHorizontalHeaderLabels([tr("col.class"), tr("col.conf"), tr("col.bbox")])
        self._refresh_panels()
        self._apply_state(self._running)
        if is_translation_of(self.statusBar().currentMessage(), "status.ready"):
            self.statusBar().showMessage(tr("status.ready"))

    def set_model(self, path: str):
        if path:
            self.model_edit.setText(path)
            self.model_edit.setToolTip(path)

    def _on_kind_changed(self):
        kind = self.kind_combo.currentData()
        if kind == "camera":
            self.source_edit.setPlaceholderText(tr("ph.camera_index"))
            if not self.source_edit.text().strip().isdigit():
                self.source_edit.setText("0")
            self.browse_source.setEnabled(False)
        elif kind == "stream":
            self.source_edit.setPlaceholderText("rtsp://user:pwd@ip:554/Streaming/Channels/101")
            self.browse_source.setEnabled(False)
        else:
            self.source_edit.setPlaceholderText(tr("ph.video") if kind == "video" else tr("ph.image"))
            self.browse_source.setEnabled(True)
        is_camera = kind == "camera"
        self.res_combo.setEnabled(is_camera)
        self.fps_spin.setEnabled(is_camera)

    def _pick_model(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("dlg.model"), str(ROOT / "weights"), tr("flt.pt"))
        if path:
            self.model_edit.setText(path)

    def _pick_source(self):
        kind = self.kind_combo.currentData()
        if kind == "video":
            path, _ = QFileDialog.getOpenFileName(
                self, tr("dlg.video"), str(ROOT), tr("flt.video"))
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, tr("dlg.image"), str(ROOT), tr("flt.image"))
        if path:
            self.source_edit.setText(path)

    def _collect_cfg(self):
        model = self.model_edit.text().strip()
        if not model or not Path(model).is_file():
            QMessageBox.warning(self, tr("msg.no_model_title"), tr("msg.no_model_body"))
            return None
        kind = self.kind_combo.currentData()
        raw = self.source_edit.text().strip()
        if kind == "camera":
            if not raw.isdigit():
                QMessageBox.warning(self, tr("msg.param_title"), tr("msg.camera_index"))
                return None
            source = int(raw)
        elif kind == "stream":
            if not raw.lower().startswith(("rtsp://", "rtmp://", "http://", "https://")):
                QMessageBox.warning(self, tr("msg.param_title"), tr("msg.stream_url"))
                return None
            source = raw
        else:
            if not Path(raw).is_file():
                QMessageBox.warning(self, tr("msg.file_missing_title"), tr("msg.file_missing_body", path=raw))
                return None
            source = raw
        try:
            imgsz = int(self.imgsz_combo.currentText())
        except ValueError:
            QMessageBox.warning(self, tr("msg.param_title"), tr("msg.imgsz_int"))
            return None
        return {
            "model": model,
            "kind": kind,
            "source": source,
            "conf": self.conf_spin.value(),
            "iou": self.iou_spin.value(),
            "imgsz": imgsz,
            "device": self.device_combo.currentData(),
            "capture": {
                "resolution": self.res_combo.currentData() if kind == "camera" else None,
                "fps": self.fps_spin.value() if kind == "camera" else 0,
            },
        }

    def _start(self):
        if self.worker is not None and self.worker.isRunning():
            return
        cfg = self._collect_cfg()
        if cfg is None:
            return

        self.preview.clear_image()
        self.table.setRowCount(0)
        self._latest_dets = []
        self._latest_stats = {}
        self._det_signature = None
        for card, value, sub in ((self.stat_fps, "—", tr("sub.waiting")), (self.stat_count, "—", ""),
                                 (self.stat_size, "—", ""), (self.stat_infer, "—", "")):
            card.set_value(value, sub)

        self.worker = InferenceWorker(cfg, self)
        self.worker.sig_frame.connect(self._on_frame)
        self.worker.sig_stats.connect(self._on_stats)
        self.worker.sig_detections.connect(self._on_detections)
        self.worker.sig_log.connect(self._append_log)
        self.worker.sig_finished.connect(self._on_finished)
        self.worker.sig_failed.connect(self._on_failed)
        self.worker.start()
        self._apply_state(True)
        self.statusBar().showMessage(tr("msg.verifying", source=cfg["source"]))

    def _stop(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.statusBar().showMessage(tr("msg.stopping"))

    def _on_frame(self, image: QImage):
        self._last_image = image
        self.preview.set_image(image)

    def _on_stats(self, stats: dict):
        self._latest_stats = stats

    def _on_detections(self, detections: list):
        self._latest_dets = detections

    def _on_finished(self, payload: dict):
        self._apply_state(False)
        reason = payload.get("reason")
        text = {"end": tr("msg.video_done"), "image": tr("msg.image_done"),
                "stopped": tr("msg.verify_stopped")}.get(reason, tr("msg.verify_end"))
        self._append_log(text, "INFO")
        self.statusBar().showMessage(text, 10000)

    def _on_failed(self, message: str):
        self._apply_state(False)
        lines = [line for line in message.splitlines() if line.strip()]
        short = lines[-1] if lines else tr("msg.unknown_error")
        self.statusBar().showMessage(tr("msg.verify_failed", error=short), 20000)
        QMessageBox.critical(self, tr("msg.verify_failed_title"), "\n".join(lines[-8:]))

    def _apply_state(self, running: bool):
        self._running = running
        self.state_chip.setText(tr("status.verifying") if running else tr("status.idle"))
        self.state_chip.setStyleSheet(
            f"color:{CYAN}; background:#0e2b33;" if running else f"color:{MUTED}; background:#161d29;"
        )
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for widget in (self.model_edit, self.kind_combo, self.source_edit, self.browse_source,
                       self.conf_spin, self.iou_spin, self.imgsz_combo, self.device_combo,
                       self.res_combo, self.fps_spin):
            widget.setEnabled(not running)
        if not running:
            self._on_kind_changed()

    def _refresh_panels(self):
        stats = self._latest_stats
        if stats:
            self.stat_fps.set_value(f"{stats['fps']:.1f}", tr("sub.fps"))
            self.stat_count.set_value(str(stats["count"]), tr("sub.count"))
            width, height = stats["size"]
            self.stat_size.set_value(f"{width}×{height}", tr("sub.pixels"))
            self.stat_infer.set_value(f"{stats['infer_ms']:.1f} ms", tr("sub.infer_ms"))

        detections = self._latest_dets
        signature = tuple((d["name"], round(d["conf"], 3), tuple(d["xyxy"])) for d in detections[:20])
        if signature == self._det_signature:
            return
        self._det_signature = signature
        self.table.setRowCount(len(detections))
        for row, det in enumerate(detections):
            self.table.setItem(row, 0, QTableWidgetItem(det["name"]))
            conf_item = QTableWidgetItem(f"{det['conf']:.3f}")
            conf_item.setForeground(QColor(OK if det["conf"] >= 0.5 else WARN))
            self.table.setItem(row, 1, conf_item)
            self.table.setItem(row, 2, QTableWidgetItem(
                ", ".join(f"{v:.0f}" for v in det["xyxy"])))

    def _snapshot(self):
        if self._last_image is None:
            self.statusBar().showMessage(tr("msg.no_frame"), 5000)
            return
        import cv2

        image = self._last_image.convertToFormat(QImage.Format_RGB888)
        width, height = image.width(), image.height()
        buffer = image.constBits()
        buffer.setsize(image.sizeInBytes())
        array = np.frombuffer(buffer, np.uint8).reshape(height, image.bytesPerLine())[:, : width * 3]
        frame = array.reshape(height, width, 3)[:, :, ::-1].copy()

        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self.snapshot_dir / f"verify_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(str(path), frame)
        self._append_log(tr("msg.snapshot_saved", path=path), "INFO")
        self.statusBar().showMessage(tr("msg.snapshot_saved", path=path), 8000)

    def _append_log(self, text: str, level: str = "INFO"):
        self.statusBar().showMessage(text, 8000)

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)
        event.accept()


def main():
    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    load_language()
    app.setStyleSheet(QSS)
    app.setApplicationName("YOLO26 Suite")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()