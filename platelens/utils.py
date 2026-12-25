# ============================================
# PlateLens 车牌识别系统 - 通用工具：图像读写、推理结果结构、评估指标与 CRNN 识别网络
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-11-05
# @File   : platelens/utils.py
# ============================================

"""通用工具：图像读写、推理结果结构、评估指标与 CRNN 识别网络。"""

from __future__ import annotations

import base64
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Generator, Iterable, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

from . import config

# ────────────────────────────── 图像读写 ──────────────────────────────
# Windows 下 OpenCV 的 imread/imwrite 无法处理含中文的路径（本项目目录就带中文），
# 因此统一走 ``np.fromfile`` + ``cv2.imdecode`` / ``cv2.imencode`` + ``tofile``。


def imread(path: str | os.PathLike[str], flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """读取图片，失败返回 None。支持中文路径。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite(path: str | os.PathLike[str], image: np.ndarray,
            params: Optional[list[int]] = None) -> bool:
    """写出图片，失败返回 False。支持中文路径。"""
    ext = os.path.splitext(str(path))[1] or ".jpg"
    ok, buf = cv2.imencode(ext, image, params or [])
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True


def decode_image(data: bytes, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """把上传的二进制数据解码成 BGR 图片。"""
    if not data:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    """编码成 JPEG 字节流。"""
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG 编码失败")
    return buf.tobytes()


def to_data_url(image: np.ndarray, quality: int = 90) -> str:
    """编码成 data:image/jpeg;base64,... 形式，便于直接塞进前端 <img>。"""
    b64 = base64.b64encode(encode_jpeg(image, quality)).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def resize_to_width(image: np.ndarray, max_width: int) -> np.ndarray:
    """等比缩放到指定最大宽度；小图不放大。"""
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / w
    return cv2.resize(image, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


# ────────────────────────────── 结果结构 ──────────────────────────────


@dataclass
class PlateResult:
    """单块车牌的检测 + 识别结果。

    ``chars`` 保留 CRNN/CTC 解码出的每个字符及其概率，
    ``crop`` 保存车牌区域的 BGR 裁剪图（仅内存传递，不参与 JSON 序列化），
    两者用于前端做「检测 -> 矫正 -> 逐字符识别」的流水线可视化。
    """

    bbox: list[float]                 # [x1, y1, x2, y2]
    text: str = ""                    # 识别出的车牌号
    det_conf: float = 0.0             # 检测置信度
    rec_conf: float = 0.0             # 识别置信度（字符概率均值）
    chars: list[tuple[str, float]] = field(default_factory=list)
    crop: Optional[Any] = field(default=None, repr=False, compare=False)
    plate_type: str = "other"          # fuel / new_energy / large / other
    valid: bool = True                 # 是否符合车牌编码结构（省份 + 字母 + 序号）

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(float(v), 2) for v in self.bbox],
            "text": self.text,
            "det_conf": round(self.det_conf, 4),
            "rec_conf": round(self.rec_conf, 4),
            "chars": [{"ch": ch, "conf": round(float(conf), 4)} for ch, conf in self.chars],
            "plate_type": self.plate_type,
            "valid": self.valid,
        }

    @property
    def ok(self) -> bool:
        """是否识别出了非空车牌。"""
        return bool(self.text)


PLATE_TYPE_LABELS = {
    "fuel": "燃油",
    "new_energy": "新能源",
    "large": "大型车",
    "other": "其他",
}


def classify_plate_type(crop: Optional[np.ndarray], text: str = "") -> str:
    """按车牌底色判断车辆类型，返回 fuel / new_energy / large / other。

    只看饱和度足够高的像素的色相分布：蓝牌色相约 95–140，绿牌约 35–85，
    黄牌约 10–34（OpenCV 的 H 是 0–179）。白字、反光和边框饱和度低，
    会被掩码滤掉。8 位车牌号在国内一定是新能源，作为兜底先验。
    """
    if crop is None or crop.size == 0:
        return "other"

    # 国内 8 位车牌号一定是新能源（含大型新能源车的黄绿双拼牌），先验优先
    if len(text) >= 8:
        return "new_energy"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    mask = (sat > 100) & (val > 60)
    if int(mask.sum()) < 20:            # 几乎全是白/黑，信息量不足
        return "other"

    h = hue[mask]
    green = float(np.mean((h >= 35) & (h <= 85)))
    blue = float(np.mean((h >= 95) & (h <= 140)))
    yellow = float(np.mean((h >= 10) & (h <= 34)))

    if green > 0.45:
        return "new_energy"
    if blue > 0.18:
        return "fuel"
    if green > 0.20:
        return "new_energy"
    if yellow > 0.20:
        return "large"
    return "other"


# ────────────────────────────── 评估指标 ──────────────────────────────

Box = Sequence[float]  # x1, y1, x2, y2


def iou(box_a: Box, box_b: Box) -> float:
    """两个轴对齐矩形框的交并比。"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def levenshtein(a: str, b: str) -> int:
    """编辑距离，用于计算字符级准确率。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        cur = [i]
        for j, char_b in enumerate(b, 1):
            cur.append(min(
                prev[j] + 1,          # 删除
                cur[j - 1] + 1,       # 插入
                prev[j - 1] + (char_a != char_b),  # 替换
            ))
        prev = cur
    return prev[-1]


def best_match(plates: Iterable[dict], gt_box: Box) -> tuple[Optional[dict], float]:
    """在多块检测结果中找出与真值框 IoU 最大的那块。"""
    best, best_iou = None, 0.0
    for plate in plates:
        score = iou(plate["bbox"], gt_box)
        if score > best_iou:
            best, best_iou = plate, score
    return best, best_iou


# ────────────────────────────── CRNN 识别网络 ──────────────────────────────
# 结构：卷积层提取图像特征 -> 高度压成 1、宽度保留为时间步 -> 两层双向 LSTM
# 建模字符序列 -> 全连接输出每个时间步的类别分布 -> CTC 损失。


class CRNN(nn.Module):
    """Convolutional Recurrent Neural Network。"""

    def __init__(self, num_classes: int, hidden_size: int = 256, cnn_out: int = 512):
        super().__init__()
        self.cnn = nn.Sequential(
            self._block(1, 64),
            nn.MaxPool2d(2, 2),                 # 48x160 -> 24x80
            self._block(64, 128),
            nn.MaxPool2d(2, 2),                 # -> 12x40
            self._block(128, 256),
            self._block(256, 256),
            nn.MaxPool2d((2, 1)),               # 高度减半，宽度不变
            self._block(256, cnn_out),
            nn.MaxPool2d((2, 1)),
        )
        # 把特征图高度压成 1，宽度即时间步
        self.pool = nn.AdaptiveAvgPool2d((1, None))
        self.rnn = nn.LSTM(
            cnn_out, hidden_size,
            num_layers=2, bidirectional=True, batch_first=True,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    @staticmethod
    def _block(cin: int, cout: int) -> nn.Sequential:
        """卷积 + BN + ReLU 的基础块。"""
        return nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 B x 1 x 48 x 160，输出 log 概率 T x B x num_classes。"""
        feat = self.pool(self.cnn(x))           # B x C x 1 x T
        feat = feat.squeeze(2).transpose(1, 2)  # B x T x C
        out, _ = self.rnn(feat)
        logits = self.fc(out)                   # B x T x num_classes
        return logits.transpose(0, 1).log_softmax(2)


def count_parameters(model: nn.Module) -> int:
    """统计可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ────────────────────────────── 结果可视化 ──────────────────────────────
# OpenCV 的 putText 不支持中文，这里借助 Pillow + 系统字体绘制。

# Windows / Linux 常见中文字体，按优先级尝试
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyhbd.ttc",     # 微软雅黑 Bold
    r"C:\Windows\Fonts\msyh.ttc",       # 微软雅黑
    r"C:\Windows\Fonts\simhei.ttf",     # 黑体
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]

COLOR_OK = (34, 197, 94)      # 成功：绿色
COLOR_FAIL = (239, 68, 68)    # 未识别出文字：红色
TEXT_COLOR = (255, 255, 255)


@lru_cache(maxsize=16)
def _load_font(size: int):
    """按字号加载中文字体，带缓存避免重复打开文件。"""
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_plates(
    image: np.ndarray,
    plates: Sequence[PlateResult],
    show_conf: bool = True,
) -> np.ndarray:
    """在 BGR 原图上绘制检测框与车牌号，返回新的 BGR 图片。

    show_conf=False 时只画车牌号，标签更短，适合截图分享或大图批量浏览。
    """
    if not plates:
        return image

    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    # 字号随图片尺寸自适应，保证小图不糊、大图不细
    scale = max(pil_img.size) / 1000
    font_size = int(max(16, min(42, 24 * max(scale, 0.75))))
    font = _load_font(font_size)
    line_width = max(2, int(2 * max(scale, 1)))

    for plate in plates:
        x1, y1, x2, y2 = plate.bbox
        color = COLOR_OK if plate.ok else COLOR_FAIL

        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        label = plate.text or "未识别"
        if plate.ok and show_conf:
            label = f"{label} {plate.rec_conf * 100:.0f}%"
        try:
            text_width = draw.textlength(label, font=font)
        except Exception:  # 兼容极老版本的 Pillow
            text_width = len(label) * font_size * 0.6
        text_height = font_size + 10

        # 标签默认画在框上方；贴到图片顶部时改画在框内
        top = y1 - text_height
        if top < 0:
            top = y1
        left = max(0, min(x1, pil_img.width - text_width - 14))

        draw.rectangle(
            [left, top, left + text_width + 14, top + text_height],
            fill=color,
        )
        draw.text((left + 7, top + 3), label, font=font, fill=TEXT_COLOR)

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


# ────────────────────────────── 视频关键帧 ──────────────────────────────
# 视频只做「关键帧识别」：按固定间隔取帧，逐帧检测车牌，再按车牌号去重汇总。
# OpenCV 在 Windows 下打不开中文路径的视频，因此非 ASCII 路径会先复制到临时目录。


@contextmanager
def open_capture(path: str):
    """打开视频文件；非 ASCII 路径先复制到系统临时目录，退出时清理。"""
    temp_path: Optional[str] = None
    source = str(path)

    if not source.isascii():
        suffix = os.path.splitext(source)[1] or ".mp4"
        fd, temp_path = tempfile.mkstemp(prefix="platelens_", suffix=suffix)
        os.close(fd)
        shutil.copyfile(source, temp_path)
        source = temp_path

    capture = cv2.VideoCapture(source)
    try:
        yield capture
    finally:
        capture.release()
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def probe_video(path: str) -> dict:
    """读取视频基本信息：分辨率、帧率、总帧数、时长。"""
    with open_capture(path) as cap:
        if not cap.isOpened():
            raise ValueError("无法打开视频文件，请确认格式受支持")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    return {
        "fps": round(fps, 2),
        "total_frames": total,
        "duration": round(total / fps, 2) if total else 0.0,
        "width": width,
        "height": height,
    }


def iter_keyframes(
    path: str,
    step: int = 0,
    max_frames: int = config.VIDEO_MAX_FRAMES,
) -> Generator[tuple[int, float, np.ndarray], None, None]:
    """按间隔抽取关键帧。

    参数
    ----
    step: 每隔多少帧取一帧；<=0 时根据总帧数自动计算，保证不超过 max_frames
    max_frames: 最多返回的帧数，防止超长视频拖垮请求

    产出
    ----
    (帧序号, 时间戳秒, BGR 图像)
    """
    with open_capture(path) as cap:
        if not cap.isOpened():
            raise ValueError("无法打开视频文件")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if step <= 0:
            step = max(1, total // max(max_frames, 1)) if total else 15
        step = max(1, int(step))

        index = 0
        yielded = 0
        while yielded < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                break
            yield index, round(index / fps, 2), frame
            yielded += 1
            index += step
