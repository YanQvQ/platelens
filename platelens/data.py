# ============================================
# PlateLens 车牌识别系统 - 数据层：YOLO 标注读取、字符表与 CTC 解码、识别数据集
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-11-05
# @File   : platelens/data.py
# ============================================

"""数据层：YOLO 标注读取、字符表与 CTC 解码、识别数据集。

检测标注采用标准 YOLO 目录结构：``images/`` 下的每张图片对应 ``labels/``
下同名 ``.txt``，每行::

    class cx cy w h [车牌号]

前 5 列是类别与归一化框，第 6 列可选，用于识别训练的文本标签。
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Iterable, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import REC_IMG_H, REC_IMG_W
from .utils import imread

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 全国车牌字符集（31 省简称 + 24 字母 + 10 数字）。
# 字符表固定为全集，避免某个省份样本缺失时该字符被裁掉、模型永远无法输出。
PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
]
ALPHABETS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
]
DIGITS = list("0123456789")
PLATE_CHARS = PROVINCES + ALPHABETS + DIGITS


@dataclass
class PlateAnnotation:
    """一张图片中某个车牌框的标注（像素坐标）。"""

    path: str
    bbox: tuple[int, int, int, int]      # x1, y1, x2, y2
    text: str = ""                       # 车牌号，例如 皖A12345

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


def load_yolo_annotations(image_dir: str, label_dir: str) -> list[PlateAnnotation]:
    """读取 YOLO 目录下的图片与同名标签，返回像素坐标的标注列表。

    标签每行 ``class cx cy w h [text]``；第 6 列存在时作为车牌号。
    缺少标签文件或框非法的图片会被跳过。
    """
    results: list[PlateAnnotation] = []
    if not os.path.isdir(image_dir):
        return results

    for name in sorted(os.listdir(image_dir)):
        if not name.lower().endswith(IMAGE_EXTS):
            continue
        image_path = os.path.join(image_dir, name)
        label_path = os.path.join(label_dir, os.path.splitext(name)[0] + ".txt")
        if not os.path.isfile(label_path):
            continue
        image = imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        height, width = image.shape[:2]

        with open(label_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split(maxsplit=5)
                if len(parts) < 5:
                    continue
                try:
                    cx, cy, bw, bh = (float(v) for v in parts[1:5])
                except ValueError:
                    continue

                x1 = max(0, int(round((cx - bw / 2) * width)))
                y1 = max(0, int(round((cy - bh / 2) * height)))
                x2 = min(width, int(round((cx + bw / 2) * width)))
                y2 = min(height, int(round((cy + bh / 2) * height)))
                if x2 <= x1 or y2 <= y1:
                    continue

                text = parts[5].strip() if len(parts) >= 6 else ""
                results.append(
                    PlateAnnotation(path=image_path, bbox=(x1, y1, x2, y2), text=text)
                )
    return results


# ────────────────────────────── 字符表与 CTC 解码 ──────────────────────────────
# 识别模型输出的是「时间步 × 类别」的概率矩阵，需要按 CTC 规则把重复字符合并、
# 去掉空白符（blank）后才能得到车牌字符串。字符表在数据预处理阶段写入
# ``data/rec/charset.json``，类别 0 固定为 CTC 的 blank。


class Charset:
    """车牌字符表，负责「字符 <-> 索引」的双向映射与 CTC 贪心解码。"""

    def __init__(self, chars: list[str]):
        self.chars: list[str] = list(chars)
        self.blank = 0  # CTC blank 固定为 0
        self.char2idx: dict[str, int] = {c: i + 1 for i, c in enumerate(self.chars)}
        self.idx2char: dict[int, str] = {i + 1: c for i, c in enumerate(self.chars)}

    @classmethod
    def load(cls, path: str) -> "Charset":
        """从 charset.json 读取字符表。"""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["chars"])

    @property
    def num_classes(self) -> int:
        """模型输出类别数 = 字符数 + 1（blank）。"""
        return len(self.chars) + 1

    def encode(self, text: str) -> list[int]:
        """字符串 -> 索引序列；未知字符会被跳过。"""
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def decode(self, indices: Iterable[int]) -> str:
        """CTC 贪心解码：先合并连续重复，再删除 blank。"""
        out: list[str] = []
        prev: Optional[int] = None
        for raw in indices:
            idx = int(raw)
            if idx != self.blank and idx != prev:
                out.append(self.idx2char.get(idx, ""))
            prev = idx
        return "".join(out)


# ────────────────────────────── 识别数据集 ──────────────────────────────


class PlateRecDataset(Dataset):
    """车牌字符识别数据集。

    参数
    ----
    img_dir: 图片目录
    label_file: tsv 标签文件
    charset: 字符表
    train: 是否启用数据增强（仅训练集）
    """

    def __init__(self, img_dir: str, label_file: str, charset: Charset, train: bool,
                 img_h: int = 0, img_w: int = 0):
        self.img_dir = img_dir
        self.charset = charset
        self.train = train
        # 输入尺寸存成实例属性：DataLoader 的 worker 进程会重新 import 模块，
        # 只有参数化的尺寸才能在子进程里保留
        self.img_h = img_h or REC_IMG_H
        self.img_w = img_w or REC_IMG_W
        self.samples: list[tuple[str, str]] = []

        with open(label_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                name, text = line.split("\t")
                # 过滤掉含未知字符的样本，避免训练时索引越界
                if self.charset.encode(text):
                    self.samples.append((name, text))

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        """数据增强：模拟街景检测框裁剪后的低分辨率、边距、模糊与压缩。

        CBLPRD 是近距离的干净裁剪图，而线上输入来自检测框裁剪（分辨率低、
        带背景边距、有运动模糊）。下面的增强刻意向后者靠拢以缩小域偏移。
        """
        h, w = img.shape[:2]

        # 1) 低分辨率模拟：先缩小再放大，接近街景中车牌的像素量
        if random.random() < 0.6:
            scale = random.uniform(0.25, 0.65)
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        # 2) 随机边缘填充：模拟检测框多带的背景边距
        if random.random() < 0.7:
            pad_top = random.randint(0, int(h * 0.1))
            pad_bottom = random.randint(0, int(h * 0.1))
            pad_left = random.randint(0, int(w * 0.12))
            pad_right = random.randint(0, int(w * 0.12))
            if pad_top or pad_bottom or pad_left or pad_right:
                img = cv2.copyMakeBorder(
                    img, pad_top, pad_bottom, pad_left, pad_right,
                    cv2.BORDER_CONSTANT, value=random.randint(20, 220),
                )
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

        # 3) 几何扰动：旋转 / 缩放 / 轻微错切
        angle = random.uniform(-4.0, 4.0)
        scale = random.uniform(0.92, 1.08)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        matrix[0, 1] += random.uniform(-0.08, 0.08)
        img = cv2.warpAffine(
            img, matrix, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )

        # 4) 模糊：高斯 + 偶发水平运动模糊
        if random.random() < 0.5:
            img = cv2.GaussianBlur(img, (3, 3), random.uniform(0.4, 1.5))
        if random.random() < 0.15:
            kernel = np.ones(
                (random.randint(3, 6), random.randint(1, 3)), dtype=np.float32
            )
            img = cv2.filter2D(img, -1, kernel / kernel.size)

        # 5) 亮度 / 对比度 / 传感器噪声
        if random.random() < 0.6:
            img = cv2.convertScaleAbs(
                img, alpha=random.uniform(0.7, 1.35), beta=random.uniform(-35, 35)
            )
        if random.random() < 0.2:
            noise = np.random.normal(0, random.uniform(3, 12), img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # 6) JPEG 压缩伪影
        if random.random() < 0.3:
            ok, buf = cv2.imencode(
                ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(45, 85)]
            )
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        return img

    def __getitem__(self, index: int):
        name, text = self.samples[index]
        img: Optional[np.ndarray] = imread(
            os.path.join(self.img_dir, name), cv2.IMREAD_GRAYSCALE
        )
        if img is None:  # 极端情况下用灰图兜底，保证训练不中断
            img = np.full((self.img_h, self.img_w), 128, dtype=np.uint8)

        img = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        if self.train:
            img = self._augment(img)

        # 归一化到 [-1, 1]
        arr = img.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(arr).unsqueeze(0)  # 1 x H x W
        target = torch.tensor(self.charset.encode(text), dtype=torch.long)
        return tensor, target


def ctc_collate(batch):
    """CTC 需要把 batch 内所有标签首尾拼接，并给出每条标签的长度。"""
    imgs = torch.stack([item[0] for item in batch], dim=0)
    targets = torch.cat([item[1] for item in batch])
    target_lens = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
    return imgs, targets, target_lens
