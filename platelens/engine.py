# ============================================
# PlateLens 车牌识别系统 - 推理引擎：YOLOv8 检测 + CRNN/CTC 识别
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-27
# @File   : platelens/engine.py
# ============================================

"""推理引擎：YOLOv8 检测 + CRNN/CTC 识别。

对 Web 服务和命令行脚本提供同一套接口：
    recognizer = PlateRecognizer()
    plates = recognizer.recognize(image_bgr)
    annotated = recognizer.draw(image_bgr, plates)

YOLO 与 CRNN 共用一块 GPU，内部用互斥锁串行化推理，避免多线程下显存竞争。
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np
import torch

from . import config, province, rules
from .data import Charset, PlateAnnotation
from .utils import (
    CRNN,
    PlateResult,
    best_match,
    classify_plate_type,
    count_parameters,
    draw_plates,
    imread,
    levenshtein,
)


class PlateRecognizer:
    """端到端车牌识别器。"""

    def __init__(
        self,
        det_weights: str = str(config.DET_WEIGHTS),
        rec_weights: str = str(config.REC_WEIGHTS),
        charset_path: str = str(config.CHARSET_PATH),
        device: Optional[str] = None,
        conf_threshold: float = config.DEFAULT_CONF,
        det_imgsz: int = config.DET_IMG_SIZE,
    ):
        if not _exists(det_weights):
            raise FileNotFoundError(
                f"缺少检测权重 {det_weights}，请先运行 scripts/cli.py detect"
            )
        if not _exists(rec_weights):
            raise FileNotFoundError(
                f"缺少识别权重 {rec_weights}，请先运行 scripts/cli.py rec"
            )

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.conf_threshold = conf_threshold
        self.det_imgsz = det_imgsz
        self._lock = threading.Lock()
        self._province_prior: dict | None = None
        self._province_prior_loaded = False

        # 检测模型
        from ultralytics import YOLO

        self.det_model = YOLO(det_weights)

        # 识别模型
        checkpoint = torch.load(rec_weights, map_location="cpu", weights_only=False)
        self.charset = Charset(checkpoint["chars"])
        self.rec_model = CRNN(self.charset.num_classes).to(self.device)
        self.rec_model.load_state_dict(checkpoint["state_dict"])
        self.rec_model.eval()
        self.rec_accuracy = float(checkpoint.get("exact_acc", 0.0))
        # 输入尺寸随权重走：老权重 48×160，高分辨率权重 64×192
        self.rec_size = (
            int(checkpoint.get("img_w", config.REC_IMG_W)),
            int(checkpoint.get("img_h", config.REC_IMG_H)),
        )

    # ------------------------------------------------------------------ #
    # 识别
    # ------------------------------------------------------------------ #
    def recognize(
        self,
        image: np.ndarray,
        conf: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_plates: Optional[int] = None,
        pad_ratio: Optional[float] = None,
        deskew: Optional[bool] = None,
    ) -> list[PlateResult]:
        """识别一张 BGR 图片，返回按横向位置排序的车牌列表。

        imgsz / max_plates / pad_ratio / deskew 都由用户在系统设置里控制：
        分辨率越高越准但越慢；max_plates 限制单图输出条数；
        pad_ratio 是裁剪外扩比例；deskew 控制是否自动把倾斜车牌转正。
        """
        if image is None or image.size == 0:
            return []

        threshold = self.conf_threshold if conf is None else float(conf)
        det_size = self.det_imgsz if imgsz is None else int(imgsz)
        pad = 0.20 if pad_ratio is None else float(pad_ratio)
        need_deskew = True if deskew is None else bool(deskew)
        with self._lock:
            result = self.det_model.predict(
                image, conf=threshold, imgsz=det_size, verbose=False
            )[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()

        crops: list[np.ndarray] = []
        boxes: list[tuple[int, int, int, int]] = []
        kept: list[int] = []
        for i, (x1, y1, x2, y2) in enumerate(xyxy):
            cropped = self._crop_with_padding(
                image, (x1, y1, x2, y2),
                pad_x_ratio=pad, pad_y_ratio=pad / 2, deskew=need_deskew,
            )
            if cropped is None:
                continue
            crop_box, crop = cropped
            crops.append(crop)
            boxes.append(crop_box)
            kept.append(i)

        decoded = self._recognize_crops(crops)

        plates: list[PlateResult] = []
        for j, ((text, rec_conf, chars), i) in enumerate(zip(decoded, kept)):
            plates.append(PlateResult(
                bbox=[float(v) for v in boxes[j]],
                text=text,
                det_conf=float(scores[i]),
                rec_conf=float(rec_conf),
                chars=chars,
                crop=crops[j],
                plate_type=classify_plate_type(crops[j], text),
                valid=rules.is_valid(text),
            ))

        plates.sort(key=lambda p: (p.bbox[0], p.bbox[1]))
        if max_plates is not None and int(max_plates) > 0:
            plates = plates[:int(max_plates)]
        return plates

    def recognize_file(self, path: str) -> list[PlateResult]:
        """读取文件并识别（支持中文路径）。"""
        image = imread(path)
        return self.recognize(image) if image is not None else []

    def recognize_paths(self, paths: Iterable[str]) -> list[list[PlateResult]]:
        """批量识别多个文件。"""
        return [self.recognize_file(p) for p in paths]

    def recognize_plate(
        self, image: np.ndarray,
    ) -> tuple[str, float, list[tuple[str, float]]]:
        """直接识别一张已裁剪好的车牌图（跳过 YOLO 检测）。

        识别验证集里是完整的车牌裁剪图，没有「检测」这一步，
        用这个入口可以单独评估 CRNN 的字符识别能力。
        """
        if image is None or image.size == 0:
            return "", 0.0, []
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return self._recognize_crops([image])[0]

    # ------------------------------------------------------------------ #
    # 内部实现
    # ------------------------------------------------------------------ #
    @staticmethod
    def _crop_with_padding(
        image: np.ndarray,
        box: tuple[float, float, float, float],
        pad_x_ratio: float = 0.20,
        pad_y_ratio: float = 0.10,
        deskew: bool = True,
    ) -> Optional[tuple[tuple[int, int, int, int], np.ndarray]]:
        """按检测框裁剪车牌并转正，同时返回实际取用的标注框。

        检测框经常只圈住车牌的一部分（8 位新能源牌尤其明显），
        所以先向外留 20% / 10% 的余量取候选区，再用牌底颜色把范围收紧到整块车牌；
        收紧失败就退回候选区，保证识别流程不受影响。
        """
        h, w = image.shape[:2]
        x1, y1, x2, y2 = box
        pad_x = int((x2 - x1) * pad_x_ratio)
        pad_y = int((y2 - y1) * pad_y_ratio)
        ox1 = max(0, int(x1) - pad_x)
        oy1 = max(0, int(y1) - pad_y)
        ox2 = min(w, int(x2) + pad_x)
        oy2 = min(h, int(y2) + pad_y)
        if ox2 - ox1 < 12 or oy2 - oy1 < 6:   # 太小直接跳过
            return None

        region = image[oy1:oy2, ox1:ox2]
        crop_box = (ox1, oy1, ox2, oy2)

        contours, _ = cv2.findContours(
            PlateRecognizer._plate_mask(region), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            rx, ry, rw, rh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            # 与检测框的重叠要过半，避免误收缩到旁边的彩色物体
            dx1, dy1 = int(x1) - ox1, int(y1) - oy1
            dx2, dy2 = int(x2) - ox1, int(y2) - oy1
            inter = max(0, min(rx + rw, dx2) - max(rx, dx1)) * max(
                0, min(ry + rh, dy2) - max(ry, dy1)
            )
            if rw * rh >= 0.15 * region.shape[0] * region.shape[1] and inter >= 0.5 * rw * rh:
                crop_box = (ox1 + rx, oy1 + ry, ox1 + rx + rw, oy1 + ry + rh)
                region = region[ry:ry + rh, rx:rx + rw]

        if not deskew:
            return crop_box, region
        return crop_box, PlateRecognizer._rectify(region)

    @staticmethod
    def _rectify(crop: np.ndarray) -> np.ndarray:
        """先尝试四点透视校正，失败时退回平面旋转。"""
        contours, _ = cv2.findContours(
            PlateRecognizer._plate_mask(crop), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return crop

        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 0.15 * crop.shape[0] * crop.shape[1]:
            return crop

        approx = cv2.approxPolyDP(
            contour, 0.02 * cv2.arcLength(contour, True), True,
        )
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            return PlateRecognizer._deskew(crop)

        tl, tr, br, bl = PlateRecognizer._order_points(
            approx.reshape(4, 2).astype(np.float32)
        )
        width = max(float(np.linalg.norm(br - bl)), float(np.linalg.norm(tr - tl)))
        height = max(float(np.linalg.norm(tr - br)), float(np.linalg.norm(tl - bl)))
        aspect = width / max(height, 1.0)
        # 与平面旋转使用同一组合理性约束，避免把车身误当车牌做透视
        if height < 6 or not 1.8 <= aspect <= 7.0:
            return PlateRecognizer._deskew(crop)

        target = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(
            np.array([tl, tr, br, bl], dtype=np.float32), target
        )
        return cv2.warpPerspective(
            crop, matrix, (max(int(width), 1), max(int(height), 1)),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
        )

    @staticmethod
    def _order_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """把任意顺序的四个角点排成左上、右上、右下、左下。"""
        ordered = np.zeros((4, 2), dtype=np.float32)
        total = points.sum(axis=1)
        ordered[0] = points[int(np.argmin(total))]   # 左上：x + y 最小
        ordered[2] = points[int(np.argmax(total))]   # 右下：x + y 最大
        diff = np.diff(points, axis=1).ravel()
        ordered[1] = points[int(np.argmin(diff))]    # 右上：y - x 最小
        ordered[3] = points[int(np.argmax(diff))]    # 左下：y - x 最大
        return ordered[0], ordered[1], ordered[2], ordered[3]

    @staticmethod
    def _plate_mask(crop: np.ndarray) -> np.ndarray:
        """车牌底色的高饱和掩膜：只留黄 / 绿 / 蓝，红尾灯与车身被排除。"""
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # hue 10..135 覆盖黄(15-35) / 绿(35-95) / 蓝(95-135)
        mask = cv2.inRange(hsv, np.array([10, 70, 45]), np.array([135, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    @staticmethod
    def _deskew(crop: np.ndarray) -> np.ndarray:
        """按车牌底色估计倾斜角，把车牌条转正。

        只认蓝 / 绿 / 黄牌底的高饱和区域，红尾灯、车身等不会被选中；
        估角失败或角度不合理时原样返回，保证识别流程不受影响。
        """
        mask = PlateRecognizer._plate_mask(crop)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return crop

        rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
        (cx, cy), (rw, rh), angle = rect
        if rw < 8 or rh < 4 or rw * rh < 0.15 * crop.shape[0] * crop.shape[1]:
            return crop

        # 统一成「宽 > 高」，角度落在 [-45, 45]
        if rw < rh:
            rw, rh = rh, rw
            angle += 90
        if angle > 45:
            angle -= 90
        aspect = rw / max(rh, 1)
        if abs(angle) < 1.0 or abs(angle) > 30 or not 1.8 <= aspect <= 7.0:
            return crop

        cos, sin = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
        w, h = crop.shape[1], crop.shape[0]
        new_w, new_h = int(w * cos + h * sin), int(w * sin + h * cos)
        # 绕裁剪图自身中心旋转，再平移到新画布中心，保证四角不被裁掉
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        matrix[0, 2] += new_w / 2 - w / 2
        matrix[1, 2] += new_h / 2 - h / 2
        return cv2.warpAffine(
            crop, matrix, (new_w, new_h),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
        )

    @torch.no_grad()
    def _recognize_crops(
        self, crops: list[np.ndarray],
    ) -> list[tuple[str, float, list[tuple[str, float]]]]:
        """对一批车牌裁剪图做 CRNN 识别。

        返回 (文本, 平均置信度, 逐字符明细)。CTC 解码规则：
        每个时间步取概率最大的类别，跳过 blank，并把连续重复合并成一个字符。
        """
        if not crops:
            return []

        batch = []
        for crop in crops:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(
                gray, self.rec_size, interpolation=cv2.INTER_LINEAR,
            )
            arr = gray.astype(np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
            batch.append(arr)

        tensor = torch.from_numpy(np.stack(batch)).unsqueeze(1).to(self.device)
        with self._lock:
            logits = self.rec_model(tensor)          # T x B x C
        logp = logits.cpu().numpy()                   # 对数概率：保留候选供省份重打分
        probs = np.exp(logp)
        best = probs.argmax(axis=2)                   # T x B
        prior = self._load_province_prior()

        results: list[tuple[str, float, list[tuple[str, float]]]] = []
        for b in range(len(crops)):
            chars: list[tuple[str, float]] = []
            province_candidates: list[tuple[str, float]] = []
            prev = None
            first_char = True
            for t in range(best.shape[0]):
                idx = int(best[t, b])
                if idx != self.charset.blank and idx != prev:
                    if first_char:
                        # 首位字符所在时间步保留 top-k，供省份混淆对重打分
                        top = np.argpartition(-logp[t, b], 5)[:6]
                        province_candidates = [
                            (self.charset.idx2char.get(int(i), ""), float(logp[t, b, i]))
                            for i in top
                        ]
                        province_candidates = [
                            (ch, lp) for ch, lp in province_candidates if ch in rules.PROVINCES
                        ]
                        first_char = False
                    chars.append((self.charset.idx2char.get(idx, ""), float(probs[t, b, idx])))
                prev = idx
            # 规则层只做确定性修正（分隔符、全角、序号段 I/O）
            text = rules.check("".join(ch for ch, _ in chars)).text
            # 省份层只在已知混淆对、且 CTC 分差很小时按先验重打分
            choice = province.resolve(text, province_candidates, prior)
            if choice.logprob is not None and chars and chars[0][0] == text[0]:
                chars[0] = (choice.text[0], float(math.exp(choice.logprob)))
                text = choice.text
            mean_conf = float(np.mean([c for _, c in chars])) if chars else 0.0
            results.append((text, mean_conf, chars))
        return results

    def _load_province_prior(self) -> dict | None:
        """首次识别时加载省份先验；本地没有标签则返回 None（跳过重打分）。"""
        if not self._province_prior_loaded:
            self._province_prior = province.load_prior()
            self._province_prior_loaded = True
        return self._province_prior

    # ------------------------------------------------------------------ #
    # 可视化 / 模型信息
    # ------------------------------------------------------------------ #
    def draw(
        self, image: np.ndarray, plates: list[PlateResult], show_conf: bool = True,
    ) -> np.ndarray:
        """在图片上绘制识别结果。"""
        return draw_plates(image, plates, show_conf=show_conf)

    def model_info(self) -> dict:
        """汇总模型结构、权重与训练信息，供前端「模型」页展示。"""
        info: dict = {
            "device": str(self.device),
            "cuda": torch.cuda.is_available(),
            "rec": {
                "name": "CRNN (CNN + 2×BiLSTM + CTC)",
                "input": f"{self.rec_size[1]}×{self.rec_size[0]} 灰度图",
                "params": count_parameters(self.rec_model),
                "num_classes": self.charset.num_classes,
                "charset": "".join(self.charset.chars),
                "val_exact_acc": self.rec_accuracy,
            },
            "det": {
                "name": "YOLOv8n",
                "imgsz": self.det_imgsz,
                "conf_threshold": self.conf_threshold,
            },
        }
        try:
            info["det"]["params"] = sum(
                p.numel() for p in self.det_model.model.parameters()
            )
        except Exception:  # 不同 ultralytics 版本内部结构略有差异
            pass
        return info

    def timed_recognize(
        self, image: np.ndarray, conf: Optional[float] = None, **kwargs,
    ) -> tuple[list[PlateResult], float]:
        """带耗时的识别，返回 (结果, 毫秒)。kwargs 透传给 recognize。"""
        start = time.perf_counter()
        plates = self.recognize(image, conf=conf, **kwargs)
        return plates, (time.perf_counter() - start) * 1000


def _exists(path: str) -> bool:
    return Path(path).exists()


# ────────────────────────────── 端到端评估 ──────────────────────────────
# 评估集使用 data/detect/images/val；检测标签只有 5 列，车牌号文本由
# prepare 单独写入 data/detect/val_annotations.json。


def load_val_annotations() -> list:
    """读取预处理生成的验证集真值（含车牌号）。"""
    if not config.VAL_ANNOTATIONS_PATH.exists():
        return []
    try:
        with open(config.VAL_ANNOTATIONS_PATH, encoding="utf-8") as f:
            items = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    return [
        PlateAnnotation(path=item["path"], bbox=tuple(item["bbox"]), text=item["text"])
        for item in items
        if item.get("path") and item.get("bbox") and item.get("text")
    ]


def load_rec_val_samples() -> list[tuple[str, str]]:
    """读取识别验证集 ``data/rec/labels/val.tsv``，返回 [(图片路径, 车牌号)]。

    识别验证集是整块车牌裁剪图（31 省各 50 张），没有检测框，
    用于单独评估 CRNN 的字符识别能力。
    """
    label_file = config.REC_VAL_LABELS
    image_dir = config.REC_VAL_DIR
    if not label_file.exists():
        return []

    samples: list[tuple[str, str]] = []
    with open(label_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            name, text = line.split("\t", 1)
            path = str(image_dir / name)
            if text and os.path.isfile(path):
                samples.append((path, text))
    return samples


def _group_metrics() -> dict:
    """分组统计的累加器：命中 / 字符错误 / 字符总数。"""
    return {"num": 0, "exact": 0, "char_errors": 0, "char_total": 0}


def _group_finish(groups: dict[str, dict]) -> dict[str, dict]:
    """把累加器换算成准确率，并按样本数倒序排列。"""
    ordered = sorted(groups.items(), key=lambda kv: (-kv[1]["num"], kv[0]))
    return {
        key: {
            "num": acc["num"],
            "exact_acc": round(acc["exact"] / max(acc["num"], 1), 4),
            "char_acc": round(1 - acc["char_errors"] / max(acc["char_total"], 1), 4),
        }
        for key, acc in ordered
    }


def evaluate_rec(
    recognizer,
    num: int = 0,
    seed: int = 7,
    max_wrong_examples: int = 10,
) -> dict[str, Any]:
    """在识别验证集（车牌裁剪图）上评估 CRNN，不经过检测模型。

    结果按省份与车牌长度拆分，便于看出「哪个省份 / 新能源 8 位牌更差」。
    """
    samples = load_rec_val_samples()
    if not samples:
        raise RuntimeError("识别验证集为空，请先准备 data/rec/labels/val.tsv")

    random.Random(seed).shuffle(samples)
    if num > 0:
        samples = samples[:num]

    exact = char_errors = char_total = 0
    latencies: list[float] = []
    wrong_examples: list[dict[str, Any]] = []
    by_province: dict[str, dict] = {}
    by_length: dict[str, dict] = {}

    for path, text in samples:
        image = imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue

        start = time.perf_counter()
        prediction, rec_conf, _ = recognizer.recognize_plate(image)
        latencies.append((time.perf_counter() - start) * 1000)

        is_correct = prediction == text
        exact += int(is_correct)
        errors = levenshtein(text, prediction)
        char_errors += errors
        char_total += len(text)

        for bucket in (
            by_province.setdefault(text[0], _group_metrics()),
            by_length.setdefault(f"{len(text)}位", _group_metrics()),
        ):
            bucket["num"] += 1
            bucket["exact"] += int(is_correct)
            bucket["char_errors"] += errors
            bucket["char_total"] += len(text)

        if not is_correct and len(wrong_examples) < max_wrong_examples:
            wrong_examples.append({
                "file": os.path.basename(path),
                "gt": text,
                "pred": prediction,
                "rec_conf": round(rec_conf, 4),
            })

    total = len(samples)
    return {
        "num_images": total,
        "plate_exact_acc": round(exact / max(total, 1), 4),
        "char_acc": round(1 - char_errors / max(char_total, 1), 4),
        "avg_ms": round(sum(latencies) / max(len(latencies), 1), 2),
        "by_province": _group_finish(by_province),
        "by_length": _group_finish(by_length),
        "wrong_examples": wrong_examples,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }


def evaluate(
    recognizer,
    num: int = 0,
    conf: Optional[float] = None,
    seed: int = 7,
    max_wrong_examples: int = 10,
) -> dict[str, Any]:
    """在验证集上评估端到端效果。

    参数
    ----
    recognizer: PlateRecognizer 实例
    num: 评估图片数，0 表示全部
    conf: 检测置信度阈值，None 表示用引擎默认值
    seed: 抽样随机种子，保证结果可复现
    """
    annotations = load_val_annotations()
    if not annotations:
        raise RuntimeError("验证集为空，请先运行 scripts/cli.py prepare 准备数据")

    random.Random(seed).shuffle(annotations)
    if num > 0:
        annotations = annotations[:num]

    det_hits = exact = char_errors = char_total = 0
    latencies: list[float] = []
    wrong_examples: list[dict[str, Any]] = []
    by_province: dict[str, dict] = {}
    by_length: dict[str, dict] = {}

    for ann in annotations:
        image = imread(ann.path)
        if image is None:
            continue

        start = time.perf_counter()
        plates = recognizer.recognize(image, conf=conf)
        latencies.append((time.perf_counter() - start) * 1000)

        matched, match_iou = best_match(
            (plate.to_dict() for plate in plates), ann.bbox
        )
        detected = match_iou >= 0.5
        det_hits += int(detected)

        prediction = matched["text"] if matched else ""
        is_correct = prediction == ann.text
        errors = levenshtein(ann.text, prediction)
        exact += int(is_correct)
        char_errors += errors
        char_total += len(ann.text)

        for bucket in (
            by_province.setdefault(ann.text[0], _group_metrics()),
            by_length.setdefault(f"{len(ann.text)}位", _group_metrics()),
        ):
            bucket["num"] += 1
            bucket["exact"] += int(is_correct)
            bucket["char_errors"] += errors
            bucket["char_total"] += len(ann.text)

        if not is_correct and len(wrong_examples) < max_wrong_examples:
            wrong_examples.append({
                "file": os.path.basename(ann.path),
                "gt": ann.text,
                "pred": prediction,
                "iou": round(match_iou, 3),
            })

    total = len(annotations)
    return {
        "num_images": total,
        "det_recall_iou50": round(det_hits / max(total, 1), 4),
        "plate_exact_acc": round(exact / max(total, 1), 4),
        "char_acc": round(1 - char_errors / max(char_total, 1), 4),
        "avg_ms": round(sum(latencies) / max(len(latencies), 1), 2),
        "by_province": _group_finish(by_province),
        "by_length": _group_finish(by_length),
        "wrong_examples": wrong_examples,
        "conf_threshold": conf if conf is not None else recognizer.conf_threshold,
        "rec_model_acc": round(recognizer.rec_accuracy, 4),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_result(result: dict, path: Optional[str] = None) -> None:
    """把评估结果写入 outputs/evaluation.json。"""
    target = path or str(config.EVALUATION_PATH)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
