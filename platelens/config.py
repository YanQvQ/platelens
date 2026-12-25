# ============================================
# PlateLens 车牌识别系统 - 全局配置：目录、权重路径、模型超参数与运行期默认值
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-27
# @File   : platelens/config.py
# ============================================

"""全局配置：目录、权重路径、模型超参数与运行期默认值。

所有模块都从这里取路径，避免在代码里散落硬编码字符串。
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# 目录结构
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"                 # CCPD 原始图片
DETECT_DIR = DATA_DIR / "detect"           # 检测数据集：images/{train,val} + labels
REC_DIR = DATA_DIR / "rec"                 # 识别数据集：车牌裁剪图 + tsv 标签

MODEL_DIR = ROOT_DIR / "models"            # 训练好的权重
OUTPUT_DIR = ROOT_DIR / "outputs"          # 评估结果、历史缩略图、数据库
HISTORY_DIR = OUTPUT_DIR / "history"       # 历史记录对应的标注图
UPLOAD_DIR = OUTPUT_DIR / "uploads"        # 视频等临时上传文件

# --------------------------------------------------------------------------- #
# 文件路径
# --------------------------------------------------------------------------- #
DET_WEIGHTS = MODEL_DIR / "yolo_plate.pt"
PRETRAINED_DET = MODEL_DIR / "yolov8n.pt"   # 检测训练时的初始化权重
REC_WEIGHTS = MODEL_DIR / "crnn_plate.pt"
CHARSET_PATH = REC_DIR / "charset.json"
REC_VAL_DIR = REC_DIR / "images" / "val"       # 识别验证集：车牌裁剪图
REC_VAL_LABELS = REC_DIR / "labels" / "val.tsv"  # 每行「文件名 \t 车牌号」
DATASET_YAML = DETECT_DIR / "data.yaml"
VAL_ANNOTATIONS_PATH = DETECT_DIR / "val_annotations.json"  # 评估用真值（含车牌号）
DATASET_SUMMARY = DATA_DIR / "dataset_summary.json"
EVALUATION_PATH = OUTPUT_DIR / "evaluation.json"
CRNN_HISTORY_PATH = MODEL_DIR / "crnn_history.json"
DB_PATH = OUTPUT_DIR / "platelens.db"
SETTINGS_PATH = OUTPUT_DIR / "settings.json"
PROVINCE_PRIOR_PATH = OUTPUT_DIR / "province_prior.json"  # 省份候选重打分先验（可自动重建）
SECRET_KEY_PATH = OUTPUT_DIR / "secret_key"   # 会话签名密钥（自动生成）

# --------------------------------------------------------------------------- #
# 模型超参数
# --------------------------------------------------------------------------- #
REC_IMG_H = 64          # 识别网络输入高度（需与训练一致）
REC_IMG_W = 192         # 识别网络输入宽度（需与训练一致）
DET_IMG_SIZE = 640      # YOLO 推理分辨率
DEFAULT_CONF = 0.35     # 默认检测置信度阈值
DEFAULT_VIDEO_STEP = 15  # 视频默认每隔多少帧取一帧
VIDEO_MAX_FRAMES = 30    # 单次视频识别最多返回的关键帧数

# 服务端限制
MAX_UPLOAD_BYTES = 100 * 1024 * 1024   # 单次请求最大 100MB（主要给视频用）
THUMB_MAX_WIDTH = 420                  # 批量 / 视频缩略图最大宽度
SAMPLE_MAX_WIDTH = 560                 # 样例图展示宽度


def ensure_dirs() -> None:
    """创建运行期需要的目录（幂等）。"""
    for path in (MODEL_DIR, OUTPUT_DIR, HISTORY_DIR, UPLOAD_DIR):
        path.mkdir(parents=True, exist_ok=True)


def is_ready() -> bool:
    """权重是否齐备，用于启动时给出友好提示。

    字符表随识别权重一起保存在 checkpoint 里，推理不依赖 data/rec/charset.json。
    """
    return DET_WEIGHTS.exists() and REC_WEIGHTS.exists()



