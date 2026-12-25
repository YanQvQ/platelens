"""PlateLens：基于深度学习的车牌检测与识别系统。

整体流程：
    车辆图片 -> YOLOv8 车牌检测 -> 车牌裁剪 -> CRNN + CTC 字符识别 -> 结果渲染

对外主要出口：
    platelens.engine.PlateRecognizer   推理引擎（Web 与命令行共用）
    platelens.storage.HistoryStore     识别历史（SQLite）
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "YanQvQ"
__license__ = "MIT"
__url__ = "https://github.com/YanQvQ/platelens"
__all__ = ["__version__", "__author__", "__license__", "__url__"]
