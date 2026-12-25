# ============================================
# PlateLens 车牌识别系统 - 页面与接口共享的服务层
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-28
# @File   : platelens/web/services.py
# ============================================

"""页面与接口共享的服务层。

把「取引擎 / 取历史库 / 取运行期设置 / 写历史」等重复逻辑集中在此，
``api.py`` 与 ``pages.py`` 都依赖这里，避免两边各写一份。
"""

from __future__ import annotations

import json
import os
import traceback
import uuid
from typing import Any, Optional

import cv2
from flask import current_app, g, jsonify, render_template, request

from .. import config
from ..utils import PlateResult, imwrite, to_data_url


class ApiError(Exception):
    """业务层可预期的错误，会被转换成 ``{"error": "..."}`` 的 JSON 响应。"""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def _wants_json() -> bool:
    return request.path.startswith("/api")


def register_error_handlers(app) -> None:
    """注册 JSON 化的错误处理，避免前端拿到 HTML 错误页。"""

    @app.errorhandler(ApiError)
    def handle_api_error(error: ApiError):  # noqa: ANN001
        return jsonify({"error": error.message}), error.status

    @app.errorhandler(404)
    def handle_404(_error):  # noqa: ANN001
        if _wants_json():
            return jsonify({"error": "接口不存在"}), 404
        return render_template(
            "error.html", code=404, title="页面不存在",
            message="这个地址没有对应的页面，可能是链接过期或输入有误。",
        ), 404

    @app.errorhandler(413)
    def handle_413(_error):  # noqa: ANN001
        limit_mb = config.MAX_UPLOAD_BYTES // 1024 // 1024
        return jsonify({"error": f"文件过大，单次请求上限 {limit_mb} MB"}), 413

    @app.errorhandler(500)
    def handle_500(error):  # noqa: ANN001
        traceback.print_exception(type(error), error, error.__traceback__)
        if _wants_json():
            return jsonify({"error": "服务器内部错误，请查看服务端日志"}), 500
        return render_template(
            "error.html", code=500, title="服务器内部错误",
            message="服务端处理请求时出现异常，请查看服务器日志后重试。",
        ), 500


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


# --------------------------------------------------------------------------- #
# 依赖获取
# --------------------------------------------------------------------------- #
def engine():
    """获取推理引擎（首次调用会加载模型）。"""
    try:
        return current_app.extensions["engine"].get()
    except FileNotFoundError as exc:
        raise ApiError(f"{exc}；请先训练或放置权重到 models/ 目录", 503) from exc


def store():
    return current_app.extensions["store"]


def settings():
    """全局默认设置（outputs/settings.json）。"""
    return current_app.extensions["settings"]


def auth():
    return current_app.extensions["auth"]


def user_settings() -> dict:
    """当前用户的生效设置 = 全局默认 + 个人覆盖，再按管理员配额收紧。

    SaaS 语义：阈值、是否保存历史、视频参数都是「每个账号自己的一份」；
    数据集开关与配额上限由管理员在系统设置中统一控制。
    """
    defaults = settings().get()
    user = g.get("user")
    merged = auth().get_settings(user["id"], defaults) if user else dict(defaults)
    caps = settings_limits()
    for key, cap in caps.items():
        try:
            merged[key] = min(int(merged.get(key, cap)), cap)
        except (TypeError, ValueError):
            merged[key] = cap
    return merged


def admin_settings() -> dict:
    """全站管理员设置：数据集功能开关与参数上限。"""
    return settings().admin()


def settings_limits() -> dict:
    """普通账号在个人设置里能达到的最大值。"""
    caps = admin_settings()
    return {
        "max_plates": int(caps.get("cap_max_plates", 20)),
        "batch_max_files": int(caps.get("cap_batch_max_files", 48)),
        "video_max_frames": int(caps.get("cap_video_max_frames", 60)),
    }


def dataset_enabled() -> bool:
    """数据集功能（摘要 + 验证集评测）是否由管理员开启。"""
    return bool(admin_settings().get("dataset_enabled", False))


def conf_threshold() -> float:
    return float(user_settings()["conf_threshold"])


def recognition_options() -> dict:
    """当前用户的推理参数，直接展开传给 recognize / timed_recognize。"""
    runtime = user_settings()
    return {
        "imgsz": int(runtime.get("det_imgsz", config.DET_IMG_SIZE)),
        "max_plates": int(runtime.get("max_plates", 8)),
        "pad_ratio": float(runtime.get("pad_ratio", 0.20)),
        "deskew": bool(runtime.get("auto_deskew", True)),
    }


def show_confidence() -> bool:
    """标注图是否在车牌号后面附带置信度。"""
    return bool(user_settings().get("draw_conf", True))


def audit(
    action: str,
    target: str = "",
    detail: str = "",
    user: Optional[dict] = None,
    username: str = "",
) -> None:
    """记录敏感操作。审计失败只写日志，不影响正在处理的业务请求。"""
    actor = user if user is not None else g.get("user")
    try:
        store().add_audit(
            action,
            user_id=(actor or {}).get("id"),
            username=(actor or {}).get("username") or username,
            target=str(target),
            detail=str(detail),
            ip=request.remote_addr or "",
        )
    except Exception:  # noqa: BLE001 - 审计是旁路，不能反过来拖垮业务
        current_app.logger.exception("写入审计日志失败")


def read_json(path) -> Any:
    """安全读取 JSON 文件，不存在或损坏时返回 None。"""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def plates_payload(plates: list[PlateResult], with_crops: bool = False) -> list[dict]:
    """转成 JSON 字典列表；with_crops 时附上车牌裁剪图的 data URL，
    供前端做「矫正车牌条 + 逐字符置信度」的流水线展示。"""
    items = [plate.to_dict() for plate in plates]
    if with_crops:
        for item, plate in zip(items, plates):
            if plate.crop is not None:
                item["crop"] = to_data_url(plate.crop, 85)
    return items


def val_dir() -> str:
    return str(config.DETECT_DIR / "images" / "val")


def save_history(
    source: str,
    filename: str,
    annotated,
    plate_dicts: list[dict],
    latency_ms: float,
    ground_truth: str = "",
    correct: Optional[bool] = None,
    input_ref: str = "",
    output_ref: str = "",
) -> tuple[Optional[int], str]:
    """写入识别历史并保存标注图，返回 (记录 ID, 图片 URL)。记录归属当前用户。"""
    user = g.get("user")
    if user is None or not user_settings()["save_history"]:
        return None, ""

    config.ensure_dirs()
    thumb_name = f"{uuid.uuid4().hex}.jpg"
    thumb_path = config.HISTORY_DIR / thumb_name
    imwrite(thumb_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
    thumb_rel = f"history/{thumb_name}"

    record_id = store().add(
        source=source,
        filename=filename,
        plates=plate_dicts,
        latency_ms=latency_ms,
        thumb=thumb_rel,
        ground_truth=ground_truth,
        correct=correct,
        user_id=user["id"],
        input_ref=input_ref,
        output_ref=output_ref,
    )
    return record_id, f"/media/{thumb_rel}"


def weights_info() -> list[dict]:
    """列出模型权重文件的基本信息（不加载模型）。"""
    from datetime import datetime

    items = []
    for path in (config.DET_WEIGHTS, config.REC_WEIGHTS):
        if os.path.exists(path):
            stat = os.stat(path)
            items.append({
                "name": os.path.basename(path),
                "size_mb": round(stat.st_size / 1024 / 1024, 2),
                "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            })
    return items
