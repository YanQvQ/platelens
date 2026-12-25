# ============================================
# PlateLens 车牌识别系统 - REST API：识别、历史、用户与模型接口
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-28
# @File   : platelens/web/api.py
# ============================================

"""REST API（JSON），供各页面脚本调用。

接口：
    GET    /api/health        健康检查
    GET    /api/config        运行配置 + 模型指标摘要
    GET    /api/model         模型结构 / 权重 / 训练历史 / 数据集信息
    POST   /api/settings      更新阈值等设置
    POST   /api/recognize     单图识别
    POST   /api/batch         多图批量识别
    POST   /api/video         视频关键帧识别
    POST   /api/rtsp          RTSP 抽帧识别
    GET    /api/audit         审计日志（仅管理员）
    GET    /api/samples       验证集样例（source=detect 街景 / rec 裁剪车牌）
    GET    /api/history       历史分页查询
    DELETE /api/history/<id>  删除单条历史
    DELETE /api/history       清空历史
    GET    /api/history/export 导出 CSV / JSON
    GET    /api/stats         统计看板
    POST   /api/evaluate      在验证集上快速评估
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import time
import uuid
from datetime import datetime

import cv2

from flask import (
    Blueprint,
    Response,
    current_app,
    g,
    jsonify,
    request,
)

from .. import config
from ..engine import (
    evaluate as run_evaluation,
    evaluate_rec as run_rec_evaluation,
    load_rec_val_samples,
    load_val_annotations,
)
from ..utils import (
    PlateResult,
    decode_image,
    imread,
    imwrite,
    iter_keyframes,
    probe_video,
    resize_to_width,
    to_data_url,
)
from .auth import AuthError
from .services import (
    ApiError,
    IMAGE_EXTS,
    audit,
    VIDEO_EXTS,
    auth,
    conf_threshold,
    dataset_enabled,
    engine,
    plates_payload,
    read_json,
    recognition_options,
    save_history,
    show_confidence,
    store,
    user_settings,
    val_dir,
)

api = Blueprint("api", __name__, url_prefix="/api")


# --------------------------------------------------------------------------- #
# 基础信息
# --------------------------------------------------------------------------- #
@api.get("/health")
def health():
    lazy = current_app.extensions["engine"]
    sample_dir = val_dir()
    try:
        sample_count = len([n for n in os.listdir(sample_dir) if n.lower().endswith(IMAGE_EXTS)])
    except OSError:
        sample_count = 0

    return jsonify({
        "status": "ok",
        "version": current_app.extensions["app_version"],
        "engine_loaded": bool(getattr(lazy, "loaded", True)),
        "engine_warming": bool(getattr(lazy, "warming", False)),
        "weights_ready": config.is_ready(),
        "val_samples": sample_count,
        "server_time": datetime.now().isoformat(timespec="seconds"),
    })


@api.get("/config")
def get_config():
    lazy = current_app.extensions["engine"]
    metrics = read_json(config.EVALUATION_PATH) or {}
    dataset = read_json(config.DATASET_SUMMARY) or {}

    return jsonify({
        "version": current_app.extensions["app_version"],
        "settings": user_settings(),
        "dataset_enabled": dataset_enabled(),
        "engine_loaded": bool(getattr(lazy, "loaded", True)),
        "weights_ready": config.is_ready(),
        "max_upload_mb": config.MAX_UPLOAD_BYTES // 1024 // 1024,
        "thumb_max_width": config.THUMB_MAX_WIDTH,
        "metrics": {
            "det_recall": metrics.get("det_recall_iou50"),
            "plate_exact_acc": metrics.get("plate_exact_acc"),
            "char_acc": metrics.get("char_acc"),
            "avg_ms": metrics.get("avg_ms"),
        },
        "dataset": {
            "train": dataset.get("train"),
            "val": dataset.get("val"),
            "charset_size": dataset.get("charset_size"),
        },
    })


@api.get("/model")
def model_info():
    recognizer = engine()
    info = recognizer.model_info()
    info["version"] = current_app.extensions["app_version"]
    info["evaluation"] = read_json(config.EVALUATION_PATH)
    info["history"] = read_json(config.CRNN_HISTORY_PATH) or []
    info["dataset"] = read_json(config.DATASET_SUMMARY)

    weights = []
    for path in (config.DET_WEIGHTS, config.REC_WEIGHTS):
        if os.path.exists(path):
            stat = os.stat(path)
            weights.append({
                "name": os.path.basename(path),
                "size_mb": round(stat.st_size / 1024 / 1024, 2),
                "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            })
    info["weights"] = weights
    return jsonify(info)


@api.post("/settings")
def update_settings():
    """更新当前用户的个人设置（全局默认值只有管理员概念，暂不开放）。"""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ApiError("请求体必须是 JSON 对象")
    updated = auth().update_settings(g.user["id"], payload)

    # 引擎已加载时同步阈值，避免设置与推理行为不一致
    engine_box = current_app.extensions["engine"]
    if getattr(engine_box, "loaded", False):
        engine_box.get().conf_threshold = float(updated["conf_threshold"])

    return jsonify({"settings": updated})


# --------------------------------------------------------------------------- #
# 识别
# --------------------------------------------------------------------------- #
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _save_original(raw: bytes, filename: str) -> str:
    """把用户上传的原图落盘，供记录页展示「原图 / 标注图」两种视图。

    没有这一步，记录里只剩标注图，用户无法回看自己上传的原始画面。
    """
    config.ensure_dirs()
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in IMAGE_EXTS:
        ext = ".jpg"
    stored = f"{uuid.uuid4().hex}{ext}"
    (config.UPLOAD_DIR / stored).write_bytes(raw)
    return f"uploads/{stored}"


@api.post("/recognize")
def recognize():
    upload = request.files.get("image")
    if upload is None:
        raise ApiError("没有收到图片，请使用 image 字段上传")

    raw = upload.read()
    image = decode_image(raw)
    if image is None:
        raise ApiError("图片解码失败，请更换一张图片")

    try:
        conf = float(request.form.get("conf", conf_threshold()))
    except ValueError:
        conf = conf_threshold()

    recognizer = engine()
    plates, ms = recognizer.timed_recognize(
        image, conf=conf, **recognition_options()
    )
    annotated = recognizer.draw(image, plates, show_conf=show_confidence())

    input_ref = _save_original(raw, upload.filename or "")
    record_id, thumb_url = save_history(
        source="upload",
        filename=upload.filename or "图片",
        annotated=annotated,
        plate_dicts=plates_payload(plates),
        latency_ms=ms,
        input_ref=input_ref,
    )

    return jsonify({
        "filename": upload.filename or "图片",
        "plates": plates_payload(plates, with_crops=True),
        "num_plates": len(plates),
        "ms": round(ms, 2),
        "conf_threshold": conf,
        "annotated": to_data_url(annotated, 90),
        "record_id": record_id,
        "thumb_url": thumb_url,
    })


@api.post("/batch")
def recognize_batch():
    uploads = request.files.getlist("images")
    if not uploads:
        raise ApiError("没有收到图片，请使用 images 字段批量上传")

    max_files = int(user_settings().get("batch_max_files", 24))
    if len(uploads) > max_files:
        raise ApiError(f"一次最多批量识别 {max_files} 张图片")

    recognizer = engine()
    conf = conf_threshold()
    infer = recognition_options()
    show_conf = show_confidence()
    items: list[dict] = []
    total_ms = 0.0
    with_plate = 0

    for upload in uploads:
        name = upload.filename or "图片"
        raw = upload.read()
        image = decode_image(raw)
        if image is None:
            items.append({"filename": name, "error": "图片解码失败", "plates": []})
            continue

        plates, ms = recognizer.timed_recognize(image, conf=conf, **infer)
        total_ms += ms
        annotated = recognizer.draw(image, plates, show_conf=show_conf)
        record_id, thumb_url = save_history(
            source="batch",
            filename=name,
            annotated=annotated,
            plate_dicts=plates_payload(plates),
            latency_ms=ms,
            input_ref=_save_original(raw, name),
        )
        if plates:
            with_plate += 1
        items.append({
            "filename": name,
            "plates": plates_payload(plates, with_crops=True),
            "num_plates": len(plates),
            "ms": round(ms, 2),
            "record_id": record_id,
            "thumb_url": thumb_url,
            "annotated": to_data_url(resize_to_width(annotated, config.THUMB_MAX_WIDTH), 82),
        })

    return jsonify({
        "items": items,
        "count": len(items),
        "with_plate": with_plate,
        "total_ms": round(total_ms, 2),
        "avg_ms": round(total_ms / max(len(items), 1), 2),
        "conf_threshold": conf,
    })


@api.post("/video")
def recognize_video():
    upload = request.files.get("video")
    if upload is None:
        raise ApiError("没有收到视频，请使用 video 字段上传")

    filename = upload.filename or "视频"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in VIDEO_EXTS:
        raise ApiError("暂不支持该视频格式，请上传 mp4 / avi / mov / mkv / webm")

    runtime = user_settings()
    try:
        step = int(request.form.get("step") or runtime["video_step"])
        max_frames = int(request.form.get("max_frames") or runtime["video_max_frames"])
    except ValueError:
        step, max_frames = runtime["video_step"], runtime["video_max_frames"]
    max_frames = max(4, min(60, max_frames))

    config.ensure_dirs()
    stored_name = f"{uuid.uuid4().hex}{ext}"
    temp_path = config.UPLOAD_DIR / stored_name
    upload.save(temp_path)

    meta = probe_video(str(temp_path))
    recognizer = engine()
    conf = conf_threshold()
    infer = recognition_options()
    show_conf = show_confidence()

    frames: list[dict] = []
    unique: dict[str, dict] = {}
    total_ms = 0.0
    first_annotated = None

    for index, timestamp, frame in iter_keyframes(str(temp_path), step, max_frames):
        plates, ms = recognizer.timed_recognize(frame, conf=conf, **infer)
        total_ms += ms
        annotated = recognizer.draw(frame, plates, show_conf=show_conf)
        if first_annotated is None:
            first_annotated = annotated

        plate_dicts = plates_payload(plates, with_crops=True)
        for plate in plate_dicts:
            text = plate["text"]
            if not text:
                continue
            entry = unique.get(text)
            if entry is None:
                entry = {
                    "text": text,
                    "count": 0,
                    "det_conf": 0.0,
                    "rec_conf": 0.0,
                    "plate_type": plate.get("plate_type", ""),
                    "first_time": timestamp,
                    "bbox": plate["bbox"],
                }
                unique[text] = entry
            entry["count"] += 1
            entry["det_conf"] = max(entry["det_conf"], plate["det_conf"])
            entry["rec_conf"] = max(entry["rec_conf"], plate["rec_conf"])

        frames.append({
            "index": index,
            "time": timestamp,
            "ms": round(ms, 2),
            "plates": plate_dicts,
            "annotated": to_data_url(resize_to_width(annotated, 340), 78),
        })

    unique_list = sorted(unique.values(), key=lambda x: (-x["count"], x["first_time"]))
    record_id, thumb_url = (None, "")
    if first_annotated is not None:
        record_id, thumb_url = save_history(
            source="video",
            filename=filename,
            annotated=first_annotated,
            plate_dicts=[
                {
                    "text": u["text"],
                    "det_conf": u["det_conf"],
                    "rec_conf": u["rec_conf"],
                    "plate_type": u["plate_type"],
                }
                for u in unique_list
            ],
            latency_ms=total_ms,
            input_ref=f"uploads/{stored_name}",
        )

    return jsonify({
        "filename": filename,
        "meta": meta,
        "step": step,
        "frames": frames,
        "unique": unique_list,
        "unique_count": len(unique_list),
        "total_ms": round(total_ms, 2),
        "record_id": record_id,
        "thumb_url": thumb_url,
        "video_url": f"/media/uploads/{stored_name}",
    })


@api.post("/rtsp")
def recognize_rtsp():
    """从 RTSP 地址按步长抽帧识别（不写入历史，实时流没有原视频文件）。"""
    payload = request.get_json(silent=True) or {}
    url = str(payload.get("url") or "").strip()
    if not url.lower().startswith(("rtsp://", "rtsps://")):
        raise ApiError("只支持 rtsp:// 或 rtsps:// 地址")

    runtime = user_settings()
    try:
        step = int(payload.get("step") or runtime["video_step"])
        max_frames = int(payload.get("max_frames") or runtime["video_max_frames"])
    except (TypeError, ValueError):
        step, max_frames = runtime["video_step"], runtime["video_max_frames"]
    step = max(1, min(120, step))
    max_frames = max(4, min(60, max_frames))

    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    for name, value in (
        ("CAP_PROP_OPEN_TIMEOUT_MSEC", 8000),
        ("CAP_PROP_READ_TIMEOUT_MSEC", 5000),
        ("CAP_PROP_BUFFERSIZE", 1),
    ):
        prop = getattr(cv2, name, None)
        if prop is not None:
            cap.set(prop, value)
    if not cap.isOpened():
        cap.release()
        raise ApiError("无法连接 RTSP 地址，请检查地址、网络与鉴权", 502)

    recognizer = engine()
    conf = conf_threshold()
    infer = recognition_options()
    show_conf = show_confidence()

    frames: list[dict] = []
    unique: dict[str, dict] = {}
    total_ms = 0.0
    sampled = 0
    index = 0
    misses = 0
    started = time.perf_counter()

    try:
        while sampled < max_frames and misses < 30:
            if time.perf_counter() - started > 60:   # 防止断流时长时间占用请求
                break
            ok, frame = cap.read()
            if not ok:
                misses += 1
                continue
            misses = 0
            if index % step:
                index += 1
                continue

            timestamp = round(float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0, 3)
            plates, ms = recognizer.timed_recognize(frame, conf=conf, **infer)
            total_ms += ms
            annotated = recognizer.draw(frame, plates, show_conf=show_conf)
            plate_dicts = plates_payload(plates, with_crops=True)
            for plate in plate_dicts:
                text = plate["text"]
                if not text:
                    continue
                entry = unique.get(text)
                if entry is None:
                    entry = {
                        "text": text,
                        "count": 0,
                        "det_conf": 0.0,
                        "rec_conf": 0.0,
                        "plate_type": plate.get("plate_type", ""),
                        "first_time": timestamp,
                        "bbox": plate["bbox"],
                        "valid": plate.get("valid", True),
                    }
                    unique[text] = entry
                entry["count"] += 1
                entry["det_conf"] = max(entry["det_conf"], plate["det_conf"])
                entry["rec_conf"] = max(entry["rec_conf"], plate["rec_conf"])

            frames.append({
                "index": index,
                "time": timestamp,
                "ms": round(ms, 2),
                "plates": plate_dicts,
                "annotated": to_data_url(resize_to_width(annotated, 340), 78),
            })
            sampled += 1
            index += 1
    finally:
        cap.release()

    unique_list = sorted(unique.values(), key=lambda x: (-x["count"], x["first_time"]))
    return jsonify({
        "url": url,
        "step": step,
        "frames": frames,
        "unique": unique_list,
        "unique_count": len(unique_list),
        "sampled_frames": sampled,
        "total_ms": round(total_ms, 2),
        "conf_threshold": conf,
    })


# --------------------------------------------------------------------------- #
# 验证集样例
# --------------------------------------------------------------------------- #
@api.get("/samples")
def samples():
    if not dataset_enabled():
        raise ApiError("数据集功能未开启，请联系管理员在系统设置中开启", 403)
    source = (request.args.get("source") or "detect").strip().lower()
    if source not in ("detect", "rec"):
        source = "detect"

    try:
        count = max(1, min(12, int(request.args.get("n", 6))))
    except ValueError:
        count = 6

    recognizer = engine()
    conf = conf_threshold()

    if source == "rec":
        items, total = _rec_samples(recognizer, count)
    else:
        items, total = _detect_samples(recognizer, count, conf)

    return jsonify({
        "source": source,
        "items": items,
        "total_samples": total,
        "correct": sum(1 for item in items if item["correct"]),
        "conf_threshold": conf,
    })


def _detect_samples(recognizer, count: int, conf: float) -> tuple[list[dict], int]:
    """街景验证集：检测 + 识别端到端，真值与预测逐字符对比。"""
    sample_dir = val_dir()
    if not os.path.isdir(sample_dir):
        raise ApiError("验证集目录不存在，请先运行 scripts/cli.py prepare", 404)

    names = [n for n in os.listdir(sample_dir) if n.lower().endswith(IMAGE_EXTS)]
    if not names:
        raise ApiError("验证集为空", 404)

    ground_truth = {
        os.path.basename(ann.path): ann.text for ann in load_val_annotations()
    }
    items = []
    for name in random.sample(names, min(count, len(names))):
        path = os.path.join(sample_dir, name)
        image = imread(path)
        text = ground_truth.get(name, "")
        if image is None or not text:
            continue

        plates, ms = recognizer.timed_recognize(
            image, conf=conf, **recognition_options()
        )
        plate_dicts = plates_payload(plates, with_crops=True)
        prediction = plate_dicts[0]["text"] if plate_dicts else ""
        correct = prediction == text
        annotated = recognizer.draw(image, plates, show_conf=show_confidence())

        # 抽样结果写入历史（source=sample），记录页可按「验证集评测」筛选回看
        save_history(
            "sample", name, annotated, plates_payload(plates), ms,
            ground_truth=text, correct=correct,
        )

        items.append({
            "name": name,
            "ground_truth": text,
            "prediction": prediction,
            "correct": correct,
            "plates": plate_dicts,
            "ms": round(ms, 2),
            "annotated": to_data_url(
                resize_to_width(annotated, config.SAMPLE_MAX_WIDTH), 84
            ),
        })
    return items, len(names)


def _rec_samples(recognizer, count: int) -> tuple[list[dict], int]:
    """识别验证集（CBLPRD 裁剪车牌）：只走 CRNN，覆盖新的省份分布。"""
    pool = load_rec_val_samples()
    if not pool:
        raise ApiError("识别验证集为空，请先准备 data/rec/labels/val.tsv", 404)

    items = []
    for path, text in random.sample(pool, min(count, len(pool))):
        image = imread(path)
        if image is None:
            continue

        start = time.perf_counter()
        prediction, rec_conf, chars = recognizer.recognize_plate(image)
        ms = (time.perf_counter() - start) * 1000

        height, width = image.shape[:2]
        plate = PlateResult(
            bbox=[0.0, 0.0, float(width), float(height)],
            text=prediction,
            rec_conf=rec_conf,
            chars=chars,
            crop=image,
        )
        plate_dicts = plates_payload([plate], with_crops=True)
        correct = prediction == text
        save_history(
            "sample", os.path.basename(path), image, plates_payload([plate]), ms,
            ground_truth=text, correct=correct,
        )

        items.append({
            "name": os.path.basename(path),
            "ground_truth": text,
            "prediction": prediction,
            "correct": correct,
            "plates": plate_dicts,
            "ms": round(ms, 2),
            # 裁剪图本身就是车牌，不再叠加检测框，直接展示原图
            "annotated": to_data_url(
                resize_to_width(image, config.SAMPLE_MAX_WIDTH), 84
            ),
        })
    return items, len(pool)


# --------------------------------------------------------------------------- #
# 历史记录
# --------------------------------------------------------------------------- #
@api.get("/history")
def history():
    try:
        page = int(request.args.get("page", 1))
        page_size = int(request.args.get("page_size", 12))
    except ValueError:
        page, page_size = 1, 12

    return jsonify(store().list(
        page=page,
        page_size=page_size,
        query=request.args.get("query", "").strip(),
        source=request.args.get("source", "").strip(),
        user_id=g.user["id"],
    ))


@api.delete("/history/<int:record_id>")
def delete_history(record_id: int):
    if not store().delete(record_id, user_id=g.user["id"]):
        raise ApiError("记录不存在", 404)
    audit("delete_record", target=record_id)
    return jsonify({"deleted": record_id})


@api.delete("/history")
def clear_history():
    deleted = store().clear(user_id=g.user["id"])
    audit("clear_history", detail=f"删除 {deleted} 条")
    return jsonify({"deleted": deleted})


@api.get("/history/export")
def export_history():
    rows = store().export_rows(user_id=g.user["id"])
    fmt = request.args.get("format", "csv").lower()
    audit("export_history", detail=f"{len(rows)} 行 / {fmt}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")

    if fmt == "json":
        body = json.dumps(rows, ensure_ascii=False, indent=2)
        return Response(
            body,
            mimetype="application/json",
            headers={
                "Content-Disposition": f"attachment; filename=platelens_history_{stamp}.json"
            },
        )

    buffer = io.StringIO()
    buffer.write("\ufeff")  # BOM，保证 Excel 打开中文不乱码
    writer = csv.writer(buffer)
    writer.writerow([
        "ID", "时间", "来源", "文件名", "车牌号", "检测置信度",
        "识别置信度", "耗时(ms)", "车牌数", "真值", "是否正确",
    ])
    for row in rows:
        writer.writerow([
            row["id"],
            row["created_at"],
            row["source"],
            row["filename"],
            " | ".join(row["texts"]),
            row["det_conf"],
            row["rec_conf"],
            row["latency_ms"],
            row["num_plates"],
            row["ground_truth"],
            "" if row["correct"] is None else ("是" if row["correct"] else "否"),
        ])

    return Response(
        buffer.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename=platelens_history_{stamp}.csv"
        },
    )


@api.get("/stats")
def stats():
    data = store().stats()
    data["metrics"] = read_json(config.EVALUATION_PATH) or {}
    data["engine_loaded"] = bool(getattr(current_app.extensions["engine"], "loaded", True))

    # 参考前端（首页 / 个人中心）期望 {code, data:{img_count, ...}}，
    # 这里在原有扁平结构上补充同类计数字段，两套契约并存。
    uid = g.user["id"]
    data["img_count"] = len(store().list_by_sources(("upload", "batch", "sample"), user_id=uid))
    data["video_count"] = len(store().list_by_sources(("video",), user_id=uid))
    data["camera_count"] = len(store().list_by_sources(("camera",), user_id=uid))
    data["user_count"] = auth().count_users()
    return jsonify({"code": 0, "message": "ok", "data": data, **data})


# --------------------------------------------------------------------------- #
# 快速评估
# --------------------------------------------------------------------------- #
@api.post("/evaluate")
def quick_evaluate():
    if not dataset_enabled():
        raise ApiError("数据集功能未开启，请联系管理员在系统设置中开启", 403)
    payload = request.get_json(silent=True) or {}
    source = str(payload.get("source") or request.args.get("source") or "detect").lower()
    if source not in ("detect", "rec"):
        source = "detect"

    try:
        num = int(payload.get("num", request.args.get("num", 50)))
    except (TypeError, ValueError):
        num = 50
    # 0 表示全量；按数据源限制单次评估上限（街景 290 张、裁剪车牌 1,550 张）
    num = max(0, min(2000 if source == "rec" else 290, num))

    started = time.perf_counter()
    if source == "rec":
        result = run_rec_evaluation(engine(), num=num)
    else:
        result = run_evaluation(engine(), num=num, conf=conf_threshold())
    result["source"] = source
    result["elapsed_s"] = round(time.perf_counter() - started, 2)
    return jsonify(result)


# --------------------------------------------------------------------------- #
# 摄像头实时识别（页面按固定间隔推帧）
#
# 会话态放在进程内字典而不是 session cookie：命中车牌会持续累积，
# 写进签名 cookie 很容易超出 4 KB 上限，进而导致整个会话丢失。
# --------------------------------------------------------------------------- #
_CAMERA_SESSIONS: dict[int, dict] = {}
_CAMERA_LOG_LIMIT = 50


def _camera_state() -> dict:
    return _CAMERA_SESSIONS.setdefault(
        g.user["id"], {"labels": [], "confs": [], "types": [], "count": 0}
    )


@api.post("/camera/start")
def camera_start():
    _CAMERA_SESSIONS.pop(g.user["id"], None)
    state = _camera_state()
    return jsonify({"labels": [], "confs": [], "types": [], "count": 0, "message": "摄像头会话已开启"})


@api.post("/camera/frame")
def camera_frame():
    state = _CAMERA_SESSIONS.get(g.user["id"])
    if state is None:
        raise ApiError("请先开启摄像头会话", 409)

    upload = request.files.get("frame")
    if upload is None:
        raise ApiError("没有收到画面，请使用 frame 字段上传")

    image = decode_image(upload.read())
    if image is None:
        raise ApiError("画面解码失败")

    recognizer = engine()
    plates, ms = recognizer.timed_recognize(
        image, conf=conf_threshold(), **recognition_options()
    )
    annotated = recognizer.draw(image, plates, show_conf=show_confidence())
    plate_dicts = plates_payload(plates)

    texts = [p["text"] for p in plate_dicts if p.get("text")]
    confs = [p["rec_conf"] for p in plate_dicts if p.get("text")]
    types = [p.get("plate_type", "") for p in plate_dicts if p.get("text")]
    thumb_url = ""
    if texts:
        config.ensure_dirs()
        frame_name = f"{uuid.uuid4().hex}.jpg"
        imwrite(config.UPLOAD_DIR / frame_name, image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        state["labels"].extend(texts)
        state["confs"].extend(confs)
        state.setdefault("types", []).extend(types)
        state["labels"] = state["labels"][-_CAMERA_LOG_LIMIT:]
        state["confs"] = state["confs"][-_CAMERA_LOG_LIMIT:]
        state["types"] = state["types"][-_CAMERA_LOG_LIMIT:]
        state["count"] += len(texts)
        _record_id, thumb_url = save_history(
            source="camera",
            filename="摄像头抓拍",
            annotated=annotated,
            plate_dicts=plate_dicts,
            latency_ms=ms,
            input_ref=f"uploads/{frame_name}",
        )

    return jsonify({
        "labels": texts,
        "confs": confs,
        "types": types,
        "count": state["count"],
        "ms": round(ms, 2),
        "thumb_url": thumb_url,
    })


@api.post("/camera/stop")
def camera_stop():
    state = _CAMERA_SESSIONS.pop(g.user["id"], None) or {}
    return jsonify({
        "labels": state.get("labels") or [],
        "confs": state.get("confs") or [],
        "types": state.get("types") or [],
        "count": state.get("count") or 0,
    })


# --------------------------------------------------------------------------- #
# 模型文件
# --------------------------------------------------------------------------- #
def _model_items() -> list[dict]:
    config.ensure_dirs()
    defaults = {config.DET_WEIGHTS.name, config.REC_WEIGHTS.name}
    items = []
    for path in sorted(config.MODEL_DIR.glob("*.pt")):
        stat = path.stat()
        items.append({
            "name": path.name,
            "size_mb": round(stat.st_size / 1024 / 1024, 2),
            "is_default": path.name in defaults,
        })
    return items


@api.get("/models")
def list_models():
    return jsonify({"items": _model_items(), "engine_loaded": bool(getattr(current_app.extensions["engine"], "loaded", True))})


@api.post("/models")
def upload_model():
    if g.user.get("role") != "admin":
        raise ApiError("仅管理员可以上传模型", 403)
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        raise ApiError("没有收到模型文件")
    if not upload.filename.lower().endswith(".pt"):
        raise ApiError("只支持 .pt 权重文件")

    name = os.path.basename(upload.filename)
    if (config.MODEL_DIR / name).exists():
        raise ApiError("同名模型已存在，请先删除或重命名")
    config.ensure_dirs()
    upload.save(str(config.MODEL_DIR / name))
    audit("model_upload", target=name)
    return jsonify({"name": name, "items": _model_items()})


@api.delete("/models/<path:name>")
def delete_model(name: str):
    if g.user.get("role") != "admin":
        raise ApiError("仅管理员可以删除模型", 403)
    path = config.MODEL_DIR / os.path.basename(name)
    if not path.exists():
        raise ApiError("模型不存在", 404)
    if path.name in {config.DET_WEIGHTS.name, config.REC_WEIGHTS.name, config.PRETRAINED_DET.name}:
        raise ApiError("预置模型不能删除")
    path.unlink()
    audit("model_delete", target=path.name)
    return jsonify({"deleted": path.name, "items": _model_items()})


# --------------------------------------------------------------------------- #
# 审计日志
# --------------------------------------------------------------------------- #
@api.get("/audit")
def audit_logs():
    if g.user.get("role") != "admin":
        raise ApiError("仅管理员可以查看审计日志", 403)
    try:
        page = int(request.args.get("page", 1))
        page_size = int(request.args.get("page_size", 20))
    except ValueError as exc:
        raise ApiError("page 与 page_size 必须是整数") from exc

    user_id = request.args.get("user_id")
    if user_id:
        try:
            user_id = int(user_id)
        except ValueError as exc:
            raise ApiError("user_id 必须是整数") from exc
    else:
        user_id = None

    data = store().list_audit(
        page=page,
        page_size=page_size,
        action=request.args.get("action", "").strip(),
        user_id=user_id,
    )
    return jsonify(data)


# --------------------------------------------------------------------------- #
# 用户管理
# --------------------------------------------------------------------------- #
@api.get("/users")
def list_users():
    if g.user.get("role") != "admin":
        raise ApiError("仅管理员可以查看用户列表", 403)
    users = auth().list_users()
    return jsonify({"items": users, "total": len(users)})


@api.post("/users")
def create_user():
    if g.user.get("role") != "admin":
        raise ApiError("仅管理员可以新增用户", 403)
    payload = request.get_json(silent=True) or {}
    try:
        user = auth().create_user(
            payload.get("username", ""),
            payload.get("password", ""),
            role=payload.get("role") or "user",
            name=payload.get("name") or "",
            sex=payload.get("sex") or "",
            email=payload.get("email") or "",
            tel=payload.get("tel") or "",
        )
    except AuthError as exc:
        raise ApiError(exc.message) from exc
    audit("user_create", target=user["username"], detail=f"role={user['role']}")
    return jsonify({"user": user}), 201


@api.patch("/users/<int:user_id>")
def update_user(user_id: int):
    is_admin = g.user.get("role") == "admin"
    if not is_admin and user_id != g.user["id"]:
        raise ApiError("只能修改自己的资料", 403)
    payload = request.get_json(silent=True) or {}
    patch = {key: payload[key] for key in ("name", "sex", "email", "tel") if key in payload}
    if is_admin and "role" in payload:
        patch["role"] = payload["role"]
    auth().update_profile(user_id, patch)
    if is_admin and "role" in patch:
        audit("user_role_change", target=user_id, detail=patch["role"])

    # 让当前会话的用户信息立即生效（避免页头还显示旧名字）
    if user_id == g.user["id"]:
        g.user.update({key: value for key, value in patch.items() if key != "role"})
    return jsonify({"updated": user_id})


@api.delete("/users/<int:user_id>")
def delete_user(user_id: int):
    if g.user.get("role") != "admin":
        raise ApiError("仅管理员可以删除用户", 403)
    if user_id == g.user["id"]:
        raise ApiError("不能删除当前登录的账号")
    if not auth().delete_user(user_id):
        raise ApiError("用户不存在", 404)
    audit("user_delete", target=user_id)
    return jsonify({"deleted": user_id})


@api.post("/users/<int:user_id>/password")
def change_password(user_id: int):
    if user_id != g.user["id"] and g.user.get("role") != "admin":
        raise ApiError("只能修改自己的密码", 403)
    payload = request.get_json(silent=True) or {}
    try:
        auth().change_password(user_id, payload.get("current_password", ""), payload.get("new_password", ""))
    except AuthError as exc:
        raise ApiError(exc.message) from exc
    audit("password_change", target=user_id)
    return jsonify({"changed": True})
