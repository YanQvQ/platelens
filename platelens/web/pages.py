# ============================================
# PlateLens 车牌识别系统 - 多页面路由：每个功能一个独立 URL + 独立模板
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-28
# @File   : platelens/web/pages.py
# ============================================

"""多页面路由：每个功能一个独立 URL + 独立模板。

页面采用服务端渲染（Jinja），导航是真实的 ``<a href>``：
可刷新、可收藏、可用浏览器前进/后退。只有上传与推理这类交互
仍通过 ``/api/*`` 异步完成，页面本身不依赖前端路由。

信息架构遵循「一页一职责」，同一份数据不在两个页面重复呈现：

    智能检测    /detect            图片预测（单张 / 批量两个模式）
                /video             视频预测
                /camera            摄像头预测
    历史记录    /records/images    图片记录
                /records/videos    视频记录
                /records/cameras   摄像头记录
    数据分析    /stats             统计看板（首页，只读聚合，不列明细）
                /samples           验证集评测（真值 vs 预测）
    系统管理    /admin/users       用户管理（仅管理员）
                /settings          系统设置（识别参数 + 模型文件）
    个人中心    /personal          我的资料 / 密码 / 用量摘要

SaaS 多用户：所有涉及历史 / 统计 / 设置的路由都带 ``user_id``，
数据按账号隔离；登录、注册页面未登录也可访问。
"""

from __future__ import annotations

import os
from datetime import datetime

from flask import (
    Blueprint,
    current_app,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from .. import config
from ..utils import PLATE_TYPE_LABELS
from . import services
from .auth import AuthError, csrf_token, csrf_valid

pages = Blueprint("pages", __name__)

# --------------------------------------------------------------------------- #
# 导航与页面元信息
# --------------------------------------------------------------------------- #
NAV_GROUPS = [
    {
        "label": "总览",
        "items": [
            {"key": "stats", "href": "/stats", "title": "仪表台"},
        ],
    },
    {
        "label": "识别",
        "items": [
            {"key": "img_predict", "href": "/detect", "title": "图片识别"},
            {"key": "video_predict", "href": "/video", "title": "视频分析"},
            {"key": "camera_predict", "href": "/camera", "title": "摄像头"},
        ],
    },
    {
        "label": "历史记录",
        "items": [
            {"key": "img_records", "href": "/records/images", "title": "图片记录"},
            {"key": "video_records", "href": "/records/videos", "title": "视频记录"},
            {"key": "camera_records", "href": "/records/cameras", "title": "摄像头记录"},
        ],
    },
    {
        "label": "分析验证",
        "dataset": True,
        "items": [
            {"key": "samples", "href": "/samples", "title": "验证集评测"},
        ],
    },
    {
        "label": "系统管理",
        "items": [
            {"key": "user_manage", "href": "/admin/users", "title": "用户管理", "admin": True},
            {"key": "settings", "href": "/settings", "title": "系统设置"},
        ],
    },
    {
        "label": "个人中心",
        "items": [
            {"key": "personal", "href": "/personal", "title": "个人中心"},
        ],
    },
]

PAGE_META = {
    "img_predict": {"group": "识别", "title": "图片识别",
                    "sub": "单张看清检测、矫正、识别三步，或多张一次批量处理"},
    "video_predict": {"group": "识别", "title": "视频分析",
                      "sub": "按关键帧抽样识别视频中的车牌，并按车牌号去重"},
    "camera_predict": {"group": "识别", "title": "摄像头",
                       "sub": "本机摄像头实时抓帧识别，命中车牌自动写入记录"},
    "img_records": {"group": "历史记录", "title": "图片记录",
                    "sub": "单张、批量与评测产生的图片识别结果"},
    "video_records": {"group": "历史记录", "title": "视频记录",
                      "sub": "每次视频分析的车牌汇总与原视频"},
    "camera_records": {"group": "历史记录", "title": "摄像头记录",
                       "sub": "摄像头实时识别时的抓拍结果"},
    "stats": {"group": "总览", "title": "仪表台",
              "sub": "识别量、类型构成、来源与质量的一页概览"},
    "samples": {"group": "分析验证", "title": "验证集评测",
                "sub": "抽样验证集图片，把预测与文件名真值逐字符对齐"},
    "user_manage": {"group": "系统管理", "title": "用户管理",
                    "sub": "新增、编辑与删除账号，分配管理员权限"},
    "settings": {"group": "系统管理", "title": "系统设置",
                 "sub": "个人识别参数、数据集开关、全站配额与模型权重"},
    "personal": {"group": "个人中心", "title": "个人中心",
                 "sub": "资料、登录密码与使用量"},
}

SOURCE_LABELS = {
    "upload": "单张上传",
    "batch": "批量识别",
    "video": "视频识别",
    "sample": "验证集评测",
    "camera": "摄像头",
}

CONF_LABELS = ["< 0.6", "0.6+", "0.7+", "0.8+", "0.9+"]

# 记录页分组：一个页面只对应一组来源
RECORD_GROUPS = {
    "images": ("upload", "batch", "sample"),
    "videos": ("video",),
    "cameras": ("camera",),
}


# --------------------------------------------------------------------------- #
# 共享上下文与模板过滤器
# --------------------------------------------------------------------------- #
@pages.app_context_processor
def inject_site():
    runtime = services.user_settings()
    engine_box = current_app.extensions["engine"]
    user = g.get("user")
    is_admin = (user or {}).get("role") == "admin"
    dataset_on = services.dataset_enabled()
    return {
        "nav_groups": NAV_GROUPS if dataset_on else [g for g in NAV_GROUPS if not g.get("dataset")],
        "page_meta": PAGE_META,
        "active_page": request.endpoint.split(".")[-1] if request.endpoint else "",
        "source_labels": SOURCE_LABELS,
        "evaluation": services.read_json(config.EVALUATION_PATH) or {},
        "dataset": services.read_json(config.DATASET_SUMMARY) or {},
        "dataset_enabled": dataset_on,
        "limits": services.settings_limits(),
        "csrf_token": csrf_token,
        "user": user,
        "is_admin": is_admin,
        "site": {
            "version": current_app.extensions["app_version"],
            "conf_threshold": runtime["conf_threshold"],
            "save_history": runtime["save_history"],
            "video_step": runtime["video_step"],
            "video_max_frames": runtime["video_max_frames"],
            "weights_ready": config.is_ready(),
            "engine_loaded": bool(getattr(engine_box, "loaded", True)),
            "engine_warming": bool(getattr(engine_box, "warming", False)),
        },
    }


@pages.app_template_filter("ms")
def fmt_ms(value) -> str:
    """毫秒 -> 易读耗时。"""
    try:
        number = float(value or 0)
    except (TypeError, ValueError):
        return "—"
    return f"{number / 1000:.2f} s" if number >= 1000 else f"{number:.0f} ms"


@pages.app_template_filter("dt")
def fmt_dt(value) -> str:
    """ISO 时间 -> YYYY-MM-DD HH:MM。"""
    return str(value or "").replace("T", " ")[:16]


@pages.app_template_filter("conf")
def fmt_conf(value) -> str:
    try:
        return f"{float(value or 0) * 100:.1f}%"
    except (TypeError, ValueError):
        return "—"


# --------------------------------------------------------------------------- #
# 认证页面（未登录可访问）
# --------------------------------------------------------------------------- #
@pages.get("/login")
def login():
    if g.get("user") is not None:
        return redirect(url_for("pages.stats"))
    return render_template("login.html", error=None, username="")


@pages.post("/login")
def login_submit():
    error = None
    username = (request.form.get("username") or "").strip()
    if not csrf_valid():
        error = "页面已过期，请刷新后重试"
    else:
        try:
            user = services.auth().verify_user(username, request.form.get("password"))
        except AuthError as exc:
            error = exc.message
            services.audit("login_failed", username=username, detail=error)
        else:
            _establish_session(user)
            services.audit("login", user=user, detail="web")
            target = request.form.get("next") or url_for("pages.stats")
            # 只允许站内跳转，防止开放重定向
            if not str(target).startswith("/"):
                target = url_for("pages.stats")
            return redirect(target)
    return render_template("login.html", error=error, username=username), 401


@pages.get("/register")
def register():
    if g.get("user") is not None:
        return redirect(url_for("pages.stats"))
    return render_template("register.html", error=None, username="")


@pages.post("/register")
def register_submit():
    error = None
    username = (request.form.get("username") or "").strip()
    if not csrf_valid():
        error = "页面已过期，请刷新后重试"
    elif request.form.get("password") != request.form.get("password2"):
        error = "两次输入的密码不一致"
    else:
        try:
            user = services.auth().create_user(username, request.form.get("password"))
        except AuthError as exc:
            error = exc.message
        else:
            _establish_session(user)
            services.audit("register", user=user)
            return redirect(url_for("pages.stats"))
    return render_template("register.html", error=error, username=username), 400


def _establish_session(user: dict) -> None:
    """登录 / 注册成功后重建会话：换新会话防会话固定，并轮换 CSRF token。"""
    session.clear()
    session["uid"] = user["id"]
    csrf_token()


@pages.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("pages.login"))


# --------------------------------------------------------------------------- #
# 业务页面（登录后由 __init__.py 的 before_request 统一守卫）
# --------------------------------------------------------------------------- #
@pages.get("/")
def index():
    return redirect(url_for("pages.stats"))


def _rows_to_view(records: list[dict]) -> list[dict]:
    """记录行 -> 模板视图（统一字段名，并补上可直接访问的媒体 URL）。"""
    items = []
    for row in records:
        texts = row.get("texts") or []
        items.append({
            "id": row["id"],
            "texts": texts,
            "plate": texts[0] if texts else "",
            "conf": float(row.get("rec_conf") or 0),
            "det_conf": float(row.get("det_conf") or 0),
            "source": row.get("source", ""),
            "source_label": SOURCE_LABELS.get(row.get("source"), row.get("source")),
            "filename": row.get("filename", ""),
            "plate_type": row.get("plate_type", ""),
            "plate_type_label": PLATE_TYPE_LABELS.get(row.get("plate_type", ""), ""),
            "time": row.get("created_at", ""),
            "latency_ms": float(row.get("latency_ms") or 0),
            "num_plates": int(row.get("num_plates") or 0),
            "thumb_url": f"/media/{row['thumb']}" if row.get("thumb") else "",
            "input_url": _public_url(row.get("input_ref")),
            "output_url": _public_url(row.get("output_ref")),
            "ground_truth": row.get("ground_truth", ""),
            "correct": row.get("correct"),
            "records_href": _record_href(row.get("source", "")),
        })
    return items


def _record_href(source: str) -> str:
    """记录来源 -> 对应的记录页地址。"""
    if source == "video":
        return "/records/videos"
    if source == "camera":
        return "/records/cameras"
    return "/records/images"


def _public_url(relpath: str) -> str:
    """相对 outputs 的路径 -> 浏览器可访问的 URL（统一走 /media/<path>）。"""
    return f"/media/{relpath}" if relpath else ""


@pages.get("/detect")
def img_predict():
    return render_template(
        "img_predict.html",
        max_batch=int(services.user_settings().get("batch_max_files", 24)),
        evaluation=evaluation_context(),
    )


def evaluation_context() -> dict:
    return services.read_json(config.EVALUATION_PATH) or {}


@pages.get("/video")
def video_predict():
    return render_template("video_predict.html", values=services.user_settings())


@pages.get("/camera")
def camera_predict():
    return render_template("camera_predict.html", values=services.user_settings())


RECORD_PATHS = {"images": "/records/images", "videos": "/records/videos", "cameras": "/records/cameras"}


def _records_page(kind: str):
    """三类记录页共用一份模板：只有媒体形态与来源分组不同。"""
    group = RECORD_GROUPS[kind]
    active_type = request.args.get("type", "")
    if active_type not in PLATE_TYPE_LABELS:
        active_type = ""
    rows = _rows_to_view(services.store().list_by_sources(
        group, user_id=g.user["id"], limit=200, plate_type=active_type,
    ))
    base = RECORD_PATHS[kind]
    type_filters = [{"key": "", "label": "全部", "href": base}] + [
        {"key": key, "label": label, "href": f"{base}?type={key}"}
        for key, label in PLATE_TYPE_LABELS.items()
    ]
    return render_template(
        "records.html",
        kind=kind,
        sources=[{"key": key, "label": SOURCE_LABELS[key]} for key in group],
        records=rows,
        total=len(rows),
        active_type=active_type,
        type_filters=type_filters,
    )


@pages.get("/records/images")
def img_records():
    return _records_page("images")


@pages.get("/records/videos")
def video_records():
    return _records_page("videos")


@pages.get("/records/cameras")
def camera_records():
    return _records_page("cameras")


@pages.get("/stats")
def stats():
    data = services.store().stats(user_id=g.user["id"])
    daily = _with_pct(data["daily"])
    sources = _source_rows(data["by_source"])
    # 统计看板已并入首页：顶部四项分别覆盖总量（含今日）、密度、来源与质量
    total = data["total_records"] or 0
    summary = {
        "plates_per_record": round(data["total_plates"] / total, 1) if total else 0,
        "top_source": sources[0] if sources else None,
        "accuracy": data.get("accuracy"),
    }
    recent = _rows_to_view(services.store().list_by_sources(
        ("upload", "batch", "video", "camera"), user_id=g.user["id"], limit=6,
    ))
    return render_template(
        "stats.html",
        stats=data,
        summary=summary,
        daily=daily,
        conf_rows=_conf_rows(data["conf_hist"]),
        sources=sources,
        type_rows=_type_rows(data.get("by_plate_type", {})),
        top_plates=data["top_plates"],
        recent=recent,
        has_data=bool(data["total_records"]),
    )


@pages.get("/samples")
def samples():
    return render_template(
        "samples.html",
        total_samples=_count_val_samples(),
        total_rec_samples=_count_rec_samples(),
        evaluation=evaluation_context(),
    )


@pages.get("/admin/users")
def user_manage():
    if (g.user or {}).get("role") != "admin":
        return redirect(url_for("pages.stats"))
    return render_template("user_manage.html", users=services.auth().list_users())


SETTINGS_TABS = ("identify", "video", "models", "dataset", "admin", "about")


def _settings_tab(default: str = "identify") -> str:
    """当前二级菜单：表单字段优先，其次 URL，最后回落到默认分区。"""
    tab = request.form.get("tab") or request.args.get("tab") or ""
    if tab not in SETTINGS_TABS:
        tab = default
    if tab == "admin" and (g.user or {}).get("role") != "admin":
        tab = "identify"
    return tab


@pages.get("/settings")
def settings():
    store = current_app.extensions["settings"]
    saved = request.args.get("saved") == "1"
    admin_saved = request.args.get("admin_saved") == "1"
    defaults_action = request.args.get("defaults") or ""
    return render_template(
        "system_settings.html",
        values=services.user_settings(),
        models=_model_files(),
        admin=store.admin(),
        defaults=store.get(),
        saved=saved,
        admin_saved=admin_saved,
        defaults_action=defaults_action,
        active_tab=_settings_tab("admin" if admin_saved or defaults_action else "identify"),
    )


def _model_files() -> list[dict]:
    """models/ 目录下的全部 .pt 权重（含是否为预置模型）。"""
    defaults = {config.DET_WEIGHTS.name, config.REC_WEIGHTS.name}
    items = []
    for path in sorted(config.MODEL_DIR.glob("*.pt")) if config.MODEL_DIR.exists() else []:
        stat = path.stat()
        items.append({
            "name": path.name,
            "size_mb": round(stat.st_size / 1024 / 1024, 2),
            "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            "is_default": path.name in defaults,
        })
    return items


@pages.post("/settings")
def settings_save():
    """表单提交：保存当前用户的识别参数（与服务端校验同一套规则）。"""
    patch = {
        "conf_threshold": request.form.get("conf_threshold"),
        "det_imgsz": request.form.get("det_imgsz"),
        "max_plates": request.form.get("max_plates"),
        "pad_ratio": request.form.get("pad_ratio"),
        "auto_deskew": request.form.get("auto_deskew") == "on",
        "draw_conf": request.form.get("draw_conf") == "on",
        "save_history": request.form.get("save_history") == "on",
        "batch_max_files": request.form.get("batch_max_files"),
        "video_step": request.form.get("video_step"),
        "video_max_frames": request.form.get("video_max_frames"),
    }
    updated = services.auth().update_settings(g.user["id"], patch)

    engine_box = current_app.extensions["engine"]
    if getattr(engine_box, "loaded", False):
        engine_box.get().conf_threshold = float(updated["conf_threshold"])
    return redirect(url_for("pages.settings", saved="1", tab=_settings_tab()))


@pages.post("/settings/admin")
def settings_admin_save():
    """管理员：数据集开关 + 普通账号的参数上限。"""
    if (g.user or {}).get("role") != "admin":
        return redirect(url_for("pages.settings"))
    current_app.extensions["settings"].update_admin({
        "dataset_enabled": request.form.get("dataset_enabled") == "on",
        "cap_max_plates": request.form.get("cap_max_plates"),
        "cap_batch_max_files": request.form.get("cap_batch_max_files"),
        "cap_video_max_frames": request.form.get("cap_video_max_frames"),
    })
    services.audit(
        "admin_settings_update",
        detail=(
            f"dataset_enabled={request.form.get('dataset_enabled') == 'on'}, "
            f"cap_max_plates={request.form.get('cap_max_plates')}, "
            f"cap_batch_max_files={request.form.get('cap_batch_max_files')}, "
            f"cap_video_max_frames={request.form.get('cap_video_max_frames')}"
        ),
    )
    return redirect(url_for("pages.settings", admin_saved="1", tab="admin"))


@pages.post("/settings/admin/defaults")
def settings_admin_defaults():
    """管理员：直接编辑全站默认参数、同步当前参数，或恢复内置默认值。"""
    if (g.user or {}).get("role") != "admin":
        return redirect(url_for("pages.settings"))
    store = current_app.extensions["settings"]
    action = request.form.get("action") or "save"
    if action == "reset":
        store.reset()
        services.audit("admin_defaults_reset")
        return redirect(url_for("pages.settings", defaults="reset", tab="admin"))

    if action == "copy":
        base = store.get()
        runtime = services.auth().get_settings(g.user["id"], base)
        store.update({key: runtime.get(key, base[key]) for key in store.DEFAULTS})
        services.audit("admin_defaults_copy")
        return redirect(url_for("pages.settings", defaults="copy", tab="admin"))

    store.update({
        "conf_threshold": request.form.get("conf_threshold"),
        "det_imgsz": request.form.get("det_imgsz"),
        "max_plates": request.form.get("max_plates"),
        "pad_ratio": request.form.get("pad_ratio"),
        "auto_deskew": request.form.get("auto_deskew") == "on",
        "draw_conf": request.form.get("draw_conf") == "on",
        "save_history": request.form.get("save_history") == "on",
        "batch_max_files": request.form.get("batch_max_files"),
        "video_step": request.form.get("video_step"),
        "video_max_frames": request.form.get("video_max_frames"),
    })
    services.audit("admin_defaults_update")
    return redirect(url_for("pages.settings", defaults="saved", tab="admin"))


@pages.get("/personal")
def personal():
    uid = g.user["id"]
    data = services.store().stats(user_id=uid)
    return render_template("personal.html", profile=g.user, stats=data)


# 旧地址兼容：统一重定向到新的信息架构，避免收藏夹与旧链接失效
_LEGACY_REDIRECTS = {
    "dashboard_legacy": ("/dashboard", "/stats"),
    "img_predict_legacy": ("/img-predict", "/detect"),
    "batch_legacy": ("/batch", "/detect?mode=batch"),
    "video_predict_legacy": ("/video-predict", "/video"),
    "camera_predict_legacy": ("/camera-predict", "/camera"),
    "img_records_legacy": ("/img-records", "/records/images"),
    "video_records_legacy": ("/video-records", "/records/videos"),
    "camera_records_legacy": ("/camera-records", "/records/cameras"),
    "history_legacy": ("/history", "/records/images"),
    "user_manage_legacy": ("/user-manage", "/admin/users"),
}


def _register_legacy(endpoint: str, old: str, new: str) -> None:
    def view():
        return redirect(new, code=301)

    pages.add_url_rule(old, endpoint, view, methods=["GET"])


for _endpoint, (_old, _new) in _LEGACY_REDIRECTS.items():
    _register_legacy(_endpoint, _old, _new)


# --------------------------------------------------------------------------- #
# 会话式认证接口（供外部脚本调用，返回结构 {code, message, data}）
# --------------------------------------------------------------------------- #
@pages.post("/api/login")
def compat_login():
    payload = request.get_json(silent=True) or {}
    username = str(payload.get("username") or "").strip()
    password = payload.get("password") or ""
    if not username or not password:
        return jsonify({"code": 1, "message": "用户名和密码不能为空"})
    try:
        user = services.auth().verify_user(username, password)
    except AuthError as exc:
        services.audit("login_failed", username=username, detail=exc.message)
        return jsonify({"code": 1, "message": exc.message})
    _establish_session(user)
    services.audit("login", user=user, detail="api")
    return jsonify({
        "code": 0,
        "message": "登录成功",
        "data": {"token": session.get("csrf") or "", "role": user.get("role") or "user"},
    })


@pages.post("/api/register")
def compat_register():
    payload = request.get_json(silent=True) or {}
    username = str(payload.get("username") or "").strip()
    password = payload.get("password") or ""
    if payload.get("password2") not in (None, "") and payload.get("password2") != password:
        return jsonify({"code": 1, "message": "两次输入的密码不一致"})
    try:
        user = services.auth().create_user(username, password)
    except AuthError as exc:
        return jsonify({"code": 1, "message": exc.message})
    _establish_session(user)
    services.audit("register", user=user, detail="api")
    return jsonify({"code": 0, "message": "注册成功", "data": {"token": session.get("csrf") or ""}})


@pages.get("/api/user/me")
def compat_current_user():
    user = g.user or {}
    return jsonify({
        "code": 0,
        "data": {
            "id": user.get("id"),
            "username": user.get("username") or "",
            "name": user.get("name") or user.get("username") or "",
            "sex": user.get("sex") or "",
            "email": user.get("email") or "",
            "tel": user.get("tel") or "",
            "role": user.get("role") or "user",
            "avatar": "",
            "create_time": user.get("created_at") or "",
            "profile_complete": bool(user.get("name")),
        },
    })


@pages.post("/api/logout")
def compat_logout():
    session.clear()
    return jsonify({"code": 0, "message": "已退出登录"})


@pages.get("/media/<path:relpath>")
def media(relpath: str):
    return send_from_directory(str(config.OUTPUT_DIR), relpath, max_age=3600)


# --------------------------------------------------------------------------- #
# 数据整理
# --------------------------------------------------------------------------- #
def _count_val_samples() -> int:
    try:
        return len([
            name for name in os.listdir(services.val_dir())
            if name.lower().endswith(services.IMAGE_EXTS)
        ])
    except OSError:
        return 0


def _count_rec_samples() -> int:
    """识别验证集（裁剪车牌）的样本数，直接数 tsv 行。"""
    try:
        with open(config.REC_VAL_LABELS, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def _with_pct(daily: list[dict]) -> list[dict]:
    """给每日计数补一个相对高度，供模板直接画柱状图。"""
    peak = max([item["count"] for item in daily], default=0) or 1
    return [{**item, "pct": max(2, round(item["count"] / peak * 100))} for item in daily]


def _source_rows(by_source: dict) -> list[dict]:
    rows = [
        {"label": SOURCE_LABELS.get(key, key), "count": count}
        for key, count in (by_source or {}).items()
    ]
    rows.sort(key=lambda row: -row["count"])
    peak = max([row["count"] for row in rows], default=0) or 1
    total = sum(row["count"] for row in rows)
    for row in rows:
        row["pct"] = round(row["count"] / peak * 100)
        row["share"] = round(row["count"] / total * 100, 1) if total else 0
    return rows


def _type_rows(by_type: dict) -> list[dict]:
    """车牌类型构成（燃油 / 新能源 / 大型车 / 其他），按固定顺序展示。"""
    rows = [
        {"key": key, "label": label, "count": int(by_type.get(key, 0) or 0)}
        for key, label in PLATE_TYPE_LABELS.items()
    ]
    peak = max([row["count"] for row in rows], default=0) or 1
    total = sum(row["count"] for row in rows)
    for row in rows:
        row["pct"] = round(row["count"] / peak * 100)
        row["share"] = round(row["count"] / total * 100, 1) if total else 0
    return rows


def _conf_rows(hist: list) -> list[dict]:
    values = list(hist or [])[: len(CONF_LABELS)]
    values += [0] * (len(CONF_LABELS) - len(values))
    peak = max(values, default=0) or 1
    return [
        {"label": label, "count": count, "pct": max(2, round(count / peak * 100))}
        for label, count in zip(CONF_LABELS, values)
    ]
