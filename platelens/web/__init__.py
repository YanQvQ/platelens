# ============================================
# PlateLens 车牌识别系统 - Flask 应用工厂：装配引擎、历史库、运行期设置与路由
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-27
# @File   : platelens/web/__init__.py
# ============================================

"""Flask 应用工厂：装配引擎、历史库、运行期设置与路由。

引擎采用「懒加载」：服务启动瞬间不会加载 PyTorch / YOLO 权重，
第一个真正需要推理的请求到来时才初始化，避免启动耗时过长。
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from typing import Any, Optional

from flask import Flask, g, jsonify, redirect, request, session

from .. import __version__, config
from ..engine import PlateRecognizer
from ..storage import HistoryStore
from .auth import AuthStore, csrf_valid, validate_admin_settings, validate_settings


class LazyEngine:
    """线程安全的模型懒加载包装器。"""

    def __init__(self, factory=None):
        self._factory = factory or PlateRecognizer
        self._engine: Optional[PlateRecognizer] = None
        self._lock = threading.Lock()
        self._warming = False

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    @property
    def warming(self) -> bool:
        """是否正在后台预热（尚未加载完成）。"""
        return self._warming and not self.loaded

    def warm(self) -> bool:
        """后台线程预热模型，避免首个识别请求等待数秒。返回是否启动了预热。"""
        if self.loaded or self._warming or not self.configured():
            return False
        self._warming = True
        threading.Thread(target=self._warm, name="platelens-warm", daemon=True).start()
        return True

    def _warm(self) -> None:
        try:
            self.get()
        except Exception:      # 预热失败不阻塞服务，首个识别请求会再次尝试
            pass
        finally:
            self._warming = False

    def get(self) -> PlateRecognizer:
        """获取引擎实例，必要时初始化（可能耗时数秒）。"""
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is None:
                self._engine = self._factory()
            return self._engine

    def configured(self) -> bool:
        """权重是否齐备。"""
        return config.is_ready()


class Settings:
    """运行期可调参数，持久化到 outputs/settings.json。

    分两层：``DEFAULTS`` 是每个账号的默认参数（个人可覆盖），
    ``ADMIN_DEFAULTS`` 是只有管理员能改的全站开关与配额上限。
    """

    DEFAULTS = {
        "conf_threshold": config.DEFAULT_CONF,
        "det_imgsz": config.DET_IMG_SIZE,
        "max_plates": 8,
        "pad_ratio": 0.20,
        "auto_deskew": True,
        "draw_conf": True,
        "save_history": True,
        "batch_max_files": 24,
        "video_step": config.DEFAULT_VIDEO_STEP,
        "video_max_frames": config.VIDEO_MAX_FRAMES,
    }

    ADMIN_DEFAULTS = {
        "dataset_enabled": False,
        "cap_max_plates": 20,
        "cap_batch_max_files": 48,
        "cap_video_max_frames": 60,
    }

    def __init__(self, path: str | os.PathLike[str] = config.SETTINGS_PATH):
        self.path = str(path)
        self._lock = threading.Lock()
        self._data = {**self.DEFAULTS, **self.ADMIN_DEFAULTS}
        self._load()

    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as f:
                stored = json.load(f)
            for key in self._data:
                if key in stored:
                    self._data[key] = stored[key]
        except (OSError, json.JSONDecodeError):
            pass

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def get(self) -> dict[str, Any]:
        """每个账号可继承的默认参数（不含管理员专用键）。"""
        with self._lock:
            return {key: self._data[key] for key in self.DEFAULTS}

    def admin(self) -> dict[str, Any]:
        """全站开关与配额上限，只有管理员能写。"""
        with self._lock:
            return {key: self._data[key] for key in self.ADMIN_DEFAULTS}

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        """校验并更新全站默认参数；非法值会被忽略。"""
        with self._lock:
            self._data = validate_settings(self._data, patch)
            self._save()
            return {key: self._data[key] for key in self.DEFAULTS}

    def update_admin(self, patch: dict[str, Any]) -> dict[str, Any]:
        """更新数据集开关与配额上限。"""
        with self._lock:
            self._data = validate_admin_settings(self._data, patch)
            self._save()
            return {key: self._data[key] for key in self.ADMIN_DEFAULTS}

    def reset(self) -> dict[str, Any]:
        """恢复内置默认值（含管理员开关与配额）。"""
        with self._lock:
            self._data = {**self.DEFAULTS, **self.ADMIN_DEFAULTS}
            self._save()
            return {key: self._data[key] for key in self.DEFAULTS}


def _load_or_create_secret_key(path: str) -> str:
    """会话签名密钥：首次启动随机生成并落盘，重启后用户仍保持登录。"""
    try:
        with open(path, encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key
    except OSError:
        pass
    key = secrets.token_hex(32)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(key)
    return key


# 无需登录即可访问的路径前缀（静态资源与健康检查）
_PUBLIC_PREFIXES = ("/static/",)
# 参考项目页面使用的登录/注册接口（前端在未登录时调用）
_PUBLIC_PATHS = ("/login", "/register", "/api/login", "/api/register", "/api/health")
# 这些接口由登录页直接 POST，天然没有 CSRF token
_CSRF_EXEMPT = ("/api/login", "/api/register")


def _is_public(path: str) -> bool:
    return path.startswith(_PUBLIC_PREFIXES) or path in _PUBLIC_PATHS


def create_app(
    engine: Optional[LazyEngine | PlateRecognizer] = None,
    db_path: Optional[str] = None,
    settings_path: Optional[str] = None,
) -> Flask:
    """创建 Flask 应用。

    参数仅供测试注入自定义引擎 / 临时数据库；正常启动时全部使用默认值。
    """
    config.ensure_dirs()

    app = Flask(
        __name__,
        static_folder="static",
        template_folder="templates",
    )
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
    app.config["JSON_AS_ASCII"] = False  # 中文直接输出，便于调试
    app.json.ensure_ascii = False
    # 会话安全：签名 cookie、禁止 JS 读取、跨站 POST 不携带 cookie（配合 CSRF token）
    app.secret_key = _load_or_create_secret_key(str(config.SECRET_KEY_PATH))
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    if engine is None:
        engine = LazyEngine()
    elif isinstance(engine, PlateRecognizer):
        engine = LazyEngine(factory=lambda: engine)

    app.extensions["engine"] = engine
    app.extensions["store"] = HistoryStore(db_path or config.DB_PATH)
    app.extensions["settings"] = Settings(settings_path or config.SETTINGS_PATH)
    app.extensions["auth"] = AuthStore(db_path or config.DB_PATH)
    app.extensions["app_version"] = __version__

    @app.before_request
    def access_control():
        """集中式访问控制：加载当前用户、放行公开路径、校验 CSRF。

        - 未登录访问页面 → 跳转 /login；未登录调用 API → 401 JSON。
        - 登录后的所有写请求（POST / PUT / PATCH / DELETE）都必须携带有效 CSRF token。
        """
        g.user = None
        uid = session.get("uid")
        if uid is not None:
            g.user = app.extensions["auth"].get_user(uid)
        if _is_public(request.path):
            # 公开路径也要带上 g.user：登录页需要据此把已登录用户跳回 dashboard
            return None
        if g.user is None:
            if request.path.startswith("/api/"):
                return jsonify({"message": "登录状态已失效，请重新登录"}), 401
            return redirect("/login")
        if (
            request.method in ("POST", "PUT", "PATCH", "DELETE")
            and request.path not in _CSRF_EXEMPT
            and not csrf_valid()
        ):
            return jsonify({"message": "CSRF 校验失败，请刷新页面重试"}), 403
        return None

    from .api import api
    from .pages import pages
    from .services import register_error_handlers

    register_error_handlers(app)
    app.register_blueprint(pages)
    app.register_blueprint(api)

    return app


__all__ = ["create_app", "LazyEngine", "Settings"]
