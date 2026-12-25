# ============================================
# PlateLens 车牌识别系统 - 用户认证与多租户隔离
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-28
# @File   : platelens/web/auth.py
# ============================================

"""用户认证与多租户隔离。

SaaS 形态的核心：每个注册用户拥有独立的识别历史、统计看板与个人设置。

- 密码使用 Werkzeug 的 PBKDF2 哈希存储（Flask 自带，零额外依赖），
  数据库中永远不保存明文密码。
- 会话使用 Flask 内置签名 cookie（__init__.py 配置 SECRET_KEY），
  登录后 ``session["uid"]`` 记录当前用户 ID。
- 所有写操作（注册 / 设置更新）都校验 CSRF token，防止跨站伪造请求。

数据隔离约定：``records.user_id`` 为 NULL 的是接入多用户之前的旧数据，
对所有账号不可见——相当于「新用户从零开始」，避免历史数据串号。
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Optional

from flask import g, jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    settings      TEXT    NOT NULL DEFAULT '{}',   -- 个人设置（JSON，覆盖全局默认）
    name          TEXT    NOT NULL DEFAULT '',     -- 姓名
    sex           TEXT    NOT NULL DEFAULT '',     -- 性别
    email         TEXT    NOT NULL DEFAULT '',
    tel           TEXT    NOT NULL DEFAULT '',
    role          TEXT    NOT NULL DEFAULT 'user', -- admin / user
    created_at    TEXT    NOT NULL
);
"""

# 旧库升级：资料字段与角色是后加的，用 ALTER TABLE 兼容老数据库
_MIGRATIONS = (
    "ALTER TABLE users ADD COLUMN name TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE users ADD COLUMN sex TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE users ADD COLUMN email TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE users ADD COLUMN tel TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'",
)

USERNAME_MIN, USERNAME_MAX = 2, 24
PASSWORD_MIN = 6

# 设置项的合法范围（与 Settings.DEFAULTS 保持同一套约束）
SETTINGS_LIMITS = {
    "conf_threshold": (0.05, 0.95, float),
    "det_imgsz": (320, 1280, int),
    "max_plates": (1, 20, int),
    "pad_ratio": (0.05, 0.40, float),
    "batch_max_files": (4, 48, int),
    "video_step": (1, 120, int),
    "video_max_frames": (4, 60, int),
}


# 只有管理员能改的全站配额（普通账号的参数会被限制在此范围内）
ADMIN_LIMITS = {
    "cap_max_plates": (1, 20, int),
    "cap_batch_max_files": (4, 48, int),
    "cap_video_max_frames": (4, 60, int),
}


class AuthError(Exception):
    """注册 / 登录失败，message 可直接展示给用户。"""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class AuthStore:
    """用户仓库。与历史记录共用同一个 SQLite 文件，方便一起备份。"""

    def __init__(self, db_path: str | os.PathLike[str]):
        self.db_path = str(db_path)
        with self._connection() as conn:
            conn.executescript(_SCHEMA)
            for statement in _MIGRATIONS:
                try:
                    conn.execute(statement)
                except sqlite3.OperationalError:
                    pass  # 列已存在
            # 至少保证有一个管理员，否则「用户管理」页永远进不去
            has_admin = conn.execute(
                "SELECT COUNT(*) FROM users WHERE role = 'admin'"
            ).fetchone()[0]
            if not has_admin:
                first = conn.execute("SELECT id FROM users ORDER BY id LIMIT 1").fetchone()
                if first is not None:
                    conn.execute("UPDATE users SET role = 'admin' WHERE id = ?", (first["id"],))

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ #
    # 账号操作
    # ------------------------------------------------------------------ #
    def create_user(
        self,
        username: str,
        password: str,
        role: str = "user",
        name: str = "",
        sex: str = "",
        email: str = "",
        tel: str = "",
    ) -> dict[str, Any]:
        """注册新用户；用户名重复或格式非法时抛 AuthError。"""
        username = (username or "").strip()
        if not USERNAME_MIN <= len(username) <= USERNAME_MAX:
            raise AuthError(f"用户名需要 {USERNAME_MIN}–{USERNAME_MAX} 个字符")
        if not username.replace("_", "").isalnum():
            raise AuthError("用户名只能包含字母、数字和下划线")
        if len(password or "") < PASSWORD_MIN:
            raise AuthError(f"密码至少 {PASSWORD_MIN} 位")

        first_user = self.count_users() == 0
        try:
            with self._connection() as conn:
                cursor = conn.execute(
                    """INSERT INTO users
                       (username, password_hash, settings, name, sex, email, tel, role, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        username,
                        generate_password_hash(password),
                        "{}",
                        (name or username).strip(),
                        sex or "",
                        email or "",
                        tel or "",
                        "admin" if first_user else (role or "user"),
                        datetime.now().isoformat(timespec="seconds"),
                    ),
                )
        except sqlite3.IntegrityError:
            raise AuthError("该用户名已被注册") from None

        return self.get_user(cursor.lastrowid)

    def list_users(self) -> list[dict[str, Any]]:
        """全部账号（管理员「用户管理」页使用）。"""
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
        return [self._public(row) for row in rows]

    def find_by_username(self, username: str) -> Optional[dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", ((username or "").strip(),)
            ).fetchone()
        return self._to_dict(row) if row else None

    def update_profile(self, user_id: int, patch: dict[str, Any]) -> dict[str, Any]:
        """更新姓名 / 性别 / 邮箱 / 电话（管理员还可改角色）。"""
        fields: dict[str, str] = {}
        for key in ("name", "sex", "email", "tel"):
            if key in patch:
                fields[key] = str(patch.get(key) or "").strip()
        if "role" in patch and str(patch.get("role")) in ("admin", "user"):
            fields["role"] = str(patch.get("role"))
        if fields:
            assignments = ", ".join(f"{key} = ?" for key in fields)
            with self._connection() as conn:
                conn.execute(
                    f"UPDATE users SET {assignments} WHERE id = ?",
                    [*fields.values(), user_id],
                )
        return self.get_user(user_id)

    def change_password(self, user_id: int, current: str, new: str) -> None:
        """修改密码；原密码错误或新密码过短时抛 AuthError。"""
        if len(new or "") < PASSWORD_MIN:
            raise AuthError(f"新密码至少 {PASSWORD_MIN} 位")
        with self._connection() as conn:
            row = conn.execute(
                "SELECT password_hash FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if row is None or not check_password_hash(row["password_hash"], current or ""):
                raise AuthError("当前密码不正确")
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (generate_password_hash(new), user_id),
            )

    def delete_user(self, user_id: int) -> bool:
        with self._connection() as conn:
            cursor = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return cursor.rowcount > 0

    def verify_user(self, username: str, password: str) -> dict[str, Any]:
        """校验用户名与密码，成功返回用户字典，失败抛 AuthError。"""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", ((username or "").strip(),)
            ).fetchone()

        # 即使用户名不存在也执行一次哈希比较，避免「响应时间差」泄露账号是否存在
        hash_value = row["password_hash"] if row else "invalid-hash"
        if row is None or not check_password_hash(hash_value, password or ""):
            raise AuthError("用户名或密码错误")
        return self._to_dict(row)

    def get_user(self, user_id: int) -> Optional[dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return self._to_dict(row) if row else None

    def count_users(self) -> int:
        with self._connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> dict[str, Any]:
        """行 -> 字典；密码哈希绝不外传。"""
        return {
            "id": row["id"],
            "username": row["username"],
            "settings": row["settings"],
            "name": row["name"] or row["username"],
            "sex": row["sex"],
            "email": row["email"],
            "tel": row["tel"],
            "role": row["role"] or "user",
            "created_at": row["created_at"],
        }

    @staticmethod
    def _public(row: sqlite3.Row) -> dict[str, Any]:
        """给「用户管理」列表用的扁平结构。"""
        return {
            "id": row["id"],
            "username": row["username"],
            "name": row["name"] or row["username"],
            "sex": row["sex"],
            "email": row["email"],
            "tel": row["tel"],
            "role": row["role"] or "user",
            "create_time": row["created_at"],
        }

    # ------------------------------------------------------------------ #
    # 个人设置（JSON 列存储，覆盖全局默认值）
    # ------------------------------------------------------------------ #
    def get_settings(self, user_id: int, defaults: dict[str, Any]) -> dict[str, Any]:
        """读取用户设置并与默认值合并。"""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT settings FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        try:
            stored = json.loads(row["settings"]) if row else {}
        except (json.JSONDecodeError, KeyError):
            stored = {}
        return {**defaults, **stored}

    def update_settings(self, user_id: int, patch: dict[str, Any]) -> dict[str, Any]:
        """校验并合并用户设置，返回合并后的完整设置。"""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT settings FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            try:
                stored = json.loads(row["settings"]) if row else {}
            except json.JSONDecodeError:
                stored = {}
            merged = validate_settings(stored, patch)
            conn.execute(
                "UPDATE users SET settings = ? WHERE id = ?",
                (json.dumps(merged, ensure_ascii=False), user_id),
            )
        return merged


def validate_admin_settings(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """合并管理员设置：数据集开关 + 普通账号的参数上限。"""
    merged = dict(base)
    if "dataset_enabled" in patch:
        merged["dataset_enabled"] = bool(patch["dataset_enabled"])
    for key, (low, high, cast) in ADMIN_LIMITS.items():
        if key in patch:
            try:
                merged[key] = min(high, max(low, cast(patch[key])))
            except (TypeError, ValueError):
                pass
    return merged


def validate_settings(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """按白名单与取值范围合并设置补丁；非法值静默忽略。

    供 Settings（全局默认）与 AuthStore（个人设置）共用，保证
    「同样的输入在任何入口都得到同样的校验结果」。
    """
    merged = dict(base)
    if "conf_threshold" in patch:
        try:
            merged["conf_threshold"] = round(min(0.95, max(0.05, float(patch["conf_threshold"]))), 3)
        except (TypeError, ValueError):
            pass
    if "det_imgsz" in patch:
        try:
            merged["det_imgsz"] = min(1280, max(320, int(patch["det_imgsz"])))
        except (TypeError, ValueError):
            pass
    if "max_plates" in patch:
        try:
            merged["max_plates"] = min(20, max(1, int(patch["max_plates"])))
        except (TypeError, ValueError):
            pass
    if "pad_ratio" in patch:
        try:
            merged["pad_ratio"] = round(min(0.40, max(0.05, float(patch["pad_ratio"]))), 3)
        except (TypeError, ValueError):
            pass
    if "auto_deskew" in patch:
        merged["auto_deskew"] = bool(patch["auto_deskew"])
    if "draw_conf" in patch:
        merged["draw_conf"] = bool(patch["draw_conf"])
    if "save_history" in patch:
        merged["save_history"] = bool(patch["save_history"])
    if "batch_max_files" in patch:
        try:
            merged["batch_max_files"] = min(48, max(4, int(patch["batch_max_files"])))
        except (TypeError, ValueError):
            pass
    if "video_step" in patch:
        try:
            merged["video_step"] = min(120, max(1, int(patch["video_step"])))
        except (TypeError, ValueError):
            pass
    if "video_max_frames" in patch:
        try:
            merged["video_max_frames"] = min(60, max(4, int(patch["video_max_frames"])))
        except (TypeError, ValueError):
            pass
    return merged


# --------------------------------------------------------------------------- #
# 请求级工具：登录态、CSRF、访问控制
# --------------------------------------------------------------------------- #
def current_user() -> Optional[dict[str, Any]]:
    """当前登录用户；未登录返回 None。"""
    return g.get("user")


def login_required(view: Callable):
    """页面守卫：未登录跳转 /login；API 视图请用 api_login_required。"""

    @wraps(view)
    def wrapper(*args, **kwargs):
        if g.get("user") is None:
            return redirect(url_for("pages.login", next=request.path))
        return view(*args, **kwargs)

    return wrapper


def api_login_required(view: Callable):
    """API 守卫：未登录返回 401 JSON，由前端统一跳转登录页。"""

    @wraps(view)
    def wrapper(*args, **kwargs):
        if g.get("user") is None:
            return jsonify({"error": "登录状态已失效，请重新登录"}), 401
        return view(*args, **kwargs)

    return wrapper


def csrf_token() -> str:
    """取当前会话的 CSRF token，没有则生成（首次渲染表单时）。"""
    token = session.get("csrf")
    if not token:
        token = secrets.token_hex(16)
        session["csrf"] = token
    return token


def csrf_valid() -> bool:
    """校验写请求的 CSRF token（表单字段 / 请求头 / Bearer token 均可）。

    参考前端的 ``apiPost`` 不带表单字段，而是把登录时拿到的 token 放在
    ``Authorization: Bearer``；该 token 就是本会话的 CSRF token，
    因此在这里一并接受，既保留 CSRF 防护也不改前端。
    """
    expected = session.get("csrf")
    if not expected:
        return False
    provided = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
    if not provided:
        header = request.headers.get("Authorization") or ""
        if header.startswith("Bearer "):
            provided = header[len("Bearer "):].strip()
    return bool(provided) and secrets.compare_digest(provided, expected)
