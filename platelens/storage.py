# ============================================
# PlateLens 车牌识别系统 - 识别历史存储（SQLite）
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-10-27
# @File   : platelens/storage.py
# ============================================

"""识别历史存储（SQLite）。

每次识别（单图 / 批量 / 视频）都会落一条记录，用于历史列表、统计看板与导出。
数据库默认位于 ``outputs/platelens.db``，测试时可传入临时路径。
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Optional

from . import config

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS records (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    source      TEXT    NOT NULL,          -- upload / batch / video / sample
    filename    TEXT    NOT NULL DEFAULT '',
    texts       TEXT    NOT NULL DEFAULT '[]',  -- JSON 数组，一张图里的所有车牌
    best_text   TEXT    NOT NULL DEFAULT '',
    det_conf    REAL    NOT NULL DEFAULT 0,
    rec_conf    REAL    NOT NULL DEFAULT 0,
    latency_ms  REAL    NOT NULL DEFAULT 0,
    num_plates  INTEGER NOT NULL DEFAULT 0,
    thumb       TEXT    NOT NULL DEFAULT '',    -- 相对 outputs 的标注图路径
    input_ref   TEXT    NOT NULL DEFAULT '',    -- 相对 outputs 的原图 / 原视频路径
    output_ref  TEXT    NOT NULL DEFAULT '',    -- 相对 outputs 的结果文件（视频等）
    ground_truth TEXT   NOT NULL DEFAULT '',
    correct     INTEGER,                        -- 1 正确 / 0 错误 / NULL 无真值
    user_id     INTEGER,                        -- 归属用户；NULL 为多用户之前的旧数据
    plate_type  TEXT    NOT NULL DEFAULT ''     -- 车牌类型：fuel / new_energy / large / other
);
"""

# 旧库升级：SQLite 用 ALTER TABLE 安全加列（列已存在时忽略异常）
_MIGRATIONS = (
    "ALTER TABLE records ADD COLUMN user_id INTEGER",
    "ALTER TABLE records ADD COLUMN input_ref TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE records ADD COLUMN output_ref TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE records ADD COLUMN plate_type TEXT NOT NULL DEFAULT ''",
)

# 索引必须在迁移（加列）之后建，否则旧库上会报 no such column
_SCHEMA = """
CREATE INDEX IF NOT EXISTS idx_records_created ON records(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_records_text ON records(best_text);
CREATE INDEX IF NOT EXISTS idx_records_user ON records(user_id);
"""

_AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    user_id     INTEGER,                       -- 操作者；未登录（登录失败）时为空
    username    TEXT    NOT NULL DEFAULT '',
    action      TEXT    NOT NULL,              -- login / register / delete_record / ...
    target      TEXT    NOT NULL DEFAULT '',   -- 操作对象：记录 ID、用户名、文件名等
    detail      TEXT    NOT NULL DEFAULT '',
    ip          TEXT    NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_logs(action);
"""


class HistoryStore:
    """识别历史记录仓库。所有查询都按 ``user_id`` 隔离（多用户 SaaS）。"""

    def __init__(self, db_path: str | os.PathLike[str] = config.DB_PATH):
        self.db_path = str(db_path)
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(_CREATE_TABLE)
            for statement in _MIGRATIONS:
                try:
                    conn.execute(statement)
                except sqlite3.OperationalError:
                    pass  # 列已存在
            conn.executescript(_SCHEMA)
            conn.executescript(_AUDIT_SCHEMA)

    # ------------------------------------------------------------------ #
    # 基础操作
    # ------------------------------------------------------------------ #
    @contextmanager
    def _connection(self):
        """每次操作使用独立连接，用完立即关闭（避免 Windows 文件占用）。"""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def add(
        self,
        source: str,
        filename: str,
        plates: list[dict[str, Any]],
        latency_ms: float,
        thumb: str = "",
        ground_truth: str = "",
        correct: Optional[bool] = None,
        user_id: Optional[int] = None,
        input_ref: str = "",
        output_ref: str = "",
    ) -> int:
        """写入一条记录，返回自增 ID。plates 为识别结果字典列表。"""
        texts = [p.get("text", "") for p in plates if p.get("text")]
        best = texts[0] if texts else ""
        # 主车牌的底色类型（有车牌号时优先取第一块有文字的）
        plate_type = next(
            (p.get("plate_type", "") for p in plates if p.get("text")),
            (plates[0].get("plate_type", "") if plates else ""),
        )
        det_conf = max((float(p.get("det_conf", 0)) for p in plates), default=0.0)
        rec_conf = max((float(p.get("rec_conf", 0)) for p in plates), default=0.0)

        with self._connection() as conn:
            cursor = conn.execute(
                """INSERT INTO records
                   (created_at, source, filename, texts, best_text, det_conf,
                    rec_conf, latency_ms, num_plates, thumb, input_ref, output_ref,
                    ground_truth, correct, user_id, plate_type)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    datetime.now().isoformat(timespec="seconds"),
                    source,
                    filename,
                    json.dumps(texts, ensure_ascii=False),
                    best,
                    det_conf,
                    rec_conf,
                    float(latency_ms),
                    len(plates),
                    thumb,
                    input_ref,
                    output_ref,
                    ground_truth,
                    None if correct is None else int(correct),
                    user_id,
                    plate_type,
                ),
            )
            return int(cursor.lastrowid)

    def list_by_sources(
        self,
        sources: tuple[str, ...],
        user_id: Optional[int] = None,
        limit: int = 300,
        plate_type: str = "",
    ) -> list[dict[str, Any]]:
        """按来源集合取记录（新→旧），供「图片 / 视频 / 摄像头记录」页使用。"""
        if not sources:
            return []
        marks = ",".join("?" for _ in sources)
        params: list[Any] = list(sources)
        clause = f"source IN ({marks})"
        if user_id is not None:
            clause += " AND user_id = ?"
            params.append(user_id)
        if plate_type:
            clause += " AND plate_type = ?"
            params.append(plate_type)
        params.append(max(1, int(limit)))
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM records WHERE {clause} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def list(
        self,
        page: int = 1,
        page_size: int = 12,
        query: str = "",
        source: str = "",
        user_id: Optional[int] = None,
        plate_type: str = "",
    ) -> dict[str, Any]:
        """分页查询历史，支持按车牌号 / 文件名模糊搜索、来源与车牌类型过滤。"""
        page = max(1, int(page))
        page_size = max(1, min(int(page_size), 100))

        where: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            where.append("user_id = ?")
            params.append(user_id)
        if query:
            where.append("(filename LIKE ? OR best_text LIKE ? OR texts LIKE ?)")
            keyword = f"%{query}%"
            params.extend([keyword, keyword, keyword])
        if source:
            where.append("source = ?")
            params.append(source)
        if plate_type:
            where.append("plate_type = ?")
            params.append(plate_type)
        clause = ("WHERE " + " AND ".join(where)) if where else ""

        with self._connection() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM records {clause}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"""SELECT * FROM records {clause}
                    ORDER BY id DESC LIMIT ? OFFSET ?""",
                [*params, page_size, (page - 1) * page_size],
            ).fetchall()

        items = [self._row_to_dict(row) for row in rows]
        pages = max(1, (total + page_size - 1) // page_size)
        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "pages": pages,
        }

    def delete(self, record_id: int, user_id: Optional[int] = None) -> bool:
        """删除单条记录（限定属于当前用户），并顺带删掉它的标注图。"""
        with self._connection() as conn:
            if user_id is None:
                row = conn.execute(
                    "SELECT thumb FROM records WHERE id = ?", (record_id,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT thumb FROM records WHERE id = ? AND user_id = ?",
                    (record_id, user_id),
                ).fetchone()
            if row is None:
                return False
            conn.execute(
                "DELETE FROM records WHERE id = ?" + (" AND user_id = ?" if user_id is not None else ""),
                (record_id, user_id) if user_id is not None else (record_id,),
            )
        self._remove_thumb(row["thumb"])
        return True

    def clear(self, user_id: Optional[int] = None) -> int:
        """清空当前用户的全部历史，返回删除条数。"""
        with self._connection() as conn:
            if user_id is None:
                thumbs = [r["thumb"] for r in conn.execute(
                    "SELECT thumb FROM records WHERE thumb != ''"
                ).fetchall()]
                count = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
                conn.execute("DELETE FROM records")
            else:
                thumbs = [r["thumb"] for r in conn.execute(
                    "SELECT thumb FROM records WHERE thumb != '' AND user_id = ?",
                    (user_id,),
                ).fetchall()]
                count = conn.execute(
                    "SELECT COUNT(*) FROM records WHERE user_id = ?", (user_id,)
                ).fetchone()[0]
                conn.execute("DELETE FROM records WHERE user_id = ?", (user_id,))
        for thumb in thumbs:
            self._remove_thumb(thumb)
        return int(count)

    def export_rows(self, user_id: Optional[int] = None) -> list[dict[str, Any]]:
        """导出用：当前用户的全部记录（按时间正序）。"""
        with self._connection() as conn:
            if user_id is None:
                rows = conn.execute("SELECT * FROM records ORDER BY id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM records WHERE user_id = ? ORDER BY id ASC",
                    (user_id,),
                ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    # ------------------------------------------------------------------ #
    # 审计日志
    # ------------------------------------------------------------------ #
    def add_audit(
        self,
        action: str,
        user_id: Optional[int] = None,
        username: str = "",
        target: str = "",
        detail: str = "",
        ip: str = "",
    ) -> int:
        """记录一条敏感操作，返回自增 ID。"""
        with self._connection() as conn:
            cursor = conn.execute(
                """INSERT INTO audit_logs
                   (created_at, user_id, username, action, target, detail, ip)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    datetime.now().isoformat(timespec="seconds"),
                    user_id,
                    username or "",
                    action,
                    target or "",
                    detail or "",
                    ip or "",
                ),
            )
            return int(cursor.lastrowid)

    def list_audit(
        self,
        page: int = 1,
        page_size: int = 20,
        action: str = "",
        user_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """分页查询审计日志（新→旧），支持按动作与操作者过滤。"""
        page = max(1, int(page))
        page_size = max(1, min(int(page_size), 100))

        where: list[str] = []
        params: list[Any] = []
        if action:
            where.append("action = ?")
            params.append(action)
        if user_id is not None:
            where.append("user_id = ?")
            params.append(user_id)
        clause = ("WHERE " + " AND ".join(where)) if where else ""

        with self._connection() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM audit_logs {clause}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"""SELECT * FROM audit_logs {clause}
                    ORDER BY id DESC LIMIT ? OFFSET ?""",
                [*params, page_size, (page - 1) * page_size],
            ).fetchall()

        return {
            "items": [dict(row) for row in rows],
            "total": total,
            "page": page,
            "page_size": page_size,
            "pages": max(1, (total + page_size - 1) // page_size),
        }

    # ------------------------------------------------------------------ #
    # 统计
    # ------------------------------------------------------------------ #
    def stats(self, user_id: Optional[int] = None) -> dict[str, Any]:
        """统计看板数据：总量、今日、准确率、来源分布、近 14 天趋势等。"""
        today = datetime.now().strftime("%Y-%m-%d")
        since = (datetime.now() - timedelta(days=13)).strftime("%Y-%m-%d")
        scope = "WHERE user_id = ?" if user_id is not None else ""
        arg = (user_id,) if user_id is not None else ()

        with self._connection() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM records {scope}", arg).fetchone()[0]
            total_plates = conn.execute(
                f"SELECT COALESCE(SUM(num_plates), 0) FROM records {scope}", arg
            ).fetchone()[0]
            today_count = conn.execute(
                f"SELECT COUNT(*) FROM records {scope} {'AND' if scope else 'WHERE'} created_at LIKE ?",
                [*arg, f"{today}%"],
            ).fetchone()[0]
            avg_latency = conn.execute(
                f"SELECT COALESCE(AVG(latency_ms), 0) FROM records {scope}", arg
            ).fetchone()[0]
            gt_rows = conn.execute(
                f"SELECT correct FROM records {scope} {'AND' if scope else 'WHERE'} correct IS NOT NULL",
                arg,
            ).fetchall()
            source_rows = conn.execute(
                f"""SELECT source, COUNT(*) c FROM records {scope}
                    GROUP BY source ORDER BY c DESC""",
                arg,
            ).fetchall()
            daily_rows = conn.execute(
                f"""SELECT substr(created_at, 1, 10) d, COUNT(*) c FROM records
                    {scope} {'AND' if scope else 'WHERE'} created_at >= ?
                    GROUP BY d ORDER BY d""",
                [*arg, f"{since}T00:00:00"],
            ).fetchall()
            top_rows = conn.execute(
                f"""SELECT best_text, COUNT(*) c FROM records
                    {scope} {'AND' if scope else 'WHERE'} best_text != ''
                    GROUP BY best_text ORDER BY c DESC LIMIT 8""",
                arg,
            ).fetchall()
            type_rows = conn.execute(
                f"""SELECT plate_type, COUNT(*) c FROM records
                    {scope} {'AND' if scope else 'WHERE'} plate_type != ''
                    GROUP BY plate_type""",
                arg,
            ).fetchall()
            conf_row = conn.execute(
                f"""SELECT
                     SUM(CASE WHEN rec_conf < 0.6 THEN 1 ELSE 0 END) AS b1,
                     SUM(CASE WHEN rec_conf >= 0.6 AND rec_conf < 0.7 THEN 1 ELSE 0 END) AS b2,
                     SUM(CASE WHEN rec_conf >= 0.7 AND rec_conf < 0.8 THEN 1 ELSE 0 END) AS b3,
                     SUM(CASE WHEN rec_conf >= 0.8 AND rec_conf < 0.9 THEN 1 ELSE 0 END) AS b4,
                     SUM(CASE WHEN rec_conf >= 0.9 THEN 1 ELSE 0 END) AS b5
                   FROM records {scope}""",
                arg,
            ).fetchone()

        # 补齐近 14 天中没有记录的日期，保证图表横轴连续
        daily_map = {row["d"]: row["c"] for row in daily_rows}
        daily = []
        for offset in range(13, -1, -1):
            day = (datetime.now() - timedelta(days=offset)).strftime("%Y-%m-%d")
            daily.append({"date": day, "count": daily_map.get(day, 0)})

        judged = len(gt_rows)
        correct = sum(1 for row in gt_rows if row["correct"] == 1)

        return {
            "total_records": total,
            "total_plates": int(total_plates),
            "today_records": today_count,
            "avg_latency_ms": round(float(avg_latency), 2),
            "accuracy": round(correct / judged, 4) if judged else None,
            "judged": judged,
            "by_source": {row["source"]: row["c"] for row in source_rows},
            "daily": daily,
            "top_plates": [{"text": row["best_text"], "count": row["c"]} for row in top_rows],
            "by_plate_type": {row["plate_type"]: row["c"] for row in type_rows},
            "conf_hist": [conf_row["b1"] or 0, conf_row["b2"] or 0, conf_row["b3"] or 0,
                          conf_row["b4"] or 0, conf_row["b5"] or 0],
        }

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        try:
            item["texts"] = json.loads(item.get("texts") or "[]")
        except json.JSONDecodeError:
            item["texts"] = []
        item["correct"] = None if item["correct"] is None else bool(item["correct"])
        return item

    @staticmethod
    def _remove_thumb(thumb: str) -> None:
        """删除缩略图文件（thumb 为相对 outputs 的路径）。"""
        if not thumb:
            return
        path = os.path.join(config.OUTPUT_DIR, thumb)
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
