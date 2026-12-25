# ============================================
# PlateLens 车牌识别系统 - 单元测试：YOLO 标注、字符表 / CTC、评估指标与 Web 接口
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-11-05
# @File   : tests/test_all.py
# ============================================

"""PlateLens 单元测试：YOLO 标注、字符表 / CTC、评估指标与 Web 接口。

接口测试不加载模型，只验证路由、访问控制与按用户隔离的存储逻辑。
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from collections import Counter

import numpy as np

from platelens import province
from platelens.data import Charset, PlateAnnotation, load_yolo_annotations
from platelens.utils import best_match, imwrite, iou, levenshtein
from platelens.web import create_app


# --------------------------------------------------------------------------- #
# YOLO 标注读取
# --------------------------------------------------------------------------- #
class TestYoloAnnotations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.image_dir = os.path.join(self.tmp.name, "images")
        self.label_dir = os.path.join(self.tmp.name, "labels")
        os.makedirs(self.image_dir)
        os.makedirs(self.label_dir)
        # 100x50 纯黑图，标签坐标按归一化换算
        imwrite(os.path.join(self.image_dir, "a.jpg"), np.zeros((50, 100, 3), dtype=np.uint8))

    def tearDown(self):
        self.tmp.cleanup()

    def _label(self, name: str, content: str) -> None:
        with open(os.path.join(self.label_dir, name), "w", encoding="utf-8") as f:
            f.write(content)

    def test_reads_box_and_text(self):
        self._label("a.txt", "0 0.5 0.5 0.4 0.4 皖A12345\n")
        annotations = load_yolo_annotations(self.image_dir, self.label_dir)
        self.assertEqual(len(annotations), 1)
        self.assertEqual(annotations[0].bbox, (30, 15, 70, 35))
        self.assertEqual(annotations[0].text, "皖A12345")
        self.assertEqual(annotations[0].width, 40)
        self.assertEqual(annotations[0].height, 20)

    def test_text_is_optional(self):
        self._label("a.txt", "0 0.5 0.5 0.4 0.4\n")
        annotations = load_yolo_annotations(self.image_dir, self.label_dir)
        self.assertEqual(len(annotations), 1)
        self.assertEqual(annotations[0].text, "")

    def test_skips_missing_or_invalid_labels(self):
        # b.jpg 没有同名标签，c.jpg 的框宽高为 0，d.jpg 标签格式错误
        for name in ("b.jpg", "c.jpg", "d.jpg"):
            imwrite(os.path.join(self.image_dir, name), np.zeros((50, 100, 3), dtype=np.uint8))
        self._label("a.txt", "0 0.5 0.5 0.4 0.4 皖A12345\n")
        self._label("c.txt", "0 0.5 0.5 0 0 皖A1\n")
        self._label("d.txt", "garbage\n")
        annotations = load_yolo_annotations(self.image_dir, self.label_dir)
        self.assertEqual(len(annotations), 1)   # 只剩 a.jpg


# --------------------------------------------------------------------------- #
# 省份均衡采样
# --------------------------------------------------------------------------- #
class TestProvinceBalance(unittest.TestCase):
    def test_cap_and_min(self):
        from scripts.cli import _balance_provinces

        annotations = [
            PlateAnnotation(path=f"/a{i}.jpg", bbox=(0, 0, 10, 10), text="皖A12345")
            for i in range(6)
        ] + [
            PlateAnnotation(path=f"/b{i}.jpg", bbox=(0, 0, 10, 10), text="苏A12345")
            for i in range(2)
        ]
        balanced, duplicated = _balance_provinces(
            annotations, cap=2, minimum=4, rng=random.Random(1)
        )
        counts = Counter(annotation.text[0] for annotation in balanced)
        self.assertEqual(counts["皖"], 2)          # 大省截断到 cap
        self.assertEqual(counts["苏"], 4)          # 小省补到 minimum
        self.assertEqual(duplicated, 2)
        self.assertEqual(len(balanced), 6)


# --------------------------------------------------------------------------- #
# 字符表与 CTC 解码
# --------------------------------------------------------------------------- #
class TestCharset(unittest.TestCase):
    def setUp(self):
        self.charset = Charset(["皖", "A", "1"])

    def test_encode_decode_roundtrip(self):
        indices = self.charset.encode("皖A1")
        self.assertEqual(indices, [1, 2, 3])
        self.assertEqual(self.charset.decode(indices), "皖A1")

    def test_unknown_char_is_skipped(self):
        self.assertEqual(self.charset.encode("皖X1"), [1, 3])

    def test_ctc_collapses_repeats_and_blanks(self):
        # 1,0,1 -> 中间的 blank 会把两个「皖」分开，因此都要保留
        self.assertEqual(self.charset.decode([1, 0, 1]), "皖皖")
        # 连续重复的字符会被合并
        self.assertEqual(self.charset.decode([2, 2, 2]), "A")
        # 纯 blank 输出空串
        self.assertEqual(self.charset.decode([0, 0, 0]), "")
        # 典型序列：皖 皖 A 1 1 -> 皖A1
        self.assertEqual(self.charset.decode([1, 1, 2, 3, 3]), "皖A1")
        # blank 会把两侧相同字符分开，因此保留两个 A
        self.assertEqual(self.charset.decode([1, 1, 2, 0, 2, 3, 3]), "皖AA1")

    def test_num_classes_includes_blank(self):
        self.assertEqual(self.charset.num_classes, 4)
        self.assertEqual(self.charset.blank, 0)


# --------------------------------------------------------------------------- #
# 评估指标
# --------------------------------------------------------------------------- #
class TestMetrics(unittest.TestCase):
    def test_iou_identical(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_iou_disjoint(self):
        self.assertEqual(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_iou_partial_overlap(self):
        # 两个 10x10 框重叠 5x10，交并比 = 50 / 150
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3, places=6)

    def test_levenshtein(self):
        self.assertEqual(levenshtein("皖A12345", "皖A12345"), 0)
        self.assertEqual(levenshtein("", "ABC"), 3)
        self.assertEqual(levenshtein("ABC", ""), 3)
        self.assertEqual(levenshtein("皖A12345", "皖A1234"), 1)
        self.assertEqual(levenshtein("kitten", "sitting"), 3)

    def test_best_match(self):
        plates = [
            {"bbox": [100, 100, 200, 150], "text": "皖A11111"},
            {"bbox": [10, 10, 90, 40], "text": "皖A22222"},
        ]
        matched, score = best_match(plates, [12, 12, 88, 38])
        self.assertIsNotNone(matched)
        self.assertEqual(matched["text"], "皖A22222")
        self.assertGreater(score, 0.8)

        none, zero = best_match([], [0, 0, 10, 10])
        self.assertIsNone(none)
        self.assertEqual(zero, 0.0)


# --------------------------------------------------------------------------- #
# 识别验证集分组统计
# --------------------------------------------------------------------------- #
class TestRecEvalGroups(unittest.TestCase):
    def test_group_finish_rates_and_order(self):
        from platelens.engine import _group_finish, _group_metrics

        groups = {
            "皖": {"num": 2, "exact": 2, "char_errors": 0, "char_total": 14},
            "苏": {"num": 3, "exact": 1, "char_errors": 2, "char_total": 21},
        }
        result = _group_finish(groups)
        self.assertEqual(list(result), ["苏", "皖"])       # 样本多的排前面
        self.assertEqual(result["皖"]["exact_acc"], 1.0)
        self.assertAlmostEqual(result["苏"]["exact_acc"], 0.3333, places=4)
        self.assertAlmostEqual(result["苏"]["char_acc"], 0.9048, places=4)
        self.assertEqual(_group_metrics()["num"], 0)

    def test_group_finish_empty(self):
        from platelens.engine import _group_finish

        self.assertEqual(_group_finish({}), {})


# --------------------------------------------------------------------------- #
# Web 接口
# --------------------------------------------------------------------------- #
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.app = create_app(
            db_path=os.path.join(cls._tmp.name, "test.db"),
            settings_path=os.path.join(cls._tmp.name, "settings.json"),
        )
        cls.client = cls.app.test_client()

        # 注册两个账号并保持「主账号」登录态
        user = cls.app.extensions["auth"].create_user("tester", "secret6")
        other = cls.app.extensions["auth"].create_user("other", "secret6")
        cls.uid = user["id"]
        cls.other_id = other["id"]

        with cls.client.session_transaction() as sess:
            sess["uid"] = cls.uid
            sess["csrf"] = "test-csrf-token"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def csrf_header(cls):
        return {"X-CSRF-Token": "test-csrf-token"}

    # ------------------------------------------------------------------ #
    # 页面
    # ------------------------------------------------------------------ #
    def test_root_redirects_to_stats(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].endswith("/stats"))

    def test_anonymous_redirects_to_login(self):
        """未登录访问业务页应跳转登录页（SaaS 访问控制核心行为）。"""
        anon = self.app.test_client()
        response = anon.get("/stats")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.headers["Location"])

    def test_register_login_flow(self):
        """注册 → 退出 → 登录 的完整流程。"""
        anon = self.app.test_client()
        csrf = {"X-CSRF-Token": "flow-token"}

        def set_csrf():
            """每次服务端 session.clear() 会轮换 token，重新对齐测试值。"""
            with anon.session_transaction() as sess:
                sess["csrf"] = "flow-token"

        set_csrf()
        # 注册
        resp = anon.post("/register", data={
            "username": "newuser", "password": "secret6",
            "password2": "secret6", "csrf_token": "flow-token",
        })
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp.headers["Location"].endswith("/stats"))

        # 退出
        set_csrf()
        resp = anon.post("/logout", data={"csrf_token": "flow-token"})
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/login", resp.headers["Location"])

        # 登录
        set_csrf()
        resp = anon.post("/login", data={
            "username": "newuser", "password": "secret6",
            "csrf_token": "flow-token",
        })
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/stats", resp.headers["Location"])

        # 错误密码应被拒绝
        set_csrf()
        anon.post("/logout", data={"csrf_token": "flow-token"})
        resp = anon.post("/login", data={
            "username": "newuser", "password": "wrong!",
            "csrf_token": "flow-token",
        })
        self.assertEqual(resp.status_code, 401)

    def test_pages_render(self):
        """每个功能页都是独立 URL，能直接访问与刷新。"""
        for path in ("/detect", "/video", "/camera",
                     "/records/images", "/records/videos", "/records/cameras",
                     "/samples", "/stats", "/settings", "/admin/users", "/personal"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            body = response.get_data(as_text=True)
            self.assertIn("PlateLens", body, path)
            self.assertIn('class="nav-item', body, path)

    def test_records_page_and_legacy_redirect(self):
        response = self.client.get("/records/images?source=upload")
        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn('class="rec-grid', body)

        # 旧地址统一 301 到新的信息架构
        legacy = self.client.get("/history")
        self.assertEqual(legacy.status_code, 301)
        self.assertTrue(legacy.headers["Location"].endswith("/records/images"))

        # 已并入统计看板的旧总览页
        legacy_home = self.client.get("/dashboard")
        self.assertEqual(legacy_home.status_code, 301)
        self.assertTrue(legacy_home.headers["Location"].endswith("/stats"))

    # ------------------------------------------------------------------ #
    # 设置（个人设置，按用户隔离）
    # ------------------------------------------------------------------ #
    def test_settings_form_post(self):
        response = self.client.post(
            "/settings",
            data={"conf_threshold": "0.42", "video_step": "12",
                  "video_max_frames": "8", "csrf_token": "test-csrf-token"},
        )
        self.assertEqual(response.status_code, 302)
        data = self.client.get("/api/config").get_json()
        self.assertAlmostEqual(data["settings"]["conf_threshold"], 0.42)
        self.assertFalse(data["settings"]["save_history"])

    def test_update_settings(self):
        response = self.client.post(
            "/api/settings",
            data=json.dumps({"conf_threshold": 0.5, "save_history": False,
                             "video_step": 20, "video_max_frames": 10}),
            content_type="application/json",
            headers=self.csrf_header(),
        )
        self.assertEqual(response.status_code, 200)
        settings = response.get_json()["settings"]
        self.assertAlmostEqual(settings["conf_threshold"], 0.5)
        self.assertFalse(settings["save_history"])
        self.assertEqual(settings["video_step"], 20)

        # 后续读取应保持已保存的值
        data = self.client.get("/api/config").get_json()
        self.assertAlmostEqual(data["settings"]["conf_threshold"], 0.5)

    def test_update_settings_rejects_non_json(self):
        response = self.client.post("/api/settings", data="not json",
                                    headers=self.csrf_header())
        self.assertEqual(response.status_code, 400)

    def test_update_settings_requires_csrf(self):
        """缺少 CSRF token 的写请求应被拒绝（403）。"""
        response = self.client.post(
            "/api/settings",
            data=json.dumps({"conf_threshold": 0.7}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 403)

    def test_user_settings_isolated(self):
        """两个账号的设置互不影响。"""
        self.client.post(
            "/api/settings",
            data=json.dumps({"conf_threshold": 0.66}),
            content_type="application/json",
            headers=self.csrf_header(),
        )
        other = self.app.test_client()
        with other.session_transaction() as sess:
            sess["uid"] = self.other_id
            sess["csrf"] = "t2"
        data = other.get("/api/config").get_json()
        self.assertAlmostEqual(data["settings"]["conf_threshold"], 0.35)  # 默认值

    # ------------------------------------------------------------------ #
    # 历史（按用户隔离）
    # ------------------------------------------------------------------ #
    def test_history_empty_then_export(self):
        data = self.client.get("/api/history").get_json()
        self.assertIn("items", data)

        csv_response = self.client.get("/api/history/export?format=csv")
        self.assertEqual(csv_response.status_code, 200)
        body = csv_response.get_data(as_text=True)
        self.assertTrue(body.startswith("\ufeff"))  # Excel BOM
        self.assertIn("车牌号", body)

        json_response = self.client.get("/api/history/export?format=json")
        self.assertEqual(json_response.status_code, 200)
        self.assertEqual(json.loads(json_response.get_data(as_text=True)), [])

    def test_history_add_and_delete(self):
        store = self.app.extensions["store"]
        record_id = store.add(
            source="upload",
            filename="test.jpg",
            plates=[{"text": "皖A12345", "det_conf": 0.9, "rec_conf": 0.95}],
            latency_ms=18.5,
            user_id=self.uid,
        )
        data = self.client.get("/api/history").get_json()
        self.assertTrue(any(item["id"] == record_id for item in data["items"]))

        self.assertEqual(self.client.delete(f"/api/history/{record_id}",
                                            headers=self.csrf_header()).status_code, 200)
        self.assertEqual(self.client.delete(f"/api/history/{record_id}",
                                            headers=self.csrf_header()).status_code, 404)

    def test_history_isolated_between_users(self):
        """A 账号的记录对 B 账号不可见，B 也无法删除 A 的记录。"""
        store = self.app.extensions["store"]
        record_id = store.add(
            source="batch", filename="mine.jpg",
            plates=[{"text": "皖B00001", "det_conf": 0.9, "rec_conf": 0.9}],
            latency_ms=10, user_id=self.uid,
        )

        other = self.app.test_client()
        with other.session_transaction() as sess:
            sess["uid"] = self.other_id
            sess["csrf"] = "t2"

        data = other.get("/api/history").get_json()
        self.assertFalse(any(item["id"] == record_id for item in data["items"]))
        # 跨用户删除应返回 404（而不是把别人的记录删掉）
        resp = other.delete(f"/api/history/{record_id}",
                            headers={"X-CSRF-Token": "t2"})
        self.assertEqual(resp.status_code, 404)
        # 记录仍在
        data = self.client.get("/api/history").get_json()
        self.assertTrue(any(item["id"] == record_id for item in data["items"]))
        store.delete(record_id, user_id=self.uid)

    # ------------------------------------------------------------------ #
    # 统计
    # ------------------------------------------------------------------ #
    def test_stats_structure(self):
        data = self.client.get("/api/stats").get_json()
        self.assertIn("total_records", data)
        self.assertIn("daily", data)
        self.assertEqual(len(data["daily"]), 14)
        self.assertIn("by_source", data)

    # ------------------------------------------------------------------ #
    # 边界
    # ------------------------------------------------------------------ #
    def test_unknown_api_returns_json_404(self):
        response = self.client.get("/api/not-exists")
        self.assertEqual(response.status_code, 404)
        self.assertIn("error", response.get_json())

    def test_unknown_page_returns_html_404(self):
        response = self.client.get("/not-a-page")
        self.assertEqual(response.status_code, 404)
        self.assertIn("页面不存在", response.get_data(as_text=True))

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("version", data)

    def test_health_public_without_login(self):
        """健康检查不需要登录（部署探活用）。"""
        anon = self.app.test_client()
        self.assertEqual(anon.get("/api/health").status_code, 200)

    def test_config(self):
        data = self.client.get("/api/config").get_json()
        self.assertIn("settings", data)
        self.assertIn("conf_threshold", data["settings"])

    def test_recognize_requires_file(self):
        response = self.client.post("/api/recognize",
                                    headers=self.csrf_header())
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())


class TestProvinceRescoring(unittest.TestCase):
    """省份候选重打分：只在混淆对、小 CTC 分差时按先验替换。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = os.path.join(self.tmp.name, "labels.tsv")
        rows = (
            ["a.jpg\t粤B12345"] * 30
            + ["b.jpg\t鄂B12345"] * 2
            + ["c.jpg\t鄂A12345"] * 10
            + ["d.jpg\t粤A12345"] * 2
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(rows) + "\n")
        self.prior = province.build_prior_from(path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_prefers_letter_prior_within_confusion_pair(self):
        choice = province.resolve(
            "鄂B12345", [("鄂", -1.0), ("粤", -1.3)], self.prior,
        )
        self.assertEqual(choice.text, "粤B12345")
        self.assertAlmostEqual(choice.logprob, -1.3)

    def test_keeps_top1_when_letter_prior_favours_it(self):
        choice = province.resolve(
            "鄂A12345", [("鄂", -1.0), ("粤", -1.3)], self.prior,
        )
        self.assertEqual(choice.text, "鄂A12345")
        self.assertIsNone(choice.logprob)

    def test_keeps_top1_when_ctc_gap_is_large(self):
        choice = province.resolve(
            "鄂B12345", [("鄂", -0.2), ("粤", -1.2)], self.prior,
        )
        self.assertEqual(choice.text, "鄂B12345")
        self.assertIsNone(choice.logprob)

    def test_ignores_non_confusion_pairs(self):
        choice = province.resolve(
            "京B12345", [("京", -1.0), ("粤", -1.1)], self.prior,
        )
        self.assertEqual(choice.text, "京B12345")

    def test_without_prior_keeps_text(self):
        choice = province.resolve("鄂B12345", [("鄂", -1.0), ("粤", -1.3)], None)
        self.assertEqual(choice.text, "鄂B12345")


if __name__ == "__main__":
    unittest.main()
