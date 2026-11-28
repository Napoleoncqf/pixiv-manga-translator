import base64
import io
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import translate_manga as tm
from pipeline import store


def region(rid, typ="dialogue", tr="译文", src="原文"):
    return {"id": rid, "source": src, "translation": tr, "type": typ}


class ValidatePageResultTests(unittest.TestCase):
    def test_ok_sorted_by_id(self):
        out = tm.validate_page_result({"regions": [region(2), region(1, "sfx", "")]}, 2)
        self.assertEqual([r["id"] for r in out], [1, 2])

    def test_rejects_missing_duplicate_out_of_range_bad_type(self):
        bad = [
            {"regions": [region(1)]},                       # 缺 2
            {"regions": [region(1), region(1)]},            # 重复
            {"regions": [region(1), region(3)]},            # 越界
            {"regions": [region(1), region(2, "poem")]},    # 类型不合法
            {"missed": []},                                 # 没有 regions
            {"regions": [region(1), region(2, "dialogue", " ")]},  # 对白译文为空
        ]
        for result in bad:
            with self.assertRaises(tm.GeminiError):
                tm.validate_page_result(result, 2)
        # 音效、标签译文为空是正常的
        tm.validate_page_result({"regions": [region(1, "sfx", ""), region(2, "label", "")]}, 2)


class TranslationApplyTests(unittest.TestCase):
    def test_skip_words_become_labels_and_text_is_sanitized(self):
        u = {}
        tm._apply_translation(u, region(1, tr="38。3度ー"), {"長女"})
        self.assertEqual(u["translation"], "38.3度—")
        self.assertTrue(tm.should_render(u))
        u = {}
        tm._apply_translation(u, region(1, src="「長女」", tr="长女"), {"長女"})
        self.assertEqual(u["type"], "label")
        self.assertFalse(tm.should_render(u))

    def test_non_translatable_types_are_not_rendered(self):
        for typ in ("sfx", "label", "non_japanese", "unreadable"):
            self.assertFalse(tm.should_render({"type": typ, "translation": "有字"}))
        self.assertFalse(tm.should_render({"type": "dialogue", "translation": "  "}))


class SanitizeTests(unittest.TestCase):
    def test_trailing_garbage_and_quotes(self):
        self.assertEqual(tm.sanitize_translated_text("好的“吧”"), "好的“吧”")
        self.assertEqual(tm.sanitize_translated_text("好的###"), "好的")
        self.assertEqual(tm.sanitize_translated_text("来看你的吧，"), "来看你的吧")

    def test_symbols_kept_for_fallback_fonts(self):
        self.assertEqual(tm.sanitize_translated_text("好♪"), "好♪")
        self.assertEqual(tm.sanitize_translated_text("喜欢♡～"), "喜欢♡~")


class LayoutTests(unittest.TestCase):
    def test_direction_rules(self):
        self.assertEqual(tm.choose_direction("38.3度", [0, 0, 50, 200], [0, 0, 50, 200]), "horizontal")
        self.assertEqual(tm.choose_direction("嗯", [0, 0, 50, 200], [0, 0, 50, 200]), "horizontal")
        self.assertEqual(tm.choose_direction("你好啊", [0, 0, 50, 200], [0, 0, 50, 200]), "vertical")
        self.assertEqual(tm.choose_direction("你好啊", [0, 0, 300, 100], [0, 0, 300, 100]), "horizontal")
        self.assertEqual(tm.choose_direction("？？？", [0, 0, 50, 200], [0, 0, 50, 200]), "horizontal")
        self.assertEqual(tm.choose_direction("……", [0, 0, 50, 200], [0, 0, 50, 200]), "vertical")

    def test_sole_unit_uses_bubble_interior(self):
        mask = np.zeros((200, 100), bool)
        mask[10:190, 5:95] = True
        bubbles = [{"box": [100, 100, 200, 300], "mask": mask}]
        unit = {"box": [140, 150, 160, 250], "bubble": 0}
        box = tm.layout_box(unit, bubbles, sole_in_bubble=True)
        self.assertLess(box[0], 140)
        self.assertGreater(box[2], 160)
        self.assertTrue(100 <= box[0] and box[2] <= 200 and 100 <= box[1] and box[3] <= 300)
        self.assertEqual(tm.layout_box(unit, bubbles, sole_in_bubble=False), [140, 150, 160, 250])
        self.assertEqual(tm.layout_box({"box": [1, 2, 3, 4], "bubble": None}, bubbles, True), [1, 2, 3, 4])


class FakeLayout:
    def __init__(self, instances):
        self.instances = instances

    def detect(self, img):
        return self.instances


class MissedTests(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((1000, 1000, 3), np.uint8)
        self.ctd = np.zeros((1000, 1000), bool)

    def run_missed(self, missed, units=(), sfx=(), layout_insts=()):
        with patch.object(tm, "get_layout", return_value=FakeLayout(list(layout_insts))):
            return tm.units_from_missed(missed, self.img, list(units), list(sfx), [], self.ctd)

    def test_local_redetect_builds_unit(self):
        # 漏检框 [y 100-200, x 300-400]；窗口外扩 100//2+32=82，左上角 = (218, 18)
        inst = {"cls": "text", "box": [100, 100, 140, 170], "mask": np.ones((70, 40), bool), "score": 0.9}
        far = {"cls": "text", "box": [0, 0, 20, 20], "mask": np.ones((20, 20), bool), "score": 0.9}
        new, review = self.run_missed([{"box_2d": [100, 300, 200, 400]}], layout_insts=[inst, far])
        self.assertEqual(review, [])
        self.assertEqual(len(new), 1)
        self.assertEqual(new[0]["origin"], "vision")
        self.assertEqual(new[0]["box"], [318, 118, 358, 188])

    def test_ctd_mask_fallback_and_review(self):
        self.ctd[120:180, 320:380] = True
        new, review = self.run_missed([{"box_2d": [100, 300, 200, 400]},
                                       {"box_2d": [600, 600, 700, 700], "text": "看不清"}])
        self.assertEqual(len(new), 1)
        self.assertEqual(len(review), 1)
        self.assertEqual(review[0]["text"], "看不清")

    def test_overlapping_existing_unit_is_ignored(self):
        units = [{"box": [290, 90, 410, 210]}]
        new, review = self.run_missed([{"box_2d": [100, 300, 200, 400]}], units=units)
        self.assertEqual((new, review), ([], []))

    def test_sfx_instance_is_promoted_even_if_box_is_off(self):
        # 竖排标题被判成音效；Gemini 的框只框到上半截、而且是横的
        sfx = {"box": [330, 100, 370, 400], "mask": np.ones((300, 40), bool)}
        new, review = self.run_missed([{"box_2d": [90, 300, 150, 420]}], sfx=[sfx])
        self.assertEqual(review, [])
        self.assertEqual(new[0]["box"], [330, 100, 370, 400])
        self.assertTrue(new[0]["mask"].all())


class _PaintLama:
    def inpaint(self, img, mask):
        out = img.copy()
        out[mask] = 0
        return out


class _RenderResponse:
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


class RenderStageTests(unittest.TestCase):
    def setUp(self):
        self.img = np.full((100, 100, 3), 255, np.uint8)
        m = np.zeros((20, 20), bool)
        m[5:15, 5:15] = True
        self.units = [{"id": 1, "box": [10, 10, 30, 30], "mask": m, "stroke": np.zeros((20, 20), bool),
                       "bubble": None, "type": "dialogue", "translation": "你好", "source": "x"}]

    def render(self, response, out):
        with patch.object(tm, "get_lama", return_value=_PaintLama()), \
                patch.object(tm.requests, "post", return_value=_RenderResponse(response)):
            return tm.render_stage(self.img, self.units, [], out)

    def test_partial_render_failure_raises_without_png(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "p.png")
            with self.assertRaisesRegex(RuntimeError, "渲染失败"):
                self.render({"success": True, "final_image": "", "failed_bubbles": [0]}, out)
            self.assertFalse(os.path.exists(out))

    def test_success_writes_png(self):
        buf = io.BytesIO()
        Image.new("RGB", (100, 100), "white").save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "p.png")
            self.assertEqual(self.render({"success": True, "final_image": b64, "failed_bubbles": []}, out), 1)
            self.assertTrue(os.path.exists(out))
            self.assertEqual(self.units[0]["clean"], "solid")


class AffectedPagesTests(unittest.TestCase):
    def test_pages_using_context(self):
        with tempfile.TemporaryDirectory() as d:
            for stem, ctx in [("p1", []), ("p2", ["p1"]), ("p3", ["p1", "p2"]), ("p4", ["p2", "p3"])]:
                store.save_page(store.json_path(d, stem), {"version": store.VERSION, "context_pages": ctx})
            self.assertEqual(tm.pages_using_context(d, ["p1", "p2", "p3", "p4"], "p1"), ["p2", "p3"])
            self.assertEqual(tm.pages_using_context(d, ["p1", "p2", "p3", "p4"], "p4"), [])


if __name__ == "__main__":
    unittest.main()
