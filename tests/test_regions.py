import base64
import io
import unittest

import numpy as np
from PIL import Image

from pipeline import masks
from pipeline.regions import build_units, reading_order


def inst(cls, box, score=0.9, fill=True):
    h, w = box[3] - box[1], box[2] - box[0]
    return {"cls": cls, "box": list(box), "mask": np.full((h, w), fill, dtype=bool), "score": score}


class MaskTests(unittest.TestCase):
    def test_rle_roundtrip(self):
        rng = np.random.default_rng(0)
        for shape in [(1, 1), (5, 7), (40, 33)]:
            for first in (False, True):
                m = rng.random(shape) > 0.6
                m.flat[0] = first
                self.assertTrue(np.array_equal(masks.rle_decode(masks.rle_encode(m)), m))
        empty = np.zeros((3, 4), dtype=bool)
        self.assertTrue(np.array_equal(masks.rle_decode(masks.rle_encode(empty)), empty))

    def test_png_mask_is_thresholded_and_resized(self):
        arr = np.zeros((4, 6), dtype=np.uint8)
        arr[1, 2] = 200
        arr[2, 3] = 100  # 插值出来的灰边，不算
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        m = masks.decode_png_mask_b64(b64, (4, 6))
        self.assertEqual(m.sum(), 1)
        self.assertTrue(m[1, 2])
        self.assertEqual(masks.decode_png_mask_b64(b64, (8, 12)).shape, (8, 12))

    def test_box_helpers(self):
        self.assertEqual(masks.clip_box([-5, 2, 50, 9], 20, 8), [0, 2, 20, 8])
        self.assertAlmostEqual(masks.containment([0, 0, 10, 10], [0, 0, 5, 10]), 0.5)
        self.assertEqual(masks.mask_bbox(masks.paste(np.ones((2, 3), bool), [4, 5, 7, 7], (10, 10))),
                         [4, 5, 7, 7])


class ReadingOrderTests(unittest.TestCase):
    def test_right_to_left_then_rows(self):
        boxes = [[0, 0, 10, 10],     # 第一行左
                 [20, 2, 30, 12],    # 第一行右（纵向重叠，同一行）
                 [5, 40, 15, 50]]    # 第二行
        self.assertEqual(reading_order(boxes), [1, 0, 2])


class BuildUnitsTests(unittest.TestCase):
    shape = (200, 200)

    def build(self, instances, ctd_boxes=(), ctd_mask=None):
        if ctd_mask is None:
            ctd_mask = np.zeros(self.shape, dtype=bool)
        return build_units(instances, list(ctd_boxes), ctd_mask, self.shape)

    def test_sfx_inside_bubble_becomes_text_outside_is_skipped(self):
        out = self.build([
            inst("bubble", [10, 10, 90, 90]),
            inst("onomatopoeia", [30, 30, 50, 50], 0.4),
            inst("onomatopoeia", [120, 120, 180, 180], 0.9),
        ])
        self.assertEqual(len(out["units"]), 1)
        self.assertEqual(out["units"][0]["bubble"], 0)
        self.assertEqual(len(out["sfx"]), 1)

    def test_nested_text_merges_into_larger(self):
        out = self.build([inst("text", [10, 10, 60, 100]), inst("text", [15, 20, 40, 60])])
        self.assertEqual(len(out["units"]), 1)
        self.assertEqual(out["units"][0]["box"], [10, 10, 60, 100])

    def test_text_vs_sfx_keeps_text_for_gemini_to_decide(self):
        # 音效分数更高也保留 text 单元（交给 Gemini 判类型），重复的音效判定去掉
        out = self.build([inst("text", [120, 10, 180, 60], 0.3),
                          inst("onomatopoeia", [118, 8, 182, 62], 0.8),
                          inst("onomatopoeia", [120, 150, 180, 190], 0.8)])
        self.assertEqual(len(out["units"]), 1)
        self.assertEqual([s["box"] for s in out["sfx"]], [[120, 150, 180, 190]])

    def test_ctd_recall_only_for_uncovered_boxes(self):
        ctd_mask = np.zeros(self.shape, dtype=bool)
        ctd_mask[150:190, 20:30] = True
        out = self.build([inst("text", [10, 10, 60, 100])],
                         ctd_boxes=[[12, 12, 58, 98], [18, 148, 32, 192], [100, 5, 190, 15],
                                    [120, 120, 180, 180]],
                         ctd_mask=ctd_mask)
        origins = sorted(u["origin"] for u in out["units"])
        # 第一个被 Koharu 覆盖、第三个是极扁横条、第四个框里没有 CTD 掩膜，只补第二个
        self.assertEqual(origins, ["ctd", "koharu"])
        ctd_unit = next(u for u in out["units"] if u["origin"] == "ctd")
        self.assertTrue(ctd_unit["stroke"].any())

    def test_units_follow_panel_order(self):
        out = self.build([
            inst("panel", [100, 0, 200, 100]), inst("panel", [0, 0, 100, 100]),
            inst("panel", [0, 100, 200, 200]),
            inst("text", [10, 10, 30, 60]), inst("text", [150, 10, 170, 60]),
            inst("text", [80, 130, 100, 180]),
        ])
        self.assertEqual([u["box"][0] for u in out["units"]], [150, 10, 80])
        self.assertEqual([u["id"] for u in out["units"]], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
