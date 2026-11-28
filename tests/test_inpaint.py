import unittest

import numpy as np

from pipeline import inpaint
from pipeline.inpaint import _pad_to_multiple, erase_units, inpaint_scaled


class FakeLama:
    """把掩膜区域涂成固定颜色，记录调用尺寸。"""

    def __init__(self):
        self.calls = []

    def inpaint(self, img, mask):
        self.calls.append(mask.shape)
        out = img.copy()
        out[mask] = (10, 200, 10)
        return out


def unit(uid, box, bubble=None):
    h, w = box[3] - box[1], box[2] - box[0]
    m = np.zeros((h, w), bool)
    m[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    return {"id": uid, "box": box, "mask": m, "stroke": np.zeros((h, w), bool), "bubble": bubble}


class EraseTests(unittest.TestCase):
    def setUp(self):
        self.img = np.full((300, 300, 3), 250, np.uint8)
        self.img[100:140, 120:140] = 20  # 黑色"文字"

    def test_uniform_background_uses_solid_fill_and_keeps_outside_pixels(self):
        bub_mask = np.ones((200, 200), bool)
        bubbles = [{"box": [50, 20, 250, 220], "mask": bub_mask}]
        u = unit(1, [100, 80, 160, 160], bubble=0)
        lama = FakeLama()
        out, info = erase_units(self.img, [u], bubbles, lama)
        self.assertEqual(info[1]["clean"], "solid")
        self.assertEqual(info[1]["color"], "#141414")
        self.assertEqual(lama.calls, [])
        self.assertTrue((out[100:140, 120:140] == 250).all())
        changed = (out != self.img).any(axis=2)
        # 改动只发生在单元框附近（文字掩膜外扩后的范围内）
        ys, xs = np.nonzero(changed)
        self.assertTrue(ys.min() >= 80 and ys.max() < 160 and xs.min() >= 100 and xs.max() < 160)

    def test_textured_background_goes_to_lama(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
        lama = FakeLama()
        out, info = erase_units(img, [unit(1, [100, 80, 160, 160])], [], lama)
        self.assertEqual(info[1]["clean"], "lama")
        self.assertEqual(len(lama.calls), 1)
        changed = (out != img).any(axis=2)
        self.assertTrue(changed.any())
        ys, xs = np.nonzero(changed)
        self.assertTrue(ys.min() >= 80 - 10 and ys.max() < 160 + 10)

    def test_bubble_border_is_not_erased(self):
        bub_mask = np.zeros((100, 100), bool)
        bub_mask[5:95, 5:95] = True
        bubbles = [{"box": [100, 100, 200, 200], "mask": bub_mask}]
        u = unit(1, [100, 100, 200, 200], bubble=0)
        u["mask"][:] = True  # 文字掩膜铺满整个框
        lama = FakeLama()
        out, _ = erase_units(self.img, [u], bubbles, lama)
        # 气泡掩膜外（边线所在的 5px 边框）原样保留
        self.assertTrue((out[100:103, 100:200] == self.img[100:103, 100:200]).all())


class LamaHelpersTests(unittest.TestCase):
    def test_pad_to_multiple(self):
        self.assertEqual(_pad_to_multiple(np.zeros((13, 17, 3))).shape, (16, 24, 3))
        self.assertEqual(_pad_to_multiple(np.zeros((16, 8))).shape, (16, 8))

    def test_scaled_inpaint_returns_original_size_and_only_mask_changes(self):
        img = np.full((2100, 900, 3), 128, np.uint8)
        mask = np.zeros((2100, 900), bool)
        mask[1000:1100, 400:500] = True
        lama = FakeLama()
        out = inpaint_scaled(lama, img, mask)
        self.assertEqual(out.shape, img.shape)
        self.assertLessEqual(max(lama.calls[0]), inpaint.LAMA_MAX_SIDE)
        self.assertTrue((out[~mask] == 128).all())


if __name__ == "__main__":
    unittest.main()
