"""掩膜与框的基础工具。

约定：
- 框是 [x1, y1, x2, y2] 整数，x2/y2 不含（切片 arr[y1:y2, x1:x2] 正好是框内）。
- 实例掩膜只存框内那一块（shape == (y2-y1, x2-x1) 的 bool），需要时再贴回原图尺寸。
- 整页掩膜一律是原图尺寸 (H, W) 的 bool。
"""

import base64
import io

import cv2
import numpy as np
from PIL import Image


def clip_box(box, w, h):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    return [x1, y1, max(x1, x2), max(y1, y2)]


def box_area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def box_intersection(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def inter_area(a, b):
    return box_area(box_intersection(a, b))


def iou(a, b):
    inter = inter_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def containment(a, b):
    """a 有多大比例落在 b 里（按框面积）。"""
    area = box_area(a)
    return inter_area(a, b) / area if area > 0 else 0.0


def box_union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def expand_box(box, pad_x, pad_y, w, h):
    return clip_box([box[0] - pad_x, box[1] - pad_y, box[2] + pad_x, box[3] + pad_y], w, h)


def crop(full, box):
    x1, y1, x2, y2 = box
    return full[y1:y2, x1:x2]


def paste(mask_crop, box, shape):
    """把框内掩膜贴回 shape 尺寸的整页 bool 掩膜。"""
    full = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = box
    full[y1:y2, x1:x2] = mask_crop
    return full


def mask_bbox(mask):
    """整页掩膜的外接框；空掩膜返回 None。"""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _kernel(r):
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask, r):
    if r <= 0:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), _kernel(r)).astype(bool)


def erode(mask, r):
    if r <= 0:
        return mask.copy()
    return cv2.erode(mask.astype(np.uint8), _kernel(r)).astype(bool)


def rle_encode(mask):
    """按行优先展开，交替记录 False/True 的游程长度（第一个游程是 False，可为 0）。"""
    flat = np.asarray(mask, dtype=bool).ravel()
    h, w = mask.shape
    if flat.size == 0:
        return {"h": h, "w": w, "counts": []}
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(bounds).tolist()
    if flat[0]:
        runs = [0] + runs
    return {"h": int(h), "w": int(w), "counts": [int(r) for r in runs]}


def rle_decode(rle):
    h, w = rle["h"], rle["w"]
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for run in rle["counts"]:
        if val:
            flat[pos:pos + run] = True
        pos += run
        val = not val
    return flat.reshape(h, w)


def decode_png_mask_b64(b64, shape):
    """Saber 返回的 Base64 PNG 掩膜 → 原图尺寸 bool（灰度 >127 为真）。

    CTD 掩膜是线性插值缩放回来的，不是严格二值，所以要阈值化；尺寸对不上时用最近邻缩放。
    """
    if not b64:
        return np.zeros(shape, dtype=bool)
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
    arr = np.array(img)
    h, w = shape
    if arr.shape != (h, w):
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
    return arr > 127
