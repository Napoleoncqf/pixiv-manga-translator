"""擦除原文：按背景复杂度分两档。

- 掩膜外一圈像素颜色均匀（白气泡、纯色底）→ 用这圈的中位色纯色填充；
- 不均匀（网点、线稿、画面）→ lama-manga 修复，只把掩膜内像素贴回。
两档都保证掩膜外像素一个不改。

lama-manga（https://huggingface.co/mayocream/lama-manga，MIT）是 Big-LaMa
FFCResNetGenerator 的 safetensors 版本，键名与 litelama 的 generator 子模块一一对应，
所以借用 litelama 的网络定义，只把权重严格装进 generator。
"""

import os

import cv2
import numpy as np

from pipeline.masks import crop, dilate, erode, expand_box, mask_bbox

DEFAULT_LAMA_PATH = os.path.join("models", "lama-manga", "lama-manga.safetensors")
PAD_MULTIPLE = 8


def _pad_to_multiple(arr, mod=PAD_MULTIPLE):
    h, w = arr.shape[:2]
    ph = (mod - h % mod) % mod
    pw = (mod - w % mod) % mod
    pad = ((0, ph), (0, pw)) + ((0, 0),) * (arr.ndim - 2)
    return np.pad(arr, pad, mode="symmetric")


class LamaManga:
    """lama-manga 推理包装。输入输出都是原尺寸，掩膜外像素保证不变。"""

    def __init__(self, ckpt_path=DEFAULT_LAMA_PATH, device=None):
        self.ckpt_path = ckpt_path
        self.device = device
        self._model = None

    def load(self):
        if self._model is not None:
            return self
        import torch
        import yaml
        import litelama
        from omegaconf import OmegaConf
        from litelama.model import DefaultInpaintingTrainingModule
        from safetensors.torch import load_file

        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(f"lama-manga 权重不存在: {self.ckpt_path}")
        cfg_path = os.path.join(os.path.dirname(litelama.__file__), "config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = OmegaConf.create(yaml.safe_load(f))
        model = DefaultInpaintingTrainingModule(cfg)
        # strict=True：键名或形状对不上就直接报错，不让 litelama 的 strict=False 静默吞掉
        model.generator.load_state_dict(load_file(self.ckpt_path), strict=True)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = model.eval().to(device)
        self.device = device
        return self

    def inpaint(self, img_rgb, mask):
        """img_rgb: (H,W,3) uint8；mask: (H,W) bool，True 为要重画的像素。"""
        import torch

        if img_rgb.shape[:2] != mask.shape:
            raise ValueError(f"图像 {img_rgb.shape[:2]} 与掩膜 {mask.shape} 尺寸不一致")
        if not mask.any():
            return img_rgb.copy()
        self.load()
        h, w = mask.shape
        img = _pad_to_multiple(img_rgb).astype(np.float32) / 255.0
        m = _pad_to_multiple(mask.astype(np.float32)[:, :, None])
        with torch.no_grad():
            t_img = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
            t_mask = torch.from_numpy(m.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
            out = self._model({"image": t_img, "mask": t_mask})["inpainted"]
        out = out[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
        out = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
        result = img_rgb.copy()
        result[mask] = out[mask]
        return result


# ── 分级擦除 ──────────────────────────────────────────────

UNIFORM_SPREAD = 24      # 掩膜外一圈像素每通道 p90-p10 都不超过这个值，算纯色背景
STROKE_DIST = 60         # 与背景色欧氏距离超过这个值的像素算文字笔画
LAMA_MAX_SIDE = 1024     # LaMa 输入长边上限，超过先缩小再放大回来


def _scale_px(shape, ratio, lo, hi):
    return int(min(hi, max(lo, round(max(shape) * ratio))))


def _hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*(int(c) for c in rgb))


def _local(mask_crop, box, win):
    """把框内掩膜放到窗口坐标系里（框超出窗口的部分裁掉）。"""
    out = np.zeros((win[3] - win[1], win[2] - win[0]), dtype=bool)
    x1, y1 = max(box[0], win[0]), max(box[1], win[1])
    x2, y2 = min(box[2], win[2]), min(box[3], win[3])
    if x2 > x1 and y2 > y1:
        out[y1 - win[1]:y2 - win[1], x1 - win[0]:x2 - win[0]] = \
            mask_crop[y1 - box[1]:y2 - box[1], x1 - box[0]:x2 - box[0]]
    return out


def inpaint_scaled(lama, img, mask, max_side=LAMA_MAX_SIDE):
    """LaMa 在不超过 max_side 的尺寸上推理，结果放大回原尺寸后只贴掩膜内像素。"""
    h, w = mask.shape
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return lama.inpaint(img, mask)
    sw, sh = max(8, int(w * s)), max(8, int(h * s))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    small_mask = dilate(small_mask, 1)
    up = cv2.resize(lama.inpaint(small, small_mask), (w, h), interpolation=cv2.INTER_CUBIC)
    out = img.copy()
    out[mask] = up[mask]
    return out


def analyze_units(orig, units, bubbles):
    """擦除前的分析：每个单元的擦除掩膜、背景色、背景是否均匀、文字颜色。

    返回 {单元 id: {"win", "m", "bg", "spread", "color"}}；win 是窗口框，m 是窗口内的擦除掩膜。
    文字颜色取文字区域内与背景色差别大的像素的中位色，翻译前就要用（提示说话人）。
    """
    shape = orig.shape[:2]
    h, w = shape
    grow = _scale_px(shape, 0.004, 3, 8)       # 文字掩膜外扩，盖住抗锯齿边
    keep_border = _scale_px(shape, 0.003, 2, 6)  # 气泡掩膜内缩，保住气泡边线
    ring_w = _scale_px(shape, 0.004, 4, 10)

    # 所有单元的文字区域（整页），取背景圈时排除别的单元的字
    all_text = np.zeros(shape, dtype=bool)
    for u in units:
        x1, y1, x2, y2 = u["box"]
        all_text[y1:y2, x1:x2] |= u["mask"] | u["stroke"]
    all_text = dilate(all_text, grow)

    result = {}
    for u in units:
        box = u["box"]
        pad = max(24, int(0.25 * max(box[2] - box[0], box[3] - box[1]))) + ring_w
        win = expand_box(box, pad, pad, w, h)
        text = _local(u["mask"] | u["stroke"], box, win)
        m = dilate(text, grow)
        inner = None
        if u.get("bubble") is not None:
            b = bubbles[u["bubble"]]
            inner = erode(_local(b["mask"], b["box"], win), keep_border)
            m &= inner
        ring = dilate(m, ring_w) & ~m & ~crop(all_text, win)
        if inner is not None:
            ring &= inner
        orig_win = crop(orig, win)
        ring_px = orig_win[ring]
        if len(ring_px) >= 20:
            bg = np.median(ring_px, axis=0)
            spread = float((np.percentile(ring_px, 90, axis=0)
                            - np.percentile(ring_px, 10, axis=0)).max())
        else:
            rest = orig_win[~m] if (~m).any() else orig_win.reshape(-1, 3)
            bg, spread = np.median(rest, axis=0), 999.0

        text_px = orig_win[text]
        dist = np.linalg.norm(text_px.astype(np.float32) - bg.astype(np.float32), axis=1)
        strokes = text_px[dist > STROKE_DIST]
        color = _hex(np.median(strokes, axis=0)) if len(strokes) >= 10 else (
            "#ffffff" if bg.mean() < 100 else "#000000")
        result[u["id"]] = {"win": win, "m": m, "bg": bg, "spread": spread, "color": color}
    return result


def erase_units(orig, units, bubbles, lama, analysis=None, only_ids=None):
    """擦除单元，返回 (擦除后的图, {单元 id: {"clean", "color"}})。

    analysis 为 analyze_units 的结果（不传就现算，此时 units 里应包含页面上全部单元，
    好让背景圈避开别的字）；only_ids 限定实际要擦的单元。
    """
    if analysis is None:
        analysis = analyze_units(orig, units, bubbles)
    h, w = orig.shape[:2]
    canvas = orig.copy()
    info = {}
    for u in units:
        if only_ids is not None and u["id"] not in only_ids:
            continue
        a = analysis[u["id"]]
        win, m = a["win"], a["m"]
        if not m.any():
            info[u["id"]] = {"clean": "none", "color": a["color"]}
            continue
        if a["spread"] <= UNIFORM_SPREAD:
            canvas_win = canvas[win[1]:win[3], win[0]:win[2]]
            canvas_win[m] = np.round(a["bg"]).astype(np.uint8)
            info[u["id"]] = {"clean": "solid", "color": a["color"]}
            continue

        # LaMa：在掩膜外接框外再留一圈上下文
        full_m = np.zeros((h, w), dtype=bool)
        full_m[win[1]:win[3], win[0]:win[2]] = m
        mb = mask_bbox(full_m)
        ctx = max(32, int(0.5 * max(mb[2] - mb[0], mb[3] - mb[1])))
        lb = expand_box(mb, ctx, ctx, w, h)
        region = crop(canvas, lb)
        region[:] = inpaint_scaled(lama, region, crop(full_m, lb))
        info[u["id"]] = {"clean": "lama", "color": a["color"]}
    return canvas, info
