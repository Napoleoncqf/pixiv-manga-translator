"""Koharu Layout HighRes：漫画版面分割（text / onomatopoeia / bubble / panel）。

模型：https://huggingface.co/mayocream/koharu-layout-highres（Apache-2.0）
RF-DETR Seg 2XL，输入 1920，num_select 160，用 rfdetr 1.7.0 训练。
"""

import json
import os

import numpy as np

from pipeline.masks import clip_box

DEFAULT_DIR = os.path.join("models", "koharu-layout")


class KoharuLayout:
    def __init__(self, model_dir=DEFAULT_DIR, device=None):
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.ckpt = os.path.join(model_dir, self.config["checkpoint"])
        self.classes = {int(k): v for k, v in self.config["classes"].items()}
        self.thresholds = self.config["recommended_thresholds"]
        self.device = device
        self._rf = None

    def load(self):
        if self._rf is not None:
            return self
        import torch
        from rfdetr import RFDETRSeg2XLarge
        from safetensors.torch import load_file

        if self.config.get("architecture") != "RFDETRSeg2XLarge":
            raise ValueError(f"不支持的架构: {self.config.get('architecture')}")
        kwargs = dict(resolution=self.config["resolution"], num_classes=len(self.classes),
                      num_select=self.config["num_select"], pretrain_weights=None)
        if self.device:
            kwargs["device"] = self.device
        rf = RFDETRSeg2XLarge(**kwargs)
        net = rf.model.model
        state = load_file(self.ckpt)
        expected = net.state_dict()
        missing = [k for k in expected if k not in state]
        unexpected = [k for k in state if k not in expected]
        bad_shape = [k for k in expected if k in state and tuple(state[k].shape) != tuple(expected[k].shape)]
        if missing or unexpected or bad_shape:
            raise RuntimeError(
                f"Koharu 权重与 rfdetr 模型对不上：缺 {len(missing)} {missing[:3]}，"
                f"多 {len(unexpected)} {unexpected[:3]}，形状不符 {len(bad_shape)} {bad_shape[:3]}")
        net.load_state_dict(state, strict=True)
        net.eval()
        rf.model.class_names = [self.classes[i] for i in sorted(self.classes)]
        self._rf = rf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def detect(self, img_rgb):
        """img_rgb: (H,W,3) uint8 → [{cls, box, mask(框内 bool), score}]，按各类推荐阈值过滤。

        先把图缩到长边不超过模型输入分辨率再推理：模型内部本来就缩到这个分辨率，
        而 rfdetr 会把全部候选掩膜放大到输入图尺寸，大图直接送进去显存峰值会到 9GB+。
        """
        import cv2
        from PIL import Image

        self.load()
        h, w = img_rgb.shape[:2]
        s = min(1.0, self.config["resolution"] / max(h, w))
        small = img_rgb
        if s < 1.0:
            small = cv2.resize(img_rgb, (max(1, round(w * s)), max(1, round(h * s))),
                               interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        min_thr = min(self.thresholds.values())
        det = self._rf.predict(Image.fromarray(small), threshold=min_thr)
        out = []
        masks = det.mask if det.mask is not None else [None] * len(det)
        for xyxy, cid, score, m in zip(det.xyxy, det.class_id, det.confidence, masks):
            cls = self.classes.get(int(cid))
            if cls is None or float(score) < self.thresholds.get(cls, 0.5):
                continue
            sb = clip_box([np.floor(xyxy[0]), np.floor(xyxy[1]), np.ceil(xyxy[2]), np.ceil(xyxy[3])], sw, sh)
            if sb[2] <= sb[0] or sb[3] <= sb[1]:
                continue
            box = clip_box([sb[0] / s, sb[1] / s, sb[2] / s, sb[3] / s], w, h)
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bw <= 0 or bh <= 0:
                continue
            if m is None:
                mc = np.ones((bh, bw), dtype=bool)
            else:
                part = np.asarray(m, dtype=np.uint8)[sb[1]:sb[3], sb[0]:sb[2]]
                mc = cv2.resize(part, (bw, bh), interpolation=cv2.INTER_NEAREST) > 0
            out.append({"cls": cls, "box": box, "mask": mc, "score": float(score)})
        return out
