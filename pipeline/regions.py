"""把 Koharu 分割结果和 CTD 结果整理成翻译单元。

规则（理由见 Koharu Layout HighRes 模型卡的 Limitations）：
- 翻译单元以 Koharu 的 text 实例为准（块级）。
- onomatopoeia 落在气泡里按对白处理（短句「!」「で?」常被误判成音效）；气泡外的才算音效，跳过。
- 同一处字同时被判成 text 和音效时，保留置信度高的那个；text 嵌套在更大的 text 里时并进大的。
- CTD 把多行合成一个框，和 Koharu 不是一一对应，所以不做 IoU 配对；只有被 Koharu 文字/音效框
  覆盖不到 30% 的 CTD 框才作为补召回单元。CTD 的整页掩膜另外用作笔画级擦除掩膜。
"""

import numpy as np

from pipeline.masks import box_area, box_intersection, clip_box, containment, crop, iou

TEXT, SFX, BUBBLE, PANEL = "text", "onomatopoeia", "bubble", "panel"

IN_BUBBLE_FRACTION = 0.5     # 实例掩膜有一半以上落在气泡掩膜里，就算气泡内
CTD_RECALL_MAX_COVER = 0.3   # CTD 框被已有文字/音效框覆盖不到这个比例，才补成新单元
MIN_SIDE = 6                 # 小于这个边长的框忽略


def _sub_mask(box, mask, sub_box):
    """取实例（box, 框内 mask）在 sub_box 范围内的那一块。"""
    x1, y1 = sub_box[0] - box[0], sub_box[1] - box[1]
    x2, y2 = sub_box[2] - box[0], sub_box[3] - box[1]
    return mask[y1:y2, x1:x2]


def bubble_of(box, mask, bubbles):
    """返回 (气泡下标或 None, 覆盖比例)。按实例掩膜像素落在气泡掩膜里的比例选最大的。"""
    total = int(mask.sum()) or box_area(box)
    best, best_frac = None, 0.0
    for bi, b in enumerate(bubbles):
        ib = box_intersection(box, b["box"])
        if box_area(ib) == 0:
            continue
        inst = _sub_mask(box, mask, ib)
        if not mask.any():
            inst = np.ones_like(inst, dtype=bool)
        frac = float((inst & _sub_mask(b["box"], b["mask"], ib)).sum()) / total
        if frac > best_frac:
            best, best_frac = bi, frac
    if best_frac >= IN_BUBBLE_FRACTION:
        return best, best_frac
    return None, best_frac


def _overlaps(a, b):
    return iou(a["box"], b["box"]) > 0.5 or containment(a["box"], b["box"]) > 0.8 \
        or containment(b["box"], a["box"]) > 0.8


def _merge_into(big, small):
    """small 的掩膜并进 big（big 的框不变，small 超出部分丢掉——它本来就 >80% 在 big 里）。"""
    ib = box_intersection(big["box"], small["box"])
    if box_area(ib) == 0:
        return
    x1, y1 = ib[0] - big["box"][0], ib[1] - big["box"][1]
    big["mask"][y1:y1 + ib[3] - ib[1], x1:x1 + ib[2] - ib[0]] |= _sub_mask(small["box"], small["mask"], ib)


def _resolve(texts, sfxs):
    """去掉嵌套的 text、处理 text/音效重复判定。返回 (texts, sfxs)。"""
    texts = sorted(texts, key=lambda t: -box_area(t["box"]))
    kept = []
    for t in texts:
        host = next((k for k in kept if containment(t["box"], k["box"]) > 0.8), None)
        if host is not None:
            _merge_into(host, t)
        else:
            kept.append(t)
    final_t, final_s = [], list(sfxs)
    for t in kept:
        rivals = [s for s in final_s if _overlaps(t, s)]
        if rivals and max(s["score"] for s in rivals) > t["score"]:
            continue  # 音效判定更可信，这块不翻译
        final_s = [s for s in final_s if s not in rivals]
        final_t.append(t)
    return final_t, final_s


def reading_order(boxes):
    """日漫阅读顺序：先按行（纵向重叠的归为一行）从上到下，行内从右到左。返回下标列表。"""
    idx = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
    rows = []
    for i in idx:
        b = boxes[i]
        h = b[3] - b[1]
        for row in rows:
            top, bottom = row["top"], row["bottom"]
            overlap = min(bottom, b[3]) - max(top, b[1])
            if overlap >= 0.5 * min(h, bottom - top):
                row["items"].append(i)
                row["top"], row["bottom"] = min(top, b[1]), max(bottom, b[3])
                break
        else:
            rows.append({"top": b[1], "bottom": b[3], "items": [i]})
    rows.sort(key=lambda r: r["top"])
    order = []
    for row in rows:
        order.extend(sorted(row["items"], key=lambda i: -(boxes[i][0] + boxes[i][2])))
    return order


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _panel_of(box, panels):
    cx, cy = _center(box)
    for pi, p in enumerate(panels):
        x1, y1, x2, y2 = p["box"]
        if x1 <= cx < x2 and y1 <= cy < y2:
            return pi
    if not panels:
        return None
    return min(range(len(panels)),
               key=lambda pi: (_center(panels[pi]["box"])[0] - cx) ** 2
               + (_center(panels[pi]["box"])[1] - cy) ** 2)


def build_units(instances, ctd_boxes, ctd_mask, shape):
    """生成翻译单元。

    instances: Koharu 输出 [{cls, box, mask(框内 bool), score}]
    ctd_boxes: CTD 框列表；ctd_mask: 原图尺寸 bool 的 CTD 文字掩膜
    返回 {"units", "bubbles", "panels", "sfx"}，units 已按阅读顺序编号（id 从 1 开始）。
    """
    h, w = shape
    bubbles = [i for i in instances if i["cls"] == BUBBLE]
    panels = [i for i in instances if i["cls"] == PANEL]

    texts, sfxs = [], []
    for inst in instances:
        if inst["cls"] not in (TEXT, SFX):
            continue
        b = inst["box"]
        if b[2] - b[0] < MIN_SIDE or b[3] - b[1] < MIN_SIDE:
            continue
        item = dict(inst, mask=inst["mask"].copy())
        item["bubble"], _ = bubble_of(b, item["mask"], bubbles)
        if inst["cls"] == SFX and item["bubble"] is None:
            sfxs.append(item)
        else:
            item["cls"] = TEXT
            texts.append(item)
    texts, sfxs = _resolve(texts, sfxs)
    for t in texts:
        t["origin"] = "koharu"

    # CTD 补召回
    covered = np.zeros(shape, dtype=bool)
    for it in texts + sfxs:
        x1, y1, x2, y2 = it["box"]
        covered[y1:y2, x1:x2] = True
    for cb in ctd_boxes:
        b = clip_box(cb, w, h)
        bw, bh = b[2] - b[0], b[3] - b[1]
        if bw < MIN_SIDE or bh < MIN_SIDE:
            continue
        if crop(covered, b).mean() >= CTD_RECALL_MAX_COVER:
            continue
        if bw / max(bh, 1) > 4 and bh < 80:
            continue  # 极扁横条（时间戳、页码）
        m = crop(ctd_mask, b).copy()
        if m.sum() < 0.02 * bw * bh:
            m = np.ones((bh, bw), dtype=bool)
        bubble, _ = bubble_of(b, m, bubbles)
        texts.append({"cls": TEXT, "box": b, "mask": m, "score": 0.0,
                      "bubble": bubble, "origin": "ctd"})

    # 阅读顺序：分镜顺序 → 分镜内顺序
    panel_rank = {pi: r for r, pi in enumerate(reading_order([p["box"] for p in panels]))}
    groups = {}
    for t in texts:
        t["panel"] = _panel_of(t["box"], panels)
        groups.setdefault(t["panel"], []).append(t)
    units = []
    for pi in sorted(groups, key=lambda p: panel_rank.get(p, len(panels))):
        g = groups[pi]
        units.extend(g[i] for i in reading_order([t["box"] for t in g]))

    for uid, u in enumerate(units, 1):
        u["id"] = uid
        u["stroke"] = crop(ctd_mask, u["box"]).copy()
    return {"units": units, "bubbles": bubbles, "panels": panels, "sfx": sfxs}
