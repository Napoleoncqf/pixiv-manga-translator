"""每页中间结果落盘（<stem>.json）与断点续跑判定。

JSON 记录：源图哈希、状态、气泡与翻译单元（框 + 掩膜 RLE + 译文等）、所用上下文页。
有了它，改译文或改排版只需 --rerender，不用重调 Gemini。
"""

import hashlib
import json
import os
import re

from pipeline.masks import rle_decode, rle_encode

VERSION = 1

NO_TEXT = "no_text"        # 没有要翻译的字，不出图
TRANSLATED = "translated"  # Gemini 结果已校验并落盘，还没渲染
RENDERED = "rendered"      # 已出图
FAILED = "failed"          # 本页失败，下次重跑

TRANSLATE, RENDER, SKIP = "translate", "render", "skip"


def natural_key(name):
    """文件名里的数字按数值比较：xx_p2 排在 xx_p10 前面。"""
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_path(output_dir, stem):
    return os.path.join(output_dir, stem + ".json")


def png_path(output_dir, stem):
    return os.path.join(output_dir, stem + "_translated.png")


def save_page(path, page):
    """先写临时文件再改名，进程中途被杀也不会留下半截 JSON。"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(page, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_page(path):
    """读不到或内容损坏都返回 None（当作没有中间结果）。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            page = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(page, dict) or page.get("version") != VERSION:
        return None
    return page


def resume_action(page, src_hash, png_exists, force=False, rerender=False):
    """决定这一页要做什么：重新翻译 / 只渲染 / 跳过。"""
    valid = page is not None and page.get("sha256") == src_hash
    status = page.get("status") if valid else None
    if rerender:
        # no_text 也重渲染：手把某个单元的类型/译文改成要翻译的，--rerender 才能生效
        return RENDER if status in (TRANSLATED, RENDERED, NO_TEXT) else SKIP
    if force or not valid or status == FAILED:
        return TRANSLATE
    if status == NO_TEXT:
        return SKIP
    if status == TRANSLATED or (status == RENDERED and not png_exists):
        return RENDER
    return SKIP if status == RENDERED else TRANSLATE


_UNIT_FIELDS = ("id", "origin", "box", "bubble", "panel", "source", "translation",
                "type", "color", "direction", "clean")


def dump_units(units):
    out = []
    for u in units:
        d = {k: u[k] for k in _UNIT_FIELDS if k in u}
        d["mask"] = rle_encode(u["mask"])
        d["stroke"] = rle_encode(u["stroke"])
        out.append(d)
    return out


def load_units(items):
    units = []
    for d in items:
        u = dict(d)
        u["mask"] = rle_decode(d["mask"])
        u["stroke"] = rle_decode(d["stroke"])
        units.append(u)
    return units


def dump_bubbles(bubbles):
    return [{"box": b["box"], "mask": rle_encode(b["mask"])} for b in bubbles]


def load_bubbles(items):
    return [{"box": d["box"], "mask": rle_decode(d["mask"])} for d in items]
