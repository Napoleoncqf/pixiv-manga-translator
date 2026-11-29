"""
漫画翻译嵌字 - 日文 → 中文

每页流程：
    Koharu 版面分割 + CTD 补召回 → 生成翻译单元（排好阅读顺序）
    → 一次 Gemini 调用（编号整页图 + 每个单元放大图 + 术语表 + 前几页译文）翻译并查漏
    → 结果校验后落盘 <页>.json → 分级擦除（纯色 / lama-manga）→ Saber 渲染

使用方法（两个进程、两个 venv，见 README）:
    1. 后端: SABER_HEADLESS=1 venv/Scripts/python app.py
    2. 翻译: venv-pipeline/Scripts/python translate_manga.py <输入目录> [输出目录]
       常用参数: --pages '*_p3*'  --force  --rerender
"""
import argparse
import base64
import fnmatch
import gc
import io
import json
import os
import re
import sys
import time

import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

from pipeline import store
from pipeline.context import build_context_prompt, is_skip_word, load_series_config, previous_pages
from pipeline.inpaint import analyze_units, erase_units
from pipeline.masks import (box_area, box_intersection, box_union, clip_box, containment, crop,
                            decode_png_mask_b64, erode, expand_box, inter_area, iou, mask_bbox)
from pipeline.regions import bubble_of, build_units
from fallback_llm import FallbackError, fallback_configured, fallback_json, fallback_models
from vertex_auth import auth_configured, build_vertex_client

# 加载 .env 配置
load_dotenv()

API_BASE = os.getenv("TRANSLATE_API_BASE", "http://127.0.0.1:5000/api")
MODEL = os.getenv("TRANSLATE_MODEL", "gemini-3.1-pro-preview")
FONT = os.getenv("TRANSLATE_FONT", "src/app/static/fonts/ZhanKuKuaiLeTi.ttf")
FONT_CAP_RATIO = 0.06  # 自动字号上限 = 图片短边 × 此值（2315px 宽约 138px，和原作强调字差不多）

STATS = {"gemini_calls": 0, "fallback_calls": 0}

# ── Vertex 调用（鉴权在 vertex_auth.py：有项目配置走 ADC，否则回退旧 key）──

class GeminiError(RuntimeError):
    """Gemini 调用没有拿到完整的正常结果（被拦截、截断、HTTP 错误、JSON 不合法）。"""


# 连不上或连接被中途断开（代理节点抖动时常见 SSLEOFError）就等一会儿重连；读超时不在此列，
# 那是已经等满了 timeout 秒，交给调用方自己的重试
NETWORK_RETRY_DELAYS = (5, 15)

# 思考档位：Gemini 3 系列用 thinkingLevel，2.5 系列用 thinkingBudget（token 数）
_THINKING_BUDGETS = {"low": 1536, "high": 8192}


def _thinking_config(model, level):
    if str(model).startswith("gemini-3"):
        return {"thinkingLevel": level.upper()}
    return {"thinkingBudget": _THINKING_BUDGETS[level]}


def chat_create(model=None, messages=None, temperature=0.1, max_tokens=4000,
                timeout=None, response_schema=None, thinking="low"):
    """调用 Vertex generateContent，返回模型输出的文本。

    messages 沿用 OpenAI 的 text / image_url(data URL) 写法。给了 response_schema
    就要求模型按该 schema 返回 JSON。只有 finishReason == STOP 才算成功，其余一律抛
    GeminiError（不把截断或被拦截的输出当成正常结果）。
    """
    contents = []
    for msg in messages:
        parts = []
        c = msg.get("content")
        if isinstance(c, str):
            parts.append({"text": c})
        else:
            for item in c:
                if item.get("type") == "text":
                    parts.append({"text": item.get("text", "")})
                elif item.get("type") == "image_url":
                    head, b64 = item["image_url"]["url"].split(",", 1)
                    mime = head[len("data:"):].split(";", 1)[0]
                    parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        contents.append({"role": "user", "parts": parts})
    gen_config = {
        "temperature": temperature,
        # 思考 token 也算在 maxOutputTokens 里，必须给输出留足余量
        "maxOutputTokens": max_tokens,
        "thinkingConfig": _thinking_config(model, thinking),
    }
    if response_schema is not None:
        gen_config["responseMimeType"] = "application/json"
        gen_config["responseSchema"] = response_schema
    payload = {"contents": contents, "generationConfig": gen_config}
    STATS["gemini_calls"] += 1
    # 这里抛出的异常一律只报类型：异常文本可能带请求 URL（旧 key 方式时 URL 里有凭据）或请求头
    try:
        client = build_vertex_client()
    except Exception as e:
        raise GeminiError(f"Vertex 鉴权准备失败: {type(e).__name__}") from None
    for delay in (*NETWORK_RETRY_DELAYS, None):
        try:
            r = client.post(model, payload, timeout=timeout or 300)
            break
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as e:
            if delay is None:
                raise GeminiError(f"Vertex {model} 网络错误，重试 {len(NETWORK_RETRY_DELAYS)} 次仍失败: "
                                  f"{type(e).__name__}") from None
            print(f"     ⚠ Vertex 网络错误（{type(e).__name__}），{delay} 秒后重试")
            time.sleep(delay)
        except Exception as e:  # 读超时、鉴权刷新失败等：交给调用方的整页重试和备用模型
            raise GeminiError(f"Vertex {model} 请求失败: {type(e).__name__}") from None
    try:
        data = _as_dict(r.json())
    except ValueError:
        data = {}
    if r.status_code != 200:
        # 只报 HTTP 码和错误枚举（如 RESOURCE_EXHAUSTED）：旧 key 方式的错误详情
        # 可能回显请求元数据，凭据不能进日志。
        status = _enum(_as_dict(data.get("error")).get("status"))
        raise GeminiError(f"Vertex {model} HTTP {r.status_code} {status}".rstrip())
    block = _as_dict(data.get("promptFeedback")).get("blockReason")
    if block:
        raise GeminiError(f"Vertex {model} 请求被拦截: {_enum(block) or '原因不明'}")
    cands = data.get("candidates")
    cand = _as_dict(cands[0]) if isinstance(cands, list) and cands else {}
    if not cand:
        raise GeminiError(f"Vertex {model} 没有返回候选结果")
    finish = cand.get("finishReason")
    if finish != "STOP":
        raise GeminiError(f"Vertex {model} 未正常结束: finishReason={_enum(finish) or '空'}")
    parts = _as_dict(cand.get("content")).get("parts")
    if not isinstance(parts, list):
        raise GeminiError(f"Vertex {model} 返回内容格式不对")
    return "".join(p["text"] for p in parts
                   if isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought"))


def _as_dict(x):
    return x if isinstance(x, dict) else {}


def _enum(v):
    """只放行枚举样子的值（大写字母和下划线），别的一律不回显。"""
    return v if isinstance(v, str) and re.fullmatch(r"[A-Z_]{1,40}", v) else ""


def gemini_json(response_schema, **kwargs):
    """chat_create + JSON 解析；解析失败同样抛 GeminiError。"""
    text = chat_create(response_schema=response_schema, **kwargs)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise GeminiError(f"返回内容不是合法 JSON: {e}") from e


# ── 工具函数 ─────────────────────────────────────────────

def b64_to_file(b64_str, path):
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    with open(path, "wb") as f:
        f.write(base64.b64decode(b64_str))


def sanitize_translated_text(text):
    """清理译文里会渲染出错的字符。

    - 日文长音符 ー 在中文里不对，换成破折号；全角波浪线换成 ASCII（渲染器竖排时统一转竖排波浪线）。
    - ♪★♡ 等符号保留：主字体缺这些字时渲染器会用系统回退字体（src/core/rendering.py 的 FALLBACK_FONTS）。
    - 数字间被错用的中文句号、逗号改回 ASCII（38。3 → 38.3）。
    - 去掉末尾不认识的垃圾符号，以及句末多出来的逗号、顿号。
    """
    if not text:
        return text
    text = text.replace("ー", "—").replace("～", "~")

    text = re.sub(r'(\d)[。．](\d)', r'\1.\2', text)
    text = re.sub(r'(\d)，(\d)', r'\1,\2', text)

    text = re.sub(
        "[^\\w一-鿿　-〿。，！？、：；“”‘’「」『』（）—…·.,!?:;()\\-~\\s♥♡♪♬★☆]+$",
        '', text
    )
    return text.rstrip().rstrip("，、,")


# ── 编号整页图与放大图 ─────────────────────────────────────

def _get_annotation_font(size=40):
    """找一个能渲染编号的字体"""
    for fp in [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _make_annotated_page(img_arr, coords, max_dim=1600):
    """在原图上画红色编号框，返回 (缩放后的 PNG bytes, scale)"""
    pil = Image.fromarray(img_arr).convert("RGB").copy()
    draw = ImageDraw.Draw(pil)
    font_size = max(24, int(min(pil.size) * 0.025))
    font = _get_annotation_font(font_size)

    for i, c in enumerate(coords):
        x1, y1, x2, y2 = [int(v) for v in c]
        num = str(i + 1)
        # 红色框
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        # 编号标签：放在左上角外侧（如果溢出顶边就放内侧）
        try:
            bbox = draw.textbbox((0, 0), num, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            tw, th = font_size, font_size
        lx1 = x1 - 4
        ly1 = y1 - th - 8
        if ly1 < 2:
            ly1 = y1 + 2
        lx2 = lx1 + tw + 8
        ly2 = ly1 + th + 6
        draw.rectangle([lx1, ly1, lx2, ly2], fill=(255, 0, 0))
        draw.text((lx1 + 4, ly1 + 2), num, fill=(255, 255, 255), font=font)

    # 缩小到合理尺寸
    w, h = pil.size
    scale = min(max_dim / w, max_dim / h, 1.0)
    if scale < 1.0:
        pil = pil.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue(), scale


def _crop_bubble(img_arr, coord, pad_ratio=0.12, min_pad=15):
    x1, y1, x2, y2 = [int(v) for v in coord]
    ih, iw = img_arr.shape[:2]
    pad_x = max(min_pad, int((x2 - x1) * pad_ratio))
    pad_y = max(min_pad, int((y2 - y1) * pad_ratio))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(iw, x2 + pad_x)
    cy2 = min(ih, y2 + pad_y)
    return img_arr[cy1:cy2, cx1:cx2]


# ── 本地模型（运行在 venv-pipeline）────────────────────────

_MODELS = {}


def get_layout():
    if "layout" not in _MODELS:
        from pipeline.layout import KoharuLayout
        _MODELS["layout"] = KoharuLayout().load()
    return _MODELS["layout"]


def get_lama():
    if "lama" not in _MODELS:
        from pipeline.inpaint import LamaManga
        _MODELS["lama"] = LamaManga().load()
    return _MODELS["lama"]


def release_models():
    """释放 Koharu / LaMa 占的显存（网页服务空闲时用）。下次 get_layout / get_lama 会重新加载。"""
    if not _MODELS:
        return False
    _MODELS.clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return True


def run_ctd(img_b64, shape):
    """Saber 后端的 CTD：返回 (框列表, 原图尺寸 bool 文字掩膜)。只用于补召回和笔画级擦除。"""
    det = requests.post(f"{API_BASE}/parallel/detect",
                        json={"image": img_b64, "detector_type": "ctd"}, timeout=120).json()
    if not det.get("success"):
        raise RuntimeError(f"CTD 检测失败: {det.get('error')}")
    boxes = [[int(v) for v in c] for c in det.get("bubble_coords", [])]
    return boxes, decode_png_mask_b64(det.get("raw_mask"), shape)


# ── Gemini 整页翻译（编号整页图 + 每个单元放大图，一次调用顺带查漏）──────

TRANSLATE_TYPES = ("dialogue", "narration", "thought")
UNIT_TYPES = ["dialogue", "narration", "thought", "sfx", "label", "non_japanese", "unreadable"]

PAGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "regions": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {
                "id": {"type": "INTEGER"},
                "source": {"type": "STRING"},
                "translation": {"type": "STRING"},
                "type": {"type": "STRING", "enum": UNIT_TYPES},
            },
            "required": ["id", "source", "translation", "type"],
        }},
        "missed": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {
                "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                "text": {"type": "STRING"},
            },
            "required": ["box_2d"],
        }},
        "glossary_additions": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {"source": {"type": "STRING"}, "target": {"type": "STRING"}},
            "required": ["source", "target"],
        }},
    },
    "required": ["regions", "missed", "glossary_additions"],
}

# 备用模型（OpenAI 兼容接口）没有 responseSchema，靠这段说明约束输出
FALLBACK_SCHEMA_HINT = (
    "\n只输出一个 JSON 对象，不要任何解释或代码块，结构如下：\n"
    '{"regions": [{"id": 编号整数, "source": "原文", "translation": "中文译文", '
    f'"type": {"|".join(UNIT_TYPES)} 之一}}], "missed": [], '
    '"glossary_additions": [{"source": "原文专名", "target": "译名"}]}\n'
    "regions 必须按编号 1 到 N 各一条，一个不能少。"
)


def validate_page_result(result, n):
    """regions 的编号必须恰好是 1..n，不缺、不重、不越界，类型合法；
    对白 / 旁白 / 心声必须有非空译文（空的说明模型漏翻，不能当成功缓存）。返回按编号排好的列表。"""
    if not isinstance(result, dict) or not isinstance(result.get("regions"), list):
        raise GeminiError("翻译结果缺少 regions")
    by_id = {}
    for r in result["regions"]:
        rid = r.get("id") if isinstance(r, dict) else None
        # 报错里只放校验过的编号，不回显模型返回的任意内容；bool 是 int 的子类，要单独排除
        if isinstance(rid, bool) or not isinstance(rid, int) or not 1 <= rid <= n:
            raise GeminiError("编号越界或不是整数")
        if rid in by_id:
            raise GeminiError(f"编号重复: {rid}")
        if r.get("type") not in UNIT_TYPES:
            raise GeminiError(f"编号 {rid} 类型不合法")
        for key in ("source", "translation"):  # PAGE_SCHEMA 要求两项都有，不需要翻译的类型译文填空字符串
            if not isinstance(r.get(key), str):
                raise GeminiError(f"编号 {rid} 的 {key} 缺失或不是字符串")
        if r["type"] in TRANSLATE_TYPES and not (r.get("translation") or "").strip():
            raise GeminiError(f"编号 {rid} 是 {r['type']} 但译文为空")
        by_id[rid] = r
    missing = [i for i in range(1, n + 1) if i not in by_id]
    if missing:
        raise GeminiError(f"缺编号: {missing}")
    return [by_id[i] for i in range(1, n + 1)]


def _page_prompt(units, colors, context_text, ask_missed):
    n = len(units)
    unit_lines = []
    bubble_members = {}
    for i, u in enumerate(units, 1):
        if u.get("bubble") is not None:
            bubble_members.setdefault(u["bubble"], []).append(i)
    for i, u in enumerate(units, 1):
        if u.get("bubble") is None:
            where = "气泡外（写在画面上）"
        else:
            mates = bubble_members[u["bubble"]]
            where = "气泡内" + (f"（与编号 {'、'.join(map(str, mates))} 同一个气泡，按编号顺序连起来读）"
                               if len(mates) > 1 else "")
        unit_lines.append(f"- 编号 {i}：{where}，文字颜色 {colors.get(u['id'], '未知')}")
    missed_rule = (
        "- **查漏**：如果整页上还有包含日文、需要翻译、但没有被红框标注的文字（对白、旁白、心声、标题；"
        "不含拟声词音效字、角色名牌、非日文），在 missed 里给出它的框 box_2d=[ymin, xmin, ymax, xmax]，"
        "坐标按第一张整页图归一化到 0-1000，并附上原文 text。没有就返回空数组。\n"
        if ask_missed else "- missed 返回空数组。\n")
    context_block = f"{context_text}\n\n" if context_text else ""
    return (
        f"{context_block}"
        f"这是一张日文漫画页。第一张图是整页图，我用红框和红色数字 1 到 {n} 标注了每个文字区域；"
        f"后面跟着 {n} 张按编号排列的放大截图。\n"
        f"各编号的位置与文字颜色（颜色相同的台词通常是同一个人说的）：\n"
        + "\n".join(unit_lines) + "\n\n"
        "请结合整页场景、前文和每张放大图，为每个编号输出：\n"
        "- source：原文逐字转写。\n"
        "- translation：中文译文。\n"
        "- type：dialogue=对白；narration=旁白、说明文字、标题、人物简介；thought=心声、独白；"
        "sfx=拟声词、音效字；label=角色名牌或分类标签（如「長女」「次女」）；"
        "non_japanese=非日文（英文 Logo、AM 0:30 之类的时间、页码）；unreadable=实在看不清。"
        "sfx / label / non_japanese / unreadable 的 translation 填空字符串，它们会保留原图。\n\n"
        "**要求**：\n"
        "- 每个编号只翻译它自己方框里的字，靠得再近也不要混进别的编号的内容。\n"
        "- 数字、温度、时间要先看整页场景（体温计、扑克牌、倒计时等）再确认，不要猜；"
        "小数点用 ASCII 的 .（38.3度，不写 38。3度）。\n"
        "- 对白里的叹词用中文习惯说法（うわあ→呜哇，きゃあ→呀，えっ→咦）。\n"
        "- 标点：保留原文的语气标点并换成中文标点（，。！？……～），例如「いつまで寝てんの？」→「要睡到什么时候？」；"
        "不要用空格代替标点，不要日文长音符 ー。\n"
        "- 同一个气泡被拆成几个编号时（中间夹着头像、注音之类），各编号翻译自己那一段，"
        "但按顺序连起来必须是一句通顺的中文。注音假名（小字读音）不用单独翻译。\n"
        "- 不加注释、括号说明或原文。\n"
        "- 人物设定、简介类长段落译成一段连贯中文，不分段。\n"
        "- 人名、称呼、术语沿用上面的术语表和前文。\n"
        f"{missed_rule}"
        "- glossary_additions：本页新出现的人名、称呼、专有名词及你采用的译法（术语表里已有的不用重复）。\n"
    )


def translate_units(img_arr, units, colors, context_text, ask_missed=True, max_retries=2):
    """一次 Gemini 调用翻译整页的单元。返回 (按单元顺序的结果列表, missed, glossary_additions, 实际用的模型)。

    Gemini 重试用完后，按 TRANSLATE_FALLBACK_MODEL 的顺序改试备用模型，每个一次。备用模型不查漏
    （missed 的框坐标要按 Gemini 的 0-1000 归一化，别家模型的坐标习惯不同，框错了会把译文贴到别处）。
    """
    page_bytes, _ = _make_annotated_page(img_arr, [u["box"] for u in units], max_dim=2400)
    images = [
        {"type": "text", "text": "【整页图（红色数字为编号）】"},
        {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(page_bytes).decode()}},
    ]
    for i, u in enumerate(units, 1):
        buf = io.BytesIO()
        Image.fromarray(_crop_bubble(img_arr, u["box"])).save(buf, format="PNG")
        images.append({"type": "text", "text": f"【编号 {i} 的放大图】"})
        images.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}})
    content = [{"type": "text", "text": _page_prompt(units, colors, context_text, ask_missed)}] + images

    last_error = None
    for attempt in range(max_retries):
        try:
            result = gemini_json(
                PAGE_SCHEMA,
                model=MODEL,
                messages=[{"role": "user", "content": content}],
                temperature=0.1,
                max_tokens=32000,  # 思考 token 也计入上限，给足输出余量
                thinking="high",
                timeout=300,
            )
            regions = validate_page_result(result, len(units))
            return regions, result.get("missed") or [], result.get("glossary_additions") or [], MODEL
        except GeminiError as e:
            last_error = e
            print(f"     ⚠ Gemini 翻译尝试 {attempt + 1}/{max_retries} 失败: {e}")
    gemini_error = GeminiError(f"Gemini 翻译 {max_retries} 次都失败: {last_error}")
    if not fallback_configured():
        raise gemini_error

    fb_content = [{"type": "text", "text": _page_prompt(units, colors, context_text, False)}] + images
    for model in fallback_models():
        STATS["fallback_calls"] += 1
        print(f"     ↪ 改用备用模型 {model} ...")
        try:
            result = fallback_json([{"role": "user", "content": fb_content}], model=model,
                                   schema_hint=FALLBACK_SCHEMA_HINT)
            regions = validate_page_result(result, len(units))
            additions = result.get("glossary_additions")
            return regions, [], additions if isinstance(additions, list) else [], model
        except Exception as e:  # 任何一家出任何错都换下一家；消息只用我们自己的异常文本
            last_error = e if isinstance(e, (FallbackError, GeminiError)) else type(e).__name__
            print(f"     ⚠ 备用模型 {model} 失败: {last_error}")
    raise GeminiError(f"{gemini_error}；备用模型也失败: {last_error}")


def _apply_translation(unit, region, skip_words):
    unit["source"] = str(region.get("source") or "")
    unit["translation"] = sanitize_translated_text(str(region.get("translation") or "")).strip()
    unit["type"] = region.get("type")
    if is_skip_word(unit["source"], skip_words) or is_skip_word(unit["translation"], skip_words):
        unit["type"] = "label"  # 角色分类标签保留原图


def should_render(unit):
    return unit.get("type") in TRANSLATE_TYPES and bool((unit.get("translation") or "").strip())


def _touches(a, b, ratio=0.2):
    """两个框的交集占较小那个框的面积不少于 ratio。"""
    small = min(box_area(a), box_area(b))
    return small > 0 and inter_area(a, b) >= ratio * small


def units_from_missed(missed, img_arr, units, sfx, bubbles, ctd_mask):
    """Gemini 报告的漏检框 → 新单元。

    框只是定位：先找整页检测里与框重叠的音效实例，再在框周围裁块重跑 Koharu，最后看 CTD 掩膜，
    拿到可靠的文字掩膜才建单元；拿不到就保留原图，记进 needs_review。
    """
    h, w = img_arr.shape[:2]
    new_units, review, used_sfx = [], [], []
    for item in missed:
        b2 = item.get("box_2d") or []
        if len(b2) != 4:
            continue
        ymin, xmin, ymax, xmax = b2
        box = clip_box([xmin / 1000 * w, ymin / 1000 * h, xmax / 1000 * w, ymax / 1000 * h], w, h)
        if box[2] - box[0] < 6 or box[3] - box[1] < 6:
            continue
        if any(containment(box, u["box"]) > 0.5 or iou(box, u["box"]) > 0.3
               for u in units + new_units):
            continue
        # 1) 整页检测里被判成音效、但 Gemini 认为是要翻译的字：直接用那个实例（掩膜准）
        promoted = [s for s in sfx if s not in used_sfx and _touches(s["box"], box)]
        if promoted:
            used_sfx.extend(promoted)
            hits, win = promoted, [0, 0, w, h]
        else:
            # 2) 在框周围裁一块重跑 Koharu（Gemini 的框常常偏、只框住一部分，窗口放宽）
            bw, bh = box[2] - box[0], box[3] - box[1]
            pad = max(bw, bh) // 2 + 32
            win = expand_box(box, pad, pad, w, h)
            local_box = [box[0] - win[0], box[1] - win[1], box[2] - win[0], box[3] - win[1]]
            hits = [inst for inst in get_layout().detect(np.ascontiguousarray(crop(img_arr, win)))
                    if inst["cls"] in ("text", "onomatopoeia") and _touches(inst["box"], local_box)]
        bw, bh = box[2] - box[0], box[3] - box[1]
        if hits:
            ub = hits[0]["box"]
            for inst in hits[1:]:
                ub = box_union(ub, inst["box"])
            local_mask = np.zeros((win[3] - win[1], win[2] - win[0]), dtype=bool)
            for inst in hits:
                x1, y1, x2, y2 = inst["box"]
                local_mask[y1:y2, x1:x2] |= inst["mask"]
            ubox = [ub[0] + win[0], ub[1] + win[1], ub[2] + win[0], ub[3] + win[1]]
            umask = crop(local_mask, ub).copy()
        elif crop(ctd_mask, box).sum() >= 0.03 * bw * bh:
            ubox, umask = box, crop(ctd_mask, box).copy()
        else:
            review.append({"box": box, "text": item.get("text", ""), "reason": "找不到可靠的文字掩膜"})
            continue
        bubble, _ = bubble_of(ubox, umask, bubbles)
        new_units.append({"cls": "text", "box": ubox, "mask": umask, "score": 0.0,
                          "bubble": bubble, "panel": None, "origin": "vision",
                          "stroke": crop(ctd_mask, ubox).copy()})
    return new_units, review


def translate_stage(img_arr, img_b64, page, cfg, prev_pages):
    """检测 → 生成单元 → Gemini 翻译（含查漏）。结果写进 page（未序列化的单元在 page["_units"]）。"""
    shape = img_arr.shape[:2]
    print("  [检测] Koharu 分割 + CTD ...")
    instances = get_layout().detect(img_arr)
    ctd_boxes, ctd_mask = run_ctd(img_b64, shape)
    n_text = sum(1 for i in instances if i["cls"] in ("text", "onomatopoeia"))
    if n_text and not ctd_boxes:
        print("  ⚠ Koharu 找到文字但 CTD 返回 0 个框（CTD 可能出错，补召回失效）")
    layout = build_units(instances, ctd_boxes, ctd_mask, shape)
    units, bubbles, sfx = layout["units"], layout["bubbles"], layout["sfx"]
    if not units and sfx:
        # 整页一个文字单元都没有、却有音效判定：可能是旁白全被误判成音效。
        # 把音效实例交给 Gemini 判类型（判成 sfx 照样保留原图），顺带跑一次查漏。
        for k, s in enumerate(sfx, 1):
            s.update(id=k, origin="koharu_sfx", panel=None, stroke=crop(ctd_mask, s["box"]).copy())
        units, sfx = sfx, []
    by_origin = {}
    for u in units:
        by_origin[u["origin"]] = by_origin.get(u["origin"], 0) + 1
    print(f"  单元 {len(units)} 个 {by_origin}，气泡 {len(bubbles)}，音效 {len(sfx)}")
    page.update(bubbles=bubbles, sfx=[s["box"] for s in sfx], needs_review=[],
                glossary_additions=[], context_pages=[s for s, _ in prev_pages])
    if not units:
        page["status"] = store.NO_TEXT
        page["_units"] = []
        return page

    context_text = build_context_prompt(cfg, prev_pages)
    colors = {k: v["color"] for k, v in analyze_units(img_arr, units, bubbles).items()}
    print(f"  [翻译] {MODEL}，{len(units)} 个单元 ...")
    regions, missed, additions, used = translate_units(img_arr, units, colors, context_text, ask_missed=True)
    for u, r in zip(units, regions):
        _apply_translation(u, r, cfg["skip_words"])
    if used != MODEL:
        page["model"] = used
        page["fallback_model"] = used
        page["needs_review"] = [{"text": f"本页由备用模型 {used} 翻译，没有查漏"}]

    if missed:
        new_units, review = units_from_missed(missed, img_arr, units, sfx, bubbles, ctd_mask)
        page["needs_review"] = page["needs_review"] + review
        print(f"  [查漏] Gemini 报告 {len(missed)} 处，新建单元 {len(new_units)}，待复核 {len(review)}")
        if new_units:
            for k, u in enumerate(new_units, len(units) + 1):
                u["id"] = k
            all_colors = analyze_units(img_arr, units + new_units, bubbles)
            colors2 = {u["id"]: all_colors[u["id"]]["color"] for u in new_units}
            regions2, _, additions2, used2 = translate_units(img_arr, new_units, colors2, context_text,
                                                             ask_missed=False)
            for u, r in zip(new_units, regions2):
                _apply_translation(u, r, cfg["skip_words"])
            if used2 != MODEL:  # 整页是 Gemini 翻的，只是补漏的几个字用了备用，不算整页备用
                page["needs_review"].append({"text": f"查漏补的字由备用模型 {used2} 翻译"})
            units = units + new_units
            additions = list(additions) + list(additions2)

    page["glossary_additions"] = [{"source": str(g.get("source", "")), "target": str(g.get("target", ""))}
                                  for g in additions if isinstance(g, dict) and g.get("source") and g.get("target")]
    page["status"] = store.TRANSLATED
    page["_units"] = units
    for u in units:
        mark = "→" if should_render(u) else "⊘"
        print(f"   {mark} [{u['id']}] {u['type']}: {u['source'][:30]} => {u['translation'][:30]}")
    return page


# ── 排版与渲染 ─────────────────────────────────────────────

def layout_box(unit, bubbles, sole_in_bubble):
    """排版框。独占一个气泡时用气泡内部（日文竖排的字框太窄，中文放进整个气泡字号才上得去）。"""
    box = unit["box"]
    if unit.get("bubble") is None or not sole_in_bubble:
        return list(box)
    b = bubbles[unit["bubble"]]
    bx = b["box"]
    r = int(0.1 * min(bx[2] - bx[0], bx[3] - bx[1]))
    body = mask_bbox(erode(b["mask"], r)) if r > 0 else None  # 腐蚀掉气泡尾巴
    if body is None:
        body = [0, 0, bx[2] - bx[0], bx[3] - bx[1]]
    body = [body[0] + bx[0], body[1] + bx[1], body[2] + bx[0], body[3] + bx[1]]
    # 每边内缩 15%：椭圆内接矩形约占外接矩形的 70.7%，留到 70% 才不会顶到边线
    sx, sy = int(0.15 * (body[2] - body[0])), int(0.15 * (body[3] - body[1]))
    inner = [body[0] + sx, body[1] + sy, body[2] - sx, body[3] - sy]
    if inner[2] <= inner[0] or inner[3] <= inner[1]:
        return list(box)
    return box_intersection(box_union(inner, box), bx)


def choose_direction(text, render_box, unit_box):
    """漫画中文默认竖排；含数字、单字、只有 ？！（如「？？？」）、横扁标题、横宽框才横排。

    只有 ？！ 时竖排，Saber 会把 3 个以上连续的 ？！ 整体旋转 90 度；横排在窄框里逐行排反而是竖直一列。
    省略号不在此列（竖排的 ︙ 更自然）。
    """
    bw, bh = render_box[2] - render_box[0], render_box[3] - render_box[1]
    obw, obh = unit_box[2] - unit_box[0], unit_box[3] - unit_box[1]
    if re.search(r"\d", text) or len(text) == 1 or re.fullmatch(r"[？！?!]+", text):
        return "horizontal"
    if obw > obh * 1.3 and obh < 150:
        return "horizontal"
    if bw > bh * 1.5:
        return "horizontal"
    return "vertical"


def _luma(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b


def render_stage(img_arr, units, bubbles, out_path):
    """分级擦除 → Saber 渲染 → 写 PNG。返回实际渲染的单元数。"""
    h, w = img_arr.shape[:2]
    for u in units:  # 手改过的译文和旧 JSON 也按当前规则清理一遍
        u["translation"] = sanitize_translated_text(u.get("translation") or "")
    todo = [u for u in units if should_render(u)]
    if not todo:
        return 0
    analysis = analyze_units(img_arr, units, bubbles)
    clean, info = erase_units(img_arr, units, bubbles, get_lama(), analysis,
                              only_ids={u["id"] for u in todo})
    for u in units:
        if u["id"] in info:
            u.update(info[u["id"]])
    per_bubble = {}
    for u in todo:
        if u.get("bubble") is not None:
            per_bubble[u["bubble"]] = per_bubble.get(u["bubble"], 0) + 1

    states = []
    for u in todo:
        rb = layout_box(u, bubbles, per_bubble.get(u.get("bubble"), 0) == 1)
        free = u.get("bubble") is None
        ub = u["box"]
        if free and (ub[2] - ub[0]) > (ub[3] - ub[1]) * 1.3 and (ub[3] - ub[1]) < 150:
            extra = (ub[3] - ub[1]) // 2  # 横扁标题：高度扩一倍，自动字号才给得大
            rb = [rb[0], max(0, rb[1] - extra), rb[2], min(h, rb[3] + extra)]
        direction = choose_direction(u["translation"], rb, ub)
        u["direction"] = direction
        color = u.get("color") or "#000000"
        # 只有背景复杂（走了 LaMa）的字才加描边和背景拉开；纯色底上加描边反而显脏
        stroke = u.get("clean") == "lama"
        states.append({
            "originalText": u.get("source", ""),
            "translatedText": u["translation"],
            "textboxText": "",
            "coords": rb,
            "polygon": [],
            "fontSize": 28,
            "fontFamily": FONT,
            "textDirection": direction,
            "autoTextDirection": direction,
            "textColor": color,
            "fillColor": "#FFFFFF",
            "rotationAngle": 0,
            "position": {"x": 0, "y": 0},
            "strokeEnabled": stroke,
            "strokeColor": "#FFFFFF" if _luma(color) < 128 else "#000000",
            "strokeWidth": 3 if stroke else 0,
            "inpaintMethod": "solid",
            "autoFgColor": None,
            "autoBgColor": None,
        })

    buf = io.BytesIO()
    Image.fromarray(clean).save(buf, format="PNG")
    render = requests.post(f"{API_BASE}/parallel/render", json={
        "clean_image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
        "bubble_states": states,
        "fontSize": 28,
        "fontFamily": FONT,
        "textDirection": "vertical",
        "textColor": "#000000",
        "strokeEnabled": False,
        "strokeColor": "#FFFFFF",
        "strokeWidth": 0,
        "autoFontSize": True,
        # 渲染器默认上限 80px，3000px 级的整页上大气泡里的字会被压小
        "maxFontSize": max(80, int(min(h, w) * FONT_CAP_RATIO)),
        "use_individual_styles": True,
    }, timeout=180).json()
    if not render.get("success"):
        raise RuntimeError(f"渲染失败: {render.get('error')}")
    failed = render.get("failed_bubbles") or []
    if failed:
        # 原文已擦、译文没画上的图不能当成品；不写 PNG，页状态留在 translated，重跑只重渲染
        ids = [todo[i]["id"] for i in failed if 0 <= i < len(todo)]
        raise RuntimeError(f"{len(failed)} 个单元渲染失败（单元 {ids}）")
    tmp = out_path + ".tmp.png"
    b64_to_file(render["final_image"], tmp)
    os.replace(tmp, out_path)
    return len(todo)


# ── 主流程 ───────────────────────────────────────────────

def _serialize(page):
    out = {k: v for k, v in page.items() if not k.startswith("_") and k != "bubbles"}
    out["bubbles"] = store.dump_bubbles(page.get("bubbles") or [])
    out["units"] = store.dump_units(page.get("_units") or [])
    return out


def pages_using_context(output_dir, stems, stem):
    """后续页里把 stem 当过上下文的页（按自然顺序）。"""
    later = stems[stems.index(stem) + 1:] if stem in stems else []
    return [s for s in later
            if stem in ((store.load_page(store.json_path(output_dir, s)) or {}).get("context_pages") or [])]


def process_page(img_path, output_dir, stems, cfg, force=False, rerender=False):
    """处理一页，返回最终状态。异常向上抛（main 记入失败）。"""
    name = os.path.basename(img_path)
    stem = os.path.splitext(name)[0]
    jp, pp = store.json_path(output_dir, stem), store.png_path(output_dir, stem)
    src_hash = store.file_sha256(img_path)
    page = store.load_page(jp)
    action = store.resume_action(page, src_hash, os.path.exists(pp), force, rerender)
    if action == store.SKIP:
        status = page.get("status") if page else "无中间结果"
        print(f"  跳过（{status}）")
        return status

    with open(img_path, "rb") as f:
        raw = f.read()
    img_arr = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    h, w = img_arr.shape[:2]

    if action == store.TRANSLATE:
        had_translation = page is not None and page.get("status") in (store.TRANSLATED, store.RENDERED)
        ext = os.path.splitext(name)[1].lower().lstrip(".")
        mime = {"jpg": "jpeg", "jpeg": "jpeg"}.get(ext, ext)
        img_b64 = f"data:image/{mime};base64," + base64.b64encode(raw).decode()
        fresh = {"version": store.VERSION, "source": name, "sha256": src_hash,
                 "size": [h, w], "model": MODEL}
        prev = previous_pages(output_dir, stems, stem)
        try:
            page = translate_stage(img_arr, img_b64, dict(fresh), cfg, prev)
        except Exception as e:
            store.save_page(jp, dict(fresh, status=store.FAILED, error=f"{type(e).__name__}: {e}"[:500]))
            raise
        page = _serialize(page)
        store.save_page(jp, page)  # 先落盘：渲染失败重跑时不用再调 Gemini
        if had_translation:
            affected = pages_using_context(output_dir, stems, stem)
            if affected:
                print(f"  ⚠ 本页重新翻译了；这些后续页用它当过上下文，需要时用 --force 重跑：{affected}")
        if page["status"] == store.NO_TEXT:
            print("  没有要翻译的文字")
            return store.NO_TEXT

    units = store.load_units(page["units"])
    bubbles = store.load_bubbles(page.get("bubbles") or [])
    print(f"  [擦除+渲染] {sum(should_render(u) for u in units)} 个单元 ...")
    n = render_stage(img_arr, units, bubbles, pp)
    if n == 0:
        page["status"] = store.NO_TEXT
        print("  没有需要渲染的单元（都是音效/标签/非日文）")
    else:
        page["status"] = store.RENDERED
        page["units"] = store.dump_units(units)
        clean_stats = {}
        for u in units:
            if u.get("clean"):
                clean_stats[u["clean"]] = clean_stats.get(u["clean"], 0) + 1
        print(f"  擦除方式 {clean_stats}，已保存 {pp}")
    store.save_page(jp, page)
    return page["status"]


def main():
    parser = argparse.ArgumentParser(description="漫画翻译嵌字（日文 → 中文）")
    parser.add_argument("input_dir", nargs="?", default="3sisters", help="输入图片目录")
    parser.add_argument("output_dir", nargs="?", default=None, help="输出目录（默认: 输入目录/translated）")
    parser.add_argument("--pages", default=None, help="只处理文件名匹配的页，如 '*_p1*'（通配符，逗号分隔多个）")
    parser.add_argument("--force", action="store_true", help="忽略中间结果，重新检测和翻译")
    parser.add_argument("--rerender", action="store_true",
                        help="只用已有 JSON 重新擦除和渲染（不调 Gemini；手改译文后用）")
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir or os.path.join(input_dir, "translated")
    os.makedirs(output_dir, exist_ok=True)

    if not args.rerender and not auth_configured():
        print("ERROR: Vertex ADC is not configured. Set VERTEX_PROJECT_ID/"
              "GOOGLE_APPLICATION_CREDENTIALS, or provide a legacy API key.")
        sys.exit(1)

    image_exts = (".jpg", ".jpeg", ".png", ".webp")
    images = sorted((f for f in os.listdir(input_dir)
                     if os.path.isfile(os.path.join(input_dir, f)) and f.lower().endswith(image_exts)),
                    key=store.natural_key)
    if not images:
        print(f"No images found in {input_dir}")
        sys.exit(1)
    stems = [os.path.splitext(f)[0] for f in images]
    selected = images
    if args.pages:
        patterns = [p.strip() for p in args.pages.split(",") if p.strip()]
        selected = [f for f in images if any(fnmatch.fnmatch(f, p) for p in patterns)]

    cfg = load_series_config(input_dir)
    print(f"共 {len(images)} 张，本次处理 {len(selected)} 张；输出 {output_dir}")
    print(f"模型 {MODEL}；字体 {FONT}；系列配置 {cfg['path'] or '无（用默认跳过词）'}")

    results, failed = {}, []
    t_all = time.time()
    for idx, fname in enumerate(selected, 1):
        print(f"\n[{idx}/{len(selected)}] {fname}")
        t0, calls0 = time.time(), STATS["gemini_calls"]
        try:
            status = process_page(os.path.join(input_dir, fname), output_dir, stems, cfg,
                                  force=args.force, rerender=args.rerender)
            results[status] = results.get(status, 0) + 1
        except Exception as e:
            print(f"  ✗ 失败: {type(e).__name__}: {e}")
            failed.append(fname)
        print(f"  用时 {time.time() - t0:.1f}s，Gemini 调用 {STATS['gemini_calls'] - calls0} 次")

    print(f"\n{'=' * 60}")
    print(f"完成：{results}；失败 {len(failed)} 张；总用时 {time.time() - t_all:.0f}s，"
          f"Gemini 调用共 {STATS['gemini_calls']} 次"
          + (f"，备用模型 {STATS['fallback_calls']} 次" if STATS["fallback_calls"] else ""))
    for f in failed:
        print(f"  - {f}（上次成功的图如果有会保留；JSON 标记为 failed，下次重跑）")
    review = []
    for fname in selected:
        pg = store.load_page(store.json_path(output_dir, os.path.splitext(fname)[0]))
        if pg and pg.get("needs_review"):
            review.append(f"{fname}: " + "、".join(r.get("text") or "?" for r in pg["needs_review"]))
    if review:
        print("待复核（查漏发现的字没找到可靠掩膜而保留原图，或本页用了备用模型）：")
        for line in review:
            print(f"  - {line}")
    if failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
