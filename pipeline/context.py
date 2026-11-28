"""跨页上下文与系列配置。

series.yaml（放在输入图片目录里，可选）示例：

    characters:
      - name: 長女          # 日文名或标签
        zh: 大姐            # 中文译名
        call: 姐姐          # 别人怎么称呼她（可选）
        speech: 说话带「〜ですわ」  # 口癖、语气（可选）
        color: "#b5523b"    # 台词文字颜色（可选，用来提示说话人）
    glossary:               # 固定译法
      ゲーム: 游戏
    skip_words: [長女, 次女, 三女]   # 原样保留不翻译的词
    notes: 三姐妹日常，口语化、轻松

上下文只取自然顺序在当前页之前、状态有效的页面，后面页面的术语不会反过来污染前面。
"""

import os

import yaml

from pipeline import store

# 角色分类标签：原样保留（中文读者能看懂日文汉字）
DEFAULT_SKIP_WORDS = {
    "長女", "次女", "三女", "四女", "五女", "長姉", "次姉", "三姉",
    "長男", "次男", "三男", "兄", "姉", "妹", "弟", "お姉ちゃん", "お兄ちゃん",
    "长女", "长姐", "次姐", "三姐", "二姐", "大姐", "大女儿", "二女儿", "三女儿",
}

PREV_PAGES = 3
_BRACKETS = "「」『』（）()[]【】 　"


def load_series_config(input_dir):
    path = os.path.join(input_dir, "series.yaml")
    cfg = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    glossary = cfg.get("glossary") or {}
    if isinstance(glossary, list):  # 也接受 [{source, target}] 写法
        glossary = {g["source"]: g["target"] for g in glossary if g.get("source")}
    skip = cfg.get("skip_words")
    return {
        "characters": cfg.get("characters") or [],
        "glossary": {str(k): str(v) for k, v in glossary.items()},
        "skip_words": set(skip) if skip is not None else set(DEFAULT_SKIP_WORDS),
        "notes": str(cfg.get("notes") or "").strip(),
        "path": path if os.path.exists(path) else None,
    }


def is_skip_word(text, skip_words):
    return text.strip().strip(_BRACKETS) in skip_words


def previous_pages(output_dir, stems_in_order, current_stem):
    """当前页之前、已成功翻译的页面 JSON（按自然顺序）。"""
    pages = []
    for stem in stems_in_order:
        if stem == current_stem:
            break
        page = store.load_page(store.json_path(output_dir, stem))
        if page and page.get("status") in (store.TRANSLATED, store.RENDERED):
            pages.append((stem, page))
    return pages


def auto_glossary(prev_pages):
    """前序页面 glossary_additions 汇总，先出现的译法优先。"""
    merged = {}
    for _, page in prev_pages:
        for g in page.get("glossary_additions") or []:
            src, tgt = str(g.get("source", "")).strip(), str(g.get("target", "")).strip()
            if src and tgt and src not in merged:
                merged[src] = tgt
    return merged


def build_context_prompt(cfg, prev_pages):
    """拼进翻译提示词的上下文段落；没有任何上下文时返回空串。"""
    parts = []
    if cfg["notes"]:
        parts.append(f"【作品说明】{cfg['notes']}")
    if cfg["characters"]:
        lines = []
        for c in cfg["characters"]:
            desc = [f"{c.get('name', '')} → {c.get('zh', '')}"]
            if c.get("call"):
                desc.append(f"称呼：{c['call']}")
            if c.get("speech"):
                desc.append(f"语气：{c['speech']}")
            if c.get("color"):
                desc.append(f"台词颜色：{c['color']}")
            lines.append("- " + "；".join(desc))
        parts.append("【角色】\n" + "\n".join(lines))
    glossary = dict(auto_glossary(prev_pages))
    glossary.update(cfg["glossary"])  # 手写术语表优先
    if glossary:
        parts.append("【术语表（必须沿用这些译法）】\n"
                     + "\n".join(f"- {s} → {t}" for s, t in glossary.items()))
    recent = prev_pages[-PREV_PAGES:]
    if recent:
        lines = []
        for stem, page in recent:
            pairs = [f"  {u.get('source', '')} → {u.get('translation', '')}"
                     for u in page.get("units", []) if u.get("translation")]
            if pairs:
                lines.append(f"[{stem}]\n" + "\n".join(pairs))
        if lines:
            parts.append("【前几页的原文与译文（保持人名、称呼、语气一致）】\n" + "\n".join(lines))
    return "\n\n".join(parts)
