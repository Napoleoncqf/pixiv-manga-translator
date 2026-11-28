"""全面审查已翻译的图片，列出有问题的文件名。

对比原图和翻译图，用 Gemini Vision 严格检查每张图，输出需要重跑的列表。
"""
import os, json, base64, sys, argparse
from dotenv import load_dotenv
from translate_manga import GeminiError, gemini_json

load_dotenv()
sys.stdout.reconfigure(encoding='utf-8')

# 审查用 flash 模型（配额更高，足以做 QA 审查）
MODEL = os.getenv("AUDIT_MODEL", "gemini-2.5-flash")

AUDIT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "ok": {"type": "BOOLEAN"},
        "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["ok", "issues"],
}

def read_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def audit_one(orig_path, trans_path):
    orig_ext = os.path.splitext(orig_path)[1].lower().lstrip(".")
    orig_mime = "jpeg" if orig_ext in ("jpg", "jpeg") else "png"
    prompt = (
        "你是漫画翻译质量审查员。第一张是日文漫画原图，第二张是翻译成中文后的图。\n\n"
        "请严格检查第二张中文图，对比原图，找出以下问题：\n"
        "1. **残留日文**：中文旁边或下面还能清晰读出原日文字（假名或日文汉字）\n"
        "2. **漏翻**：原图有日文对话但中文图上该位置没有中文（漏掉整个气泡）\n"
        "3. **文字遮挡**：中文白底块覆盖到了气泡外的人物、物体画面\n"
        "4. **翻译错误**：中文明显不通顺、字面错误（例如数字/温度识别错）\n"
        "5. **字体乱码**：出现方框、豆腐字或明显的字符错位\n"
        "6. **方向错乱**：文字排列混乱、列顺序不对\n\n"
        "**不算问题**：\n"
        "- 角色分类标签（長女/次女/三女 等）保留原日文汉字是故意的\n"
        "- AM 0:30 等时间标记\n"
        "- 服装英文 Logo\n"
        "- 艺术字标题翻译质量一般但能看懂\n"
        "- 轻微的 JPEG 压缩模糊\n\n"
        "没有问题返回 ok: true, issues: []。\n"
        "有问题的话，每条 issue 用一句话简要描述（不超过 50 字），最多列 3 个最严重的问题。"
    )
    try:
        result = gemini_json(
            AUDIT_SCHEMA,
            model=MODEL,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/{orig_mime};base64," + read_b64(orig_path)}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + read_b64(trans_path)}},
            ]}],
            temperature=0.1,
            max_tokens=4000,
            timeout=120
        )
    except GeminiError as e:
        # 拿不到有效审查结果就判不合格，不再默认放行
        return False, [f"审查失败: {e}"]
    return bool(result.get("ok")), list(result.get("issues") or [])


def main():
    parser = argparse.ArgumentParser(description="用 Gemini 对比原图审查翻译结果")
    parser.add_argument("src_dir", help="原图目录")
    parser.add_argument("tr_dir", nargs="?", default=None, help="翻译结果目录（默认: 原图目录/translated）")
    args = parser.parse_args()
    SRC_DIR = args.src_dir
    TR_DIR = args.tr_dir or os.path.join(SRC_DIR, "translated")

    files = sorted([f for f in os.listdir(TR_DIR) if f.endswith("_translated.png")])
    print(f"Auditing {len(files)} translated images...\n")

    results = []
    for i, tf in enumerate(files, 1):
        stem = tf.replace("_translated.png", "")
        # 原图可能是 jpg 或 png
        orig = None
        for ext in ("jpg", "jpeg", "png"):
            cand = os.path.join(SRC_DIR, f"{stem}.{ext}")
            if os.path.exists(cand):
                orig = cand
                break
        if not orig:
            print(f"[{i}/{len(files)}] {stem}: ⚠ 原图未找到，跳过")
            continue

        trans = os.path.join(TR_DIR, tf)
        try:
            ok, issues = audit_one(orig, trans)
        except Exception as e:
            print(f"[{i}/{len(files)}] {stem}: ⚠ 审查错误 {e}")
            results.append((stem, False, [f"审查错误: {e}"]))
            continue

        if ok:
            print(f"[{i}/{len(files)}] {stem}: ✓")
        else:
            print(f"[{i}/{len(files)}] {stem}: ✗")
            for issue in issues[:3]:
                print(f"    - {issue}")
        results.append((stem, ok, issues))

    # 汇总
    failed = [(s, i) for s, ok, i in results if not ok]
    print(f"\n{'='*60}")
    print(f"审查完成：{len(results)} 张，{len(failed)} 张有问题\n")

    if failed:
        print("有问题的文件列表（用于重跑）：")
        for stem, _ in failed:
            print(f"  {stem}")

    # 保存结果
    with open("audit_result.json", "w", encoding="utf-8") as f:
        json.dump({
            "total": len(results),
            "failed_count": len(failed),
            "failed": [{"stem": s, "issues": i} for s, i in failed]
        }, f, ensure_ascii=False, indent=2)
    print(f"\n详细结果保存到 audit_result.json")


if __name__ == "__main__":
    main()
