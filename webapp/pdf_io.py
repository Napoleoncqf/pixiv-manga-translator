"""上传文件识别、PDF 拆页与拼回。

拆页：页面只有一张正向、铺满整页的 JPEG/PNG 时直接取原图字节（不重新压缩，分辨率不变）；
其他情况（多张图、矢量文字、旋转、CMYK、带透明遮罩）按 300dpi 渲染，长边不超过 max_side。
"""
from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image

RENDER_DPI = 300
MAX_SIDE = 4000
PDF_MAX_SIDE = 3000   # 拼回的 PDF 用于阅读，长边封顶控制体积
PDF_QUALITY = 88


def sniff(head: bytes) -> str | None:
    """按文件头判断类型，不信任扩展名。"""
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def pdf_page_count(path) -> int:
    # 从内存打开：按路径打开失败时 PyMuPDF 会在异常里留着文件句柄，Windows 上任务目录就删不掉
    try:
        doc = pymupdf.open(stream=Path(path).read_bytes(), filetype="pdf")
    except Exception as e:
        raise ValueError("PDF 打不开或已损坏") from e
    with doc:
        if doc.needs_pass:
            raise ValueError("PDF 设了密码，先去掉密码再上传")
        return doc.page_count


def extract_pages(pdf_path, out_dir, *, dpi=RENDER_DPI, max_side=MAX_SIDE):
    """拆成页图，返回 [(文件名, (页宽pt, 页高pt))]，文件名为 p001.jpg / p001.png …"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    with pymupdf.open(pdf_path) as doc:
        width = max(3, len(str(doc.page_count)))
        for i, page in enumerate(doc, 1):
            stem = f"p{i:0{width}d}"
            name = _embedded_image(doc, page, out_dir, stem, max_side) or _render(page, out_dir, stem, dpi, max_side)
            pages.append((name, (round(page.rect.width, 2), round(page.rect.height, 2))))
    return pages


def _embedded_image(doc, page, out_dir, stem, max_side):
    """页面看上去就是这一张图时才直接取原图；有任何别的东西（文字、线条、批注、裁切、遮罩）都走渲染。"""
    if page.rotation or page.cropbox != page.mediabox:
        return None
    images = page.get_images(full=True)   # 只读 PDF 字典，不解码：超大图在这里就挡掉
    if len(images) != 1 or images[0][1] or max(images[0][2], images[0][3]) > max_side:
        return None
    infos = page.get_image_info(xrefs=True)
    if len(infos) != 1 or infos[0].get("xref") != images[0][0]:
        return None
    info = infos[0]
    bbox, area = pymupdf.Rect(info["bbox"]), page.rect.get_area()
    if (bbox & page.rect).get_area() < 0.98 * area or bbox.get_area() > 1.02 * area:   # 有页边距，或被页面裁掉一截
        return None
    a, b, c, d, _, _ = info["transform"]
    if a <= 0 or d <= 0 or abs(b) > 1e-3 or abs(c) > 1e-3:
        return None
    if page.get_text("text").strip() or page.get_drawings() or page.first_annot is not None:
        return None
    xref = info["xref"]
    if any(doc.xref_get_key(xref, k)[0] != "null" for k in ("SMask", "Mask", "Decode", "ImageMask")):
        return None
    img = doc.extract_image(xref)
    if img.get("ext") not in ("jpeg", "png") or img.get("smask") or img.get("colorspace") not in (1, 3):
        return None
    name = f"{stem}.{'jpg' if img['ext'] == 'jpeg' else 'png'}"
    path = out_dir / name
    path.write_bytes(img["image"])
    try:
        with Image.open(path) as im:
            ok = im.size == (img["width"], img["height"])
    except Exception:
        ok = False
    if not ok:
        path.unlink(missing_ok=True)
        return None
    return name


def _render(page, out_dir, stem, dpi, max_side):
    zoom = dpi / 72
    longest = max(page.rect.width, page.rect.height) * zoom
    if longest > max_side:
        zoom *= max_side / longest
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False, colorspace=pymupdf.csRGB)
    name = f"{stem}.png"
    pix.save(str(out_dir / name))
    return name


def build_pdf(image_paths, out_path, page_sizes=None, *, max_side=PDF_MAX_SIDE, quality=PDF_QUALITY):
    """每张图一页（JPEG），有原 PDF 页尺寸就沿用，否则按 150dpi 算页面大小。"""
    doc = pymupdf.open()
    try:
        for i, path in enumerate(image_paths):
            with Image.open(path) as im:
                im = im.convert("RGB")
                if max(im.size) > max_side:
                    im.thumbnail((max_side, max_side), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=quality, optimize=True)
                w, h = im.size
            size = page_sizes[i] if page_sizes and i < len(page_sizes) and page_sizes[i] else None
            pw, ph = size if size else (w * 72 / 150, h * 72 / 150)
            page = doc.new_page(width=pw, height=ph)
            page.insert_image(page.rect, stream=buf.getvalue())
        doc.save(str(out_path), garbage=3, deflate=True)
    finally:
        doc.close()
