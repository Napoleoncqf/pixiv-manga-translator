"""网页服务测试：翻译用替身，不需要 GPU、Gemini 或 Saber 后端。"""
import io
import json
import shutil
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient
from PIL import Image

from pipeline import store
from webapp import jobs as J
from webapp import pdf_io
from webapp.app import create_app


def png_bytes(color=(255, 255, 255), size=(60, 90)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def jpeg_bytes(color=(200, 50, 50), size=(600, 900)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def make_pdf(path, pages=2):
    """第 1 页：整页一张 JPEG；之后每页：只有文字（要渲染）。"""
    doc = pymupdf.open()
    p = doc.new_page(width=400, height=600)
    p.insert_image(p.rect, stream=jpeg_bytes())
    for i in range(1, pages):
        q = doc.new_page(width=400, height=600)
        q.insert_text((50, 100), f"page {i + 1}")
    doc.save(str(path))
    doc.close()


def wait_until(pred, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    raise AssertionError("等待超时")


class FakeTranslator:
    def __init__(self):
        self.calls = []
        self.fail = set()
        self.no_text = set()
        self.gate = None          # threading.Event：设了就在翻译时等它
        self.started = threading.Event()
        self._loaded = False
        self.released = 0
        self._gemini = 0
        self._fallback = 0
        self.fallback = set()     # 这些页模拟"Gemini 失败、备用模型翻成"

    def series_config(self, input_dir):
        return {"skip_words": set()}

    def translate_page(self, img_path, output_dir, stems, cfg):
        stem = Path(img_path).stem
        self.calls.append(stem)
        self._loaded = True
        self.started.set()
        if self.gate:
            self.gate.wait(10)
        self._gemini += 1
        if stem in self.fail:
            raise RuntimeError("模拟失败")
        page = {"status": store.RENDERED, "needs_review": [{"text": "漏字"}] if stem.endswith("1") else []}
        if stem in self.fallback:
            self._fallback += 1
            page.update(fallback_model="Kimi/Test", needs_review=[{"text": "本页由备用模型 Kimi/Test 翻译，没有查漏"}])
        if stem in self.no_text:
            page["status"] = store.NO_TEXT
        Path(output_dir, f"{stem}.json").write_text(json.dumps(page), encoding="utf-8")
        if page["status"] == store.RENDERED:
            with Image.open(img_path) as im:
                im.convert("RGB").point(lambda v: 255 - v).save(Path(output_dir, f"{stem}_translated.png"))
        return page["status"]

    def gemini_calls(self):
        return self._gemini

    def fallback_calls(self):
        return self._fallback

    def loaded(self):
        return self._loaded

    def release(self):
        if not self._loaded:
            return False
        self._loaded = False
        self.released += 1
        return True

    def auth_ready(self):
        return True


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.tr = FakeTranslator()
        self.mgr = None

    def tearDown(self):
        if self.mgr:
            self.mgr.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def manager(self, start=True, **kw):
        kw.setdefault("gpu_busy", lambda: False)
        kw.setdefault("backend_ready", lambda: True)
        kw.setdefault("idle_release", None)
        kw.setdefault("poll", 0.02)
        self.mgr = J.JobManager(self.tmp / "data", self.tr, **kw)
        if start:
            self.mgr.start()
        return self.mgr

    def images(self, *names):
        return [(n, io.BytesIO(png_bytes((i * 40 % 255, 0, 0)))) for i, n in enumerate(names)]

    def wait_status(self, job_id, *statuses):
        wait_until(lambda: self.mgr.get(job_id)["status"] in statuses)
        return self.mgr.get(job_id)


class PdfIoTests(Base):
    def test_sniff(self):
        self.assertEqual(pdf_io.sniff(b"%PDF-1.7"), "pdf")
        self.assertEqual(pdf_io.sniff(png_bytes()[:16]), "png")
        self.assertEqual(pdf_io.sniff(jpeg_bytes()[:16]), "jpg")
        self.assertEqual(pdf_io.sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 "), "webp")
        self.assertIsNone(pdf_io.sniff(b"GIF89a"))

    def test_extract_keeps_embedded_jpeg_and_renders_others(self):
        src = self.tmp / "a.pdf"
        make_pdf(src, 2)
        out = self.tmp / "pages"
        pages = pdf_io.extract_pages(src, out)
        self.assertEqual([n for n, _ in pages], ["p001.jpg", "p002.png"])
        self.assertEqual(pages[0][1], (400, 600))
        with Image.open(out / "p001.jpg") as im:
            self.assertEqual(im.size, (600, 900))       # 原分辨率，不是按页面尺寸渲染
        with Image.open(out / "p002.png") as im:
            self.assertEqual(im.size, (1667, 2500))     # 300dpi

    def test_extract_caps_long_side(self):
        src = self.tmp / "a.pdf"
        make_pdf(src, 2)
        pages = pdf_io.extract_pages(src, self.tmp / "pages", max_side=500)
        self.assertEqual(pages[0][0], "p001.png")       # 内嵌图超过上限，改为渲染
        with Image.open(self.tmp / "pages" / "p001.png") as im:
            self.assertLessEqual(max(im.size), 500)

    def test_pages_with_anything_besides_the_image_are_rendered(self):
        """整页图上叠了文字 / 线条 / 批注，或页面被裁切、图片超出页面：都不能直接取原图。"""
        src = self.tmp / "mixed.pdf"
        doc = pymupdf.open()
        rects = {"overflow": pymupdf.Rect(-40, -60, 440, 660), "margin": pymupdf.Rect(8, 12, 392, 588)}
        for kind in ("text", "line", "annot", "crop", "overflow", "margin", "clean"):
            p = doc.new_page(width=400, height=600)
            rect = rects.get(kind, p.rect)
            p.insert_image(rect, stream=jpeg_bytes())
            if kind == "text":
                p.insert_text((50, 100), "overlay")
            elif kind == "line":
                p.draw_line((0, 0), (400, 600))
            elif kind == "annot":
                p.add_text_annot((50, 50), "note")
            elif kind == "crop":
                p.set_cropbox(pymupdf.Rect(0, 0, 300, 600))
        doc.save(str(src))
        doc.close()
        names = [n for n, _ in pdf_io.extract_pages(src, self.tmp / "pages")]
        self.assertEqual([n.split(".")[1] for n in names], ["png"] * 6 + ["jpg"])

    def test_build_pdf_page_sizes(self):
        a, b = self.tmp / "a.png", self.tmp / "b.png"
        a.write_bytes(png_bytes(size=(300, 450)))
        b.write_bytes(png_bytes(size=(300, 450)))
        pdf_io.build_pdf([a, b], self.tmp / "r.pdf", [(400, 600), None])
        with pymupdf.open(self.tmp / "r.pdf") as doc:
            self.assertEqual(doc.page_count, 2)
            self.assertEqual((round(doc[0].rect.width), round(doc[0].rect.height)), (400, 600))
            self.assertEqual((round(doc[1].rect.width), round(doc[1].rect.height)), (144, 216))

    def test_encrypted_pdf_rejected(self):
        src = self.tmp / "enc.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(src), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
        doc.close()
        with self.assertRaises(ValueError):
            pdf_io.pdf_page_count(src)


class JobFlowTests(Base):
    def test_fallback_pages_counted_and_marked(self):
        self.tr.fallback = {"p002"}
        m = self.manager()
        job = m.create(self.images("a.png", "b.png"))
        done = self.wait_status(job["id"], J.DONE)
        self.assertEqual(done["fallback_calls"], 1)
        self.assertEqual([p["fallback"] for p in done["pages"]], [None, "Kimi/Test"])
        self.assertIn("备用模型", done["pages"][1]["review"][0])
        self.assertEqual(m.summaries()[0]["fallback_calls"], 1)

    def test_page_constants_match_store(self):
        self.assertEqual((J.RENDERED, J.NO_TEXT), (store.RENDERED, store.NO_TEXT))

    def test_images_job_runs_in_natural_order(self):
        m = self.manager()
        job = m.create(self.images("b10.png", "b2.png", "b1.png"))
        done = self.wait_status(job["id"], J.DONE)
        self.assertEqual([p["name"] for p in done["pages"]], ["b1.png", "b2.png", "b10.png"])
        self.assertEqual(self.tr.calls, ["p001", "p002", "p003"])
        self.assertEqual(done["gemini_calls"], 3)
        self.assertEqual(done["fallback_calls"], 0)
        self.assertEqual(done["pages"][0]["review"], ["漏字"])
        self.assertEqual([p["fallback"] for p in done["pages"]], [None, None, None])
        jdir = m.job_dir(job["id"])
        for p in done["pages"]:
            for suffix in "tos":
                self.assertTrue((jdir / "preview" / f"{p['stem']}_{suffix}.jpg").is_file())
        with zipfile.ZipFile(jdir / "result.zip") as zf:
            self.assertEqual(zf.namelist(), ["001_b1.png", "002_b2.png", "003_b10.png"])
        with pymupdf.open(jdir / "result.pdf") as doc:
            self.assertEqual(doc.page_count, 3)
        self.assertEqual(done["outputs"], ["pdf", "zip"])

    def test_pdf_job_prepares_then_translates(self):
        src = self.tmp / "book.pdf"
        make_pdf(src, 3)
        m = self.manager()
        with open(src, "rb") as f:
            job = m.create([("book.pdf", f)])
        self.assertEqual((job["kind"], job["total"]), ("pdf", 3))
        done = self.wait_status(job["id"], J.DONE)
        self.assertEqual([p["file"] for p in done["pages"]], ["p001.jpg", "p002.png", "p003.png"])
        self.assertEqual(done["pages"][0]["size"], [400, 600])
        with pymupdf.open(m.job_dir(job["id"]) / "result.pdf") as doc:
            self.assertEqual(doc.page_count, 3)
            self.assertEqual(round(doc[0].rect.width), 400)

    def test_failed_page_then_retry_only_reruns_it(self):
        self.tr.fail = {"p002"}
        m = self.manager()
        job = m.create(self.images("1.png", "2.png", "3.png"))
        done = self.wait_status(job["id"], J.DONE)
        self.assertEqual([p["status"] for p in done["pages"]], ["rendered", "failed", "rendered"])
        self.assertIn("模拟失败", done["pages"][1]["error"])
        self.tr.fail = set()
        self.tr.calls.clear()
        m.retry(job["id"])
        done = self.wait_status(job["id"], J.DONE)
        self.assertEqual(self.tr.calls, ["p002"])
        self.assertTrue(all(p["status"] == "rendered" for p in done["pages"]))

    def test_all_pages_failed_marks_job_failed(self):
        self.tr.fail = {"p001"}
        m = self.manager()
        job = m.create(self.images("1.png"))
        done = self.wait_status(job["id"], J.FAILED)
        self.assertEqual(done["outputs"], [])

    def test_no_text_page_uses_original(self):
        self.tr.no_text = {"p001"}
        m = self.manager()
        job = m.create(self.images("1.png"))
        self.wait_status(job["id"], J.DONE)
        jdir = m.job_dir(job["id"])
        with zipfile.ZipFile(jdir / "result.zip") as zf:
            self.assertEqual(zf.read("001_1.png"), (jdir / "input" / "p001.png").read_bytes())

    def test_cancel_queued_and_running(self):
        self.tr.gate = threading.Event()
        m = self.manager()
        a = m.create(self.images("1.png", "2.png"))
        b = m.create(self.images("x.png"))
        self.assertTrue(self.tr.started.wait(5))
        self.assertEqual(m.cancel(b["id"])["status"], J.CANCELLED)
        m.cancel(a["id"])
        self.tr.gate.set()
        done = self.wait_status(a["id"], J.CANCELLED)
        self.assertEqual([p["status"] for p in done["pages"]], ["rendered", "pending"])
        self.assertEqual(self.tr.calls, ["p001"])
        with self.assertRaises(J.JobError):
            m.cancel(a["id"])
        self.tr.gate = None
        m.retry(a["id"])                   # 取消后可以接着跑
        self.wait_status(a["id"], J.DONE)
        self.assertEqual(self.tr.calls, ["p001", "p002"])

    def test_delete(self):
        self.tr.gate = threading.Event()
        m = self.manager()
        job = m.create(self.images("1.png"))
        self.assertTrue(self.tr.started.wait(5))
        with self.assertRaises(J.JobError) as cm:
            m.delete(job["id"])
        self.assertEqual(cm.exception.status, 409)
        self.tr.gate.set()
        self.wait_status(job["id"], J.DONE)
        m.delete(job["id"])
        self.assertFalse(m.job_dir(job["id"]).exists())
        self.assertEqual(m.summaries(), [])

    def test_restart_requeues_unfinished(self):
        m = self.manager(start=False)
        job = m.create(self.images("1.png", "2.png"))
        with m._cond:
            j = m._jobs[job["id"]]
            j["status"] = J.RUNNING
            j["pages"][0]["status"] = J.PAGE_RUNNING
            m._save(j)
        with self.assertRaises(RuntimeError):      # 同一数据目录不能开第二个服务
            J.JobManager(self.tmp / "data", self.tr)
        m.stop()
        m2 = J.JobManager(self.tmp / "data", self.tr, gpu_busy=lambda: False, backend_ready=lambda: True,
                          idle_release=None, poll=0.02)
        j2 = m2.get(job["id"])
        self.assertEqual(j2["status"], J.QUEUED)
        self.assertEqual(j2["pages"][0]["status"], J.PENDING)
        self.mgr = m2
        m2.start()
        self.wait_status(job["id"], J.DONE)

    def test_idle_release(self):
        m = self.manager(idle_release=0)
        job = m.create(self.images("1.png"))
        self.wait_status(job["id"], J.DONE)
        wait_until(lambda: self.tr.released == 1)

    def test_waits_for_photo_studio(self):
        busy = {"n": 3}

        def gpu_busy():
            busy["n"] -= 1
            return busy["n"] >= 0

        m = self.manager(gpu_busy=gpu_busy)
        job = m.create(self.images("1.png"))
        self.wait_status(job["id"], J.DONE)
        self.assertIsNone(m.get(job["id"])["waiting"])

    def test_waits_for_backend_then_gives_up_waiting(self):
        ready = {"n": 3}

        def backend_ready():
            ready["n"] -= 1
            return ready["n"] < 0

        m = self.manager(backend_ready=backend_ready)
        job = m.create(self.images("1.png"))
        wait_until(lambda: (m.get(job["id"])["waiting"] or "").startswith("Saber"))
        self.wait_status(job["id"], J.DONE)
        self.mgr.stop()
        self.mgr = None
        m2 = self.manager(backend_ready=lambda: False, backend_wait=0)   # 等够了就照常翻译
        job = m2.create(self.images("2.png"))
        self.wait_status(job["id"], J.DONE)

    def test_cancel_during_last_page_is_honoured(self):
        self.tr.gate = threading.Event()
        m = self.manager()
        job = m.create(self.images("1.png"))
        self.assertTrue(self.tr.started.wait(5))
        m.cancel(job["id"])
        self.tr.gate.set()
        done = self.wait_status(job["id"], J.CANCELLED)
        self.assertEqual(done["pages"][0]["status"], "rendered")
        self.assertEqual(done["outputs"], [])
        m.retry(job["id"])                 # 继续：不重翻，只补出结果
        done = self.wait_status(job["id"], J.DONE)
        self.assertEqual(self.tr.calls, ["p001"])
        self.assertEqual(done["outputs"], ["pdf", "zip"])

    def test_cancel_refused_while_building_outputs(self):
        gate, entered = threading.Event(), threading.Event()
        real = pdf_io.build_pdf

        def slow_build(*a, **kw):
            entered.set()
            gate.wait(5)
            return real(*a, **kw)

        with patch.object(J.pdf_io, "build_pdf", slow_build):
            m = self.manager()
            job = m.create(self.images("1.png"))
            self.assertTrue(entered.wait(5))
            with self.assertRaises(J.JobError) as cm:
                m.cancel(job["id"])
            self.assertEqual(cm.exception.status, 409)
            gate.set()
            self.assertEqual(self.wait_status(job["id"], J.DONE)["outputs"], ["pdf", "zip"])

    def test_user_action_reverted_when_state_cannot_be_saved(self):
        m = self.manager(start=False)
        job = m.create(self.images("1.png"))
        with patch.object(J, "_write_json", side_effect=OSError("disk full")):
            with self.assertRaises(J.JobError) as cm:
                m.cancel(job["id"])
        self.assertEqual(cm.exception.status, 500)
        self.assertEqual(m.get(job["id"])["status"], J.QUEUED)
        self.assertIn(job["id"], m._queue)

    def test_lock_released_when_stopped_from_another_thread(self):
        m = self.manager()
        t = threading.Thread(target=m.stop)
        t.start()
        t.join(10)
        self.mgr = J.JobManager(self.tmp / "data", self.tr, gpu_busy=lambda: False, backend_ready=lambda: True,
                                idle_release=None, poll=0.02)

    def test_cancel_between_dequeue_and_claim(self):
        m = self.manager(start=False)
        job = m.create(self.images("1.png"))
        with m._cond:
            m._queue.popleft()              # 模拟 worker 刚出队、还没改状态
        self.assertEqual(m.cancel(job["id"])["status"], J.CANCELLED)

    def test_retry_hides_old_outputs_until_rebuilt(self):
        self.tr.fail = {"p002"}
        m = self.manager(start=False)
        job = m.create(self.images("1.png", "2.png"))
        m.start()
        self.assertEqual(self.wait_status(job["id"], J.DONE)["outputs"], ["pdf", "zip"])
        self.tr.fail = set()
        self.tr.gate = threading.Event()
        self.tr.started.clear()
        self.assertEqual(m.retry(job["id"])["outputs"], [])
        self.assertTrue(self.tr.started.wait(5))
        self.assertEqual(m.get(job["id"])["outputs"], [])
        self.tr.gate.set()
        self.assertEqual(self.wait_status(job["id"], J.DONE)["outputs"], ["pdf", "zip"])

    def test_delete_keeps_job_when_files_are_in_use(self):
        m = self.manager()
        job = m.create(self.images("1.png"))
        self.wait_status(job["id"], J.DONE)
        with patch("webapp.jobs.os.replace", side_effect=PermissionError("in use")):
            with self.assertRaises(J.JobError) as cm:
                m.delete(job["id"])
        self.assertEqual(cm.exception.status, 409)
        self.assertEqual(m.get(job["id"])["status"], J.DONE)
        self.assertTrue(m.job_dir(job["id"]).exists())

    def test_half_deleted_dirs_are_cleaned_on_start(self):
        leftover = self.tmp / "data" / "jobs" / ".deleted-20260101-000000-abcdef-123456"
        leftover.mkdir(parents=True)
        (leftover / "x.png").write_bytes(b"x")
        self.manager(start=False)
        self.assertFalse(leftover.exists())

    def test_release_error_does_not_kill_worker(self):
        def boom():
            raise RuntimeError("CUDA error")

        self.tr.release = boom
        self.tr._loaded = True
        m = self.manager(idle_release=0)
        time.sleep(0.2)
        self.assertTrue(m.busy()["worker_alive"])
        job = m.create(self.images("1.png"))
        self.wait_status(job["id"], J.DONE)

    def test_secrets_redacted_from_page_errors(self):
        class Leaky(FakeTranslator):
            def translate_page(self, img_path, output_dir, stems, cfg):
                raise ConnectionError("HTTPSConnectionPool: /models/x:generateContent?key=AIzaSECRET123&alt=json")

        self.tr = Leaky()
        m = self.manager()
        job = m.create(self.images("1.png"))
        done = self.wait_status(job["id"], J.FAILED)
        self.assertNotIn("SECRET", json.dumps(done))
        self.assertIn("key=***", done["pages"][0]["error"])
        self.assertNotIn("SECRET", (m.job_dir(job["id"]) / "job.json").read_text(encoding="utf-8"))

    def test_cancel_while_waiting_for_gpu(self):
        m = self.manager(gpu_busy=lambda: True)
        job = m.create(self.images("1.png"))
        wait_until(lambda: m.get(job["id"])["waiting"])
        m.cancel(job["id"])
        self.wait_status(job["id"], J.CANCELLED)
        self.assertEqual(self.tr.calls, [])


class UploadValidationTests(Base):
    def test_rejections(self):
        m = self.manager(start=False)
        cases = [
            ([], 400),
            ([("a.txt", io.BytesIO(b"hello world"))], 400),
            ([("a.pdf", io.BytesIO(b"%PDF-1.4 broken"))], 400),
            ([("bad.png", io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"x" * 30))], 400),
        ]
        src = self.tmp / "b.pdf"
        make_pdf(src, 1)
        cases.append(([("b.pdf", io.BytesIO(src.read_bytes())), ("c.png", io.BytesIO(png_bytes()))], 400))
        for uploads, status in cases:
            with self.subTest(uploads=[u[0] for u in uploads]):
                with self.assertRaises(J.JobError) as cm:
                    m.create(uploads)
                self.assertEqual(cm.exception.status, status)
        self.assertEqual(list(m.jobs_dir.iterdir()), [])   # 失败的上传不留目录

    def test_limits(self):
        m = self.manager(start=False)
        with patch.object(J, "MAX_UPLOAD_BYTES", 20):
            with self.assertRaises(J.JobError) as cm:
                m.create(self.images("1.png"))
            self.assertEqual(cm.exception.status, 413)
        with patch.object(J, "MAX_PAGES", 2):
            with self.assertRaises(J.JobError):
                m.create(self.images("1.png", "2.png", "3.png"))
            src = self.tmp / "c.pdf"
            make_pdf(src, 3)
            with self.assertRaises(J.JobError):
                m.create([("c.pdf", io.BytesIO(src.read_bytes()))])
        with patch.object(J, "MAX_PIXELS", 100):
            with self.assertRaises(J.JobError):
                m.create(self.images("1.png"))

    def test_display_name_strips_path(self):
        self.assertEqual(J._display_name("C:\\x\\..\\evil\x00.png"), "evil.png")
        self.assertEqual(J._display_name(""), "未命名")


TOKEN = "t" * 48


class AppTests(Base):
    def client(self, private=False, base="http://testserver"):
        m = self.manager(start=False)
        app = create_app(m, private_access={"token": TOKEN} if private else None, auth_ready=lambda: True)
        return TestClient(app, base_url=base)

    def upload(self, c, headers=None, files=None):
        files = files or [("files", ("1.png", png_bytes(), "image/png"))]
        return c.post("/api/jobs", files=files, headers={"X-Manga-Action": "1"} if headers is None else headers)

    def test_local_flow(self):
        with self.client() as c:
            r = self.upload(c)
            self.assertEqual(r.status_code, 200, r.text)
            job_id = r.json()["id"]
            wait_until(lambda: c.get(f"/api/jobs/{job_id}").json()["status"] == J.DONE)
            state = c.get("/api/state").json()
            self.assertEqual(state["jobs"][0]["done"], 1)
            self.assertTrue(state["service"]["gemini"])
            r = c.get(f"/files/{job_id}/preview/p001_t.jpg")
            self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/jpeg"))
            r = c.get(f"/files/{job_id}/result.zip")
            self.assertEqual(r.status_code, 200)
            self.assertIn("attachment", r.headers["content-disposition"])
            self.assertEqual(r.headers["cache-control"], "private, no-store")
            self.assertEqual(r.headers["x-content-type-options"], "nosniff")
            r = c.post(f"/api/jobs/{job_id}/retry", headers={"X-Manga-Action": "1"})
            self.assertEqual(r.status_code, 409)
            self.assertEqual(r.json()["detail"], "没有失败的页需要重试")
            r = c.delete(f"/api/jobs/{job_id}", headers={"X-Manga-Action": "1"})
            self.assertEqual(r.status_code, 200)

    def test_index_page_served_without_external_resources(self):
        with self.client() as c:
            r = c.get("/")
            self.assertEqual(r.status_code, 200)
            self.assertIn("text/html", r.headers["content-type"])
            self.assertIn("漫画翻译", r.text)
            self.assertNotRegex(r.text, r"(src|href)=\"(https?:)?//")   # 不引外部 CDN
            for path in ('"api/state"', "`api/jobs/${", "`files/${"):   # 相对路径：本机根目录和网站 /manga/ 都能用
                self.assertIn(path, r.text)

    def test_write_requires_action_header_and_same_origin(self):
        with self.client() as c:
            self.assertEqual(self.upload(c, headers={}).status_code, 403)
            r = self.upload(c, headers={"X-Manga-Action": "1", "Origin": "https://evil.example"})
            self.assertEqual(r.status_code, 403)
            r = self.upload(c, headers={"X-Manga-Action": "1", "Origin": "http://testserver"})
            self.assertEqual(r.status_code, 200)

    def test_gemini_status_rechecked_until_configured(self):
        answers = iter([False, True])
        m = self.manager(start=False)
        app = create_app(m, auth_ready=lambda: next(answers))
        with TestClient(app) as c:
            self.assertFalse(c.get("/api/state").json()["service"]["gemini"])
            self.assertTrue(c.get("/api/state").json()["service"]["gemini"])
            self.assertTrue(c.get("/api/state").json()["service"]["gemini"])   # 配好后缓存，不再查

    def test_unknown_host_rejected(self):
        with self.client(base="http://evil.example") as c:
            self.assertEqual(c.get("/api/state").status_code, 400)

    def test_public_host_needs_gateway_token(self):
        with self.client(base="http://isotopebase.com") as c:
            self.assertEqual(c.get("/api/state").status_code, 403)   # 没配私有网关时一律拒绝
        self.mgr.stop()
        with self.client(private=True, base="https://isotopebase.com") as c:
            self.assertEqual(c.get("/api/state").status_code, 403)
            self.assertEqual(c.get("/api/state", headers={"X-Manga-Gateway": "x" * 48}).status_code, 403)
            gw = {"X-Manga-Gateway": TOKEN}
            self.assertEqual(c.get("/api/state", headers=gw).status_code, 200)
            r = self.upload(c, headers={**gw, "X-Manga-Action": "1"})
            self.assertEqual(r.status_code, 403)                      # 网站来的写请求必须带网站 Origin
            r = self.upload(c, headers={**gw, "X-Manga-Action": "1", "Origin": "https://isotopebase.com"})
            self.assertEqual(r.status_code, 200)

    def test_file_paths_are_whitelisted(self):
        with self.client() as c:
            job_id = self.upload(c).json()["id"]
            for url in (f"/files/{job_id}/preview/job.json", f"/files/{job_id}/preview/..%2fjob.json",
                        f"/files/{job_id}/result.json", "/files/..%2f..%2fx/preview/p001_t.jpg",
                        "/files/nope/result.zip", "/api/jobs/nope"):
                with self.subTest(url=url):
                    self.assertEqual(c.get(url).status_code, 404)

    def test_oversize_rejected_before_parsing(self):
        with self.client() as c:
            with patch("webapp.app.MAX_UPLOAD_BYTES", 10):
                r = c.post("/api/jobs", content=b"x" * (2 << 20), headers={
                    "X-Manga-Action": "1", "Content-Type": "multipart/form-data; boundary=abc"})
            self.assertEqual(r.status_code, 413)


class PrivateAccessTests(Base):
    def test_gateway_listener_requires_token_and_host(self):
        from webapp.private_access import GatewayOnly
        m = self.manager(start=False)
        app = create_app(m, private_access={"token": TOKEN}, auth_ready=lambda: True)
        with TestClient(GatewayOnly(app, TOKEN), base_url="https://isotopebase.com") as c:
            self.assertEqual(c.get("/api/state").status_code, 403)
            self.assertEqual(c.get("/api/state", headers={"X-Manga-Gateway": TOKEN}).status_code, 200)
        self.mgr.stop()
        with TestClient(GatewayOnly(app, TOKEN), base_url="http://127.0.0.1") as c:
            # 隧道入口上伪造本机 Host 也不行
            self.assertEqual(c.get("/api/state", headers={"X-Manga-Gateway": TOKEN}).status_code, 403)

    def test_gateway_server_keeps_main_log_level(self):
        # uvicorn 的日志配置是全局的：网关要是设 warning，主服务的启动、关闭日志就都没了
        import http.client
        import logging
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        logger = logging.getLogger("uvicorn.error")
        old = logger.level
        logger.setLevel(logging.INFO)
        handlers = list(logging.getLogger("uvicorn").handlers)
        try:
            app = create_app(self.manager(start=False), private_access={"token": TOKEN}, gateway_port=port,
                             auth_ready=lambda: True)
            with TestClient(app):
                self.assertEqual(logger.level, logging.INFO)
                # 重新套默认 log_config 会换掉 handler，日志就不往 service.log 写了
                self.assertEqual(logging.getLogger("uvicorn").handlers, handlers)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/api/state", headers={"Host": "isotopebase.com"})
                    self.assertEqual(conn.getresponse().status, 403)
                finally:
                    conn.close()
        finally:
            logger.setLevel(old)

    def test_dpapi_roundtrip_and_validation(self):
        from webapp import private_access as P
        path = self.tmp / "cfg.json"
        self.assertIsNone(P.load_private_access(path))
        P.save_private_access(TOKEN, path)
        self.assertNotIn(TOKEN, path.read_text(encoding="utf-8"))
        self.assertEqual(P.load_private_access(path)["token"], TOKEN)
        with self.assertRaises(ValueError):
            P.save_private_access("short", path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["ssh_host"] = "elsewhere"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            P.load_private_access(path)

    def test_bridge_command_binds_server_loopback_only(self):
        from webapp.private_access import PrivateBridge
        b = PrivateBridge({"remote_port": 18893, "ssh_host": "jd"}, 8297, self.tmp)
        cmd = b.command("ssh.exe")
        self.assertIn("127.0.0.1:18893:127.0.0.1:8297", cmd)
        self.assertIn("ExitOnForwardFailure=yes", cmd)
        self.assertEqual(cmd[-1], "jd")

    def test_setup_refuses_to_print_token_to_terminal(self):
        from webapp import private_access as P
        from webapp import setup_private as S
        path = self.tmp / "cfg.json"
        P.save_private_access(TOKEN, path)
        with patch.object(S, "load_private_access", lambda: P.load_private_access(path)), \
                patch("sys.stdout") as out:
            out.isatty.return_value = True
            self.assertEqual(S.main(["--print-nginx-include"]), 1)
            out.write.assert_not_called()
            out.isatty.return_value = False
            self.assertEqual(S.main(["--print-nginx-include"]), 0)
            out.write.assert_called_once_with(f"proxy_set_header X-Manga-Gateway {TOKEN};\n")


class ParentWatchTests(unittest.TestCase):
    def test_server_told_to_exit_when_parent_dies(self):
        import subprocess
        import sys
        from types import SimpleNamespace
        from webapp.app import watch_parent
        parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
        server = SimpleNamespace(should_exit=False)
        watch_parent(parent.pid, server, interval=0.05)
        time.sleep(0.2)
        self.assertFalse(server.should_exit)
        parent.wait(10)
        wait_until(lambda: server.should_exit)

    def test_any_of_several_parents_exiting_stops_server(self):
        # 停止计划任务只结束外层 conhost，pwsh 还活着；两个都盯，任一没了就退
        import subprocess
        import sys
        from types import SimpleNamespace
        from webapp.app import watch_parent
        pwsh = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        conhost = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
        try:
            server = SimpleNamespace(should_exit=False)
            watch_parent([pwsh.pid, conhost.pid], server, interval=0.05)
            time.sleep(0.2)
            self.assertFalse(server.should_exit)
            conhost.wait(10)
            wait_until(lambda: server.should_exit)
        finally:
            pwsh.kill()
            pwsh.wait(10)

    def test_log_file_rotates_and_takes_over_stdio(self):
        import sys
        from webapp.app import open_log_file
        tmp = Path(tempfile.mkdtemp())
        log = tmp / "service.log"
        log.write_bytes(b"x" * 100)
        old = (sys.stdout, sys.stderr)
        try:
            stream = open_log_file(log, max_bytes=50)
            print("译文 ♪")
            stream.close()
        finally:
            sys.stdout, sys.stderr = old
        self.assertEqual((tmp / "service.log.1").read_bytes(), b"x" * 100)
        self.assertEqual(log.read_text(encoding="utf-8"), "译文 ♪\n")
        shutil.rmtree(tmp, ignore_errors=True)

    def test_console_event_logged_and_passed_on(self):
        import os
        if os.name != "nt":
            self.skipTest("Windows 控制台事件")
        from webapp import app as A
        with self.assertLogs("manga.app", "WARNING") as cm:
            A.log_console_events()
            self.assertIsNotNone(A._CONSOLE_HANDLER)
            self.assertFalse(A._CONSOLE_HANDLER(2))  # 不拦截，交给后面的处理函数
        self.assertIn("收到控制台事件 CLOSE", cm.output[0])
        self.assertIn("当时控制台上的进程", cm.output[1])

    def test_missing_parent_exits_immediately(self):
        from types import SimpleNamespace
        from webapp.app import watch_parent
        server = SimpleNamespace(should_exit=False)
        watch_parent(4_000_000, server, interval=0.05)
        wait_until(lambda: server.should_exit)


class BackendTests(Base):
    def test_kill_only_own_process_tree(self):
        import subprocess
        import sys
        from webapp.backend import SaberBackend
        b = SaberBackend(self.tmp, self.tmp, port=1)
        child = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); time.sleep(60)"
        b.proc = subprocess.Popen([sys.executable, "-c", child])
        import psutil
        wait_until(lambda: psutil.Process(b.proc.pid).children())
        grandchild = psutil.Process(b.proc.pid).children()[0]
        b._kill_ours()
        self.assertIsNotNone(b.proc.poll())
        self.assertFalse(grandchild.is_running() and grandchild.status() != psutil.STATUS_ZOMBIE)

    def test_kills_remembered_child_after_launcher_exits(self):
        import subprocess
        import sys
        import psutil
        from webapp.backend import SaberBackend
        b = SaberBackend(self.tmp, self.tmp, port=1)
        launcher = ("import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']);"
                    " time.sleep(1.5)")
        b.proc = subprocess.Popen([sys.executable, "-c", launcher])

        def sleeper():   # venv 的 python.exe 本身是启动器，树里会多几层；按命令行找真正长活的那个（最深的）
            found = None
            for p in psutil.Process(b.proc.pid).children(recursive=True):
                try:
                    if p.cmdline()[-1:] == ["import time; time.sleep(60)"]:
                        found = p
                except psutil.Error:
                    pass
            return found

        wait_until(sleeper)
        b._remember_tree()
        child = sleeper()
        self.assertIn(child, b._tree)
        b.proc.wait(10)                     # 启动器先退出，真正的进程还活着
        self.assertTrue(child.is_running())
        b._kill_ours()
        wait_until(lambda: not child.is_running() or child.status() == psutil.STATUS_ZOMBIE)

    def test_does_not_spawn_when_port_in_use(self):
        from webapp.backend import SaberBackend
        b = SaberBackend(self.tmp, self.tmp, check_every=0.05)
        spawned = []
        with patch.object(SaberBackend, "alive", lambda self: True), \
                patch.object(SaberBackend, "_spawn", lambda self: spawned.append(1)):
            b.start()
            time.sleep(0.3)
            b.stop()
        self.assertEqual(spawned, [])


if __name__ == "__main__":
    unittest.main()
