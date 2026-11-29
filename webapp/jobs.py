"""网页上传的翻译任务：落盘、排队，单 worker 串行调用 translate_manga.process_page。

每个任务一个目录：
    jobs/<id>/job.json     任务状态（先写临时文件再改名）
    jobs/<id>/upload/      上传的 PDF
    jobs/<id>/input/       待翻译页图 p001.jpg …（上传的图片，或 PDF 拆出来的页）
    jobs/<id>/output/      process_page 的输出：<页>.json、<页>_translated.png
    jobs/<id>/preview/     页面上看的 JPEG：<页>_t 译图、<页>_o 原图、<页>_s 缩略图
    jobs/<id>/result.pdf、result.zip

一个任务算一本：页面按顺序翻译，前几页的译文当后面的上下文。服务重启后，没跑完的任务
重新排队；process_page 自己按 <页>.json 判断续跑，已翻译的页不会再调 Gemini。
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
import traceback
import zipfile
from collections import deque
from pathlib import Path

import requests
from filelock import FileLock, Timeout
from PIL import Image

from webapp import pdf_io

log = logging.getLogger("manga.jobs")

MAX_PAGES = 200
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_PIXELS = 60_000_000
IDLE_RELEASE_SECONDS = 300
BACKEND_WAIT_SECONDS = 600   # Saber 后端没起来时，每页最多等这么久，之后照常翻译（失败会记原因）
PHOTO_STUDIO_STATE = "http://127.0.0.1:8292/api/state"
SABER_PORT = 5000

JOB_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
PREVIEW_RE = re.compile(r"^p\d{3,4}_[tos]\.jpg$")

QUEUED, PREPARING, RUNNING, DONE, FAILED, CANCELLED = (
    "queued", "preparing", "running", "done", "failed", "cancelled")
ACTIVE = (QUEUED, PREPARING, RUNNING)

# 页状态；rendered / no_text 与 pipeline.store 的同名常量一致
PENDING, PAGE_RUNNING, RENDERED, NO_TEXT, PAGE_FAILED = "pending", "running", "rendered", "no_text", "failed"
PAGE_DONE = (RENDERED, NO_TEXT)


_SECRET_RE = re.compile(r"([?&](?:key|api_key|access_token)=)[^&\s'\"]+", re.IGNORECASE)


def redact(text: str) -> str:
    """旧版 API key 走 URL 参数，requests 报错时会带出完整 URL：存进任务状态或日志前去掉。"""
    return _SECRET_RE.sub(r"\1***", text)


def _err(e: BaseException, limit=300) -> str:
    return redact(f"{type(e).__name__}: {e}")[:limit]


def saber_ready(port=SABER_PORT) -> bool:
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


class JobError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class _Stopped(Exception):
    """服务正在退出：任务保持原状态，下次启动时重新排队。"""


class PipelineTranslator:
    """真正的翻译：第一次用到时才导入 translate_manga（会加载 torch 等重依赖）。"""

    def __init__(self):
        self._tm = None

    def _mod(self):
        if self._tm is None:
            import translate_manga
            self._tm = translate_manga
        return self._tm

    def series_config(self, input_dir):
        from pipeline.context import load_series_config
        return load_series_config(str(input_dir))

    def translate_page(self, img_path, output_dir, stems, cfg):
        return self._mod().process_page(str(img_path), str(output_dir), stems, cfg)

    def gemini_calls(self):
        return self._tm.STATS["gemini_calls"] if self._tm else 0

    def fallback_calls(self):
        return self._tm.STATS.get("fallback_calls", 0) if self._tm else 0

    def loaded(self):
        return bool(self._tm and self._tm._MODELS)

    def release(self):
        return bool(self._tm and self._tm.release_models())

    def auth_ready(self):
        from vertex_auth import auth_configured
        return auth_configured()


def photo_studio_busy(url=PHOTO_STUDIO_STATE, timeout=2.0) -> bool:
    """本机照片小屋正在生图时让出 GPU。照片小屋没开就当不忙。"""
    try:
        r = requests.get(url, timeout=timeout)
        return r.ok and r.json().get("state") == "running"
    except (requests.RequestException, ValueError):
        return False


def _natural_key(name):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def _display_name(filename):
    name = os.path.basename((filename or "").replace("\\", "/"))
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    return name[:120] or "未命名"


def _save_jpeg(src, dst, max_side, quality):
    with Image.open(src) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        tmp = dst.with_name(dst.name + ".tmp")
        im.save(tmp, "JPEG", quality=quality, optimize=True)
    os.replace(tmp, dst)


def _write_json(path: Path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class JobManager:
    def __init__(self, root, translator=None, *, gpu_busy=photo_studio_busy, backend_ready=saber_ready,
                 idle_release=IDLE_RELEASE_SECONDS, poll=10.0, backend_wait=BACKEND_WAIT_SECONDS):
        self.root = Path(root)
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        # 同一数据目录只能有一个服务：第二个实例读目录时会把第一个正在跑的任务重新排队
        # thread_local=False：stop() 在别的线程（服务关闭时）调用也能释放
        self._dir_lock = FileLock(str(self.root / "service.lock"), thread_local=False)
        try:
            self._dir_lock.acquire(timeout=0)
        except Timeout:
            raise RuntimeError(f"已经有一个漫画翻译服务在使用 {self.root}") from None
        self.translator = translator or PipelineTranslator()
        self.gpu_busy = gpu_busy
        self.backend_ready = backend_ready
        self.idle_release = idle_release
        self.poll = poll
        self.backend_wait = backend_wait
        self._cond = threading.Condition()
        self._jobs: dict[str, dict] = {}
        self._queue: deque[str] = deque()
        self._cancel: set[str] = set()
        self._finalizing: set[str] = set()   # 正在生成 PDF / ZIP：这时不再接受取消
        self._running: str | None = None
        self._stop = False
        self._thread: threading.Thread | None = None
        self._load_all()

    # ── 启停 ──

    def _load_all(self):
        for d in sorted(self.jobs_dir.iterdir()):
            if d.is_dir() and d.name.startswith(".deleted-"):
                shutil.rmtree(d, ignore_errors=True)   # 上次删除时没删干净的
                continue
            if not (d.is_dir() and JOB_ID_RE.match(d.name)):
                continue
            try:
                job = json.loads((d / "job.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("跳过无法读取的任务目录 %s", d.name)
                continue
            if job.get("id") != d.name:
                continue
            if job["status"] in ACTIVE:
                job["status"] = QUEUED
                job["current"] = None
                job["waiting"] = None
                for p in job["pages"]:
                    if p["status"] == PAGE_RUNNING:
                        p["status"] = PENDING
                self._save(job)
                self._queue.append(job["id"])
            self._jobs[job["id"]] = job

    def start(self):
        self._thread = threading.Thread(target=self._worker, daemon=True, name="manga-worker")
        self._thread.start()

    def stop(self, timeout=5.0):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout)
        # worker 还在翻某一页（最长一两分钟）就不放锁：进程退出时系统会释放，期间别的实例进不来
        if self._dir_lock.is_locked and not (self._thread and self._thread.is_alive()):
            self._dir_lock.release()

    # ── 查询 ──

    def job_dir(self, job_id) -> Path:
        if not JOB_ID_RE.match(job_id or ""):
            raise JobError(404, "任务不存在")
        return self.jobs_dir / job_id

    def get(self, job_id) -> dict:
        with self._cond:
            job = self._jobs.get(job_id)
            if not job:
                raise JobError(404, "任务不存在")
            return json.loads(json.dumps(job))

    def summaries(self):
        with self._cond:
            jobs = sorted(self._jobs.values(), key=lambda j: j["created"], reverse=True)
            return [self._summary(j) for j in jobs]

    def _summary(self, job):
        pages = job["pages"]
        done = [p for p in pages if p["status"] in PAGE_DONE]
        timed = [p["seconds"] for p in done if p.get("seconds")]
        return {
            "id": job["id"], "name": job["name"], "kind": job["kind"], "created": job["created"],
            "status": job["status"], "total": job["total"], "done": len(done),
            "failed": sum(p["status"] == PAGE_FAILED for p in pages),
            "current": job.get("current"), "waiting": job.get("waiting"), "error": job.get("error"),
            "cancelling": job["id"] in self._cancel,
            "outputs": job.get("outputs", []), "gemini_calls": job.get("gemini_calls", 0),
            "fallback_calls": job.get("fallback_calls", 0),
            "seconds_per_page": round(sum(timed) / len(timed), 1) if timed else None,
            "queue_position": (list(self._queue).index(job["id"]) + 1) if job["id"] in self._queue else None,
        }

    def busy(self):
        with self._cond:
            return {"running": self._running, "queued": len(self._queue),
                    "worker_alive": bool(self._thread and self._thread.is_alive())}

    # ── 新建 ──

    def create(self, uploads):
        """uploads: [(原文件名, 可读文件对象)]。要么一个 PDF，要么 1~200 张图片。"""
        if not uploads:
            raise JobError(400, "没有收到文件")
        if len(uploads) > MAX_PAGES:
            raise JobError(400, f"一次最多 {MAX_PAGES} 张图片")
        job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        jdir = self.jobs_dir / job_id
        try:
            for sub in ("upload", "input", "output", "preview"):
                (jdir / sub).mkdir(parents=True)
            job = self._store_uploads(job_id, jdir, uploads)
            self._save(job, strict=True)   # 先落盘成功，再进内存和队列
        except JobError:
            shutil.rmtree(jdir, ignore_errors=True)
            raise
        except Exception as e:
            shutil.rmtree(jdir, ignore_errors=True)
            log.exception("保存上传失败")
            raise JobError(500, f"保存上传失败：{type(e).__name__}") from e
        with self._cond:
            self._jobs[job_id] = job
            self._queue.append(job_id)
            self._cond.notify_all()
            return self._summary(job)

    def _store_uploads(self, job_id, jdir, uploads):
        total = 0
        saved = []  # (显示名, 类型, 临时路径)
        for i, (filename, fileobj) in enumerate(uploads):
            tmp = jdir / "upload" / f"part{i:04d}"
            with open(tmp, "wb") as out:
                head = b""
                while chunk := fileobj.read(1 << 20):
                    if not head:
                        head = chunk[:16]
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise JobError(413, f"文件太大，单次最多 {MAX_UPLOAD_BYTES >> 20} MB")
                    out.write(chunk)
            kind = pdf_io.sniff(head)
            name = _display_name(filename)
            if kind is None:
                raise JobError(400, f"{name} 不是 JPG / PNG / WebP 图片或 PDF")
            saved.append((name, kind, tmp))

        kinds = {k for _, k, _ in saved}
        now = time.time()
        base = {"id": job_id, "created": now, "status": QUEUED, "current": None, "waiting": None,
                "error": None, "started": None, "finished": None, "gemini_calls": 0, "outputs": []}
        if "pdf" in kinds:
            if len(saved) != 1:
                raise JobError(400, "PDF 一次只能传一个，也不能和图片混在一起")
            name, _, tmp = saved[0]
            src = jdir / "upload" / "source.pdf"
            os.replace(tmp, src)
            try:
                count = pdf_io.pdf_page_count(src)
            except ValueError as e:
                raise JobError(400, str(e)) from e
            if count == 0:
                raise JobError(400, "PDF 没有页面")
            if count > MAX_PAGES:
                raise JobError(400, f"PDF 有 {count} 页，单次最多 {MAX_PAGES} 页")
            return dict(base, name=name, kind="pdf", total=count, pages=[])

        saved.sort(key=lambda s: _natural_key(s[0]))
        width = max(3, len(str(len(saved))))
        pages = []
        for i, (name, kind, tmp) in enumerate(saved, 1):
            try:
                with Image.open(tmp) as im:
                    w, h = im.size
                    im.verify()
            except Exception as e:
                raise JobError(400, f"{name} 图片损坏或无法读取") from e
            if w * h > MAX_PIXELS:
                raise JobError(400, f"{name} 分辨率过大（{w}×{h}）")
            stem = f"p{i:0{width}d}"
            file = f"{stem}.{kind}"
            os.replace(tmp, jdir / "input" / file)
            pages.append(self._new_page(stem, name, file))
        title = saved[0][0] if len(saved) == 1 else f"{saved[0][0]} 等 {len(saved)} 张"
        return dict(base, name=title, kind="images", total=len(pages), pages=pages)

    @staticmethod
    def _new_page(stem, name, file, size=None):
        return {"stem": stem, "name": name, "file": file, "size": size, "status": PENDING,
                "error": None, "seconds": None, "review": [], "fallback": None}

    # ── 操作 ──

    def cancel(self, job_id):
        with self._cond:
            job = self._require(job_id)
            if job_id in self._finalizing:
                raise JobError(409, "正在生成 PDF / ZIP，马上就好")
            if job["status"] == QUEUED:
                before = json.loads(json.dumps(job))
                job.update(status=CANCELLED, current=None, waiting=None, finished=time.time())
                self._save_or_revert(job, before)
                if job_id in self._queue:
                    self._queue.remove(job_id)
            elif job["status"] in (PREPARING, RUNNING):
                self._cancel.add(job_id)
                self._cond.notify_all()
            else:
                raise JobError(409, "任务已经结束")
            return self._summary(job)

    def retry(self, job_id):
        """失败页、取消后没跑的页重新排队；已完成的页不重跑。"""
        with self._cond:
            job = self._require(job_id)
            if job["status"] in ACTIVE:
                raise JobError(409, "任务还在进行中")
            if job["status"] == DONE and not any(p["status"] == PAGE_FAILED for p in job["pages"]):
                raise JobError(409, "没有失败的页需要重试")
            before = json.loads(json.dumps(job))
            for p in job["pages"]:
                if p["status"] in (PAGE_FAILED, PAGE_RUNNING):
                    p.update(status=PENDING, error=None)
            # 重跑期间不提供下载：PDF 和 ZIP 跑完后一起换成新版本
            job.update(status=QUEUED, error=None, finished=None, outputs=[])
            self._save_or_revert(job, before)
            self._queue.append(job_id)
            self._cond.notify_all()
            return self._summary(job)

    def delete(self, job_id):
        with self._cond:
            job = self._require(job_id)
            if job["status"] in (PREPARING, RUNNING):
                raise JobError(409, "正在翻译，先取消再删除")
            # 先改名（原子、快），改名失败说明文件正被占用（比如正在下载），任务原样保留
            trash = self.jobs_dir / f".deleted-{job_id}-{secrets.token_hex(3)}"
            try:
                os.replace(self.jobs_dir / job_id, trash)
            except OSError as e:
                raise JobError(409, "文件正在被使用（可能在下载），稍后再删") from e
            if job_id in self._queue:
                self._queue.remove(job_id)
            del self._jobs[job_id]
        shutil.rmtree(trash, ignore_errors=True)   # 删不干净的下次启动再删

    def _require(self, job_id):
        job = self._jobs.get(job_id)
        if not job:
            raise JobError(404, "任务不存在")
        return job

    def _save_or_revert(self, job, before):
        """用户操作（取消、重试）必须落盘成功才算数；失败就撤回内存里的改动并报错。"""
        try:
            self._save(job, strict=True)
        except OSError as e:
            job.clear()
            job.update(before)
            raise JobError(500, "保存任务状态失败（磁盘满或文件被占用），操作没有生效") from e

    def _save(self, job, strict=False):
        """内存里的状态是准的；落盘失败（磁盘满、文件被占用）只记日志，下次保存时补上。"""
        try:
            _write_json(self.jobs_dir / job["id"] / "job.json", job)
        except OSError:
            if strict:
                raise
            log.exception("任务 %s 状态落盘失败", job["id"])

    def _update(self, job, **fields):
        with self._cond:
            job.update(fields)
            self._save(job)

    def _finish_locked(self, job, status, error=None):
        job.update(status=status, error=error, current=None, waiting=None, finished=time.time())
        self._save(job)

    # ── worker ──

    def _worker(self):
        idle_since = time.monotonic()
        while True:
            job = None
            with self._cond:
                if self._stop:
                    return
                if not self._queue:
                    idle = time.monotonic() - idle_since
                    release = self.idle_release is not None and idle >= self.idle_release
                    if not (release and self._safe(self.translator.loaded, False)):
                        self._cond.wait(self.poll)
                        continue
                else:
                    # 出队和改状态在同一把锁里：中间不会被 cancel 当成还在排队
                    job = self._claim_locked(self._queue.popleft())
                    if job is None:
                        continue
            if job is None:
                if self._safe(self.translator.release, False):
                    log.info("队列空闲，已释放翻译模型显存")
                idle_since = time.monotonic()
                continue
            try:
                self._execute(job)
            except _Stopped:
                return
            except Exception:
                log.error("任务 %s 异常\n%s", job["id"], redact(traceback.format_exc()))
            finally:
                with self._cond:
                    self._running = None
                    self._cancel.discard(job["id"])
                idle_since = time.monotonic()

    @staticmethod
    def _safe(fn, default):
        try:
            return fn()
        except Exception:
            log.exception("调用 %s 失败", getattr(fn, "__name__", fn))
            return default

    def _claim_locked(self, job_id):
        job = self._jobs.get(job_id)
        if not job or job["status"] != QUEUED:
            return None
        job.update(status=RUNNING if job["pages"] else PREPARING, error=None,
                   started=job.get("started") or time.time())
        self._running = job_id
        self._save(job)
        return job

    def _check(self, job):
        """页与页之间检查：退出 → _Stopped；取消 → True。"""
        with self._cond:
            if self._stop:
                raise _Stopped()
            return job["id"] in self._cancel

    def _execute(self, job):
        job_id = job["id"]
        jdir = self.jobs_dir / job_id
        try:
            if not job["pages"]:
                pages = [self._new_page(Path(name).stem, f"第 {i} 页", name, list(size))
                         for i, (name, size) in enumerate(pdf_io.extract_pages(jdir / "upload" / "source.pdf",
                                                                               jdir / "input"), 1)]
                self._update(job, pages=pages, total=len(pages), status=RUNNING)
            cfg = self.translator.series_config(jdir / "input")
            stems = [p["stem"] for p in job["pages"]]
            for page in job["pages"]:
                if self._check(job):
                    with self._cond:
                        self._finish_locked(job, CANCELLED)
                    return
                if page["status"] in PAGE_DONE and (jdir / "preview" / f"{page['stem']}_t.jpg").exists():
                    continue
                if not self._wait_ready(job):
                    with self._cond:
                        self._finish_locked(job, CANCELLED)
                    return
                with self._cond:
                    page.update(status=PAGE_RUNNING, error=None)
                    job["current"] = page["stem"]
                    self._save(job)
                self._run_page(job, jdir, page, stems, cfg)
            with self._cond:
                if self._check(job):   # 最后一页期间点了取消：照样停，不出结果；"继续翻译"会补出
                    self._finish_locked(job, CANCELLED)
                    return
                self._finalizing.add(job_id)   # 同一把锁里：从这里起 cancel() 会直接拒绝
            try:
                self._build_outputs(job, jdir)
            finally:
                with self._cond:
                    self._finalizing.discard(job_id)
            all_failed = all(p["status"] == PAGE_FAILED for p in job["pages"])
            with self._cond:
                self._finish_locked(job, FAILED if all_failed else DONE,
                                    "所有页面都翻译失败" if all_failed else None)
        except _Stopped:
            raise
        except Exception as e:
            log.error("任务 %s 失败\n%s", job_id, redact(traceback.format_exc()))
            with self._cond:
                self._finish_locked(job, FAILED, _err(e))

    def _wait_ready(self, job):
        """照片小屋在生图就等；Saber 后端没起来也等（最多 backend_wait 秒）。取消返回 False。"""
        waiting = None
        backend_deadline = time.monotonic() + self.backend_wait
        while True:
            if self._safe(self.gpu_busy, False):
                reason = "照片小屋正在生图，等它结束后继续"
            elif time.monotonic() < backend_deadline and not self._safe(self.backend_ready, True):
                reason = "Saber 后端还在启动，等它就绪后继续"
            else:
                break
            if self._check(job):
                return False
            if reason != waiting:
                self._update(job, waiting=reason)
                waiting = reason
            with self._cond:
                self._cond.wait(self.poll)
        if waiting:
            self._update(job, waiting=None)
        return not self._check(job)   # 等待刚结束时收到的取消也要算

    def _run_page(self, job, jdir, page, stems, cfg):
        stem = page["stem"]
        t0, calls0, fb0 = time.monotonic(), self.translator.gemini_calls(), self.translator.fallback_calls()
        error = None
        try:
            status = self.translator.translate_page(jdir / "input" / page["file"], jdir / "output", stems, cfg)
            if status not in PAGE_DONE:
                status, error = PAGE_FAILED, f"未知状态：{status}"
        except Exception as e:
            log.error("任务 %s 第 %s 页失败\n%s", job["id"], stem, redact(traceback.format_exc()))
            status, error = PAGE_FAILED, _err(e)
        seconds = round(time.monotonic() - t0, 1)
        review, fallback = self._page_notes(jdir, stem)
        try:
            self._make_previews(jdir, page, status)
        except Exception as e:
            log.exception("任务 %s 第 %s 页预览图失败", job["id"], stem)
            if status != PAGE_FAILED:
                status, error = PAGE_FAILED, f"预览图生成失败：{type(e).__name__}"
        with self._cond:
            page.update(status=status, error=error, seconds=seconds, review=review, fallback=fallback)
            job["current"] = None
            job["gemini_calls"] = job.get("gemini_calls", 0) + self.translator.gemini_calls() - calls0
            job["fallback_calls"] = job.get("fallback_calls", 0) + self.translator.fallback_calls() - fb0
            self._save(job)

    @staticmethod
    def _page_notes(jdir, stem):
        """页 JSON 里的待复核项，以及翻这页用的备用模型（没用就是 None）。"""
        try:
            data = json.loads((jdir / "output" / f"{stem}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return [], None
        review = [str(r.get("text") or "?") for r in (data.get("needs_review") or []) if isinstance(r, dict)]
        return review, data.get("fallback_model") or None

    @staticmethod
    def _final_image(jdir, page):
        translated = jdir / "output" / f"{page['stem']}_translated.png"
        if page["status"] == RENDERED and translated.exists():
            return translated
        return jdir / "input" / page["file"]

    def _make_previews(self, jdir, page, status):
        src = jdir / "input" / page["file"]
        translated = jdir / "output" / f"{page['stem']}_translated.png"
        final = translated if status == RENDERED and translated.exists() else src
        prev = jdir / "preview"
        _save_jpeg(src, prev / f"{page['stem']}_o.jpg", 1600, 85)
        _save_jpeg(final, prev / f"{page['stem']}_t.jpg", 1600, 85)
        _save_jpeg(final, prev / f"{page['stem']}_s.jpg", 480, 80)

    def _build_outputs(self, job, jdir):
        """result.zip（原尺寸，翻好的用译图，没字/失败的用原图）+ result.pdf（阅读用）。"""
        self._update(job, outputs=[])
        if not any(p["status"] in PAGE_DONE for p in job["pages"]):
            return
        finals = [self._final_image(jdir, p) for p in job["pages"]]
        # 两个都生成好再一起换上，下载到的 PDF 和 ZIP 一定是同一版
        tmp_zip, tmp_pdf = jdir / "result.zip.tmp", jdir / "result.pdf.tmp"
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED) as zf:
            for i, (p, path) in enumerate(zip(job["pages"], finals), 1):
                label = Path(p["name"]).stem if job["kind"] == "images" else p["stem"]
                zf.write(path, f"{i:03d}_{label}{path.suffix}")
        pdf_io.build_pdf(finals, tmp_pdf, [p.get("size") for p in job["pages"]])
        os.replace(tmp_zip, jdir / "result.zip")
        os.replace(tmp_pdf, jdir / "result.pdf")
        self._update(job, outputs=["pdf", "zip"])
