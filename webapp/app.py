"""本机网页服务：上传图片 / PDF，排队翻译，取回译图。

本地入口 http://127.0.0.1:28296/ 直接用；网站 https://isotopebase.com/manga/ 经私有网关进来，
来自网站 Host 的请求必须带网关凭据（nginx 在 Diary 登录通过后注入），写请求另查 Origin 和动作头。
"""
from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import os
import socket
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware

from webapp.jobs import MAX_PAGES, MAX_UPLOAD_BYTES, PREVIEW_RE, JobError, JobManager

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "webapp-data"
INDEX_HTML = Path(__file__).parent / "static" / "index.html"
# 本机入口；私有网关用下一个端口。要在系统动态端口范围之外：这台电脑的动态范围是 1024–15000
# （Windows 默认 49152 起），Hyper-V / WSL 每次开机会从里面随机保留几段，2026-12-04 开机后保留了
# 8291–8390，原来的 8296 / 8297 绑不上（WinError 10013），服务起不来。28296 不在当前范围里，也不在默认范围里
LOCAL_PORT = 28296
PUBLIC_HOST = "isotopebase.com"
PUBLIC_ORIGIN = "https://isotopebase.com"
GATEWAY_HEADER = "x-manga-gateway"
ACTION_HEADER = "x-manga-action"
SABER_PORT = 5000

log = logging.getLogger("manga.app")


def port_open(port, host="127.0.0.1", timeout=0.3):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def create_app(manager: JobManager, *, private_access=None, gateway_port=None, bridge=None,
               backend=None, auth_ready=None) -> FastAPI:
    token = private_access["token"].encode("ascii") if private_access else None
    gateway = {"server": None, "thread": None}
    gemini_ready = {"value": None}

    @asynccontextmanager
    async def lifespan(app):
        if backend:
            backend.start()
        manager.start()
        try:
            if private_access and gateway_port:
                await _start_gateway(app)
                if bridge:
                    bridge.start()
            yield
        finally:
            if bridge:
                await asyncio.to_thread(bridge.close)
            if gateway["server"]:
                gateway["server"].should_exit = True
                await asyncio.to_thread(gateway["thread"].join, 15)
            await asyncio.to_thread(manager.stop)
            if backend:
                await asyncio.to_thread(backend.stop)

    async def _start_gateway(app):
        import uvicorn
        from webapp.private_access import GatewayOnly
        # log_config / log_level 都传 None：uvicorn 的日志配置是全局的，这里设 warning 会把主服务的
        # 启动、关闭日志一起压掉
        server = uvicorn.Server(uvicorn.Config(GatewayOnly(app, private_access["token"]), host="127.0.0.1",
                                               port=gateway_port, lifespan="off", log_config=None,
                                               log_level=None, access_log=False))
        thread = threading.Thread(target=server.run, daemon=True, name="manga-private-gateway")
        thread.start()
        for _ in range(100):
            if server.started:
                break
            if not thread.is_alive():
                raise RuntimeError("私有网关没能启动")
            await asyncio.sleep(0.05)
        if not server.started:
            raise RuntimeError("私有网关启动超时")
        gateway.update(server=server, thread=thread)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    hosts = ["127.0.0.1", "localhost", "testserver"]
    if private_access:
        hosts.append(PUBLIC_HOST)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        remote = request.headers.get("host", "").split(":", 1)[0].lower() == PUBLIC_HOST
        if remote and (token is None or not hmac.compare_digest(
                request.headers.get(GATEWAY_HEADER, "").encode("utf-8"), token)):
            return JSONResponse({"detail": "私有网关认证失败"}, status_code=403)
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if remote:
                valid_origin = origin == PUBLIC_ORIGIN
            else:
                valid_origin = not origin or origin == str(request.base_url).rstrip("/")
            if request.headers.get(ACTION_HEADER) != "1" or not valid_origin:
                return JSONResponse({"detail": "请从漫画翻译页面操作"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers.setdefault("Cache-Control", "private, no-store")
        return response

    @app.exception_handler(JobError)
    async def job_error(_request, exc: JobError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    def gemini():
        # 只缓存"已配置"：没配好时每次都重新查（比如服务账号 JSON 后补上）。.env 只在启动时读，改了它要重启
        if not gemini_ready["value"]:
            try:
                gemini_ready["value"] = bool(auth_ready() if auth_ready else manager.translator.auth_ready())
            except Exception:
                gemini_ready["value"] = False
        return gemini_ready["value"]

    @app.get("/")
    def index():
        return FileResponse(INDEX_HTML, media_type="text/html; charset=utf-8")

    @app.get("/api/state")
    def state():
        return {
            "jobs": manager.summaries(),
            "service": {
                "gemini": gemini(),
                "backend": backend.alive() if backend else port_open(SABER_PORT),
                "models_loaded": manager.translator.loaded(),
                **manager.busy(),
            },
            "limits": {"max_pages": MAX_PAGES, "max_upload_mb": MAX_UPLOAD_BYTES >> 20},
        }

    @app.get("/api/jobs/{job_id}")
    def job_detail(job_id: str):
        return manager.get(job_id)

    @app.post("/api/jobs")
    async def upload(request: Request):
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            raise HTTPException(411, "缺少上传大小")
        if int(length) > MAX_UPLOAD_BYTES + (1 << 20):
            raise HTTPException(413, f"文件太大，单次最多 {MAX_UPLOAD_BYTES >> 20} MB")
        form = await request.form(max_files=MAX_PAGES + 1, max_fields=10)
        try:
            files = [v for k, v in form.multi_items() if k == "files" and isinstance(v, UploadFile)]
            return await asyncio.to_thread(manager.create, [(f.filename, f.file) for f in files])
        finally:
            await form.close()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return manager.cancel(job_id)

    @app.post("/api/jobs/{job_id}/retry")
    def retry(job_id: str):
        return manager.retry(job_id)

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str):
        manager.delete(job_id)
        return {"ok": True}

    @app.get("/files/{job_id}/preview/{name}")
    def preview(job_id: str, name: str):
        if not PREVIEW_RE.match(name):
            raise HTTPException(404, "文件不存在")
        path = manager.job_dir(job_id) / "preview" / name
        if not path.is_file():
            raise HTTPException(404, "文件不存在")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/files/{job_id}/result.{ext}")
    def result(job_id: str, ext: str):
        if ext not in ("pdf", "zip"):
            raise HTTPException(404, "文件不存在")
        job = manager.get(job_id)
        path = manager.job_dir(job_id) / f"result.{ext}"
        if ext not in job.get("outputs", []) or not path.is_file():
            raise HTTPException(404, "结果还没生成")
        stem = Path(job["name"]).stem if job["kind"] == "pdf" else job["id"]
        return FileResponse(path, filename=f"{stem}_中文.{ext}",
                            media_type="application/pdf" if ext == "pdf" else "application/zip")

    return app


def main():
    parser = argparse.ArgumentParser(description="漫画翻译网页服务")
    parser.add_argument("--port", type=int, default=LOCAL_PORT)
    parser.add_argument("--data", default=str(DATA_ROOT))
    parser.add_argument("--no-private", action="store_true", help="不开私有网关和 SSH 隧道（只本机用）")
    parser.add_argument("--no-backend", action="store_true", help="不托管 Saber 后端（自己另开）")
    parser.add_argument("--parent-pid", type=int, action="append",
                        help="这个进程退出时本服务也退出，可给多次（计划任务的启动脚本传自己和外层 conhost 的 PID）")
    parser.add_argument("--log-file", help="自己写日志（含 print 输出）；不经父进程管道，父进程没了也写得进去")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)  # translate_manga 的 .env、字体路径都相对仓库根目录
    if args.log_file:
        open_log_file(Path(args.log_file))
    # process_page 会打印原文 / 译文；控制台是 GBK 时遇到 ♪♥ 会抛 UnicodeEncodeError，整页白翻
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log_console_events()
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")  # Vertex 配置；不先加载的话 Gemini 状态要等第一次翻译才准
    from webapp.winjob import bind_children_to_this_process
    bind_children_to_this_process()  # SSH 隧道、Saber 后端随本服务一起结束
    private_access = bridge = backend = None
    if not args.no_private:
        from webapp.private_access import PrivateBridge, load_private_access
        private_access = load_private_access()
        if private_access:
            bridge = PrivateBridge(private_access, args.port + 1, Path(args.data))
        else:
            log.info("没有私有网站配置，只开本机入口")
    if not args.no_backend:
        from webapp.backend import SaberBackend
        backend = SaberBackend(REPO_ROOT, Path(args.data), port=SABER_PORT)
    manager = JobManager(args.data, backend_ready=backend.alive if backend else (lambda: port_open(SABER_PORT)))
    app = create_app(manager, private_access=private_access,
                     gateway_port=args.port + 1 if private_access else None, bridge=bridge, backend=backend)

    import uvicorn
    # 页面每 5 秒轮询一次，访问日志会把 service.log 撑大，关掉
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="info",
                                           access_log=False))
    if args.parent_pid:
        watch_parent(args.parent_pid, server)
    server.run()


def open_log_file(path: Path, max_bytes=20 << 20):
    """stdout / stderr 都改写到日志文件（行缓冲）；超过 max_bytes 先把旧的挪成 .1。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > max_bytes:
        os.replace(path, path.with_name(path.name + ".1"))
    stream = open(path, "a", encoding="utf-8", errors="replace", buffering=1)
    sys.stdout = sys.stderr = stream
    return stream


_CONSOLE_HANDLER = None


def log_console_events():
    """控制台事件（Ctrl+C、关窗口等）到来时记一笔：事件类型，以及当时挂在本控制台上的进程。

    不拦截，返回 False 交给后面的处理函数（Python 的 SIGINT / SIGBREAK）。外部进程要给本控制台发
    Ctrl+C 得先挂上来，所以它会出现在名单里。"""
    global _CONSOLE_HANDLER
    if os.name != "nt" or _CONSOLE_HANDLER is not None:
        return
    import ctypes
    from ctypes import wintypes
    import psutil
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
    kernel.SetConsoleCtrlHandler.argtypes = [handler_type, wintypes.BOOL]
    kernel.SetConsoleCtrlHandler.restype = wintypes.BOOL
    kernel.GetConsoleProcessList.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
    kernel.GetConsoleProcessList.restype = wintypes.DWORD
    names = {0: "CTRL_C", 1: "CTRL_BREAK", 2: "CLOSE", 5: "LOGOFF", 6: "SHUTDOWN"}

    @handler_type
    def handler(event):
        # 先记事件类型；进程名单只是尽力而为（CLOSE 只给 5 秒，控制台正在关时 API 也不一定靠得住）
        log.warning("收到控制台事件 %s", names.get(event, event))
        members = []
        try:
            buffer = (wintypes.DWORD * 64)()
            count = kernel.GetConsoleProcessList(buffer, 64)
            if count == 0 or count > 64:  # 0 是失败；装不下时只返回所需数量，不填缓冲区
                members.append(f"列不出（返回 {count}）")
            for pid in buffer[:count] if 0 < count <= 64 else []:
                try:
                    proc = psutil.Process(pid)
                    members.append(f"{pid}:{proc.name()}<{proc.ppid()}")
                except psutil.Error:
                    members.append(f"{pid}:?")
        except Exception as e:
            members.append(f"查不到：{e}")
        log.warning("当时控制台上的进程：%s", " ".join(members))
        return False

    if kernel.SetConsoleCtrlHandler(handler, True):
        _CONSOLE_HANDLER = handler  # 留住引用，免得回调被回收
    else:
        log.warning("登记控制台事件处理失败（错误 %s），控制台事件不会记进日志", ctypes.get_last_error())


def watch_parent(pids, server, interval=2.0):
    """这些进程（计划任务里的 conhost 和 pwsh）任一没了就正常关闭。

    停止计划任务只结束任务最外层的进程（现在是 conhost），不管它下面的 pwsh 和 Python。"""
    import psutil
    pids = [pids] if isinstance(pids, int) else list(pids)
    try:
        parents = [psutil.Process(pid) for pid in pids]
    except psutil.NoSuchProcess:
        parents = []

    def run():
        while parents and all(p.is_running() for p in parents):
            time.sleep(interval)
        gone = [p.pid for p in parents if not p.is_running()] or pids
        log.info("父进程 %s 已退出，服务随之关闭", ", ".join(map(str, gone)))
        server.should_exit = True

    threading.Thread(target=run, daemon=True, name="parent-watch").start()


if __name__ == "__main__":
    main()
