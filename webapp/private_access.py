"""私有网站网关：照片小屋（isotope/tools/qwen_studio/private_access.py）的同款做法。

- 凭据用当前 Windows 用户的 DPAPI 加密保存，不进 Git、页面或日志，配置不能拷到别的电脑用。
- 网关是单独的回环端口，所有请求都要带凭据且 Host 为 isotopebase.com。
- 本机主动建立 SSH 反向隧道：服务器 127.0.0.1:18893 → 本机网关端口，断线退避重连。
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

log = logging.getLogger("manga.private")

CONFIG_PATH = Path.home() / ".local/share/isotope-maintenance/runtime/manga-private.json"
PUBLIC_ORIGIN = "https://isotopebase.com"
PUBLIC_HOST = b"isotopebase.com"
SSH_HOST = "jd"
REMOTE_PORT = 18893
TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{40,100}")
_DPAPI_LABEL = "isotope-manga-gateway"


class GatewayOnly:
    """隧道专用入口：每个请求都要带网关凭据，伪造 localhost Host 也绕不过去。"""

    def __init__(self, app, token: str):
        self.app = app
        self.token = token.encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        host = headers.get(b"host", b"").split(b":", 1)[0].lower()
        supplied = headers.get(b"x-manga-gateway", b"")
        if host != PUBLIC_HOST or not hmac.compare_digest(supplied, self.token):
            from starlette.responses import JSONResponse
            await JSONResponse({"detail": "私有网关认证失败"}, status_code=403)(scope, receive, send)
            return
        await self.app(scope, receive, send)


def save_private_access(token: str, path: Path = CONFIG_PATH):
    import win32crypt
    if not TOKEN_RE.fullmatch(token):
        raise ValueError("网关凭据格式无效")
    protected = win32crypt.CryptProtectData(token.encode("ascii"), _DPAPI_LABEL, None, None, None, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({
        "origin": PUBLIC_ORIGIN, "ssh_host": SSH_HOST, "remote_port": REMOTE_PORT,
        "protected_token": base64.b64encode(protected).decode("ascii"),
    }, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_private_access(path: Path = CONFIG_PATH):
    if not path.exists():
        return None
    import win32crypt
    value = json.loads(path.read_text(encoding="utf-8"))
    if (value.get("origin") != PUBLIC_ORIGIN or value.get("ssh_host") != SSH_HOST
            or value.get("remote_port") != REMOTE_PORT):
        raise ValueError("漫画翻译的私有网站配置无效")
    protected = base64.b64decode(value["protected_token"], validate=True)
    token = win32crypt.CryptUnprotectData(protected, None, None, None, 0)[1].decode("ascii")
    if not TOKEN_RE.fullmatch(token):
        raise ValueError("漫画翻译的网关凭据格式无效")
    return {"origin": PUBLIC_ORIGIN, "token": token, "ssh_host": SSH_HOST, "remote_port": REMOTE_PORT}


class PrivateBridge:
    """维持 ssh -R。子进程随服务进程的 Job Object 一起结束（见 winjob.py）。"""

    def __init__(self, config, local_port: int, data: Path):
        self.config = config
        self.local_port = local_port
        self.data = data
        self.stop_event = threading.Event()
        self.thread = None
        self.process = None

    def command(self, executable):
        return [executable, "-N", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                "-o", "ConnectTimeout=10", "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3",
                "-R", f"127.0.0.1:{self.config['remote_port']}:127.0.0.1:{self.local_port}",
                self.config["ssh_host"]]

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name="manga-private-bridge")
        self.thread.start()

    def _run(self):
        executable = shutil.which("ssh.exe") or shutil.which("ssh")
        if not executable:
            log.error("找不到 OpenSSH，私有网站隧道没有建立")
            return
        command = self.command(executable)
        failures = 0
        self.data.mkdir(parents=True, exist_ok=True)
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                with (self.data / "private-bridge.log").open("a", encoding="utf-8") as out:
                    self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    while self.process.poll() is None and not self.stop_event.wait(1):
                        pass
            except Exception:
                log.exception("私有网站隧道异常")
            finally:
                self._terminate()
            if time.monotonic() - started > 120:   # 连上过一阵子才断的，从短间隔重新开始
                failures = 0
            failures += 1
            self.stop_event.wait(min(30, 3 * failures))

    def _terminate(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def close(self):
        self.stop_event.set()
        self._terminate()
        if self.thread:
            self.thread.join(15)
