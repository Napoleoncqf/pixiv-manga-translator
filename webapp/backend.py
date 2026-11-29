"""托管 Saber 后端（CTD 检测 + 文字渲染，跑在 venv、端口 5000）。

端口没人监听就用 SABER_HEADLESS=1 拉起（不开浏览器、不预加载 OCR、只听 127.0.0.1），挂了再拉起；
端口已经有人在用（比如手动开的后端）就直接用，不重复启动。
"""
from __future__ import annotations

import logging
import os
import socket
import subprocess
import threading
from pathlib import Path

import psutil

log = logging.getLogger("manga.backend")


def _port_open(port, host="127.0.0.1", timeout=0.3):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class SaberBackend:
    def __init__(self, repo: Path, data: Path, port=5000, check_every=15.0, start_timeout=180.0):
        self.repo = Path(repo)
        self.data = Path(data)
        self.port = port
        self.check_every = check_every
        self.start_timeout = start_timeout
        self.proc: subprocess.Popen | None = None
        self._tree: list[psutil.Process] = []   # 自己拉起的进程树（启动器先退出时也能找到真正的 python）
        self.stop_event = threading.Event()
        self.thread = None

    def alive(self):
        return _port_open(self.port)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name="saber-backend")
        self.thread.start()

    def _spawn(self):
        python = self.repo / "venv" / "Scripts" / "python.exe"
        env = dict(os.environ, SABER_HEADLESS="1", PYTHONIOENCODING="utf-8")
        self.data.mkdir(parents=True, exist_ok=True)
        with (self.data / "saber-backend.log").open("a", encoding="utf-8") as out:
            self.proc = subprocess.Popen([str(python), "-u", "app.py"], cwd=self.repo, env=env,
                                         stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log.info("已启动 Saber 后端（PID %s）", self.proc.pid)

    def _remember_tree(self):
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            root = psutil.Process(self.proc.pid)
            found = [root] + root.children(recursive=True)
        except psutil.Error:
            return
        self._tree += [p for p in found if p not in self._tree]

    def _run(self):
        failures = 0
        while not self.stop_event.is_set():
            self._remember_tree()
            if not self.alive():
                if self.proc is None or self.proc.poll() is not None:
                    self._kill_ours()   # 启动器没了但子进程可能还在：先清掉再重启
                    try:
                        self._spawn()
                    except OSError:
                        log.exception("Saber 后端启动失败")
                if self._wait_ready():
                    failures = 0
                else:
                    failures += 1
                    log.warning("Saber 后端 %s 秒内没起来（第 %s 次）", int(self.start_timeout), failures)
                    self._kill_ours()
                    self.stop_event.wait(min(300, 30 * failures))
                    continue
            self.stop_event.wait(self.check_every)

    def _wait_ready(self):
        waited = 0.0
        while waited < self.start_timeout and not self.stop_event.is_set():
            self._remember_tree()
            if self.alive():
                return True
            if self.proc is not None and self.proc.poll() is not None:
                return False
            self.stop_event.wait(1)
            waited += 1
        return self.alive()

    def _kill_ours(self):
        """只结束自己拉起的那棵进程树（venv 启动器 + 真正的 python）。"""
        self._remember_tree()
        procs = [p for p in self._tree if p.is_running()]
        self._tree = []
        for p in procs:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(procs, timeout=10)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        _, still = psutil.wait_procs(alive, timeout=5)
        self._tree = still   # 确认结束了才忘掉；还活着的下次接着清

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(5)
        self._kill_ours()
