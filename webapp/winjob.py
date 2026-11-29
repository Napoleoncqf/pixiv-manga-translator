"""把本进程放进一个"句柄关闭即全部结束"的 Windows Job Object。

之后本进程启动的子进程（SSH 隧道、Saber 后端，以及 venv 启动器再拉起的真正 python）都自动进同一个 Job，
服务进程不论正常退出还是被强杀，系统关闭句柄时都会一并结束它们，不会留下占着端口的孤儿进程。
"""
from __future__ import annotations

import logging
import sys

log = logging.getLogger("manga.winjob")
_JOB = None


def bind_children_to_this_process() -> bool:
    global _JOB
    if _JOB is not None or sys.platform != "win32":
        return _JOB is not None
    try:
        import win32api
        import win32job
        job = win32job.CreateJobObject(None, "")
        info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
        win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
    except Exception:
        log.exception("无法建立 Job Object；子进程可能在服务退出后残留")
        return False
    _JOB = job  # 句柄一直持有到进程结束
    return True
