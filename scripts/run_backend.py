"""Keep the web app running at http://localhost:8000, reachable from this computer only.

Run at sign-in by the InvestAgents-Backend task, with pythonw so that no window opens. The server's
output goes to logs/backend.log; the output of the run before it is in logs/backend.previous.log.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.desktop_notice import show_desktop_notice  # noqa: E402

HOST, PORT = "127.0.0.1", 8000
RETRY_SECONDS = 60
# A server that lasted this long had started properly, so its end is news again.
HEALTHY_SECONDS = 600


def end_children_with_this_process() -> object:
    """Stopping the scheduled task ends only this process; make Windows end the server with it.

    The returned handle must be kept: Windows ends the group when the last handle to it closes.
    """
    import win32api
    import win32job

    group = win32job.CreateJobObject(None, "")
    limits = win32job.QueryInformationJobObject(group, win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(group, win32job.JobObjectExtendedLimitInformation, limits)
    win32job.AssignProcessToJobObject(group, win32api.GetCurrentProcess())
    return group


def port_is_taken() -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex((HOST, PORT)) == 0


def serve_once() -> int:
    """Run the server until it ends. It gets a hidden console, which the programs it starts share."""
    logs = PROJECT_ROOT / "logs"
    logs.mkdir(exist_ok=True)
    log = logs / "backend.log"
    if log.exists():
        os.replace(log, logs / "backend.previous.log")
    with log.open("wb") as output:
        return subprocess.run(
            [str(Path(sys.executable).with_name("python.exe")), "-m", "uvicorn", "api.main:app",
             "--host", HOST, "--port", str(PORT), "--no-access-log"],
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONUTF8": "1"},
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).returncode


def main() -> None:
    group = end_children_with_this_process()  # noqa: F841 - held until this process ends
    told = False
    while True:
        # The app starts its background work before it opens the port, so a second copy must not start at all.
        if not port_is_taken():
            started = time.monotonic()
            code = serve_once()
            if time.monotonic() - started >= HEALTHY_SECONDS:
                told = False
            if not told:
                show_desktop_notice(
                    "เว็บ invest-agents หยุดทำงาน", f"รหัส {code} กำลังลองเปิดใหม่ ดูสาเหตุที่ logs/backend.previous.log"
                )
                told = True
        time.sleep(RETRY_SECONDS)


if __name__ == "__main__":
    main()
