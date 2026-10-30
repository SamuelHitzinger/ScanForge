"""Running external tools (COLMAP, OpenMVS, ffmpeg, our own sub-processes) with logging,
progress parsing and cancellation."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from ..config import settings


class Cancelled(Exception):
    pass


class ToolError(RuntimeError):
    pass


ProgressFn = Callable[[float, str], None]


def colmap_cmd(*args: str) -> tuple[list[str], dict]:
    root = settings.colmap.parent
    env = os.environ.copy()
    env["PATH"] = str(root / "bin") + os.pathsep + env.get("PATH", "")
    env["QT_PLUGIN_PATH"] = str(root / "plugins")
    exe = root / "bin" / "colmap.exe"
    return [str(exe), *args], env


def openmvs_cmd(tool: str, *args: str) -> tuple[list[str], dict]:
    exe = settings.openmvs_dir / f"{tool}.exe"
    env = os.environ.copy()
    env["PATH"] = str(settings.openmvs_dir) + os.pathsep + env.get("PATH", "")
    return [str(exe), *args], env


_PROGRESS = re.compile(r"@@progress ([0-9.]+) ?(.*)")


def run(cmd: list[str], log_path: Path, *, env: dict | None = None, cwd: Path | None = None,
        cancel: threading.Event | None = None, on_line: Callable[[str], None] | None = None,
        progress: ProgressFn | None = None, timeout: float | None = None) -> None:
    """Runs a command, appends its output to log_path, raises ToolError on failure and
    Cancelled if `cancel` gets set (the whole process tree is killed). The log is line-buffered:
    readers following it (memory/phase samplers, the UI) see each line as it arrives."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(log_path, "a", encoding="utf-8", errors="replace", buffering=1) as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                                text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)

        def watchdog():
            while proc.poll() is None:
                if cancel is not None and cancel.is_set():
                    kill_tree(proc.pid)
                    return
                if timeout and time.time() - started > timeout:
                    kill_tree(proc.pid)
                    return
                time.sleep(0.5)

        threading.Thread(target=watchdog, daemon=True).start()
        assert proc.stdout is not None
        last = ""
        for line in proc.stdout:
            log.write(line)
            if line.strip() and not line.startswith("@@progress") and "Loading weights" not in line:
                last = line.strip()
            m = _PROGRESS.match(line.strip())
            if m and progress:
                progress(float(m.group(1)), m.group(2))
            elif on_line:
                on_line(line.rstrip())
        code = proc.wait()
        log.write(f"[exit {code} after {time.time() - started:.1f}s]\n")
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if code != 0:
        if Path(cmd[0]).stem.lower().startswith("python") and last:
            raise ToolError(last[:300])  # our own stages print a user-facing reason last
        detail = f": {last[:200]}" if last else ""
        raise ToolError(f"{Path(cmd[0]).name} failed (exit {code}){detail}; see {log_path.name}")


def kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:  # pragma: no cover
        os.kill(pid, 9)
