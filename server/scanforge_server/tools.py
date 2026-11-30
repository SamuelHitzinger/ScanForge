"""External process logging, progress and cancellation for handheld preparation."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable


class Cancelled(Exception):
    pass


class ToolError(RuntimeError):
    pass


ProgressFn = Callable[[float, str], None]


_PROGRESS = re.compile(r"@@progress ([0-9.]+) ?(.*)")


def run(
    cmd: list[str],
    log_path: Path,
    *,
    env: dict | None = None,
    cwd: Path | None = None,
    cancel: threading.Event | None = None,
    on_line: Callable[[str], None] | None = None,
    progress: ProgressFn | None = None,
    timeout: float | None = None,
) -> None:
    """Runs a command, appends its output to log_path, raises ToolError on failure and
    Cancelled if `cancel` gets set (the whole process tree is killed). The log is line-buffered:
    readers following it (memory/phase samplers, the UI) see each line as it arrives."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(log_path, "a", encoding="utf-8", errors="replace", buffering=1) as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )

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
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW
        )
    else:  # pragma: no cover
        os.kill(pid, 9)


_BLAS = {"lock": threading.Lock(), "users": 0, "limits": None}


def _single_blas(change: int) -> None:
    """One BLAS thread while any ``ordered_map`` runs, the original count after the last one ends. OpenBLAS's
    thread server is not reentrant: numpy matrix products from several threads at once crash it (access
    violation, measured 2026-11-30). One BLAS thread per caller is safe and gives the same products (OpenBLAS
    splits a product by rows and columns, never along the summed axis)."""
    with _BLAS["lock"]:
        if change > 0 and _BLAS["users"] == 0:
            from threadpoolctl import threadpool_limits

            _BLAS["limits"] = threadpool_limits(1, user_api="blas")
        _BLAS["users"] += change
        if change < 0 and _BLAS["users"] == 0:
            _BLAS["limits"].restore_original_limits()
            _BLAS["limits"] = None


def ordered_map(
    fn: Callable, items, *, workers: int | None = None, window: int | None = None, cancel: threading.Event | None = None
):
    """``fn(item)`` for every item on a thread pool, yielded in input order: the same results, in the same
    order, as the serial ``map(fn, items)`` (the work is numpy/OpenCV/zlib/hashlib, which release the GIL).
    At most ``window`` items are in flight, which bounds memory. A failure or a cancel stops submitting,
    drops what has not started and waits for the running items before it propagates."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    window = window or 2 * workers
    if workers == 1:
        for item in items:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            yield fn(item)
        return
    try:
        _single_blas(+1)
    except ImportError:  # without threadpoolctl, stay serial rather than risk the crash
        yield from ordered_map(fn, items, workers=1, cancel=cancel)
        return
    pool = ThreadPoolExecutor(workers, thread_name_prefix="ordered-map")
    pending: deque = deque()
    try:
        for item in items:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            pending.append(pool.submit(fn, item))
            if len(pending) >= window:
                yield pending.popleft().result()
        while pending:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        _single_blas(-1)
