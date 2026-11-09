"""Neutral stage runtime; no photogrammetry or reconstruction dependencies."""

from __future__ import annotations
import json
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from scanforge_server.tools import run


@dataclass
class Context:
    job_dir: Path
    job: dict
    cancel: threading.Event
    report_progress: Callable[[float, str], None]
    update_job: Callable[[dict], None]
    warnings: list[str] = field(default_factory=list)

    def log(self, stage):
        return self.job_dir / "logs" / f"{stage}.log"

    def progress(self, fraction, text=""):
        self.report_progress(max(0.0, min(1.0, fraction)), text)

    def python_stage(self, stage, module, *args):
        run(
            [sys.executable, "-m", module, *args],
            self.log(stage),
            cwd=Path(__file__).resolve().parents[1],
            cancel=self.cancel,
            progress=self.progress,
        )

    def meta(self):
        return self.read_json("image_meta.json")

    def write_json(self, rel, data):
        path = self.job_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1))

    def read_json(self, rel, default=None):
        path = self.job_dir / rel
        return json.loads(path.read_text()) if path.exists() else default

    @property
    def quality(self):
        return self.job.get("quality", "high")
