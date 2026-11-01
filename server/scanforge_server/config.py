"""Paths, tools and settings. Everything can be overridden with environment variables."""
from __future__ import annotations

import os
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


@dataclass
class Settings:
    home: Path = field(default_factory=lambda: _env_path("SCANFORGE_HOME", Path.home() / "ScanForgeServer"))
    host: str = os.environ.get("SCANFORGE_HOST", "127.0.0.1")
    port: int = int(os.environ.get("SCANFORGE_PORT", "8765"))
    python: Path = Path(sys.executable)

    # Limits
    max_upload_bytes: int = 8 * 1024**3          # whole job
    max_images: int = 300
    max_video_seconds: int = 240
    chunk_bytes: int = 8 * 1024 * 1024

    # Handheld ingest: independent tracking, pose and dense-view budgets.
    hh_max_track_frames: int = 900
    hh_track_hard_cap: int = 1200
    hh_max_track_gap_s: float = 0.2
    hh_track_side: int = 1024
    hh_max_pose_frames: int = 300
    hh_max_side: int = 1920
    hh_max_dense_frames: int = 120
    hh_max_decoded_bytes: int = 8 * 1024**3
    hh_clock_bound_ms: float = 2.0
    # Reconstruction route of NEW handheld jobs: "bundlesdf" (docs/BUNDLESDF-ROUTE.md) or
    # "classic". Stored jobs keep theirs; a job without hh_route is classic. Route settings
    # are deliberately not hh_-prefixed: ingest's provenance hashes every hh_* setting, so a
    # new hh_ name would invalidate the ingest of every stored job.
    handheld_route: str = os.environ.get("SCANFORGE_HH_ROUTE", "bundlesdf")
    # Mask segmenter of NEW handheld jobs: "tracker" (docs/SEGMENTATION-TRACKER.md) or
    # "identity". Stored jobs keep theirs; a job without the field uses "identity".
    handheld_segmenter: str = os.environ.get("SCANFORGE_HH_SEGMENTER", "tracker")
    # A handheld scan whose segmentation is clean ("ok") continues past the object review by
    # itself (jobs.auto_review_revision); a doubtful one still waits for the user.
    handheld_auto_review: bool = os.environ.get("SCANFORGE_HH_AUTO_REVIEW", "1") != "0"
    # BundleSDF tracks frame to frame; below this RGB-D cadence it is refused, not run.
    bundlesdf_min_fps: float = 10.0

    @property
    def data(self) -> Path:
        return self.home / "data"

    @property
    def jobs_dir(self) -> Path:
        return self.data / "jobs"

    @property
    def models_cache(self) -> Path:
        return self.data / "hf-cache"

    @property
    def colmap(self) -> Path:
        return _env_path("SCANFORGE_COLMAP", self.home / "tools" / "colmap" / "COLMAP.bat")

    @property
    def openmvs_dir(self) -> Path:
        return _env_path("SCANFORGE_OPENMVS", self.home / "tools" / "openmvs" / "cuda")

    @property
    def ffmpeg(self) -> str:
        return os.environ.get("SCANFORGE_FFMPEG", "ffmpeg")

    @property
    def web_dir(self) -> Path:
        return REPO_ROOT / "web"

    @property
    def token_file(self) -> Path:
        return self.data / "token.txt"

    def token(self) -> str:
        """Shared secret used for pairing devices. Created on first use."""
        self.data.mkdir(parents=True, exist_ok=True)
        if not self.token_file.exists():
            self.token_file.write_text(secrets.token_urlsafe(24), encoding="utf-8")
        return self.token_file.read_text(encoding="utf-8").strip()


settings = Settings()
