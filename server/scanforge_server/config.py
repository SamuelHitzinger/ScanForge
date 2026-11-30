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
    # Recordings whose longer side is above hh_max_side and at most this keep their native size as the working size
    # (2026-11-18, EXISTING-PRODUCTS.md R2: the 4032x3024 A/B trial), so features, stereo and colour read the full
    # readout instead of a silent 1920 px copy. Segmentation still runs on hh_track_side frames. Larger recordings
    # (none exist) are reduced to hh_max_side as before. Enters the ingest fingerprint only for such recordings.
    hh_full_res_max_side: int = 4032
    hh_max_decoded_bytes: int = 8 * 1024**3
    hh_clock_bound_ms: float = 2.0
    # Mask segmenter of NEW handheld jobs: "tracker" (docs/SEGMENTATION-TRACKER.md) or
    # "identity". Stored jobs keep theirs; a job without the field uses "identity".
    handheld_segmenter: str = os.environ.get("SCANFORGE_HH_SEGMENTER", "tracker")
    # Model stage (handheld/recon/stage.py) of NEW jobs and the segment it rebuilds: "focus" (the
    # tapped object), "background" or "occluder". Stored jobs keep theirs; jobs created before
    # the stage existed have none and end with the dataset as before.
    hh_reconstruct: bool = os.environ.get("SCANFORGE_HH_RECONSTRUCT", "1").lower() not in ("0", "false", "no", "off")
    hh_reconstruct_segment: str = os.environ.get("SCANFORGE_HH_RECONSTRUCT_SEGMENT", "focus")
    # Several tapped objects as one rigid target (docs/SCAN-MODES.md, milestone 2): EXPERIMENT ONLY. Off, the server
    # refuses such requests; the synthetic validation of 2026-11-19 delivered a moved object twice (SCAN-MODES.md 7).
    hh_multi_tap: bool = os.environ.get("SCANFORGE_HH_MULTI_TAP", "0").lower() in ("1", "true", "yes", "on")
    # The new scan modes (docs/SCAN-MODES.md, milestones 3-7) this server runs: EXPERIMENT ONLY until each is validated
    # on phone captures. A comma-separated list of surface, part_lasso, flip_join, small_object, large_object, scene;
    # empty (the default) refuses them all, as before.
    hh_modes: str = os.environ.get("SCANFORGE_HH_MODES", "")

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
