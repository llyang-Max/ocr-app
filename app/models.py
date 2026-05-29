from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProcessParams:
    sample_fps: float = 1.0
    start_time_sec: float | None = None
    end_time_sec: float | None = None
    image_format: str = "png"
    roi_top: int = 0
    roi_bottom: int = 0
    roi_left: int = 0
    roi_right: int = 0
    enable_duplicate_filter: bool = True
    enable_blur_mark: bool = False
    auto_delete_duplicate: bool = False
    phash_threshold: int = 8
    ssim_threshold: float = 0.985


@dataclass
class VideoMeta:
    width: int | None
    height: int | None
    duration_sec: float | None
    fps: float | None
    codec: str | None
    format_name: str | None


@dataclass
class FrameRecord:
    frame_no: int
    ts_ms: int | None
    raw_path: Path
    roi_path: Path | None = None
    dedup_path: Path | None = None
    phash: str | None = None
    phash_distance: int | None = None
    ssim_prev: float | None = None
    is_kept: bool = True
    duplicate_of_frame_no: int | None = None
