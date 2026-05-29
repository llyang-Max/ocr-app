from __future__ import annotations

import json
import subprocess
from pathlib import Path

from app.adapters.binaries import require_binary


def ffprobe_json(video_path: str | Path) -> dict:
    ffprobe = require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def extract_frames(
    video_path: str | Path,
    out_dir: Path,
    fps: float,
    start_time_sec: float | None = None,
    end_time_sec: float | None = None,
    image_format: str = "png",
) -> list[Path]:
    ffmpeg = require_binary("ffmpeg")
    fmt = image_format.lower().strip(".")
    if fmt not in {"png", "jpg", "jpeg"}:
        raise ValueError("image_format must be png or jpg")
    if fmt == "jpeg":
        fmt = "jpg"

    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.glob("frame_*.*"):
        existing.unlink()

    out_pattern = out_dir / f"frame_%06d.{fmt}"
    cmd = [ffmpeg, "-y"]
    if start_time_sec is not None and start_time_sec > 0:
        cmd.extend(["-ss", str(start_time_sec)])
    cmd.extend(["-i", str(video_path)])
    if end_time_sec is not None:
        if start_time_sec is not None and end_time_sec <= start_time_sec:
            raise ValueError("end_time_sec must be greater than start_time_sec")
        cmd.extend(["-to", str(end_time_sec)])
    cmd.extend(["-vf", f"fps={fps}", str(out_pattern)])
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("frame_*.*"))
