from __future__ import annotations

import re
import shutil
from pathlib import Path

from app.models import FrameRecord, ProcessParams


def _parse_frame_no(path: Path, fallback: int) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        return fallback
    return int(match.group(1))


def _roi_box(width: int, height: int, params: ProcessParams) -> tuple[int, int, int, int]:
    left = params.roi_left
    top = params.roi_top
    right = width - params.roi_right
    bottom = height - params.roi_bottom

    if left >= right or top >= bottom:
        raise ValueError(
            "ROI crop margins are too large for the extracted frame dimensions"
        )
    return left, top, right, bottom


def crop_frames(
    frame_paths: list[Path],
    out_dir: Path,
    params: ProcessParams,
) -> list[FrameRecord]:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.glob("frame_*.*"):
        existing.unlink()

    records: list[FrameRecord] = []
    for index, frame_path in enumerate(sorted(frame_paths), start=1):
        frame_no = _parse_frame_no(frame_path, index)
        start_ms = int((params.start_time_sec or 0) * 1000)
        ts_ms = start_ms + round((index - 1) * 1000 / params.sample_fps)
        roi_path = out_dir / frame_path.name

        if (
            params.roi_top == 0
            and params.roi_bottom == 0
            and params.roi_left == 0
            and params.roi_right == 0
        ):
            shutil.copy2(frame_path, roi_path)
        else:
            with Image.open(frame_path) as image:
                left, top, right, bottom = _roi_box(*image.size, params)
                cropped = image.crop((left, top, right, bottom))
                cropped.save(roi_path)

        records.append(
            FrameRecord(
                frame_no=frame_no,
                ts_ms=ts_ms,
                raw_path=frame_path,
                roi_path=roi_path,
            )
        )

    return records
