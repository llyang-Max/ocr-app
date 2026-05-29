from __future__ import annotations

import json
import shutil
from pathlib import Path

from app.adapters.ffmpeg import extract_frames, ffprobe_json
from app.adapters.filesystem import copy_to_original, ensure_case_dirs
from app.adapters.hashing import sha256_file
from app import config
from app.models import ProcessParams
from app.services.dedupe import filter_frames
from app.services.manifest import write_manifest
from app.services.probe import video_meta_from_ffprobe
from app.services.roi import crop_frames


def _emit_progress(progress_callback, stage: str, percent: int) -> None:
    if progress_callback is not None:
        progress_callback(stage, percent)


def run_pipeline(
    input_video: str,
    case_no: str,
    params: ProcessParams,
    progress_callback=None,
    case_id: str | None = None,
    video_id: str | None = None,
    task_id: str | None = None,
    evidence_name: str | None = None,
    case_dir: str | Path | None = None,
) -> dict:
    case_dir = Path(case_dir) if case_dir is not None else config.WORKSPACE_DIR / case_no
    dirs = ensure_case_dirs(case_dir)

    _emit_progress(progress_callback, "Backing up original video", 5)
    backup_video = copy_to_original(input_video, dirs["original"])
    original_sha256 = sha256_file(backup_video)

    _emit_progress(progress_callback, "Reading video metadata", 20)
    ffprobe_data = ffprobe_json(backup_video)
    ffprobe_path = dirs["metadata"] / "ffprobe.json"
    ffprobe_path.write_text(
        json.dumps(ffprobe_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    meta = video_meta_from_ffprobe(ffprobe_data)

    _emit_progress(progress_callback, "Extracting candidate frames", 45)
    raw_frame_paths = extract_frames(
        backup_video,
        dirs["frames_raw"],
        params.sample_fps,
        params.start_time_sec,
        params.end_time_sec,
        params.image_format,
    )

    _emit_progress(progress_callback, "Cropping chat region", 70)
    roi_frames = crop_frames(raw_frame_paths, dirs["frames_roi"], params)

    _emit_progress(progress_callback, "Removing near-duplicate frames", 90)
    if params.enable_duplicate_filter:
        kept_frames = filter_frames(roi_frames, dirs["frames_dedup"], params)
    else:
        dirs["frames_dedup"].mkdir(parents=True, exist_ok=True)
        for existing in dirs["frames_dedup"].glob("frame_*.*"):
            existing.unlink()
        kept_frames = []
        for frame in roi_frames:
            source_path = frame.roi_path or frame.raw_path
            frame.is_kept = True
            frame.dedup_path = dirs["frames_dedup"] / source_path.name
            shutil.copy2(source_path, frame.dedup_path)
            kept_frames.append(frame)
    duplicate_count = len(roi_frames) - len(kept_frames)

    manifest_path = write_manifest(
        dirs["metadata"],
        backup_video,
        original_sha256,
        meta,
        params,
        roi_frames,
    )

    _emit_progress(progress_callback, "Finished", 100)

    return {
        "case_dir": str(case_dir.resolve()),
        "case_id": case_id or case_no,
        "video_id": video_id,
        "task_id": task_id,
        "evidence_name": evidence_name,
        "backup_video": str(backup_video.resolve()),
        "original_sha256": original_sha256,
        "video_meta": {
            "width": meta.width,
            "height": meta.height,
            "duration_sec": meta.duration_sec,
            "fps": meta.fps,
            "codec": meta.codec,
            "format_name": meta.format_name,
        },
        "raw_frame_count": len(raw_frame_paths),
        "roi_frame_count": len(roi_frames),
        "kept_frame_count": len(kept_frames),
        "duplicate_frame_count": duplicate_count,
        "frames_raw_dir": str(dirs["frames_raw"].resolve()),
        "frames_roi_dir": str(dirs["frames_roi"].resolve()),
        "frames_dedup_dir": str(dirs["frames_dedup"].resolve()),
        "ffprobe": str(ffprobe_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "review_seed_count": len(kept_frames) if params.auto_delete_duplicate else len(roi_frames),
        "auto_delete_duplicate": params.auto_delete_duplicate,
        "frame_records": [
            {
                "frame_no": frame.frame_no,
                "ts_ms": frame.ts_ms,
                "raw_path": str(frame.raw_path.resolve()),
                "roi_path": str(frame.roi_path.resolve()) if frame.roi_path else None,
                "dedup_path": (
                    str(frame.dedup_path.resolve()) if frame.dedup_path else None
                ),
                "phash": frame.phash,
                "phash_distance": frame.phash_distance,
                "ssim_prev": frame.ssim_prev,
                "is_kept": frame.is_kept,
                "duplicate_of_frame_no": frame.duplicate_of_frame_no,
            }
            for frame in roi_frames
        ],
    }
