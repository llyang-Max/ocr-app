import json
from pathlib import Path

from app.adapters.hashing import sha256_file
from app.models import FrameRecord, ProcessParams, VideoMeta


def write_manifest(
    manifest_dir: Path,
    original_video: Path,
    original_sha256: str,
    meta: VideoMeta,
    params: ProcessParams,
    frame_records: list[FrameRecord],
) -> Path:
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "original_video": {
            "path": str(original_video.resolve()),
            "sha256": original_sha256,
        },
        "process_params": {
            "sample_fps": params.sample_fps,
            "start_time_sec": params.start_time_sec,
            "end_time_sec": params.end_time_sec,
            "image_format": params.image_format,
            "roi_top": params.roi_top,
            "roi_bottom": params.roi_bottom,
            "roi_left": params.roi_left,
            "roi_right": params.roi_right,
            "enable_duplicate_filter": params.enable_duplicate_filter,
            "enable_blur_mark": params.enable_blur_mark,
            "auto_delete_duplicate": params.auto_delete_duplicate,
            "phash_threshold": params.phash_threshold,
            "ssim_threshold": params.ssim_threshold,
        },
        "video_meta": {
            "width": meta.width,
            "height": meta.height,
            "duration_sec": meta.duration_sec,
            "fps": meta.fps,
            "codec": meta.codec,
            "format_name": meta.format_name,
        },
        "frame_summary": {
            "raw_count": len(frame_records),
            "kept_count": sum(1 for frame in frame_records if frame.is_kept),
            "duplicate_count": sum(1 for frame in frame_records if not frame.is_kept),
        },
        "frames": [
            {
                "frame_no": frame.frame_no,
                "ts_ms": frame.ts_ms,
                "raw_path": str(frame.raw_path.resolve()),
                "raw_sha256": sha256_file(frame.raw_path),
                "roi_path": str(frame.roi_path.resolve()) if frame.roi_path else None,
                "roi_sha256": sha256_file(frame.roi_path) if frame.roi_path else None,
                "dedup_path": (
                    str(frame.dedup_path.resolve()) if frame.dedup_path else None
                ),
                "dedup_sha256": (
                    sha256_file(frame.dedup_path) if frame.dedup_path else None
                ),
                "phash": frame.phash,
                "phash_distance": frame.phash_distance,
                "ssim_prev": frame.ssim_prev,
                "is_kept": frame.is_kept,
                "duplicate_of_frame_no": frame.duplicate_of_frame_no,
            }
            for frame in frame_records
        ],
    }

    out_path = manifest_dir / "manifest.json"
    out_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path
