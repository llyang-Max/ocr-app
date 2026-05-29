from __future__ import annotations

from app.models import VideoMeta


def _parse_fps(value: str | None) -> float | None:
    if not value or "/" not in value:
        return None

    numerator, denominator = value.split("/", 1)
    try:
        return float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        return None


def video_meta_from_ffprobe(data: dict) -> VideoMeta:
    video_stream = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break

    fmt = data.get("format", {})
    return VideoMeta(
        width=video_stream.get("width") if video_stream else None,
        height=video_stream.get("height") if video_stream else None,
        duration_sec=float(fmt["duration"]) if fmt.get("duration") else None,
        fps=_parse_fps(video_stream.get("r_frame_rate")) if video_stream else None,
        codec=video_stream.get("codec_name") if video_stream else None,
        format_name=fmt.get("format_name"),
    )
