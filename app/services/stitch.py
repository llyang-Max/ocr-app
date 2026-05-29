from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def build_stitched_chat_image(
    frames: list[dict],
    image_path: Path,
    manifest_path: Path,
    min_overlap_px: int = 80,
    max_overlap_ratio: float = 0.7,
    min_score: float = 0.82,
    max_part_height: int = 16000,
    max_workers: int | None = None,
) -> dict:
    if not frames:
        raise ValueError("没有可拼接的截图")

    workers = _worker_count(max_workers)
    loaded = _load_frame_images(frames, workers)
    images = [item[0] for item in loaded]
    source_paths = [item[1] for item in loaded]
    target_width = images[0].width
    images = _resize_images(images, target_width, workers)
    pair_results = _pair_continuity_results(
        frames,
        images,
        min_overlap_px=min_overlap_px,
        max_overlap_ratio=max_overlap_ratio,
        min_score=min_score,
        max_workers=workers,
    )

    parts: list[dict] = []
    appended: list[Image.Image] = [images[0]]
    manifest_frames = [
        _manifest_entry(
            frames[0],
            append_y=0,
            image=images[0],
            overlap_px=0,
            score=1.0,
            status="base",
            source_path=source_paths[0],
        )
    ]
    current_part_frames = [manifest_frames[0]]
    current_y = images[0].height

    for index in range(1, len(images)):
        current = images[index]
        match = pair_results[index]["match"]
        continuity = pair_results[index]["continuity"]
        if continuity["connection_status"] in {"confirmed", "probable"}:
            overlap_px = match["overlap_px"]
            segment = current.crop((0, overlap_px, current.width, current.height))
            append_status = "stitched"
        else:
            overlap_px = 0
            segment = _with_separator(current, target_width)
            append_status = "break"

        if current_y > 0 and current_y + segment.height > max_part_height:
            parts.append(
                _save_part(image_path, len(parts) + 1, target_width, appended, current_part_frames)
            )
            appended = []
            current_part_frames = []
            current_y = 0
            overlap_px = 0
            segment = current
            append_status = "part_break"

        appended.append(segment)
        entry = _manifest_entry(
            frames[index],
            append_y=current_y,
            image=current,
            overlap_px=overlap_px,
            score=continuity["confidence"],
            status=continuity["connection_status"],
            appended_height=segment.height,
            source_path=source_paths[index],
            append_status=append_status,
            continuity=continuity,
        )
        manifest_frames.append(entry)
        current_part_frames.append(entry)
        current_y += segment.height

    if appended:
        parts.append(_save_part(image_path, len(parts) + 1, target_width, appended, current_part_frames))

    manifest = {
        "output_image": parts[0]["path"] if len(parts) == 1 else None,
        "output_images": [part["path"] for part in parts],
        "part_count": len(parts),
        "parts": parts,
        "frame_count": len(frames),
        "width": target_width,
        "height": sum(part["height"] for part in parts),
        "max_part_height": max_part_height,
        "parallel_workers": workers,
        "min_overlap_px": min_overlap_px,
        "max_overlap_ratio": max_overlap_ratio,
        "min_score": min_score,
        "continuity_summary": _continuity_summary(manifest_frames),
        "frames": manifest_frames,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def find_vertical_overlap(
    previous: Image.Image,
    current: Image.Image,
    min_overlap_px: int = 80,
    max_overlap_ratio: float = 0.7,
) -> dict:
    prev_gray, scale = _match_gray(previous)
    curr_gray, _ = _match_gray(current)
    max_overlap = min(
        prev_gray.shape[0],
        curr_gray.shape[0] - 1,
        max(1, int(min(previous.height, current.height) * max_overlap_ratio * scale)),
    )
    min_overlap = min(max_overlap, max(8, int(min_overlap_px * scale)))
    if max_overlap <= min_overlap:
        return {
            "overlap_px": 0,
            "score": 0.0,
            "image_score": 0.0,
            "layout_score": 0.0,
            "content_std": 0.0,
        }

    crop_left = int(prev_gray.shape[1] * 0.04)
    crop_right = prev_gray.shape[1] - crop_left
    prev_gray = prev_gray[:, crop_left:crop_right]
    curr_gray = curr_gray[:, crop_left:crop_right]
    prev_grad = _gradient(prev_gray)
    curr_grad = _gradient(curr_gray)

    best_overlap = 0
    best_score = 0.0
    best_image_score = 0.0
    best_layout_score = 0.0
    best_content_std = 0.0
    step = 4
    for overlap in range(min_overlap, max_overlap + 1, step):
        prev_patch = prev_gray[-overlap:, :]
        curr_patch = curr_gray[:overlap, :]
        intensity_score = 1.0 - float(np.mean(np.abs(prev_patch - curr_patch))) / 255.0

        prev_grad_patch = prev_grad[-overlap:, :]
        curr_grad_patch = curr_grad[:overlap, :]
        gradient_score = 1.0 - float(np.mean(np.abs(prev_grad_patch - curr_grad_patch))) / 255.0

        content_std = min(float(prev_patch.std()), float(curr_patch.std()))
        image_score = intensity_score
        layout_score = gradient_score
        score = 0.7 * image_score + 0.3 * layout_score
        if content_std < 8.0:
            score *= 0.6
        else:
            score *= 0.9 + 0.1 * min(1.0, content_std / 36.0)
        if score > best_score:
            best_score = score
            best_overlap = overlap
            best_image_score = image_score
            best_layout_score = layout_score
            best_content_std = content_std

    return {
        "overlap_px": int(round(best_overlap / scale)),
        "score": round(best_score, 4),
        "image_score": round(best_image_score, 4),
        "layout_score": round(best_layout_score, 4),
        "content_std": round(best_content_std, 2),
    }


def assess_continuity(
    previous_frame: dict,
    current_frame: dict,
    image_match: dict,
    min_score: float = 0.82,
) -> dict:
    text_match = text_continuity_score(previous_frame, current_frame)
    image_score = float(image_match.get("image_score") or 0.0)
    layout_score = float(image_match.get("layout_score") or 0.0)
    text_score = text_match["score"]

    if text_score is None:
        confidence = 0.65 * image_score + 0.35 * layout_score
        reason = "image_layout_only"
    else:
        confidence = 0.45 * image_score + 0.35 * text_score + 0.2 * layout_score
        reason = "image_text_layout"

    if (
        confidence >= 0.88
        and image_score >= 0.84
        and layout_score >= 0.78
        and (text_score is None or text_score >= 0.72)
    ):
        status = "confirmed"
    elif confidence >= min_score and image_score >= 0.80 and (text_score is None or text_score >= 0.55):
        status = "probable"
    elif confidence < 0.55 or (
        text_score is not None and text_score < 0.35 and image_score < 0.70
    ):
        status = "gap_suspected"
    else:
        status = "uncertain"

    return {
        "connection_status": status,
        "confidence": round(confidence, 4),
        "image_score": round(image_score, 4),
        "text_score": None if text_score is None else round(text_score, 4),
        "layout_score": round(layout_score, 4),
        "overlap_px": image_match.get("overlap_px", 0),
        "text_overlap_lines": text_match["overlap_lines"],
        "text_match": text_match["matched_text"],
        "reason": reason,
    }


def text_continuity_score(previous_frame: dict, current_frame: dict) -> dict:
    previous_lines = _frame_text_lines(previous_frame)
    current_lines = _frame_text_lines(current_frame)
    if not previous_lines or not current_lines:
        return {"score": None, "overlap_lines": 0, "matched_text": []}

    previous_tail = [_normalize_text(line["text"]) for line in previous_lines[-8:]]
    current_head = [_normalize_text(line["text"]) for line in current_lines[:8]]
    previous_tail = [line for line in previous_tail if line]
    current_head = [line for line in current_head if line]
    if not previous_tail or not current_head:
        return {"score": None, "overlap_lines": 0, "matched_text": []}

    best_score = 0.0
    best_count = 0
    best_text: list[str] = []
    max_count = min(len(previous_tail), len(current_head))
    for count in range(1, max_count + 1):
        left = previous_tail[-count:]
        right = current_head[:count]
        ratios = [_line_similarity(a, b) for a, b in zip(left, right)]
        score = sum(ratios) / len(ratios)
        score *= 0.88 + 0.12 * min(1.0, count / 3)
        if score > best_score:
            best_score = score
            best_count = count
            best_text = right

    return {
        "score": best_score,
        "overlap_lines": best_count,
        "matched_text": best_text[:3],
    }


def _worker_count(max_workers: int | None = None) -> int:
    if max_workers is not None:
        return max(1, max_workers)
    return max(1, min(8, os.cpu_count() or 4))


def _load_frame_images(frames: list[dict], max_workers: int) -> list[tuple[Image.Image, Path]]:
    if max_workers <= 1 or len(frames) <= 1:
        return [_load_frame_image(frame) for frame in frames]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_load_frame_image, frames))


def _resize_images(images: list[Image.Image], width: int, max_workers: int) -> list[Image.Image]:
    if max_workers <= 1 or len(images) <= 1:
        return [_resize_to_width(image, width) for image in images]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(lambda image: _resize_to_width(image, width), images))


def _pair_continuity_results(
    frames: list[dict],
    images: list[Image.Image],
    min_overlap_px: int,
    max_overlap_ratio: float,
    min_score: float,
    max_workers: int,
) -> list[dict | None]:
    results: list[dict | None] = [None] * len(images)
    if len(images) <= 1:
        return results

    pair_indexes = list(range(1, len(images)))
    if max_workers <= 1 or len(pair_indexes) <= 1:
        for index in pair_indexes:
            results[index] = _pair_continuity_result(
                index, frames, images, min_overlap_px, max_overlap_ratio, min_score
            )
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _pair_continuity_result,
                index,
                frames,
                images,
                min_overlap_px,
                max_overlap_ratio,
                min_score,
            )
            for index in pair_indexes
        ]
        for index, future in zip(pair_indexes, futures):
            results[index] = future.result()
    return results


def _pair_continuity_result(
    index: int,
    frames: list[dict],
    images: list[Image.Image],
    min_overlap_px: int,
    max_overlap_ratio: float,
    min_score: float,
) -> dict:
    match = find_vertical_overlap(
        images[index - 1],
        images[index],
        min_overlap_px=min_overlap_px,
        max_overlap_ratio=max_overlap_ratio,
    )
    continuity = assess_continuity(frames[index - 1], frames[index], match, min_score)
    return {"match": match, "continuity": continuity}


def _load_image(path: Path) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"截图不存在: {path}")
    return Image.open(path).convert("RGB")


def _load_frame_image(frame: dict) -> tuple[Image.Image, Path]:
    candidates = [
        frame.get("path"),
        frame.get("dedup_path"),
        frame.get("roi_path"),
        frame.get("raw_path"),
    ]
    checked: list[Path] = []
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        checked.append(path)
        if path.is_file():
            return _load_image(path), path
    checked_text = ", ".join(str(path) for path in checked) or str(frame.get("filename") or "")
    raise FileNotFoundError(f"截图不存在: {checked_text}")


def _resize_to_width(image: Image.Image, width: int) -> Image.Image:
    if image.width == width:
        return image
    height = max(1, round(image.height * width / image.width))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _match_gray(image: Image.Image, max_width: int = 420) -> tuple[np.ndarray, float]:
    scale = 1.0
    source = image
    if image.width > max_width:
        scale = max_width / image.width
        height = max(1, round(image.height * scale))
        source = image.resize((max_width, height), Image.Resampling.BILINEAR)
    gray = np.asarray(source.convert("L"), dtype=np.float32)
    return gray, scale


def _gradient(gray: np.ndarray) -> np.ndarray:
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return np.clip(magnitude, 0, 255)


def _with_separator(image: Image.Image, width: int) -> Image.Image:
    separator_height = 10
    segment = Image.new("RGB", (width, image.height + separator_height), "#f1f3f5")
    segment.paste(image, (0, separator_height))
    return segment


def _save_part(
    base_path: Path,
    part_no: int,
    width: int,
    segments: list[Image.Image],
    frame_entries: list[dict],
) -> dict:
    height = sum(segment.height for segment in segments)
    output = Image.new("RGB", (width, height), "white")
    y = 0
    for segment in segments:
        output.paste(segment, (0, y))
        y += segment.height

    part_path = _part_path(base_path, part_no)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    output.save(part_path)
    return {
        "part_no": part_no,
        "path": str(part_path),
        "width": output.width,
        "height": output.height,
        "frame_count": len(frame_entries),
        "first_image_id": frame_entries[0].get("image_id") if frame_entries else None,
        "last_image_id": frame_entries[-1].get("image_id") if frame_entries else None,
        "first_timestamp": frame_entries[0].get("timestamp") if frame_entries else None,
        "last_timestamp": frame_entries[-1].get("timestamp") if frame_entries else None,
    }


def _part_path(base_path: Path, part_no: int) -> Path:
    if part_no == 1:
        return base_path.with_name(f"{base_path.stem}_part_001{base_path.suffix}")
    return base_path.with_name(f"{base_path.stem}_part_{part_no:03d}{base_path.suffix}")


def _frame_text_lines(frame: dict) -> list[dict]:
    boxes = _parse_boxes(frame.get("boxes_json") or frame.get("ocr_boxes_json"))
    if boxes:
        lines = []
        for box in boxes:
            text = str(box.get("text") or "").strip()
            if not text:
                continue
            y = float(box.get("y") or 0.0)
            height = float(box.get("height") or 0.0)
            top = 1.0 - y - height
            lines.append({"text": text, "top": top})
        return sorted(lines, key=lambda item: item["top"])

    text = frame.get("ocr_text") or ""
    if not text:
        return []
    return [
        {"text": line.strip(), "top": index}
        for index, line in enumerate(text.splitlines())
        if line.strip()
    ]


def _parse_boxes(value) -> list[dict]:
    if not value:
        return []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    try:
        payload = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _normalize_text(value: str) -> str:
    value = value.casefold()
    value = re.sub(r"\s+", "", value)
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", value)


def _line_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if left in right or right in left:
        return min(len(left), len(right)) / max(len(left), len(right))
    return SequenceMatcher(None, left, right).ratio()


def _continuity_summary(entries: list[dict]) -> dict:
    counts = {"base": 0, "confirmed": 0, "probable": 0, "uncertain": 0, "gap_suspected": 0}
    for entry in entries:
        status = entry.get("status") or "uncertain"
        counts[status] = counts.get(status, 0) + 1
    return counts


def _manifest_entry(
    frame: dict,
    append_y: int,
    image: Image.Image,
    overlap_px: int,
    score: float,
    status: str,
    appended_height: int | None = None,
    source_path: Path | None = None,
    append_status: str | None = None,
    continuity: dict | None = None,
) -> dict:
    entry = {
        "image_id": frame.get("image_id"),
        "filename": frame.get("filename"),
        "source_path": str(source_path) if source_path is not None else frame.get("path"),
        "timestamp": frame.get("timestamp"),
        "append_y": append_y,
        "source_width": image.width,
        "source_height": image.height,
        "appended_height": appended_height if appended_height is not None else image.height,
        "overlap_px": overlap_px,
        "score": score,
        "status": status,
    }
    if append_status is not None:
        entry["append_status"] = append_status
    if continuity is not None:
        entry["continuity"] = continuity
        entry["confidence"] = continuity["confidence"]
        entry["image_score"] = continuity["image_score"]
        entry["text_score"] = continuity["text_score"]
        entry["layout_score"] = continuity["layout_score"]
        entry["text_overlap_lines"] = continuity["text_overlap_lines"]
    return entry
