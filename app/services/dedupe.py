from __future__ import annotations

import shutil
from pathlib import Path

from app.models import FrameRecord, ProcessParams


def _read_gray(path: Path):
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image for dedupe: {path}")
    return image


def _compute_phash(gray_image) -> str:
    import cv2
    import numpy as np

    if hasattr(cv2, "img_hash") and hasattr(cv2.img_hash, "PHash_create"):
        hasher = cv2.img_hash.PHash_create()
        digest = hasher.compute(gray_image)
        return bytes(digest.flatten().tolist()).hex()

    resized = cv2.resize(gray_image, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low_freq = dct[:8, :8]
    median = np.median(low_freq[1:, :])
    bits = "".join("1" if value > median else "0" for value in low_freq.flatten())
    return f"{int(bits, 2):016x}"


def _hamming_distance(left: str, right: str) -> int:
    left_int = int(left, 16)
    right_int = int(right, 16)
    xor_value = left_int ^ right_int
    try:
        return xor_value.bit_count()
    except AttributeError:
        return bin(xor_value).count("1")


def _ssim_score(left_image, right_image) -> float:
    import cv2
    import numpy as np

    if left_image.shape != right_image.shape:
        right_image = cv2.resize(
            right_image,
            (left_image.shape[1], left_image.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    left = left_image.astype(np.float64)
    right = right_image.astype(np.float64)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu_left = cv2.GaussianBlur(left, (11, 11), 1.5)
    mu_right = cv2.GaussianBlur(right, (11, 11), 1.5)

    mu_left_sq = mu_left * mu_left
    mu_right_sq = mu_right * mu_right
    mu_left_right = mu_left * mu_right

    sigma_left_sq = cv2.GaussianBlur(left * left, (11, 11), 1.5) - mu_left_sq
    sigma_right_sq = cv2.GaussianBlur(right * right, (11, 11), 1.5) - mu_right_sq
    sigma_left_right = cv2.GaussianBlur(left * right, (11, 11), 1.5) - mu_left_right

    numerator = (2 * mu_left_right + c1) * (2 * sigma_left_right + c2)
    denominator = (mu_left_sq + mu_right_sq + c1) * (
        sigma_left_sq + sigma_right_sq + c2
    )

    ssim_map = numerator / denominator
    return float(ssim_map.mean())


def filter_frames(
    frame_records: list[FrameRecord],
    out_dir: Path,
    params: ProcessParams,
) -> list[FrameRecord]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.glob("frame_*.*"):
        existing.unlink()

    kept_frames: list[FrameRecord] = []
    previous_kept_frame: FrameRecord | None = None
    previous_kept_image = None

    for frame in frame_records:
        source_path = frame.roi_path or frame.raw_path
        current_image = _read_gray(source_path)
        current_hash = _compute_phash(current_image)

        frame.phash = current_hash
        frame.phash_distance = None
        frame.ssim_prev = None
        frame.is_kept = True
        frame.duplicate_of_frame_no = None
        frame.dedup_path = None

        if previous_kept_frame is None:
            frame.dedup_path = out_dir / source_path.name
            shutil.copy2(source_path, frame.dedup_path)
            kept_frames.append(frame)
            previous_kept_frame = frame
            previous_kept_image = current_image
            continue

        frame.phash_distance = _hamming_distance(previous_kept_frame.phash, current_hash)
        frame.ssim_prev = _ssim_score(previous_kept_image, current_image)

        if (
            frame.phash_distance <= params.phash_threshold
            and frame.ssim_prev >= params.ssim_threshold
        ):
            frame.is_kept = False
            frame.duplicate_of_frame_no = previous_kept_frame.frame_no
            continue

        frame.dedup_path = out_dir / source_path.name
        shutil.copy2(source_path, frame.dedup_path)
        kept_frames.append(frame)
        previous_kept_frame = frame
        previous_kept_image = current_image

    return kept_frames
