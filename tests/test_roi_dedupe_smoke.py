import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models import ProcessParams
from app.services.dedupe import filter_frames
from app.services.roi import crop_frames


def _make_frame(path: Path, offset: int = 0) -> None:
    image = Image.new("RGB", (240, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 240, 30), fill="#dddddd")
    draw.rectangle((0, 350, 240, 400), fill="#f0f0f0")
    draw.text((20, 80 + offset), "hello", fill="black")
    draw.text((120, 150 + offset), "world", fill="black")
    image.save(path)


def test_roi_and_dedupe_smoke(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    roi_dir = tmp_path / "roi"
    dedup_dir = tmp_path / "dedup"
    raw_dir.mkdir()

    frame_1 = raw_dir / "frame_000001.png"
    frame_2 = raw_dir / "frame_000002.png"
    frame_3 = raw_dir / "frame_000003.png"

    _make_frame(frame_1, offset=0)
    _make_frame(frame_2, offset=0)
    _make_frame(frame_3, offset=24)

    params = ProcessParams(
        sample_fps=2.0,
        roi_top=30,
        roi_bottom=50,
        phash_threshold=4,
        ssim_threshold=0.995,
    )

    records = crop_frames([frame_1, frame_2, frame_3], roi_dir, params)
    kept = filter_frames(records, dedup_dir, params)

    assert len(records) == 3
    assert all(record.roi_path is not None for record in records)
    assert len(kept) == 2
    assert records[0].is_kept is True
    assert records[1].is_kept is False
    assert records[1].duplicate_of_frame_no == records[0].frame_no
    assert records[2].is_kept is True
