import argparse
import json
import sys

from app.models import ProcessParams
from app.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch process chat screen recordings into evidence assets."
    )
    parser.add_argument("input_video", help="Path to the source screen-recording video")
    parser.add_argument("--case-no", required=True, help="Case identifier")
    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="Frame extraction rate for the initial candidate set",
    )
    parser.add_argument("--roi-top", type=int, default=0, help="Crop pixels from top")
    parser.add_argument(
        "--roi-bottom", type=int, default=0, help="Crop pixels from bottom"
    )
    parser.add_argument("--roi-left", type=int, default=0, help="Crop pixels from left")
    parser.add_argument(
        "--roi-right", type=int, default=0, help="Crop pixels from right"
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=8,
        help="Max pHash Hamming distance to consider frames near-duplicate",
    )
    parser.add_argument(
        "--ssim-threshold",
        type=float,
        default=0.985,
        help="Minimum SSIM score to mark near-duplicate frames as duplicates",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be greater than 0")
    if args.phash_threshold < 0:
        parser.error("--phash-threshold must be greater than or equal to 0")
    if not 0 <= args.ssim_threshold <= 1:
        parser.error("--ssim-threshold must be between 0 and 1")
    for name in ("roi_top", "roi_bottom", "roi_left", "roi_right"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be greater than or equal to 0")

    try:
        result = run_pipeline(
            input_video=args.input_video,
            case_no=args.case_no,
            params=ProcessParams(
                sample_fps=args.fps,
                roi_top=args.roi_top,
                roi_bottom=args.roi_bottom,
                roi_left=args.roi_left,
                roi_right=args.roi_right,
                phash_threshold=args.phash_threshold,
                ssim_threshold=args.ssim_threshold,
            ),
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
