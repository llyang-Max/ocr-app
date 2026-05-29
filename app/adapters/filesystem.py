from __future__ import annotations

import shutil
from pathlib import Path

from app.config import DIRS


def ensure_case_dirs(case_dir: Path) -> dict[str, Path]:
    case_dir.mkdir(parents=True, exist_ok=True)
    directories: dict[str, Path] = {}
    for key, name in DIRS.items():
        path = case_dir / name
        path.mkdir(parents=True, exist_ok=True)
        directories[key] = path
    return directories


def copy_to_original(src: str | Path, original_dir: Path) -> Path:
    src_path = Path(src)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {src_path}")

    original_dir.mkdir(parents=True, exist_ok=True)
    dst = original_dir / src_path.name
    if src_path.resolve() == dst.resolve():
        return dst
    shutil.copy2(src_path, dst)
    return dst
