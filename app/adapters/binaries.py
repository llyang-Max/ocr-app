from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def binary_filename(name: str) -> str:
    if os.name == "nt" and not name.lower().endswith(".exe"):
        return f"{name}.exe"
    return name


def find_binary(name: str) -> str | None:
    filename = binary_filename(name)
    for root in _runtime_roots():
        for folder in (root / "bin", root):
            candidate = folder / filename
            if candidate.is_file():
                return str(candidate)
    return shutil.which(filename) or shutil.which(name)


def require_binary(name: str) -> str:
    binary = find_binary(name)
    if binary is None:
        raise FileNotFoundError(f"Required binary not found: {name}")
    return binary


def _runtime_roots() -> list[Path]:
    roots: list[Path] = []
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        roots.append(Path(bundle_root))
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    roots.append(Path.cwd())

    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        resolved = root.resolve()
        if resolved not in seen:
            unique.append(resolved)
            seen.add(resolved)
    return unique
