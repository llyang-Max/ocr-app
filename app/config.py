from __future__ import annotations

import json
import os
import sys
from pathlib import Path


APP_NAME = "WeChatEvidenceTool"


def _settings_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if os.name == "nt":
        return Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming")) / APP_NAME
    return Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / APP_NAME


SETTINGS_PATH = _settings_dir() / "settings.json"


def load_saved_workspace_dir() -> Path | None:
    try:
        payload = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = str(payload.get("workspace_dir") or "").strip()
    return Path(value).expanduser() if value else None


def save_workspace_dir(path: Path) -> None:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(
        json.dumps({"workspace_dir": str(path)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def workspace_is_configured() -> bool:
    return bool(os.environ.get("WECHAT_EVIDENCE_WORKSPACE") or load_saved_workspace_dir())


def _default_workspace_dir() -> Path:
    override = os.environ.get("WECHAT_EVIDENCE_WORKSPACE")
    if override:
        return Path(override).expanduser()
    saved = load_saved_workspace_dir()
    if saved is not None:
        return saved
    if getattr(sys, "frozen", False):
        return Path.home() / "Documents" / "WeChatEvidenceTool" / "workspace"
    return Path("workspace")


WORKSPACE_DIR = _default_workspace_dir()
DB_PATH = WORKSPACE_DIR / "app.db"


def set_workspace_dir(path: str | Path, persist: bool = True) -> Path:
    global WORKSPACE_DIR, DB_PATH

    workspace = Path(path).expanduser()
    workspace.mkdir(parents=True, exist_ok=True)
    WORKSPACE_DIR = workspace
    DB_PATH = WORKSPACE_DIR / "app.db"
    if persist:
        save_workspace_dir(WORKSPACE_DIR)
    return WORKSPACE_DIR

DIRS = {
    "original": "00_original",
    "metadata": "01_metadata",
    "frames_raw": "10_frames_raw",
    "frames_roi": "20_frames_roi",
    "frames_dedup": "30_frames_dedup",
    "reviewed": "40_reviewed",
    "evidence": "50_evidence",
    "logs": "logs",
}
