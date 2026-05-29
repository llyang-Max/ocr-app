from __future__ import annotations

import sqlite3
from pathlib import Path

from app import config


SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT UNIQUE NOT NULL,
    case_name TEXT NOT NULL,
    case_type TEXT,
    client_name TEXT,
    opposite_party TEXT,
    lawyer TEXT,
    status TEXT NOT NULL DEFAULT 'draft',
    output_dir TEXT,
    remark TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS video_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT UNIQUE NOT NULL,
    case_id TEXT NOT NULL,
    evidence_no TEXT,
    evidence_name TEXT,
    original_filename TEXT NOT NULL,
    display_filename TEXT,
    source_path TEXT,
    stored_path TEXT,
    file_size INTEGER,
    duration TEXT,
    width INTEGER,
    height INTEGER,
    format TEXT,
    sha256 TEXT,
    status TEXT NOT NULL DEFAULT 'imported',
    remark TEXT,
    imported_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    FOREIGN KEY (case_id) REFERENCES cases(case_id)
);

CREATE TABLE IF NOT EXISTS frame_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT UNIQUE NOT NULL,
    case_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    fps REAL NOT NULL DEFAULT 1.0,
    start_time TEXT DEFAULT '00:00:00',
    end_time TEXT,
    image_format TEXT DEFAULT 'png',
    crop_top_percent REAL DEFAULT 0,
    crop_bottom_percent REAL DEFAULT 0,
    crop_left_percent REAL DEFAULT 0,
    crop_right_percent REAL DEFAULT 0,
    blur_filter TEXT DEFAULT 'off',
    duplicate_filter TEXT DEFAULT 'conservative',
    auto_delete_duplicate INTEGER DEFAULT 0,
    total_frames INTEGER DEFAULT 0,
    generated_images INTEGER DEFAULT 0,
    kept_images INTEGER DEFAULT 0,
    progress REAL DEFAULT 0,
    failed_reason TEXT,
    started_at TEXT,
    finished_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (case_id) REFERENCES cases(case_id),
    FOREIGN KEY (video_id) REFERENCES video_files(video_id)
);

CREATE TABLE IF NOT EXISTS image_frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id TEXT UNIQUE NOT NULL,
    case_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    raw_path TEXT,
    roi_path TEXT,
    dedup_path TEXT,
    timestamp TEXT,
    ts_ms INTEGER,
    sha256 TEXT,
    clarity_score REAL,
    similarity_prev REAL,
    phash TEXT,
    auto_status TEXT DEFAULT 'keep',
    manual_status TEXT DEFAULT 'unreviewed',
    is_important INTEGER DEFAULT 0,
    is_duplicate INTEGER DEFAULT 0,
    needs_review INTEGER DEFAULT 0,
    sort_order INTEGER,
    remark TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT,
    FOREIGN KEY (case_id) REFERENCES cases(case_id),
    FOREIGN KEY (video_id) REFERENCES video_files(video_id),
    FOREIGN KEY (task_id) REFERENCES frame_tasks(task_id)
);

CREATE TABLE IF NOT EXISTS image_ocr (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id TEXT UNIQUE NOT NULL,
    case_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    ocr_text TEXT DEFAULT '',
    confidence REAL,
    engine TEXT,
    boxes_json TEXT,
    source_sha256 TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    recognized_at TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES image_frames(image_id),
    FOREIGN KEY (case_id) REFERENCES cases(case_id),
    FOREIGN KEY (video_id) REFERENCES video_files(video_id),
    FOREIGN KEY (task_id) REFERENCES frame_tasks(task_id)
);

CREATE TABLE IF NOT EXISTS evidence_outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    output_id TEXT UNIQUE NOT NULL,
    case_id TEXT NOT NULL,
    video_id TEXT,
    output_type TEXT NOT NULL,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    file_size INTEGER,
    template_id TEXT,
    remark TEXT,
    generated_at TEXT NOT NULL,
    deleted_at TEXT,
    FOREIGN KEY (case_id) REFERENCES cases(case_id),
    FOREIGN KEY (video_id) REFERENCES video_files(video_id)
);

CREATE TABLE IF NOT EXISTS operation_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    log_id TEXT UNIQUE NOT NULL,
    case_id TEXT,
    video_id TEXT,
    task_id TEXT,
    operator TEXT,
    action TEXT NOT NULL,
    target_type TEXT,
    target_id TEXT,
    before_status TEXT,
    after_status TEXT,
    message TEXT,
    remark TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_at TEXT NOT NULL
);
"""

FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS image_ocr_fts USING fts5(
    image_id UNINDEXED,
    case_id UNINDEXED,
    task_id UNINDEXED,
    ocr_text
);
"""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        try:
            conn.executescript(FTS_SCHEMA)
        except sqlite3.OperationalError:
            # Older SQLite builds may omit FTS5. OCR search still works via LIKE.
            pass
