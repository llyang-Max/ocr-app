from __future__ import annotations

import json
import sqlite3
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from app.adapters.ffmpeg import ffprobe_json
from app.adapters.filesystem import ensure_case_dirs
from app.adapters.hashing import sha256_file
from app import config
from app.db import connect, init_db
from app.models import ProcessParams
from app.pipeline import run_pipeline
from app.services.probe import video_meta_from_ffprobe
from app.services.ocr import OcrEngineUnavailable, available_engine_name, create_ocr_engine
from app.services.stitch import build_stitched_chat_image


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def new_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def row_to_dict(row) -> dict | None:
    return dict(row) if row is not None else None


def seconds_to_time(value: float | None) -> str | None:
    if value is None:
        return None
    total_ms = int(round(value * 1000))
    ms = total_ms % 1000
    total_seconds = total_ms // 1000
    seconds = total_seconds % 60
    minutes = (total_seconds // 60) % 60
    hours = total_seconds // 3600
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"


class LogService:
    def write(
        self,
        action: str,
        message: str,
        case_id: str | None = None,
        video_id: str | None = None,
        task_id: str | None = None,
        target_type: str | None = None,
        target_id: str | None = None,
        before_status: str | None = None,
        after_status: str | None = None,
        remark: str | None = None,
        operator: str | None = None,
    ) -> None:
        init_db()
        with connect() as conn:
            conn.execute(
                """
                INSERT INTO operation_logs (
                    log_id, case_id, video_id, task_id, operator, action,
                    target_type, target_id, before_status, after_status,
                    message, remark, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id("log"),
                    case_id,
                    video_id,
                    task_id,
                    operator,
                    action,
                    target_type,
                    target_id,
                    before_status,
                    after_status,
                    message,
                    remark,
                    now_text(),
                ),
            )


class CaseService:
    def __init__(self) -> None:
        init_db()
        self.logs = LogService()

    def create_case(
        self,
        case_name: str,
        case_type: str = "",
        client_name: str = "",
        opposite_party: str = "",
        lawyer: str = "",
        output_dir: str = "",
        remark: str = "",
    ) -> dict:
        case_id = new_id("case")
        case_dir = Path(output_dir) if output_dir else config.WORKSPACE_DIR / case_id
        ensure_case_dirs(case_dir)
        created_at = now_text()
        with connect() as conn:
            conn.execute(
                """
                INSERT INTO cases (
                    case_id, case_name, case_type, client_name, opposite_party,
                    lawyer, status, output_dir, remark, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    case_name,
                    case_type,
                    client_name,
                    opposite_party,
                    lawyer,
                    "draft",
                    str(case_dir),
                    remark,
                    created_at,
                    created_at,
                ),
            )
        self.logs.write("create_case", f"创建案件: {case_name}", case_id=case_id)
        return self.get_case(case_id)

    def get_case(self, case_id: str) -> dict:
        with connect() as conn:
            row = conn.execute(
                "SELECT * FROM cases WHERE case_id = ?", (case_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Case not found: {case_id}")
        return dict(row)

    def update_case(
        self,
        case_id: str,
        case_name: str,
        case_type: str = "",
        client_name: str = "",
        opposite_party: str = "",
        lawyer: str = "",
        output_dir: str = "",
        remark: str = "",
    ) -> dict:
        if not case_name.strip():
            raise ValueError("案件名称必填")
        before = self.get_case(case_id)
        updated_at = now_text()
        with connect() as conn:
            conn.execute(
                """
                UPDATE cases
                SET case_name = ?, case_type = ?, client_name = ?,
                    opposite_party = ?, lawyer = ?, output_dir = ?,
                    remark = ?, updated_at = ?
                WHERE case_id = ? AND deleted_at IS NULL
                """,
                (
                    case_name,
                    case_type,
                    client_name,
                    opposite_party,
                    lawyer,
                    output_dir or before.get("output_dir") or "",
                    remark,
                    updated_at,
                    case_id,
                ),
            )
        self.logs.write("update_case", f"编辑案件: {case_name}", case_id=case_id)
        return self.get_case(case_id)

    def list_cases(self, keyword: str = "") -> list[dict]:
        pattern = f"%{keyword.strip()}%"
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.*,
                    COUNT(DISTINCT v.video_id) AS video_count,
                    COUNT(DISTINCT i.image_id) AS image_count,
                    COUNT(DISTINCT o.output_id) AS output_count
                FROM cases c
                LEFT JOIN video_files v ON v.case_id = c.case_id AND v.deleted_at IS NULL
                LEFT JOIN image_frames i ON i.case_id = c.case_id AND i.deleted_at IS NULL
                LEFT JOIN evidence_outputs o ON o.case_id = c.case_id AND o.deleted_at IS NULL
                WHERE c.deleted_at IS NULL
                  AND (? = '' OR c.case_name LIKE ? OR c.client_name LIKE ? OR c.opposite_party LIKE ? OR c.remark LIKE ?)
                GROUP BY c.case_id
                ORDER BY c.updated_at DESC
                """,
                (keyword.strip(), pattern, pattern, pattern, pattern),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_status(self, case_id: str, status: str) -> None:
        with connect() as conn:
            conn.execute(
                "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                (status, now_text(), case_id),
            )

    def delete_case(self, case_id: str) -> None:
        case = self.get_case(case_id)
        deleted_at = now_text()
        with connect() as conn:
            conn.execute(
                """
                UPDATE cases
                SET status = ?, deleted_at = ?, updated_at = ?
                WHERE case_id = ?
                """,
                ("deleted", deleted_at, deleted_at, case_id),
            )
            for table in ("video_files", "image_frames", "evidence_outputs"):
                conn.execute(
                    f"UPDATE {table} SET deleted_at = ? WHERE case_id = ? AND deleted_at IS NULL",
                    (deleted_at, case_id),
                )
        self.logs.write("delete_case", f"删除案件: {case['case_name']}", case_id=case_id)


class VideoService:
    def __init__(self) -> None:
        init_db()
        self.cases = CaseService()
        self.logs = LogService()

    def import_video(
        self,
        case_id: str,
        source_path: str,
        evidence_name: str,
        evidence_no: str = "证据一",
        remark: str = "",
    ) -> dict:
        case = self.cases.get_case(case_id)
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"视频文件不存在: {source_path}")

        dirs = ensure_case_dirs(Path(case["output_dir"]))
        stored_path = dirs["original"] / src.name
        if src.resolve() != stored_path.resolve():
            shutil.copy2(src, stored_path)

        original_sha256 = sha256_file(stored_path)
        ffprobe_data = ffprobe_json(stored_path)
        meta = video_meta_from_ffprobe(ffprobe_data)
        video_id = new_id("video")
        imported_at = now_text()

        with connect() as conn:
            conn.execute(
                """
                INSERT INTO video_files (
                    video_id, case_id, evidence_no, evidence_name,
                    original_filename, display_filename, source_path, stored_path,
                    file_size, duration, width, height, format, sha256, status,
                    remark, imported_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    case_id,
                    evidence_no,
                    evidence_name,
                    src.name,
                    evidence_name,
                    str(src),
                    str(stored_path),
                    stored_path.stat().st_size,
                    seconds_to_time(meta.duration_sec),
                    meta.width,
                    meta.height,
                    meta.format_name,
                    original_sha256,
                    "imported",
                    remark,
                    imported_at,
                    imported_at,
                ),
            )
            conn.execute(
                "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                ("pending_process", now_text(), case_id),
            )

        (dirs["metadata"] / f"{video_id}_ffprobe.json").write_text(
            json.dumps(ffprobe_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.logs.write(
            "import_video",
            f"导入录屏: {src.name}",
            case_id=case_id,
            video_id=video_id,
        )
        return self.get_video(video_id)

    def get_video(self, video_id: str) -> dict:
        with connect() as conn:
            row = conn.execute(
                "SELECT * FROM video_files WHERE video_id = ?", (video_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Video not found: {video_id}")
        return dict(row)

    def list_videos(self, case_id: str) -> list[dict]:
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM video_files
                WHERE case_id = ? AND deleted_at IS NULL
                ORDER BY imported_at DESC
                """,
                (case_id,),
            ).fetchall()
        return [dict(row) for row in rows]


class TaskService:
    def __init__(self) -> None:
        init_db()
        self.cases = CaseService()
        self.videos = VideoService()
        self.logs = LogService()

    def create_task(self, case_id: str, video_id: str, params: ProcessParams) -> dict:
        task_id = new_id("task")
        created_at = now_text()
        with connect() as conn:
            conn.execute(
                """
                INSERT INTO frame_tasks (
                    task_id, case_id, video_id, status, fps, start_time, end_time,
                    image_format, crop_top_percent, crop_bottom_percent,
                    crop_left_percent, crop_right_percent, blur_filter,
                    duplicate_filter, auto_delete_duplicate, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    case_id,
                    video_id,
                    "pending",
                    params.sample_fps,
                    seconds_to_time(params.start_time_sec or 0),
                    seconds_to_time(params.end_time_sec),
                    params.image_format,
                    params.roi_top,
                    params.roi_bottom,
                    params.roi_left,
                    params.roi_right,
                    "conservative" if params.enable_blur_mark else "off",
                    "conservative" if params.enable_duplicate_filter else "off",
                    int(params.auto_delete_duplicate),
                    created_at,
                    created_at,
                ),
            )
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> dict:
        with connect() as conn:
            row = conn.execute(
                "SELECT * FROM frame_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Task not found: {task_id}")
        return dict(row)

    def latest_task(self, video_id: str) -> dict | None:
        with connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM frame_tasks
                WHERE video_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (video_id,),
            ).fetchone()
        return row_to_dict(row)

    def run_task(self, task_id: str, progress_callback=None) -> dict:
        task = self.get_task(task_id)
        case = self.cases.get_case(task["case_id"])
        video = self.videos.get_video(task["video_id"])

        params = ProcessParams(
            sample_fps=task["fps"],
            start_time_sec=self._parse_time_sec(task["start_time"]),
            end_time_sec=self._parse_time_sec(task["end_time"]),
            image_format=task["image_format"],
            roi_top=int(task["crop_top_percent"] or 0),
            roi_bottom=int(task["crop_bottom_percent"] or 0),
            roi_left=int(task["crop_left_percent"] or 0),
            roi_right=int(task["crop_right_percent"] or 0),
            enable_duplicate_filter=task["duplicate_filter"] != "off",
            enable_blur_mark=task["blur_filter"] != "off",
            auto_delete_duplicate=bool(task["auto_delete_duplicate"]),
        )

        started_at = now_text()
        with connect() as conn:
            conn.execute(
                "UPDATE frame_tasks SET status = ?, progress = ?, started_at = ?, updated_at = ? WHERE task_id = ?",
                ("running", 0, started_at, started_at, task_id),
            )
            conn.execute(
                "UPDATE video_files SET status = ?, updated_at = ? WHERE video_id = ?",
                ("processing", started_at, video["video_id"]),
            )
            conn.execute(
                "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                ("processing", started_at, case["case_id"]),
            )

        def progress(stage: str, percent: int) -> None:
            with connect() as conn:
                conn.execute(
                    "UPDATE frame_tasks SET progress = ?, updated_at = ? WHERE task_id = ?",
                    (percent, now_text(), task_id),
                )
            if progress_callback is not None:
                progress_callback(stage, percent)

        try:
            result = run_pipeline(
                input_video=video["stored_path"],
                case_no=case["case_id"],
                params=params,
                progress_callback=progress,
                case_id=case["case_id"],
                video_id=video["video_id"],
                task_id=task_id,
                evidence_name=video["evidence_name"],
                case_dir=Path(case["output_dir"]),
            )
            self._replace_image_records(case["case_id"], video["video_id"], task_id, result)
        except Exception as exc:
            failed_at = now_text()
            with connect() as conn:
                conn.execute(
                    "UPDATE frame_tasks SET status = ?, failed_reason = ?, updated_at = ? WHERE task_id = ?",
                    ("failed", str(exc), failed_at, task_id),
                )
                conn.execute(
                    "UPDATE video_files SET status = ?, updated_at = ? WHERE video_id = ?",
                    ("process_failed", failed_at, video["video_id"]),
                )
                conn.execute(
                    "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                    ("error", failed_at, case["case_id"]),
                )
            self.logs.write("task_failed", str(exc), case["case_id"], video["video_id"], task_id)
            raise

        finished_at = now_text()
        with connect() as conn:
            conn.execute(
                """
                UPDATE frame_tasks
                SET status = ?, progress = ?, total_frames = ?, generated_images = ?,
                    kept_images = ?, finished_at = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (
                    "success",
                    100,
                    result["raw_frame_count"],
                    result["roi_frame_count"],
                    result["kept_frame_count"] if params.auto_delete_duplicate else result["roi_frame_count"],
                    finished_at,
                    finished_at,
                    task_id,
                ),
            )
            conn.execute(
                "UPDATE video_files SET status = ?, updated_at = ? WHERE video_id = ?",
                ("review_pending", finished_at, video["video_id"]),
            )
            conn.execute(
                "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                ("pending_review", finished_at, case["case_id"]),
            )
        self.logs.write("task_success", "抽帧处理完成", case["case_id"], video["video_id"], task_id)
        return result

    def _replace_image_records(
        self, case_id: str, video_id: str, task_id: str, result: dict
    ) -> None:
        created_at = now_text()
        with connect() as conn:
            conn.execute("DELETE FROM image_frames WHERE task_id = ?", (task_id,))
            for index, frame in enumerate(result["frame_records"], start=1):
                image_id = f"img_{task_id}_{index:06d}"
                dedup_path = frame.get("dedup_path")
                path = dedup_path or frame.get("roi_path") or frame.get("raw_path")
                is_auto_duplicate = not frame.get("is_kept")
                is_near_similar = (
                    frame.get("ssim_prev") is not None
                    and frame.get("ssim_prev") >= 0.94
                    and frame.get("phash_distance") is not None
                    and frame.get("phash_distance") <= 12
                )
                manual_status = (
                    "excluded"
                    if is_auto_duplicate and result.get("auto_delete_duplicate")
                    else "kept"
                )
                conn.execute(
                    """
                    INSERT INTO image_frames (
                        image_id, case_id, video_id, task_id, filename, path,
                        raw_path, roi_path, dedup_path, timestamp, ts_ms, sha256,
                        similarity_prev, phash, auto_status, manual_status,
                        is_duplicate, needs_review, sort_order, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        image_id,
                        case_id,
                        video_id,
                        task_id,
                        Path(path).name,
                        path,
                        frame.get("raw_path"),
                        frame.get("roi_path"),
                        dedup_path,
                        seconds_to_time((frame.get("ts_ms") or 0) / 1000),
                        frame.get("ts_ms"),
                        sha256_file(path) if path else None,
                        frame.get("ssim_prev"),
                        frame.get("phash"),
                        "duplicate" if is_auto_duplicate else ("similar" if is_near_similar else "keep"),
                        manual_status,
                        int(is_auto_duplicate or is_near_similar),
                        int(is_auto_duplicate or is_near_similar),
                        index,
                        created_at,
                        created_at,
                    ),
                )

    @staticmethod
    def _parse_time_sec(value: str | None) -> float | None:
        if not value:
            return None
        try:
            head, ms = value.split(".", 1) if "." in value else (value, "0")
            hours, minutes, seconds = [int(part) for part in head.split(":")]
            return hours * 3600 + minutes * 60 + seconds + int(ms[:3]) / 1000
        except ValueError:
            return None


class ReviewService:
    def __init__(self) -> None:
        init_db()
        self.logs = LogService()
        self.cases = CaseService()
        self.videos = VideoService()

    def list_frames(self, task_id: str) -> list[dict]:
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM image_frames
                WHERE task_id = ? AND deleted_at IS NULL
                ORDER BY sort_order
                """,
                (task_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_frame(
        self,
        image_id: str,
        manual_status: str | None = None,
        is_important: bool | None = None,
        is_duplicate: bool | None = None,
        needs_review: bool | None = None,
        remark: str | None = None,
    ) -> None:
        with connect() as conn:
            before = conn.execute(
                "SELECT * FROM image_frames WHERE image_id = ?", (image_id,)
            ).fetchone()
            if before is None:
                raise ValueError(f"Frame not found: {image_id}")
            fields = []
            values = []
            for key, value in (
                ("manual_status", manual_status),
                ("is_important", None if is_important is None else int(is_important)),
                ("is_duplicate", None if is_duplicate is None else int(is_duplicate)),
                ("needs_review", None if needs_review is None else int(needs_review)),
                ("remark", remark),
            ):
                if value is not None:
                    fields.append(f"{key} = ?")
                    values.append(value)
            if not fields:
                return
            fields.append("updated_at = ?")
            values.append(now_text())
            values.append(image_id)
            conn.execute(
                f"UPDATE image_frames SET {', '.join(fields)} WHERE image_id = ?",
                values,
            )
        self.logs.write(
            "review_frame",
            "更新截图校对状态",
            before["case_id"],
            before["video_id"],
            before["task_id"],
            target_type="image",
            target_id=image_id,
            before_status=before["manual_status"],
            after_status=manual_status or before["manual_status"],
            remark=remark,
        )

    def exclude_high_duplicates(self, task_id: str, threshold: float = 0.985) -> int:
        updated_at = now_text()
        with connect() as conn:
            sample = conn.execute(
                "SELECT case_id, video_id FROM image_frames WHERE task_id = ? LIMIT 1",
                (task_id,),
            ).fetchone()
            rows = conn.execute(
                """
                SELECT image_id FROM image_frames
                WHERE task_id = ?
                  AND deleted_at IS NULL
                  AND manual_status != 'excluded'
                  AND (
                    auto_status = 'duplicate'
                    OR (is_duplicate = 1 AND similarity_prev IS NOT NULL AND similarity_prev >= ?)
                  )
                """,
                (task_id, threshold),
            ).fetchall()
            image_ids = [row["image_id"] for row in rows]
            for image_id in image_ids:
                conn.execute(
                    """
                    UPDATE image_frames
                    SET manual_status = ?, needs_review = ?, updated_at = ?
                    WHERE image_id = ?
                    """,
                    ("excluded", 1, updated_at, image_id),
                )

        if sample is not None:
            self.logs.write(
                "exclude_high_duplicates",
                f"一键排除高重复截图 {len(image_ids)} 张",
                sample["case_id"],
                sample["video_id"],
                task_id,
            )
        return len(image_ids)

    def confirm_review(self, task_id: str) -> dict:
        frames = self.list_frames(task_id)
        if not frames:
            raise ValueError("没有可确认的截图")
        case = self.cases.get_case(frames[0]["case_id"])
        reviewed_dir = Path(case["output_dir"]) / "40_reviewed"
        kept_dir = reviewed_dir / "kept"
        excluded_dir = reviewed_dir / "excluded"
        kept_dir.mkdir(parents=True, exist_ok=True)
        excluded_dir.mkdir(parents=True, exist_ok=True)
        for directory in (kept_dir, excluded_dir):
            for existing in directory.glob("frame_*.*"):
                existing.unlink()

        kept_count = 0
        excluded_count = 0
        with connect() as conn:
            for frame in frames:
                src = Path(frame["path"])
                if not src.is_file():
                    continue
                if frame["manual_status"] == "excluded":
                    dst = excluded_dir / src.name
                    excluded_count += 1
                else:
                    dst = kept_dir / src.name
                    kept_count += 1
                shutil.copy2(src, dst)
                conn.execute(
                    "UPDATE image_frames SET path = ?, updated_at = ? WHERE image_id = ?",
                    (str(dst), now_text(), frame["image_id"]),
                )
            conn.execute(
                "UPDATE frame_tasks SET status = ?, updated_at = ? WHERE task_id = ?",
                ("reviewed", now_text(), task_id),
            )
            conn.execute(
                "UPDATE video_files SET status = ?, updated_at = ? WHERE video_id = ?",
                ("reviewed", now_text(), frames[0]["video_id"]),
            )
            conn.execute(
                "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                ("reviewed", now_text(), frames[0]["case_id"]),
            )
        self.logs.write("confirm_review", "确认校对结果", frames[0]["case_id"], frames[0]["video_id"], task_id)
        return {"kept_count": kept_count, "excluded_count": excluded_count}


class OcrService:
    def __init__(self) -> None:
        init_db()
        self.logs = LogService()

    def engine_status(self) -> dict:
        engine = available_engine_name()
        if engine:
            return {
                "available": True,
                "engine": engine,
                "message": f"当前可用 OCR 引擎：{engine}",
            }
        return {
            "available": False,
            "engine": None,
            "message": "未检测到可用 OCR 引擎。macOS 可使用系统 Vision OCR；也可安装 Tesseract。",
        }

    def recognize_task(
        self,
        task_id: str,
        force: bool = False,
        include_excluded: bool = True,
        progress_callback=None,
    ) -> dict:
        frames = self._frames_for_ocr(task_id, include_excluded)
        pending: list[dict] = []
        skipped = 0
        failed = 0

        for frame in frames:
            path = Path(frame["path"])
            if not path.is_file():
                self._save_result(
                    frame,
                    {
                        "status": "failed",
                        "text": "",
                        "confidence": 0.0,
                        "boxes": [],
                        "error": "Image file not found.",
                    },
                    engine="none",
                    source_sha256=frame.get("sha256"),
                )
                failed += 1
                continue
            if (
                not force
                and frame.get("ocr_status") == "ok"
                and frame.get("ocr_source_sha256") == frame.get("sha256")
            ):
                skipped += 1
                continue
            pending.append(frame)

        if not pending:
            return {
                "engine": available_engine_name(),
                "processed": 0,
                "skipped": skipped,
                "failed": failed,
                "total": len(frames),
            }

        try:
            engine = create_ocr_engine()
        except OcrEngineUnavailable:
            raise

        if progress_callback is not None:
            progress_callback("准备 OCR 文字识别", 0)

        image_paths = [Path(frame["path"]) for frame in pending]
        raw_results = engine.recognize_batch(image_paths)
        results_by_path = {item.get("path"): item for item in raw_results}
        processed = 0
        for index, frame in enumerate(pending, start=1):
            result = results_by_path.get(str(Path(frame["path"])))
            if result is None:
                result = {
                    "status": "failed",
                    "text": "",
                    "confidence": 0.0,
                    "boxes": [],
                    "error": "OCR engine returned no result for this image.",
                }
            if result.get("status") != "ok":
                failed += 1
            self._save_result(
                frame,
                result,
                engine=engine.name,
                source_sha256=frame.get("sha256"),
            )
            processed += 1
            if progress_callback is not None:
                percent = int(index * 100 / len(pending))
                progress_callback("OCR 文字识别中", percent)

        sample = frames[0] if frames else None
        if sample is not None:
            self.logs.write(
                "ocr_recognize",
                f"OCR 识别截图 {processed} 张",
                sample["case_id"],
                sample["video_id"],
                task_id,
            )
        return {
            "engine": engine.name,
            "processed": processed,
            "skipped": skipped,
            "failed": failed,
            "total": len(frames),
        }

    def search_task(self, task_id: str, keyword: str) -> list[dict]:
        keyword = keyword.strip()
        if not keyword:
            return []
        pattern = f"%{self._escape_like(keyword)}%"
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    f.*,
                    o.ocr_text,
                    o.confidence AS ocr_confidence,
                    o.engine AS ocr_engine,
                    o.status AS ocr_status,
                    o.error AS ocr_error
                FROM image_frames f
                JOIN image_ocr o ON o.image_id = f.image_id
                WHERE f.task_id = ?
                  AND f.deleted_at IS NULL
                  AND o.status = 'ok'
                  AND o.ocr_text LIKE ? ESCAPE '\\'
                ORDER BY f.sort_order
                """,
                (task_id, pattern),
            ).fetchall()
        results = [dict(row) for row in rows]
        for result in results:
            result["ocr_snippet"] = self._snippet(result.get("ocr_text") or "", keyword)
        return results

    def get_frame_ocr(self, image_id: str) -> dict | None:
        with connect() as conn:
            row = conn.execute(
                "SELECT * FROM image_ocr WHERE image_id = ?", (image_id,)
            ).fetchone()
        return row_to_dict(row)

    def _frames_for_ocr(self, task_id: str, include_excluded: bool) -> list[dict]:
        sql = """
            SELECT
                f.*,
                o.status AS ocr_status,
                o.source_sha256 AS ocr_source_sha256
            FROM image_frames f
            LEFT JOIN image_ocr o ON o.image_id = f.image_id
            WHERE f.task_id = ?
              AND f.deleted_at IS NULL
        """
        params: list[str] = [task_id]
        if not include_excluded:
            sql += " AND f.manual_status != 'excluded'"
        sql += " ORDER BY f.sort_order"
        with connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def _save_result(
        self,
        frame: dict,
        result: dict,
        engine: str,
        source_sha256: str | None,
    ) -> None:
        status = result.get("status") or "ok"
        text = result.get("text") or ""
        confidence = result.get("confidence")
        boxes_json = json.dumps(result.get("boxes") or [], ensure_ascii=False)
        error = result.get("error") or None
        updated_at = now_text()
        with connect() as conn:
            conn.execute(
                """
                INSERT INTO image_ocr (
                    image_id, case_id, video_id, task_id, ocr_text, confidence,
                    engine, boxes_json, source_sha256, status, error,
                    recognized_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(image_id) DO UPDATE SET
                    ocr_text = excluded.ocr_text,
                    confidence = excluded.confidence,
                    engine = excluded.engine,
                    boxes_json = excluded.boxes_json,
                    source_sha256 = excluded.source_sha256,
                    status = excluded.status,
                    error = excluded.error,
                    recognized_at = excluded.recognized_at,
                    updated_at = excluded.updated_at
                """,
                (
                    frame["image_id"],
                    frame["case_id"],
                    frame["video_id"],
                    frame["task_id"],
                    text,
                    confidence,
                    engine,
                    boxes_json,
                    source_sha256,
                    status,
                    error,
                    updated_at,
                    updated_at,
                ),
            )
            self._replace_fts(conn, frame, text, status)

    def _replace_fts(self, conn, frame: dict, text: str, status: str) -> None:
        try:
            conn.execute("DELETE FROM image_ocr_fts WHERE image_id = ?", (frame["image_id"],))
            if status == "ok" and text:
                conn.execute(
                    """
                    INSERT INTO image_ocr_fts (image_id, case_id, task_id, ocr_text)
                    VALUES (?, ?, ?, ?)
                    """,
                    (frame["image_id"], frame["case_id"], frame["task_id"], text),
                )
        except sqlite3.OperationalError:
            pass

    @staticmethod
    def _escape_like(value: str) -> str:
        return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    @staticmethod
    def _snippet(text: str, keyword: str, radius: int = 36) -> str:
        flat_text = " ".join(text.split())
        index = flat_text.casefold().find(keyword.casefold())
        if index < 0:
            return flat_text[: radius * 2]
        start = max(0, index - radius)
        end = min(len(flat_text), index + len(keyword) + radius)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(flat_text) else ""
        return f"{prefix}{flat_text[start:end]}{suffix}"


class EvidenceService:
    def __init__(self) -> None:
        init_db()
        self.cases = CaseService()
        self.videos = VideoService()
        self.tasks = TaskService()
        self.reviews = ReviewService()
        self.logs = LogService()

    def generate(
        self,
        case_id: str,
        video_id: str,
        task_id: str,
        make_pdf: bool = True,
        make_hash: bool = True,
        make_statement: bool = True,
        make_stitched: bool = False,
    ) -> list[dict]:
        import fitz

        case = self.cases.get_case(case_id)
        video = self.videos.get_video(video_id)
        frames = [
            frame
            for frame in self.reviews.list_frames(task_id)
            if frame["manual_status"] != "excluded"
        ]
        if not frames:
            raise ValueError("没有保留截图，无法生成证据附件")

        out_dir = Path(case["output_dir"]) / "50_evidence"
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs: list[dict] = []

        if make_pdf:
            pdf_path = out_dir / "evidence_attachment.pdf"
            self._build_evidence_pdf(fitz, pdf_path, case, video, frames)
            outputs.append(self._record_output(case_id, video_id, "pdf_attachment", pdf_path))

        statement_path: Path | None = None
        if make_statement:
            statement_path = out_dir / "process_statement.pdf"
            self._build_statement_pdf(fitz, statement_path, case, video, len(frames))
            outputs.append(self._record_output(case_id, video_id, "process_statement", statement_path))

        if make_stitched:
            stitched_path = out_dir / "stitched_chat.png"
            stitched_manifest_path = out_dir / "stitched_chat_manifest.json"
            stitched_manifest = build_stitched_chat_image(
                self._attach_ocr_to_frames(frames),
                stitched_path,
                stitched_manifest_path,
            )
            for index, part_path in enumerate(stitched_manifest.get("output_images") or [], start=1):
                outputs.append(
                    self._record_output(
                        case_id,
                        video_id,
                        "stitched_chat" if index == 1 else "stitched_chat_part",
                        Path(part_path),
                    )
                )
            outputs.append(
                self._record_output(case_id, video_id, "stitched_manifest", stitched_manifest_path)
            )

        if make_hash:
            hash_path = out_dir / "sha256_manifest.txt"
            self._write_hash_manifest(hash_path, video, frames, [Path(item["path"]) for item in outputs])
            outputs.append(self._record_output(case_id, video_id, "sha256_manifest", hash_path))

        metadata_path = out_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(
                {
                    "case": case,
                    "video": video,
                    "task": self.tasks.get_task(task_id),
                    "frame_count": len(frames),
                    "outputs": outputs,
                    "generated_at": now_text(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        outputs.append(self._record_output(case_id, video_id, "metadata", metadata_path))

        with connect() as conn:
            conn.execute(
                "UPDATE video_files SET status = ?, updated_at = ? WHERE video_id = ?",
                ("completed", now_text(), video_id),
            )
            conn.execute(
                "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
                ("completed", now_text(), case_id),
            )
        self.logs.write("generate_evidence", "生成证据附件", case_id, video_id, task_id)
        return outputs

    def list_outputs(self, case_id: str, video_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM evidence_outputs WHERE case_id = ? AND deleted_at IS NULL"
        params: list[str] = [case_id]
        if video_id:
            sql += " AND video_id = ?"
            params.append(video_id)
        sql += " ORDER BY generated_at DESC"
        with connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def _attach_ocr_to_frames(self, frames: list[dict]) -> list[dict]:
        image_ids = [frame["image_id"] for frame in frames if frame.get("image_id")]
        if not image_ids:
            return frames
        placeholders = ",".join("?" for _ in image_ids)
        with connect() as conn:
            rows = conn.execute(
                f"""
                SELECT image_id, ocr_text, boxes_json, confidence, engine, status
                FROM image_ocr
                WHERE image_id IN ({placeholders})
                """,
                image_ids,
            ).fetchall()
        ocr_by_image_id = {row["image_id"]: dict(row) for row in rows}
        enriched = []
        for frame in frames:
            item = dict(frame)
            ocr = ocr_by_image_id.get(frame.get("image_id"))
            if ocr and ocr.get("status") == "ok":
                item["ocr_text"] = ocr.get("ocr_text") or ""
                item["boxes_json"] = ocr.get("boxes_json") or "[]"
                item["ocr_confidence"] = ocr.get("confidence")
                item["ocr_engine"] = ocr.get("engine")
            enriched.append(item)
        return enriched

    def _record_output(
        self, case_id: str, video_id: str, output_type: str, path: Path
    ) -> dict:
        generated_at = now_text()
        output_id = new_id("output")
        digest = sha256_file(path)
        with connect() as conn:
            conn.execute(
                """
                INSERT INTO evidence_outputs (
                    output_id, case_id, video_id, output_type, filename, path,
                    sha256, file_size, generated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    output_id,
                    case_id,
                    video_id,
                    output_type,
                    path.name,
                    str(path),
                    digest,
                    path.stat().st_size,
                    generated_at,
                ),
            )
        return {
            "output_id": output_id,
            "type": output_type,
            "filename": path.name,
            "path": str(path),
            "sha256": digest,
            "file_size": path.stat().st_size,
            "generated_at": generated_at,
        }

    def _build_evidence_pdf(self, fitz, pdf_path: Path, case: dict, video: dict, frames: list[dict]) -> None:
        doc = fitz.open()
        for index, frame in enumerate(frames, start=1):
            image_path = Path(frame["path"])
            page = doc.new_page(width=595, height=842)
            header = (
                f"{case['case_name']} | {video.get('evidence_name') or ''} | "
                f"{video['original_filename']} | SHA256 {video['sha256']}"
            )
            footer = f"第 {index} / {len(frames)} 页 | {frame['filename']} | {frame.get('timestamp') or ''}"
            page.insert_text((36, 32), header[:115], fontsize=8, fontname="china-s")
            page.insert_text((36, 820), footer, fontsize=9, fontname="china-s")
            rect = fitz.Rect(36, 54, 559, 800)
            page.insert_image(rect, filename=str(image_path), keep_proportion=True)
        doc.save(pdf_path)
        doc.close()

    def _build_statement_pdf(self, fitz, pdf_path: Path, case: dict, video: dict, frame_count: int) -> None:
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        lines = [
            "聊天录屏转证据附件处理说明",
            "",
            "一、材料来源",
            f"本次处理的原始文件为当事人提供的聊天记录录屏文件：{video['original_filename']}。",
            f"原始文件 SHA256：{video['sha256']}",
            "",
            "二、处理目的",
            "为便于案件审查和提交，将原始录屏文件按固定参数抽取画面，并生成 PDF 形式的证据附件。",
            "",
            "三、处理方式",
            "1. 对原始录屏文件进行 SHA256 哈希校验；",
            "2. 按设定抽帧参数从原始录屏中提取画面；",
            "3. 对生成截图进行人工校对；",
            f"4. 根据人工确认结果生成 PDF 证据附件，共 {frame_count} 张截图；",
            "5. 对输出文件生成 SHA256 哈希清单。",
            "",
            "四、处理原则",
            "本次处理未修改、增删或重绘聊天内容；原始录屏、抽帧图片、校对图片及输出附件均已保留，可供复核。",
            "",
            f"案件名称：{case['case_name']}",
            f"生成时间：{now_text()}",
        ]
        y = 52
        for line in lines:
            page.insert_text((52, y), line, fontsize=12, fontname="china-s")
            y += 26
        doc.save(pdf_path)
        doc.close()

    def _write_hash_manifest(
        self, hash_path: Path, video: dict, frames: list[dict], output_paths: list[Path]
    ) -> None:
        lines = ["SHA256 清单", ""]
        lines.append(f"{video['sha256']}  {video['stored_path']}")
        for frame in frames:
            path = Path(frame["path"])
            if path.is_file():
                lines.append(f"{sha256_file(path)}  {path}")
        for path in output_paths:
            if path.is_file():
                lines.append(f"{sha256_file(path)}  {path}")
        hash_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
