from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from app.models import ProcessParams
from app.pipeline import run_pipeline
from app.services.workflow import EvidenceService, OcrService, TaskService


class ProcessWorker(QObject):
    finished = Signal(dict)
    failed = Signal(str)
    progress = Signal(str, int)

    def __init__(self, input_video: str, case_no: str, params: ProcessParams) -> None:
        super().__init__()
        self.input_video = input_video
        self.case_no = case_no
        self.params = params

    def run(self) -> None:
        try:
            result = run_pipeline(
                input_video=self.input_video,
                case_no=self.case_no,
                params=self.params,
                progress_callback=self.progress.emit,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return

        self.finished.emit(result)


class TaskWorker(QObject):
    finished = Signal(dict)
    failed = Signal(str)
    progress = Signal(str, int)

    def __init__(self, task_id: str) -> None:
        super().__init__()
        self.task_id = task_id

    def run(self) -> None:
        try:
            result = TaskService().run_task(
                self.task_id,
                progress_callback=self.progress.emit,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return

        self.finished.emit(result)


class OcrWorker(QObject):
    finished = Signal(dict)
    failed = Signal(str)
    progress = Signal(str, int)

    def __init__(self, task_id: str, force: bool = False) -> None:
        super().__init__()
        self.task_id = task_id
        self.force = force

    def run(self) -> None:
        try:
            result = OcrService().recognize_task(
                self.task_id,
                force=self.force,
                progress_callback=self.progress.emit,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return

        self.finished.emit(result)


class EvidenceWorker(QObject):
    finished = Signal(list)
    failed = Signal(str)

    def __init__(
        self,
        case_id: str,
        video_id: str,
        task_id: str,
        make_pdf: bool,
        make_hash: bool,
        make_statement: bool,
        make_stitched: bool,
    ) -> None:
        super().__init__()
        self.case_id = case_id
        self.video_id = video_id
        self.task_id = task_id
        self.make_pdf = make_pdf
        self.make_hash = make_hash
        self.make_statement = make_statement
        self.make_stitched = make_stitched

    def run(self) -> None:
        try:
            outputs = EvidenceService().generate(
                self.case_id,
                self.video_id,
                self.task_id,
                self.make_pdf,
                self.make_hash,
                self.make_statement,
                self.make_stitched,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return

        self.finished.emit(outputs)
