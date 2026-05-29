from __future__ import annotations

import subprocess
from pathlib import Path

from PySide6.QtCore import QEvent, QThread, Qt, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QProgressBar,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app import config
from app.db import init_db
from app.gui.workers import EvidenceWorker, OcrWorker, TaskWorker
from app.models import ProcessParams
from app.services.workflow import (
    CaseService,
    EvidenceService,
    OcrService,
    ReviewService,
    TaskService,
    VideoService,
)


def _video_to_pixmap(video_path: str) -> QPixmap | None:
    import cv2

    capture = cv2.VideoCapture(video_path)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    image = QImage(
        rgb.data,
        width,
        height,
        channels * width,
        QImage.Format.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(image)


class PreviewWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._pixmap: QPixmap | None = None
        self._margins = (0, 0, 0, 0)
        self.setMinimumSize(220, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        self._pixmap = pixmap
        self.update()

    def set_roi_margins(self, top: int, right: int, bottom: int, left: int) -> None:
        self._margins = (top, right, bottom, left)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f6f7f8"))
        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#60646c"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "导入录屏后预览裁剪区域")
            return

        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        painter.drawPixmap(x, y, scaled)

        top, right, bottom, left = self._margins
        source_width = self._pixmap.width()
        source_height = self._pixmap.height()
        if source_width <= left + right or source_height <= top + bottom:
            return
        scale_x = scaled.width() / source_width
        scale_y = scaled.height() / source_height
        pen = QPen(QColor("#0f766e"))
        pen.setWidth(3)
        painter.setPen(pen)
        painter.drawRect(
            x + int(left * scale_x),
            y + int(top * scale_y),
            int((source_width - left - right) * scale_x),
            int((source_height - top - bottom) * scale_y),
        )


class NewCaseDialog(QDialog):
    def __init__(self, parent=None, case: dict | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("编辑案件" if case else "新建案件")
        self.resize(480, 360)
        self.case_name = QLineEdit()
        self.case_type = QLineEdit()
        self.client_name = QLineEdit()
        self.opposite_party = QLineEdit()
        self.lawyer = QLineEdit()
        self.output_dir = QLineEdit()
        self.remark = QTextEdit()

        choose_dir = QPushButton("选择")
        choose_dir.clicked.connect(self._choose_dir)
        output_layout = QHBoxLayout()
        output_layout.addWidget(self.output_dir)
        output_layout.addWidget(choose_dir)

        form = QFormLayout()
        form.addRow("案件名称 *", self.case_name)
        form.addRow("案由", self.case_type)
        form.addRow("当事人 / 客户", self.client_name)
        form.addRow("对方当事人", self.opposite_party)
        form.addRow("承办律师", self.lawyer)
        form.addRow("输出目录", output_layout)
        form.addRow("案件备注", self.remark)

        cancel = QPushButton("取消")
        create = QPushButton("保存" if case else "创建案件")
        cancel.clicked.connect(self.reject)
        create.clicked.connect(self._accept)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(create)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(buttons)

        if case:
            self.case_name.setText(case.get("case_name") or "")
            self.case_type.setText(case.get("case_type") or "")
            self.client_name.setText(case.get("client_name") or "")
            self.opposite_party.setText(case.get("opposite_party") or "")
            self.lawyer.setText(case.get("lawyer") or "")
            self.output_dir.setText(case.get("output_dir") or "")
            self.remark.setPlainText(case.get("remark") or "")

    def _choose_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.output_dir.setText(path)

    def _accept(self) -> None:
        if not self.case_name.text().strip():
            QMessageBox.warning(self, "无法创建", "案件名称必填。")
            return
        self.accept()

    def values(self) -> dict:
        return {
            "case_name": self.case_name.text().strip(),
            "case_type": self.case_type.text().strip(),
            "client_name": self.client_name.text().strip(),
            "opposite_party": self.opposite_party.text().strip(),
            "lawyer": self.lawyer.text().strip(),
            "output_dir": self.output_dir.text().strip(),
            "remark": self.remark.toPlainText().strip(),
        }


class MainWindow(QMainWindow):
    PAGE_HOME = 0
    PAGE_CASE = 1
    PAGE_IMPORT = 2
    PAGE_PROCESS = 3
    PAGE_REVIEW = 4
    PAGE_EVIDENCE = 5

    def __init__(
        self,
        initial_video: str | None = None,
        initial_case_no: str | None = None,
    ) -> None:
        super().__init__()
        init_db()
        self.setWindowTitle("聊天录屏证据整理工具")
        self.resize(1180, 760)
        self.setMinimumSize(760, 520)
        self.setAcceptDrops(True)
        self.ui_scale = 0.9

        self.case_service = CaseService()
        self.video_service = VideoService()
        self.task_service = TaskService()
        self.review_service = ReviewService()
        self.evidence_service = EvidenceService()
        self.ocr_service = OcrService()

        self.current_case: dict | None = None
        self.current_video: dict | None = None
        self.current_task: dict | None = None
        self.current_frames: list[dict] = []
        self.current_frame: dict | None = None
        self.current_pixmap: QPixmap | None = None
        self.zoom_factor = 1.0
        self.worker_thread: QThread | None = None
        self.worker: TaskWorker | None = None
        self.ocr_thread: QThread | None = None
        self.ocr_worker: OcrWorker | None = None
        self.evidence_thread: QThread | None = None
        self.evidence_worker: EvidenceWorker | None = None

        self.stack = QStackedWidget()
        self.home_table = QTableWidget()
        self.case_title = QLabel()
        self.case_summary = QLabel()
        self.case_next_action = QLabel()
        self.workspace_label = QLabel()
        self.next_step_button = QPushButton("继续下一步")
        self.video_table = QTableWidget()
        self.output_table = QTableWidget()
        self.import_path = QLineEdit()
        self.import_evidence_name = QLineEdit()
        self.import_evidence_no = QLineEdit("证据一")
        self.import_remark = QPlainTextEdit()
        self.video_info_label = QLabel("请先导入录屏")
        self.preview = PreviewWidget()
        self.fps_group = QButtonGroup(self)
        self.custom_fps = QLineEdit("1")
        self.start_time = QLineEdit("00:00:00")
        self.end_time = QLineEdit()
        self.image_format = QComboBox()
        self.roi_top = QSpinBox()
        self.roi_bottom = QSpinBox()
        self.roi_left = QSpinBox()
        self.roi_right = QSpinBox()
        self.enable_duplicate = QCheckBox("重复帧标记")
        self.enable_blur = QCheckBox("模糊帧标记")
        self.auto_delete_duplicate = QCheckBox("自动删除高度重复帧")
        self.progress = QProgressBar()
        self.status_label = QLabel("等待开始")
        self.process_log = QPlainTextEdit()
        self.thumbnail_list = QListWidget()
        self.review_scroll: QScrollArea | None = None
        self.review_image = QLabel()
        self.review_info = QLabel("抽帧完成后进入校对")
        self.review_remark = QPlainTextEdit()
        self.ocr_search = QLineEdit()
        self.ocr_status = QLabel()
        self.ocr_text_preview = QPlainTextEdit()
        self.important_check = QCheckBox("重点")
        self.duplicate_check = QCheckBox("疑似重复")
        self.needs_review_check = QCheckBox("需复核")
        self.pdf_check = QCheckBox("PDF 证据附件")
        self.hash_check = QCheckBox("SHA256 哈希清单")
        self.statement_check = QCheckBox("处理说明")
        self.stitch_check = QCheckBox("长图拼接")

        self._setup_ui()
        self._setup_view_actions()
        self._connect_signals()
        QApplication.instance().installEventFilter(self)
        self.refresh_home()

        if initial_video:
            self.import_path.setText(initial_video)
            self.import_evidence_name.setText(Path(initial_video).stem)
        if initial_case_no:
            matches = [
                case for case in self.case_service.list_cases() if case["case_id"] == initial_case_no
            ]
            if matches:
                self.open_case(matches[0])

    def _setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        self._apply_style()
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)
        root.addWidget(self.stack)

        self.stack.addWidget(self._build_home_page())
        self.stack.addWidget(self._build_case_page())
        self.stack.addWidget(self._build_import_page())
        self.stack.addWidget(self._scroll_page(self._build_process_page()))
        self.stack.addWidget(self._scroll_page(self._build_review_page()))
        self.stack.addWidget(self._build_evidence_page())

    def _scroll_page(self, page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        scroll.setMinimumSize(0, 0)
        return scroll

    def _setup_view_actions(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        choose_workspace = QAction("切换工作文件夹", self)
        choose_workspace.triggered.connect(self.choose_workspace_dir)
        open_workspace = QAction("打开工作文件夹", self)
        open_workspace.triggered.connect(self.open_workspace_dir)
        file_menu.addAction(choose_workspace)
        file_menu.addAction(open_workspace)

        view_menu = self.menuBar().addMenu("显示")
        zoom_out = QAction("缩小界面", self)
        zoom_out.setShortcut("Ctrl+-")
        zoom_out.triggered.connect(lambda: self.set_ui_scale(self.ui_scale - 0.1))
        zoom_in = QAction("放大界面", self)
        zoom_in.setShortcut("Ctrl+=")
        zoom_in.triggered.connect(lambda: self.set_ui_scale(self.ui_scale + 0.1))
        reset = QAction("重置界面大小", self)
        reset.setShortcut("Ctrl+0")
        reset.triggered.connect(lambda: self.set_ui_scale(0.9))
        view_menu.addAction(zoom_out)
        view_menu.addAction(zoom_in)
        view_menu.addAction(reset)

    def set_ui_scale(self, value: float) -> None:
        self.ui_scale = max(0.75, min(1.25, value))
        self._apply_style()
        self.render_review_image()

    def _px(self, value: int) -> int:
        return max(1, round(value * self.ui_scale))

    def _apply_style(self) -> None:
        font_size = self._px(13)
        group_margin = self._px(12)
        group_padding = self._px(10)
        button_pad_v = self._px(5)
        button_pad_h = self._px(10)
        input_pad = self._px(5)
        header_pad = self._px(6)
        progress_height = self._px(10)
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #f7f8fa;
                color: #20242a;
                font-size: %dpx;
            }
            QLabel {
                background: transparent;
            }
            QGroupBox {
                background: #ffffff;
                border: 1px solid #dfe3e8;
                border-radius: 8px;
                margin-top: %dpx;
                padding: %dpx;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: %dpx;
                padding: 0 %dpx;
            }
            QPushButton {
                background: #ffffff;
                border: 1px solid #cfd6dd;
                border-radius: 6px;
                padding: %dpx %dpx;
                min-height: %dpx;
            }
            QPushButton:hover {
                background: #eef6f4;
                border-color: #8bbdb5;
            }
            QPushButton:pressed {
                background: #dcefeb;
            }
            QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QComboBox {
                background: #ffffff;
                border: 1px solid #cfd6dd;
                border-radius: 6px;
                padding: %dpx;
            }
            QTableWidget, QListWidget {
                background: #ffffff;
                border: 1px solid #dfe3e8;
                border-radius: 8px;
                gridline-color: #edf0f2;
                selection-background-color: #dcefeb;
                selection-color: #20242a;
            }
            QHeaderView::section {
                background: #eef1f4;
                border: 0;
                border-right: 1px solid #dfe3e8;
                padding: %dpx;
                font-weight: 600;
            }
            QProgressBar {
                background: #edf0f2;
                border: 0;
                border-radius: 6px;
                height: %dpx;
                text-align: center;
            }
            QProgressBar::chunk {
                background: #0f766e;
                border-radius: 6px;
            }
            """
            % (
                font_size,
                group_margin,
                group_padding,
                self._px(10),
                self._px(5),
                button_pad_v,
                button_pad_h,
                self._px(18),
                input_pad,
                header_pad,
                progress_height,
            )
        )

    def _build_home_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        header = QHBoxLayout()
        heading = QLabel("案件列表")
        heading.setStyleSheet("font-size: 20px; font-weight: 700;")
        new_case = QPushButton("新建案件")
        edit_case = QPushButton("编辑")
        delete_case = QPushButton("删除")
        refresh = QPushButton("刷新")
        new_case.clicked.connect(self.create_case)
        edit_case.clicked.connect(self.edit_selected_case)
        delete_case.clicked.connect(self.delete_selected_case)
        refresh.clicked.connect(self.refresh_home)
        header.addWidget(heading)
        header.addStretch()
        header.addWidget(refresh)
        header.addWidget(edit_case)
        header.addWidget(delete_case)
        header.addWidget(new_case)
        layout.addLayout(header)
        self.workspace_label.setWordWrap(True)
        layout.addWidget(self.workspace_label)

        self.home_table.setColumnCount(7)
        self.home_table.setHorizontalHeaderLabels(
            ["状态", "案件名称", "当事人", "录屏", "截图", "附件", "最近更新"]
        )
        self.home_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.home_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.home_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.home_table.doubleClicked.connect(lambda _: self._open_selected_case())
        layout.addWidget(self.home_table)
        layout.addWidget(QLabel("所有文件默认仅在本地处理，请妥善保管原始录屏和输出目录。"))
        return page

    def _build_case_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        top = QHBoxLayout()
        back = QPushButton("返回首页")
        open_dir = QPushButton("打开案件目录")
        back.clicked.connect(self.return_home)
        open_dir.clicked.connect(self.open_case_dir)
        top.addWidget(back)
        top.addStretch()
        top.addWidget(open_dir)
        layout.addLayout(top)
        self.case_title.setStyleSheet("font-size: 24px; font-weight: 700;")
        self.case_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.case_summary.setWordWrap(True)
        layout.addWidget(self.case_title)
        layout.addWidget(self.case_summary)

        next_group = QGroupBox("下一步")
        next_layout = QHBoxLayout(next_group)
        self.case_next_action.setWordWrap(True)
        self.next_step_button.clicked.connect(self.continue_case_flow)
        self.next_step_button.setStyleSheet(
            "background: #0f766e; color: white; border-color: #0f766e; font-weight: 700;"
        )
        next_layout.addWidget(self.case_next_action, stretch=1)
        next_layout.addWidget(self.next_step_button)
        layout.addWidget(next_group)

        flow_group = QGroupBox("完整流程")
        flow_layout = QHBoxLayout(flow_group)
        for text, slot in (
            ("1. 导入录屏", self.goto_import),
            ("2. 抽帧处理", self.goto_process),
            ("3. 截图校对", self.goto_review),
            ("4. 生成证据", self.goto_evidence),
            ("5. 查看输出", self.open_output_dir),
        ):
            button = QPushButton(text)
            button.clicked.connect(slot)
            flow_layout.addWidget(button)
        layout.addWidget(flow_group)

        self.video_table.setColumnCount(6)
        self.video_table.setHorizontalHeaderLabels(["状态", "证据材料名称", "原始文件", "时长", "截图", "下一步"])
        self.video_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.video_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.video_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.video_table.clicked.connect(lambda _: self._select_video_from_table(show_message=False))
        self.video_table.doubleClicked.connect(lambda _: self.goto_process())
        layout.addWidget(QLabel("录屏文件列表"))
        layout.addWidget(self.video_table, stretch=2)

        self.output_table.setColumnCount(4)
        self.output_table.setHorizontalHeaderLabels(["类型", "文件名", "大小", "路径"])
        self.output_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.output_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.output_table.doubleClicked.connect(lambda _: self._open_selected_output())
        layout.addWidget(QLabel("输出文件"))
        layout.addWidget(self.output_table, stretch=1)
        return page

    def _build_import_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("导入录屏文件")
        heading.setStyleSheet("font-size: 19px; font-weight: 700;")
        layout.addWidget(heading)
        source = QGroupBox("录屏文件")
        grid = QGridLayout(source)
        choose = QPushButton("选择文件")
        choose.clicked.connect(self.choose_import_file)
        grid.addWidget(QLabel("文件"), 0, 0)
        grid.addWidget(self.import_path, 0, 1)
        grid.addWidget(choose, 0, 2)
        grid.addWidget(QLabel("证据编号"), 1, 0)
        grid.addWidget(self.import_evidence_no, 1, 1, 1, 2)
        grid.addWidget(QLabel("证据材料名称"), 2, 0)
        grid.addWidget(self.import_evidence_name, 2, 1, 1, 2)
        self.import_remark.setMaximumHeight(110)
        grid.addWidget(QLabel("备注"), 3, 0)
        grid.addWidget(self.import_remark, 3, 1, 1, 2)
        layout.addWidget(source)
        buttons = QHBoxLayout()
        save = QPushButton("保存并进入抽帧")
        cancel = QPushButton("返回案件")
        save.clicked.connect(self.import_video)
        cancel.clicked.connect(self.return_to_case)
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout.addLayout(buttons)
        layout.addStretch()
        return page

    def _build_process_page(self) -> QWidget:
        page = QWidget()
        shell = QVBoxLayout(page)
        back = QPushButton("返回案件")
        back.clicked.connect(self.return_to_case)
        shell.addWidget(back)

        layout = QHBoxLayout()
        shell.addLayout(layout)
        left = QVBoxLayout()
        self.video_info_label.setWordWrap(True)
        left.addWidget(self.video_info_label)

        mode = QGroupBox("抽帧模式")
        mode_layout = QVBoxLayout(mode)
        for text, value, checked in (
            ("快速预览 0.5 fps", 0.5, False),
            ("标准处理 1 fps", 1.0, True),
            ("精细处理 2 fps", 2.0, False),
            ("高精细 3 fps", 3.0, False),
            ("自定义 fps", -1.0, False),
        ):
            radio = QRadioButton(text)
            radio.setProperty("fps", value)
            radio.setChecked(checked)
            self.fps_group.addButton(radio)
            mode_layout.addWidget(radio)
        mode_layout.addWidget(self.custom_fps)
        left.addWidget(mode)

        params = QGroupBox("参数")
        form = QFormLayout(params)
        form.addRow("开始时间", self.start_time)
        form.addRow("结束时间", self.end_time)
        self.image_format.addItems(["png", "jpg"])
        form.addRow("图片格式", self.image_format)
        for spin in (self.roi_top, self.roi_bottom, self.roi_left, self.roi_right):
            spin.setRange(0, 5000)
            spin.setSingleStep(10)
        form.addRow("顶部裁剪 px", self.roi_top)
        form.addRow("底部裁剪 px", self.roi_bottom)
        form.addRow("左侧裁剪 px", self.roi_left)
        form.addRow("右侧裁剪 px", self.roi_right)
        self.enable_duplicate.setChecked(True)
        form.addRow(self.enable_duplicate)
        form.addRow(self.enable_blur)
        form.addRow(self.auto_delete_duplicate)
        left.addWidget(params)

        run = QPushButton("开始抽帧")
        retry = QPushButton("失败重试")
        run.clicked.connect(self.start_task)
        retry.clicked.connect(self.start_task)
        buttons = QHBoxLayout()
        buttons.addWidget(run)
        buttons.addWidget(retry)
        left.addLayout(buttons)
        left.addWidget(self.status_label)
        left.addWidget(self.progress)
        self.process_log.setReadOnly(True)
        left.addWidget(self.process_log, stretch=1)
        layout.addLayout(left, stretch=0)
        layout.addWidget(self.preview, stretch=1)
        return page

    def _build_review_page(self) -> QWidget:
        page = QWidget()
        shell = QVBoxLayout(page)
        back = QPushButton("返回案件")
        back.clicked.connect(self.return_to_case)
        shell.addWidget(back)

        ocr_tools = QHBoxLayout()
        run_ocr = QPushButton("识别文字")
        search_ocr = QPushButton("搜索")
        clear_ocr = QPushButton("清除")
        self.ocr_search.setPlaceholderText("输入关键词搜索图片中文字")
        self.ocr_status.setWordWrap(True)
        self.ocr_status.setText(self.ocr_service.engine_status()["message"])
        run_ocr.clicked.connect(self.start_ocr)
        search_ocr.clicked.connect(self.search_ocr)
        clear_ocr.clicked.connect(self.clear_ocr_search)
        self.ocr_search.returnPressed.connect(self.search_ocr)
        ocr_tools.addWidget(QLabel("文字检索"))
        ocr_tools.addWidget(self.ocr_search, stretch=1)
        ocr_tools.addWidget(search_ocr)
        ocr_tools.addWidget(clear_ocr)
        ocr_tools.addWidget(run_ocr)
        shell.addLayout(ocr_tools)
        shell.addWidget(self.ocr_status)

        layout = QHBoxLayout()
        shell.addLayout(layout)
        self.thumbnail_list.setIconSize(QPixmap(88, 132).size())
        self.thumbnail_list.setMinimumWidth(170)
        self.thumbnail_list.setMaximumWidth(230)
        self.thumbnail_list.currentItemChanged.connect(self._handle_review_selection)
        layout.addWidget(self.thumbnail_list, stretch=0)

        center = QVBoxLayout()
        self.review_info.setWordWrap(True)
        center.addWidget(self.review_info)
        self.review_scroll = QScrollArea()
        self.review_scroll.setWidgetResizable(False)
        self.review_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.review_scroll.setMinimumSize(320, 320)
        self.review_scroll.viewport().installEventFilter(self)
        self.review_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.review_image.setMinimumSize(0, 0)
        self.review_image.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.review_image.setStyleSheet("background: #f6f7f8;")
        self.review_scroll.setStyleSheet("QScrollArea { background: #f6f7f8; border: 1px solid #e1e4e8; }")
        self.review_scroll.setWidget(self.review_image)
        center.addWidget(self.review_scroll, stretch=1)
        nav = QHBoxLayout()
        for text, slot in (
            ("上一张", lambda: self.move_review(-1)),
            ("下一张", lambda: self.move_review(1)),
            ("下一张疑似重复", self.move_to_next_duplicate),
            ("缩小", lambda: self.set_zoom(self.zoom_factor / 1.2)),
            ("适应", lambda: self.set_zoom(1.0)),
            ("放大", lambda: self.set_zoom(self.zoom_factor * 1.2)),
        ):
            button = QPushButton(text)
            button.clicked.connect(slot)
            nav.addWidget(button)
        center.addLayout(nav)
        layout.addLayout(center, stretch=1)

        right = QVBoxLayout()
        keep = QPushButton("保留")
        exclude = QPushButton("排除")
        exclude_high_duplicate = QPushButton("一键排除高重复")
        restore = QPushButton("恢复")
        confirm = QPushButton("确认校对结果")
        keep.clicked.connect(lambda: self.set_frame_status("kept"))
        exclude.clicked.connect(lambda: self.set_frame_status("excluded"))
        exclude_high_duplicate.clicked.connect(self.exclude_high_duplicates)
        restore.clicked.connect(lambda: self.set_frame_status("kept"))
        self.important_check.stateChanged.connect(lambda _: self.save_frame_flags())
        self.duplicate_check.stateChanged.connect(lambda _: self.save_frame_flags())
        self.needs_review_check.stateChanged.connect(lambda _: self.save_frame_flags())
        self.review_remark.textChanged.connect(self.save_frame_flags)
        confirm.clicked.connect(self.confirm_review)
        for widget in (
            keep,
            exclude,
            exclude_high_duplicate,
            restore,
            self.important_check,
            self.duplicate_check,
            self.needs_review_check,
            QLabel("识别文字"),
            self.ocr_text_preview,
            QLabel("备注"),
            self.review_remark,
            confirm,
        ):
            right.addWidget(widget)
        self.ocr_text_preview.setReadOnly(True)
        self.ocr_text_preview.setMaximumHeight(120)
        self.review_remark.setMaximumHeight(120)
        right.addStretch()
        layout.addLayout(right, stretch=0)
        return page

    def _build_evidence_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("证据附件生成")
        heading.setStyleSheet("font-size: 19px; font-weight: 700;")
        layout.addWidget(heading)
        back = QPushButton("返回案件")
        back.clicked.connect(self.return_to_case)
        layout.addWidget(back)
        self.pdf_check.setChecked(True)
        self.hash_check.setChecked(True)
        self.statement_check.setChecked(True)
        self.stitch_check.setChecked(True)
        layout.addWidget(self.pdf_check)
        layout.addWidget(self.hash_check)
        layout.addWidget(self.statement_check)
        layout.addWidget(self.stitch_check)
        generate = QPushButton("开始生成")
        open_dir = QPushButton("打开证据包目录")
        generate.clicked.connect(self.generate_evidence)
        open_dir.clicked.connect(self.open_output_dir)
        buttons = QHBoxLayout()
        buttons.addWidget(generate)
        buttons.addWidget(open_dir)
        buttons.addStretch()
        layout.addLayout(buttons)
        layout.addWidget(QLabel("生成完成后，文件会出现在案件目录的 50_evidence 下。"))
        layout.addStretch()
        return page

    def _connect_signals(self) -> None:
        for spin in (self.roi_top, self.roi_bottom, self.roi_left, self.roi_right):
            spin.valueChanged.connect(self.refresh_preview_overlay)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.is_file():
                self.import_path.setText(str(path))
                if not self.import_evidence_name.text().strip():
                    self.import_evidence_name.setText(path.stem)
                if self.current_case:
                    self.stack.setCurrentIndex(self.PAGE_IMPORT)
                else:
                    QMessageBox.information(self, "请先新建案件", "已接收文件，请先新建或打开案件后再导入。")
                event.acceptProposedAction()
                return

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.KeyPress and self._handle_review_arrow_key(event):
            return True
        if (
            self.review_scroll is not None
            and watched is self.review_scroll.viewport()
            and event.type() == QEvent.Type.Resize
        ):
            self.render_review_image()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self._handle_review_arrow_key(event):
            return
        super().keyPressEvent(event)

    def _handle_review_arrow_key(self, event) -> bool:
        if self.stack.currentIndex() != self.PAGE_REVIEW or self._is_editing_text():
            return False
        if event.modifiers() not in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier):
            return False
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.move_review(-1)
            event.accept()
            return True
        if event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.move_review(1)
            event.accept()
            return True
        return False

    def _is_editing_text(self) -> bool:
        focus = self.focusWidget()
        return isinstance(focus, (QLineEdit, QPlainTextEdit, QTextEdit))

    def create_case(self) -> None:
        dialog = NewCaseDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.current_case = self.case_service.create_case(**dialog.values())
        self.refresh_home()
        self.open_case(self.current_case)

    def edit_selected_case(self) -> None:
        case = self._selected_home_case()
        if not case:
            QMessageBox.warning(self, "请选择案件", "请先在案件列表中选择一个案件。")
            return
        case = self.case_service.get_case(case["case_id"])
        dialog = NewCaseDialog(self, case=case)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            updated = self.case_service.update_case(case["case_id"], **dialog.values())
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return
        self.current_case = updated if self.current_case and self.current_case["case_id"] == updated["case_id"] else self.current_case
        self.refresh_home()
        if self.current_case and self.current_case["case_id"] == updated["case_id"]:
            self.open_case(updated)

    def delete_selected_case(self) -> None:
        case = self._selected_home_case()
        if not case:
            QMessageBox.warning(self, "请选择案件", "请先在案件列表中选择一个案件。")
            return
        answer = QMessageBox.question(
            self,
            "删除案件",
            f"确定从列表中删除案件“{case['case_name']}”吗？\n\n原始文件和输出目录不会被物理删除。",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.case_service.delete_case(case["case_id"])
        except Exception as exc:
            QMessageBox.critical(self, "删除失败", str(exc))
            return
        if self.current_case and self.current_case["case_id"] == case["case_id"]:
            self.current_case = None
            self.current_video = None
            self.current_task = None
        self.refresh_home()

    def return_home(self) -> None:
        self.refresh_home()
        self.stack.setCurrentIndex(self.PAGE_HOME)

    def return_to_case(self) -> None:
        if self.current_case:
            self.current_case = self.case_service.get_case(self.current_case["case_id"])
            self.open_case(self.current_case)
        else:
            self.return_home()

    def refresh_home(self) -> None:
        self.refresh_workspace_label()
        cases = self.case_service.list_cases()
        self.home_table.setRowCount(len(cases))
        for row, case in enumerate(cases):
            self.home_table.setItem(row, 0, QTableWidgetItem(self.status_text(case["status"])))
            self.home_table.setItem(row, 1, QTableWidgetItem(case["case_name"]))
            self.home_table.setItem(row, 2, QTableWidgetItem(case.get("client_name") or ""))
            self.home_table.setItem(row, 3, QTableWidgetItem(str(case["video_count"])))
            self.home_table.setItem(row, 4, QTableWidgetItem(str(case["image_count"])))
            self.home_table.setItem(row, 5, QTableWidgetItem(str(case["output_count"])))
            self.home_table.setItem(row, 6, QTableWidgetItem(case["updated_at"]))
            self.home_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, case)

    def refresh_workspace_label(self) -> None:
        self.workspace_label.setText(f"当前工作文件夹：{config.WORKSPACE_DIR}")

    def open_workspace_dir(self) -> None:
        self._open_local_path(config.WORKSPACE_DIR, "工作文件夹")

    def choose_workspace_dir(self) -> None:
        if self.worker_thread is not None or self.ocr_thread is not None or self.evidence_thread is not None:
            QMessageBox.information(self, "任务运行中", "请等待当前任务完成后再切换工作文件夹。")
            return
        selected = QFileDialog.getExistingDirectory(
            self,
            "选择工作文件夹",
            str(config.WORKSPACE_DIR if config.WORKSPACE_DIR.exists() else Path.home()),
        )
        if not selected:
            return
        new_workspace = Path(selected).expanduser()
        if new_workspace.resolve() == config.WORKSPACE_DIR.expanduser().resolve():
            return
        answer = QMessageBox.question(
            self,
            "切换工作文件夹",
            "切换后会关闭当前案件，并从新工作文件夹读取案件数据库。是否继续？",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            config.set_workspace_dir(new_workspace, persist=True)
            init_db()
        except Exception as exc:
            QMessageBox.critical(self, "切换失败", str(exc))
            return
        self.current_case = None
        self.current_video = None
        self.current_task = None
        self.current_frames = []
        self.current_frame = None
        self.current_pixmap = None
        self.case_service = CaseService()
        self.video_service = VideoService()
        self.task_service = TaskService()
        self.review_service = ReviewService()
        self.evidence_service = EvidenceService()
        self.ocr_service = OcrService()
        self.refresh_home()
        self.stack.setCurrentIndex(self.PAGE_HOME)
        self.statusBar().showMessage("工作文件夹已切换", 5000)

    def _open_selected_case(self) -> None:
        case = self._selected_home_case()
        if not case:
            return
        self.open_case(case)

    def _selected_home_case(self) -> dict | None:
        row = self.home_table.currentRow()
        if row < 0:
            return None
        item = self.home_table.item(row, 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def open_case(self, case: dict) -> None:
        self.current_case = self.case_service.get_case(case["case_id"])
        self.current_video = None
        self.current_task = None
        self.case_title.setText(self.current_case["case_name"])
        self.case_summary.setText(
            f"状态：{self.current_case['status']}    当事人：{self.current_case.get('client_name') or ''}    "
            f"对方：{self.current_case.get('opposite_party') or ''}    承办律师：{self.current_case.get('lawyer') or ''}\n"
            f"案由：{self.current_case.get('case_type') or ''}    输出目录：{self.current_case['output_dir']}"
        )
        self.refresh_case_tables()
        self.refresh_next_action()
        self.stack.setCurrentIndex(self.PAGE_CASE)

    def refresh_case_tables(self) -> None:
        if not self.current_case:
            return
        videos = self.video_service.list_videos(self.current_case["case_id"])
        self.video_table.setRowCount(len(videos))
        for row, video in enumerate(videos):
            latest_task = self.task_service.latest_task(video["video_id"])
            frame_count = latest_task["kept_images"] if latest_task else 0
            values = [
                self.status_text(video["status"]),
                video["evidence_name"] or "",
                video["original_filename"],
                video.get("duration") or "",
                str(frame_count or 0),
                self.video_next_step(video, latest_task),
            ]
            for col, value in enumerate(values):
                self.video_table.setItem(row, col, QTableWidgetItem(value))
            self.video_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, video)

        outputs = self.evidence_service.list_outputs(self.current_case["case_id"])
        self.output_table.setRowCount(len(outputs))
        for row, output in enumerate(outputs):
            for col, value in enumerate(
                [
                    output["output_type"],
                    output["filename"],
                    str(output.get("file_size") or ""),
                    output["path"],
                ]
            ):
                self.output_table.setItem(row, col, QTableWidgetItem(value))
            self.output_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, output)

    def refresh_next_action(self) -> None:
        if not self.current_case:
            return
        videos = self.video_service.list_videos(self.current_case["case_id"])
        outputs = self.evidence_service.list_outputs(self.current_case["case_id"])
        if not videos:
            self.case_next_action.setText("这个案件还没有导入录屏。先导入客户提供的聊天录屏，系统会自动复制原件并计算 SHA256。")
            self.next_step_button.setText("导入录屏")
            return
        selected = self.current_video or videos[0]
        self.current_video = selected
        latest_task = self.task_service.latest_task(selected["video_id"])
        self.current_task = latest_task
        if not latest_task or latest_task["status"] in {"failed", "pending"}:
            self.case_next_action.setText(f"当前材料：{selected['evidence_name']}。下一步配置抽帧参数并开始处理。")
            self.next_step_button.setText("开始抽帧")
        elif latest_task["status"] in {"success", "running"}:
            self.case_next_action.setText(f"当前材料：{selected['evidence_name']}。截图已生成，下一步进行人工校对。")
            self.next_step_button.setText("进入校对")
        elif latest_task["status"] == "reviewed" and not outputs:
            self.case_next_action.setText(f"当前材料：{selected['evidence_name']}。校对已确认，下一步生成 PDF、哈希清单和处理说明。")
            self.next_step_button.setText("生成证据")
        else:
            self.case_next_action.setText("证据材料已生成，可以打开输出目录复核 PDF、哈希清单和处理说明。")
            self.next_step_button.setText("查看输出")

    def continue_case_flow(self) -> None:
        text = self.next_step_button.text()
        if "导入" in text:
            self.goto_import()
        elif "抽帧" in text:
            self.goto_process()
        elif "校对" in text:
            self.goto_review()
        elif "生成" in text:
            self.goto_evidence()
        else:
            self.open_output_dir()

    @staticmethod
    def status_text(status: str) -> str:
        return {
            "draft": "草稿",
            "pending_process": "待抽帧",
            "processing": "处理中",
            "imported": "已导入",
            "review_pending": "待校对",
            "reviewed": "已校对",
            "completed": "已完成",
            "process_failed": "处理失败",
            "error": "异常",
        }.get(status, status)

    @staticmethod
    def video_next_step(video: dict, latest_task: dict | None) -> str:
        if latest_task is None:
            return "抽帧处理"
        if latest_task["status"] in {"success", "running"}:
            return "人工校对"
        if latest_task["status"] == "reviewed":
            return "生成证据"
        if video["status"] == "completed":
            return "查看输出"
        return "继续处理"

    def _select_video_from_table(self, show_message: bool = True) -> bool:
        row = self.video_table.currentRow()
        if row < 0:
            return False
        item = self.video_table.item(row, 0)
        self.current_video = self.video_service.get_video(item.data(Qt.ItemDataRole.UserRole)["video_id"])
        self.current_task = self.task_service.latest_task(self.current_video["video_id"])
        self.prepare_process_page()
        self.refresh_next_action()
        if show_message:
            QMessageBox.information(self, "已选择录屏", self.current_video["evidence_name"])
        return True

    def goto_import(self) -> None:
        if not self.current_case:
            QMessageBox.warning(self, "请选择案件", "请先新建或打开案件。")
            return
        self.stack.setCurrentIndex(self.PAGE_IMPORT)

    def choose_import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择录屏文件",
            "",
            "Video Files (*.mp4 *.mov *.m4v *.avi *.mkv);;All Files (*)",
        )
        if path:
            self.import_path.setText(path)
            if not self.import_evidence_name.text().strip():
                self.import_evidence_name.setText(Path(path).stem)

    def import_video(self) -> None:
        if not self.current_case:
            QMessageBox.warning(self, "无法导入", "请先选择案件。")
            return
        if not Path(self.import_path.text().strip()).is_file():
            QMessageBox.warning(self, "无法导入", "请选择有效的视频文件。")
            return
        evidence_name = self.import_evidence_name.text().strip() or Path(self.import_path.text()).stem
        try:
            self.current_video = self.video_service.import_video(
                self.current_case["case_id"],
                self.import_path.text().strip(),
                evidence_name,
                self.import_evidence_no.text().strip() or "证据一",
                self.import_remark.toPlainText().strip(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "导入失败", str(exc))
            return
        self.current_task = None
        self.refresh_case_tables()
        self.prepare_process_page()
        self.stack.setCurrentIndex(self.PAGE_PROCESS)

    def goto_process(self) -> None:
        if self._ensure_video_selected():
            self.prepare_process_page()
            self.stack.setCurrentIndex(self.PAGE_PROCESS)

    def prepare_process_page(self) -> None:
        if not self.current_video:
            return
        self.video_info_label.setText(
            f"证据材料：{self.current_video['evidence_name']}\n"
            f"原始文件：{self.current_video['original_filename']}    时长：{self.current_video.get('duration') or ''}\n"
            f"分辨率：{self.current_video.get('width') or '-'}x{self.current_video.get('height') or '-'}\n"
            f"SHA256：{self.current_video['sha256']}"
        )
        self.preview.set_pixmap(_video_to_pixmap(self.current_video["stored_path"]))
        self.refresh_preview_overlay()

    def refresh_preview_overlay(self) -> None:
        self.preview.set_roi_margins(
            self.roi_top.value(),
            self.roi_right.value(),
            self.roi_bottom.value(),
            self.roi_left.value(),
        )

    def current_params(self) -> ProcessParams:
        selected = self.fps_group.checkedButton()
        fps = selected.property("fps") if selected is not None else 1.0
        if float(fps) < 0:
            fps = float(self.custom_fps.text().strip() or "1")
        return ProcessParams(
            sample_fps=float(fps),
            start_time_sec=self.parse_time(self.start_time.text().strip()) or 0,
            end_time_sec=self.parse_time(self.end_time.text().strip()),
            image_format=self.image_format.currentText(),
            roi_top=self.roi_top.value(),
            roi_bottom=self.roi_bottom.value(),
            roi_left=self.roi_left.value(),
            roi_right=self.roi_right.value(),
            enable_duplicate_filter=self.enable_duplicate.isChecked(),
            enable_blur_mark=self.enable_blur.isChecked(),
            auto_delete_duplicate=self.auto_delete_duplicate.isChecked(),
        )

    def start_task(self) -> None:
        if not self._ensure_video_selected() or not self.current_case:
            return
        try:
            self.current_task = self.task_service.create_task(
                self.current_case["case_id"],
                self.current_video["video_id"],
                self.current_params(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "任务创建失败", str(exc))
            return
        self.progress.setValue(0)
        self.status_label.setText("开始处理")
        self.process_log.clear()
        self.worker_thread = QThread(self)
        self.worker = TaskWorker(self.current_task["task_id"])
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.handle_task_progress)
        self.worker.finished.connect(self.handle_task_finished)
        self.worker.failed.connect(self.handle_task_failed)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self.cleanup_worker)
        self.worker_thread.start()

    def handle_task_progress(self, stage: str, percent: int) -> None:
        self.status_label.setText(stage)
        self.progress.setValue(percent)
        self.process_log.appendPlainText(f"[{percent:>3}%] {stage}")

    def handle_task_finished(self, result: dict) -> None:
        self.current_task = self.task_service.get_task(result["task_id"])
        self.status_label.setText("处理完成")
        self.progress.setValue(100)
        self.process_log.appendPlainText("处理完成，可进入人工校对。")
        self.load_review_frames()
        self.refresh_case_tables()
        self.stack.setCurrentIndex(self.PAGE_REVIEW)

    def handle_task_failed(self, message: str) -> None:
        self.status_label.setText("处理失败")
        self.process_log.appendPlainText(f"错误：{message}")
        QMessageBox.critical(self, "处理失败", message)

    def cleanup_worker(self) -> None:
        if self.worker is not None:
            self.worker.deleteLater()
        if self.worker_thread is not None:
            self.worker_thread.deleteLater()
        self.worker = None
        self.worker_thread = None

    def cleanup_ocr_worker(self) -> None:
        if self.ocr_worker is not None:
            self.ocr_worker.deleteLater()
        if self.ocr_thread is not None:
            self.ocr_thread.deleteLater()
        self.ocr_worker = None
        self.ocr_thread = None

    def cleanup_evidence_worker(self) -> None:
        if self.evidence_worker is not None:
            self.evidence_worker.deleteLater()
        if self.evidence_thread is not None:
            self.evidence_thread.deleteLater()
        self.evidence_worker = None
        self.evidence_thread = None

    def goto_review(self) -> None:
        if not self._ensure_task_selected():
            return
        self.load_review_frames()
        self.stack.setCurrentIndex(self.PAGE_REVIEW)

    def load_review_frames(self) -> None:
        if not self.current_task:
            return
        keyword = self.ocr_search.text().strip()
        if keyword:
            self.current_frames = self.ocr_service.search_task(self.current_task["task_id"], keyword)
            self.ocr_status.setText(f"搜索“{keyword}”：命中 {len(self.current_frames)} 张截图")
        else:
            self.current_frames = self.review_service.list_frames(self.current_task["task_id"])
        self.thumbnail_list.clear()
        for frame in self.current_frames:
            item = QListWidgetItem(self.frame_label(frame))
            item.setData(Qt.ItemDataRole.UserRole, frame["image_id"])
            if frame["is_duplicate"]:
                item.setBackground(QColor("#fff4d6"))
                item.setToolTip(
                    f"系统自动标注为疑似重复；相似度：{frame.get('similarity_prev') or '-'}"
                )
            if frame["manual_status"] == "excluded":
                item.setForeground(QColor("#7a8189"))
            pixmap = QPixmap(frame["path"])
            if not pixmap.isNull():
                item.setIcon(
                    QIcon(
                        pixmap.scaled(
                            120,
                            180,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
                )
            self.thumbnail_list.addItem(item)
        if self.current_frames:
            self.thumbnail_list.setCurrentRow(0)
        else:
            self.current_frame = None
            self.current_pixmap = None
            self.review_image.clear()
            self.review_info.setText("没有匹配的截图")
            self.ocr_text_preview.clear()

    def frame_label(self, frame: dict) -> str:
        marks = []
        if frame["manual_status"] == "excluded":
            marks.append("排除")
        else:
            marks.append("保留")
        if frame["is_important"]:
            marks.append("重点")
        if frame["is_duplicate"]:
            marks.append("疑似重复")
        if frame["needs_review"]:
            marks.append("需复核")
        return f"{frame['sort_order']:03d} {frame['filename']} [{' / '.join(marks)}]"

    def _handle_review_selection(self, current: QListWidgetItem | None, previous: QListWidgetItem | None) -> None:
        if current is None:
            return
        image_id = current.data(Qt.ItemDataRole.UserRole)
        self.current_frame = next((frame for frame in self.current_frames if frame["image_id"] == image_id), None)
        if not self.current_frame:
            return
        self.current_pixmap = QPixmap(self.current_frame["path"])
        self.zoom_factor = 1.0
        self.sync_review_controls()
        self.render_review_image()
        self.update_review_info()

    def sync_review_controls(self) -> None:
        if not self.current_frame:
            return
        for checkbox, key in (
            (self.important_check, "is_important"),
            (self.duplicate_check, "is_duplicate"),
            (self.needs_review_check, "needs_review"),
        ):
            checkbox.blockSignals(True)
            checkbox.setChecked(bool(self.current_frame[key]))
            checkbox.blockSignals(False)
        self.review_remark.blockSignals(True)
        self.review_remark.setPlainText(self.current_frame.get("remark") or "")
        self.review_remark.blockSignals(False)
        ocr = self.current_frame
        if "ocr_text" not in ocr:
            ocr = self.ocr_service.get_frame_ocr(self.current_frame["image_id"]) or {}
        if ocr.get("status") == "failed" or ocr.get("ocr_status") == "failed":
            self.ocr_text_preview.setPlainText(f"OCR 失败：{ocr.get('error') or ocr.get('ocr_error') or ''}")
        elif ocr.get("ocr_text"):
            self.ocr_text_preview.setPlainText(ocr.get("ocr_text") or "")
        else:
            self.ocr_text_preview.setPlainText("尚未识别")

    def render_review_image(self) -> None:
        if self.current_pixmap is None:
            self.review_image.clear()
            self.review_image.resize(1, 1)
            return
        if self.current_pixmap.isNull():
            self.review_image.setText("图片无法读取")
            self.review_image.resize(220, 80)
            return
        scale = self._review_image_scale()
        scaled = self.current_pixmap.scaled(
            max(1, int(self.current_pixmap.width() * scale)),
            max(1, int(self.current_pixmap.height() * scale)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.review_image.clear()
        self.review_image.setPixmap(scaled)
        self.review_image.resize(scaled.size())

    def _review_image_scale(self) -> float:
        if self.current_pixmap is None or self.current_pixmap.isNull() or self.review_scroll is None:
            return 1.0
        viewport = self.review_scroll.viewport().size()
        available_width = max(1, viewport.width() - 12)
        available_height = max(1, viewport.height() - 12)
        fit_scale = min(
            available_width / max(1, self.current_pixmap.width()),
            available_height / max(1, self.current_pixmap.height()),
        )
        fit_scale = max(0.04, min(1.0, fit_scale))
        return max(0.04, min(8.0, fit_scale * self.zoom_factor))

    def update_review_info(self) -> None:
        if not self.current_frame:
            return
        kept = sum(1 for frame in self.current_frames if frame["manual_status"] != "excluded")
        excluded = len(self.current_frames) - kept
        duplicate = "是" if self.current_frame["is_duplicate"] else "否"
        similarity = self.current_frame.get("similarity_prev")
        similarity_text = "-" if similarity is None else f"{similarity:.4f}"
        self.review_info.setText(
            f"{self.current_frame['sort_order']} / {len(self.current_frames)}    "
            f"{self.current_frame['filename']}    时间点：{self.current_frame.get('timestamp') or ''}    "
            f"状态：{self.current_frame['manual_status']}    系统疑似重复：{duplicate}    "
            f"相似度：{similarity_text}    保留：{kept}    排除：{excluded}"
        )
        if self.current_frame.get("ocr_snippet"):
            self.review_info.setText(f"{self.review_info.text()}\n命中：{self.current_frame['ocr_snippet']}")

    def move_review(self, step: int) -> None:
        row = self.thumbnail_list.currentRow()
        if row < 0:
            return
        self.thumbnail_list.setCurrentRow(max(0, min(self.thumbnail_list.count() - 1, row + step)))

    def move_to_next_duplicate(self) -> None:
        if not self.current_frames:
            return
        start = max(self.thumbnail_list.currentRow(), 0)
        total = len(self.current_frames)
        for offset in range(1, total + 1):
            row = (start + offset) % total
            if self.current_frames[row]["is_duplicate"]:
                self.thumbnail_list.setCurrentRow(row)
                return
        QMessageBox.information(self, "没有疑似重复", "当前任务没有系统自动标注的疑似重复截图。")

    def exclude_high_duplicates(self) -> None:
        if not self.current_task:
            return
        candidates = [
            frame
            for frame in self.current_frames
            if frame["manual_status"] != "excluded"
            and (
                frame.get("auto_status") == "duplicate"
                or (
                    frame["is_duplicate"]
                    and frame.get("similarity_prev") is not None
                    and frame["similarity_prev"] >= 0.985
                )
            )
        ]
        if not candidates:
            QMessageBox.information(self, "没有高重复图片", "当前没有达到高重复阈值的截图。")
            return
        answer = QMessageBox.question(
            self,
            "一键排除高重复",
            f"将 {len(candidates)} 张高重复截图标记为已排除，不会物理删除文件，可随时恢复。是否继续？",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        count = self.review_service.exclude_high_duplicates(self.current_task["task_id"])
        self.load_review_frames()
        QMessageBox.information(self, "已完成", f"已排除 {count} 张高重复截图。")

    def set_zoom(self, value: float) -> None:
        self.zoom_factor = max(0.2, min(4.0, value))
        self.render_review_image()

    def start_ocr(self) -> None:
        if not self._ensure_task_selected():
            return
        if self.ocr_thread is not None:
            QMessageBox.information(self, "OCR 正在运行", "当前 OCR 识别任务尚未结束。")
            return
        status = self.ocr_service.engine_status()
        if not status["available"]:
            QMessageBox.warning(self, "无法识别文字", status["message"])
            return
        self.ocr_status.setText("准备 OCR 文字识别")
        self.ocr_thread = QThread(self)
        self.ocr_worker = OcrWorker(self.current_task["task_id"])
        self.ocr_worker.moveToThread(self.ocr_thread)
        self.ocr_thread.started.connect(self.ocr_worker.run)
        self.ocr_worker.progress.connect(self.handle_ocr_progress)
        self.ocr_worker.finished.connect(self.handle_ocr_finished)
        self.ocr_worker.failed.connect(self.handle_ocr_failed)
        self.ocr_worker.finished.connect(self.ocr_thread.quit)
        self.ocr_worker.failed.connect(self.ocr_thread.quit)
        self.ocr_thread.finished.connect(self.cleanup_ocr_worker)
        self.ocr_thread.start()

    def handle_ocr_progress(self, stage: str, percent: int) -> None:
        self.ocr_status.setText(f"{stage}：{percent}%")

    def handle_ocr_finished(self, result: dict) -> None:
        self.ocr_status.setText(
            f"OCR 完成：引擎 {result.get('engine') or '-'}，"
            f"识别 {result.get('processed', 0)} 张，跳过 {result.get('skipped', 0)} 张，"
            f"失败 {result.get('failed', 0)} 张"
        )
        self.load_review_frames()

    def handle_ocr_failed(self, message: str) -> None:
        self.ocr_status.setText("OCR 失败")
        QMessageBox.critical(self, "OCR 失败", message)

    def search_ocr(self) -> None:
        if not self._ensure_task_selected():
            return
        keyword = self.ocr_search.text().strip()
        if not keyword:
            self.load_review_frames()
            return
        self.load_review_frames()
        if not self.current_frames:
            QMessageBox.information(self, "没有命中", "没有找到包含该关键词的截图。")

    def clear_ocr_search(self) -> None:
        self.ocr_search.clear()
        self.load_review_frames()

    def set_frame_status(self, status: str) -> None:
        if not self.current_frame:
            return
        self.review_service.update_frame(self.current_frame["image_id"], manual_status=status)
        self._reload_current_frame()

    def save_frame_flags(self) -> None:
        if not self.current_frame:
            return
        self.review_service.update_frame(
            self.current_frame["image_id"],
            is_important=self.important_check.isChecked(),
            is_duplicate=self.duplicate_check.isChecked(),
            needs_review=self.needs_review_check.isChecked(),
            remark=self.review_remark.toPlainText().strip(),
        )
        self._reload_current_frame()

    def _reload_current_frame(self) -> None:
        if not self.current_task or not self.current_frame:
            return
        image_id = self.current_frame["image_id"]
        keyword = self.ocr_search.text().strip()
        if keyword:
            self.current_frames = self.ocr_service.search_task(self.current_task["task_id"], keyword)
        else:
            self.current_frames = self.review_service.list_frames(self.current_task["task_id"])
        self.current_frame = next((frame for frame in self.current_frames if frame["image_id"] == image_id), None)
        row = self.thumbnail_list.currentRow()
        item = self.thumbnail_list.item(row)
        if item and self.current_frame:
            item.setText(self.frame_label(self.current_frame))
            self.sync_review_controls()
        self.update_review_info()

    def confirm_review(self) -> None:
        if not self._ensure_task_selected():
            return
        try:
            result = self.review_service.confirm_review(self.current_task["task_id"])
        except Exception as exc:
            QMessageBox.critical(self, "确认失败", str(exc))
            return
        QMessageBox.information(self, "校对完成", f"保留 {result['kept_count']} 张，排除 {result['excluded_count']} 张。")
        self.refresh_case_tables()
        self.stack.setCurrentIndex(self.PAGE_EVIDENCE)

    def goto_evidence(self) -> None:
        if self._ensure_task_selected():
            self.stack.setCurrentIndex(self.PAGE_EVIDENCE)

    def generate_evidence(self) -> None:
        if not (self.current_case and self.current_video and self.current_task):
            QMessageBox.warning(self, "无法生成", "请先选择案件、录屏并完成抽帧。")
            return
        if self.evidence_thread is not None:
            QMessageBox.information(self, "正在生成", "证据附件正在生成中，请稍候。")
            return
        self.statusBar().showMessage("正在后台生成证据附件...")
        self.evidence_thread = QThread(self)
        self.evidence_worker = EvidenceWorker(
            self.current_case["case_id"],
            self.current_video["video_id"],
            self.current_task["task_id"],
            self.pdf_check.isChecked(),
            self.hash_check.isChecked(),
            self.statement_check.isChecked(),
            self.stitch_check.isChecked(),
        )
        self.evidence_worker.moveToThread(self.evidence_thread)
        self.evidence_thread.started.connect(self.evidence_worker.run)
        self.evidence_worker.finished.connect(self.handle_evidence_finished)
        self.evidence_worker.failed.connect(self.handle_evidence_failed)
        self.evidence_worker.finished.connect(self.evidence_thread.quit)
        self.evidence_worker.failed.connect(self.evidence_thread.quit)
        self.evidence_thread.finished.connect(self.cleanup_evidence_worker)
        self.evidence_thread.start()

    def handle_evidence_finished(self, outputs: list[dict]) -> None:
        self.refresh_case_tables()
        self.statusBar().showMessage("证据附件生成完成", 5000)
        QMessageBox.information(self, "生成完成", f"已生成 {len(outputs)} 个文件。")
        self.return_to_case()

    def handle_evidence_failed(self, message: str) -> None:
        self.statusBar().clearMessage()
        QMessageBox.critical(self, "生成失败", message)

    def open_case_dir(self) -> None:
        if not self.current_case:
            return
        self._open_local_path(self.current_case["output_dir"], "案件目录")

    def open_output_dir(self) -> None:
        if not self.current_case:
            return
        case_dir = Path(self.current_case["output_dir"])
        evidence_dir = case_dir / "50_evidence"
        self._open_local_path(evidence_dir if evidence_dir.exists() else case_dir, "输出目录")

    def _open_selected_output(self) -> None:
        row = self.output_table.currentRow()
        if row < 0:
            return
        output = self.output_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        self._open_local_path(output["path"], "输出文件")

    def _open_local_path(self, path: str | Path, label: str) -> None:
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = target.resolve()
        if not target.exists():
            QMessageBox.warning(self, "无法打开", f"{label}不存在：\n{target}")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            return
        try:
            subprocess.run(["open", str(target)], check=True)
        except Exception as exc:
            QMessageBox.warning(self, "无法打开", f"{label}打开失败：\n{target}\n\n{exc}")

    def _ensure_video_selected(self) -> bool:
        if self.current_video:
            return True
        self._select_video_from_table(show_message=False)
        if self.current_video:
            return True
        QMessageBox.warning(self, "请选择录屏", "请在案件详情中双击选择一个录屏文件。")
        return False

    def _ensure_task_selected(self) -> bool:
        if self.current_task:
            return True
        if not self._ensure_video_selected():
            return False
        self.current_task = self.task_service.latest_task(self.current_video["video_id"])
        if self.current_task:
            return True
        QMessageBox.warning(self, "没有抽帧任务", "请先完成抽帧处理。")
        return False

    @staticmethod
    def parse_time(value: str) -> float | None:
        if not value:
            return None
        try:
            parts = value.split(":")
            if len(parts) != 3:
                return float(value)
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
            return hours * 3600 + minutes * 60 + seconds
        except ValueError:
            return None
