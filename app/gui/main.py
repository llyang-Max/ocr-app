import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the desktop GUI for chat evidence processing."
    )
    parser.add_argument(
        "input_video",
        nargs="?",
        help="Optional video path to preload into the GUI",
    )
    parser.add_argument("--case-no", help="Optional case identifier to preload")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    try:
        from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    except ImportError as exc:
        print(
            "Error: PySide6 is not installed. Run `pip install -r requirements.txt` first.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    from app import config

    app = QApplication([])
    if not ensure_workspace_selected(QFileDialog, QMessageBox, config):
        raise SystemExit(0)

    from app.gui.windows import MainWindow

    window = MainWindow(
        initial_video=args.input_video,
        initial_case_no=args.case_no,
    )
    window.show()
    app.exec()


def ensure_workspace_selected(QFileDialog, QMessageBox, config) -> bool:
    if config.workspace_is_configured():
        try:
            config.set_workspace_dir(config.WORKSPACE_DIR, persist=False)
            return True
        except OSError:
            pass

    QMessageBox.information(
        None,
        "选择工作文件夹",
        "请选择用于保存案件数据库、原始录屏、截图和证据输出的工作文件夹。",
    )
    start_dir = Path.home() / "Documents"
    while True:
        selected = QFileDialog.getExistingDirectory(
            None,
            "选择工作文件夹",
            str(start_dir if start_dir.exists() else Path.home()),
        )
        if selected:
            try:
                config.set_workspace_dir(selected, persist=True)
            except OSError as exc:
                QMessageBox.critical(None, "无法使用该文件夹", str(exc))
                continue
            return True

        answer = QMessageBox.question(
            None,
            "未选择工作文件夹",
            "未选择工作文件夹，应用无法继续初始化。是否退出？",
        )
        if answer == QMessageBox.StandardButton.Yes:
            return False


if __name__ == "__main__":
    main()
