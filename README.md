# WeChat Evidence Tool

Local-first batch processor for chat screen recordings used in evidence preparation.

## Current Demo

- Case-centered desktop workflow
- Import one local screen recording into a case workspace
- Compute SHA256 for the original file
- Collect video metadata via `ffprobe`
- Extract frames via `ffmpeg` with FPS, time range, and image format settings
- Crop a chat-region ROI from extracted frames
- Deduplicate adjacent candidate frames conservatively with pHash + SSIM
- Review screenshots manually: keep, exclude, restore, mark important, mark duplicate, mark needs-review, add remarks
- Recognize screenshot text with local OCR and search OCR text from the review screen
- Generate segmented stitched long images from kept screenshots with continuity scores in the manifest
- Generate PDF evidence attachment, SHA256 manifest, process statement, and metadata
- Persist case, video, task, frame, output, and operation records in SQLite

## Requirements

- Python 3.9+
- `ffmpeg`
- `ffprobe`
- OCR search: macOS with `swift` for Vision OCR, or `tesseract` installed

## Run

```bash
pip install -r requirements.txt
python -m app.cli /path/to/chat.mp4 --case-no CASE-001 --fps 3
```

Outputs are written under `workspace/<CASE_NO>/`.

## GUI

```bash
pip install -r requirements.txt
python -m app.gui.main
```

You can also preload a file:

```bash
python -m app.gui.main /path/to/chat.mp4 --case-no CASE-001
```

On first GUI launch, the app asks you to choose a workspace folder. The selected
folder stores `app.db`, original recordings, generated screenshots, and evidence
packages unless a custom output directory is chosen when creating a case. You can
switch later from `文件 -> 切换工作文件夹`.

## Packaging

Native desktop packages should be built on the target operating system:

- macOS: build on macOS to produce `dist/WeChatEvidenceTool-macos.zip`
- Windows: build on Windows to produce `dist/WeChatEvidenceTool/WeChatEvidenceTool.exe`

PyInstaller does not reliably cross-compile Windows `.exe` files from macOS. To
build the Windows package while working on a Mac, push the project to GitHub and
use the included Windows Actions workflow:

```bash
bash scripts/build_windows_from_mac.sh
```

The workflow artifact is `WeChatEvidenceTool-windows.zip`. You can also open
GitHub Actions manually and run `Build Windows App`.

Install build dependencies:

```bash
python -m pip install -r requirements-build.txt
```

Build the current platform package:

```bash
python scripts/build_app.py
```

Convenience wrappers are also available:

```bash
bash scripts/build_macos.sh
```

```powershell
.\scripts\build_windows.ps1
```

The app needs `ffmpeg` and `ffprobe` for video import and frame extraction. If
they are installed on the user's PATH, the packaged app will use them. For a
more self-contained package, place platform binaries before building:

- `packaging/bin/macos/ffmpeg`
- `packaging/bin/macos/ffprobe`
- `packaging/bin/windows/ffmpeg.exe`
- `packaging/bin/windows/ffprobe.exe`

Optional OCR packaging works the same way for `tesseract`:

- `packaging/bin/macos/tesseract`
- `packaging/bin/windows/tesseract.exe`

macOS Vision OCR still requires `swift` from Apple's developer tools. Windows
OCR requires Tesseract installed on PATH or bundled as above.
