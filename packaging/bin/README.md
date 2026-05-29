# Bundled External Binaries

Place optional external tools here before running `scripts/build_app.py`.

macOS:

- `macos/ffmpeg`
- `macos/ffprobe`
- `macos/tesseract`

Windows:

- `windows/ffmpeg.exe`
- `windows/ffprobe.exe`
- `windows/tesseract.exe`

If these files are not present, the packaged app falls back to tools installed
on the user's `PATH`.
