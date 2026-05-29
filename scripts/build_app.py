from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path


APP_NAME = "WeChatEvidenceTool"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    if importlib.util.find_spec("PyInstaller") is None:
        print(
            "PyInstaller is not installed. Run: "
            f"{sys.executable} -m pip install -r requirements-build.txt",
            file=sys.stderr,
        )
        return 1

    platform_name = current_platform()
    build_root = Path(tempfile.mkdtemp(prefix="wechat-evidence-build-")) if platform_name == "macos" else PROJECT_ROOT
    dist_path = build_root / "dist" if platform_name == "macos" else PROJECT_ROOT / "dist"
    work_path = build_root / "build" / "pyinstaller" if platform_name == "macos" else PROJECT_ROOT / "build" / "pyinstaller"
    spec_path = build_root / "build" / "pyinstaller" if platform_name == "macos" else PROJECT_ROOT / "build" / "pyinstaller"

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name",
        APP_NAME,
        "--distpath",
        str(dist_path),
        "--workpath",
        str(work_path),
        "--specpath",
        str(spec_path),
        "--collect-all",
        "cv2",
        "--hidden-import",
        "fitz",
        "--hidden-import",
        "pymupdf",
    ]
    if platform_name == "macos":
        command.extend(
            [
                "--osx-bundle-identifier",
                "com.local.wechat-evidence-tool",
            ]
        )
    for binary in bundled_binaries(platform_name):
        command.extend(["--add-binary", binary])
    command.append(str(PROJECT_ROOT / "packaging" / "launcher.py"))

    print("Building", APP_NAME, "for", platform_name)
    print("Output:", dist_path)
    env = os.environ.copy()
    if platform_name == "macos":
        env["PYINSTALLER_CONFIG_DIR"] = str(build_root / "pyinstaller-config")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, env=env)
    print_build_hint(platform_name, dist_path)
    if platform_name == "macos":
        package_macos_app(dist_path / f"{APP_NAME}.app")
    return 0


def current_platform() -> str:
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return sys.platform


def bundled_binaries(platform_name: str) -> list[str]:
    bin_dir = PROJECT_ROOT / "packaging" / "bin" / platform_name
    names = ["ffmpeg", "ffprobe", "tesseract"]
    if platform_name == "windows":
        names = [f"{name}.exe" for name in names]

    entries: list[str] = []
    for name in names:
        path = bin_dir / name
        if path.is_file():
            entries.append(f"{path}{os.pathsep}bin")
    return entries


def package_macos_app(app_path: Path) -> None:
    if not app_path.exists():
        raise FileNotFoundError(f"macOS app was not generated: {app_path}")

    subprocess.run(["xattr", "-cr", str(app_path)], check=False)
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app_path)], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--verbose=1", str(app_path)], check=True)

    output_dir = PROJECT_ROOT / "dist"
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / f"{APP_NAME}-macos.zip"
    zip_path.unlink(missing_ok=True)
    subprocess.run(
        [
            "ditto",
            "-c",
            "-k",
            "--sequesterRsrc",
            "--keepParent",
            app_path.name,
            str(zip_path),
        ],
        cwd=app_path.parent,
        check=True,
    )
    print(f"Signed macOS zip: {zip_path}")


def print_build_hint(platform_name: str, dist_path: Path) -> None:
    if platform_name == "macos":
        print(f"macOS app: {dist_path / f'{APP_NAME}.app'}")
    elif platform_name == "windows":
        print(f"Windows app: {dist_path / APP_NAME / f'{APP_NAME}.exe'}")
    else:
        print(f"App folder: {dist_path / APP_NAME}")


if __name__ == "__main__":
    raise SystemExit(main())
