from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from app.adapters.binaries import find_binary


class OcrEngineUnavailable(RuntimeError):
    pass


SWIFT_VISION_SOURCE = r'''
import Foundation
import CoreGraphics
import CoreVideo
import ImageIO
import Vision

func failed(path: String, message: String) -> [String: Any] {
    return [
        "path": path,
        "status": "failed",
        "text": "",
        "confidence": 0.0,
        "boxes": [],
        "error": message
    ]
}

func pixelBuffer(from image: CGImage) -> CVPixelBuffer? {
    let width = image.width
    let height = image.height
    let attributes: [String: Any] = [
        kCVPixelBufferCGImageCompatibilityKey as String: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
    ]
    var buffer: CVPixelBuffer?
    let status = CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_32BGRA,
        attributes as CFDictionary,
        &buffer
    )
    guard status == kCVReturnSuccess, let pixelBuffer = buffer else {
        return nil
    }

    CVPixelBufferLockBaseAddress(pixelBuffer, [])
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

    guard let context = CGContext(
        data: CVPixelBufferGetBaseAddress(pixelBuffer),
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    ) else {
        return nil
    }
    context.draw(image, in: CGRect(x: 0, y: 0, width: CGFloat(width), height: CGFloat(height)))
    return pixelBuffer
}

func recognize(path: String) -> [String: Any] {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        return failed(path: path, message: "Could not read image")
    }
    guard let buffer = pixelBuffer(from: image) else {
        return failed(path: path, message: "Could not create image buffer")
    }

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    let preferredLanguages = ["zh-Hans", "zh-Hant", "en-US"]
    if let supportedLanguages = try? request.supportedRecognitionLanguages() {
        let languages = preferredLanguages.filter { supportedLanguages.contains($0) }
        if !languages.isEmpty {
            request.recognitionLanguages = languages
        }
    }

    let handler = VNImageRequestHandler(cvPixelBuffer: buffer, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return failed(path: path, message: String(describing: error))
    }

    var lines: [String] = []
    var boxes: [[String: Any]] = []
    var confidenceTotal = 0.0
    var confidenceCount = 0.0

    for observation in request.results ?? [] {
        guard let candidate = observation.topCandidates(1).first else {
            continue
        }
        let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty {
            continue
        }
        let box = observation.boundingBox
        lines.append(text)
        confidenceTotal += Double(candidate.confidence)
        confidenceCount += 1.0
        boxes.append([
            "text": text,
            "confidence": Double(candidate.confidence),
            "x": Double(box.origin.x),
            "y": Double(box.origin.y),
            "width": Double(box.size.width),
            "height": Double(box.size.height)
        ])
    }

    let confidence = confidenceCount == 0.0 ? 0.0 : confidenceTotal / confidenceCount
    return [
        "path": path,
        "status": "ok",
        "text": lines.joined(separator: "\n"),
        "confidence": confidence,
        "boxes": boxes,
        "error": ""
    ]
}

let output = CommandLine.arguments.dropFirst().map { recognize(path: String($0)) }
let data = try JSONSerialization.data(withJSONObject: output, options: [])
FileHandle.standardOutput.write(data)
'''


class MacOSVisionOcr:
    name = "macos_vision"

    def __init__(self) -> None:
        swift = shutil.which("swift")
        if platform.system() != "Darwin" or swift is None:
            raise OcrEngineUnavailable("macOS Vision OCR requires /usr/bin/swift on macOS.")
        self.swift = swift

    def recognize_batch(self, image_paths: list[Path]) -> list[dict]:
        if not image_paths:
            return []

        script_path: Path | None = None
        cache_dir: Path | None = None
        try:
            cache_dir = Path(tempfile.mkdtemp(prefix="ocr-swift-cache-"))
            with tempfile.NamedTemporaryFile(
                "w", suffix=".swift", delete=False, encoding="utf-8"
            ) as script:
                script.write(SWIFT_VISION_SOURCE)
                script_path = Path(script.name)

            command = [
                self.swift,
                "-module-cache-path",
                str(cache_dir),
                str(script_path),
                *[str(path) for path in image_paths],
            ]
            env = os.environ.copy()
            env["CLANG_MODULE_CACHE_PATH"] = str(cache_dir)
            env["SWIFT_MODULE_CACHE_PATH"] = str(cache_dir)
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                env=env,
                timeout=max(60, len(image_paths) * 15),
            )
        finally:
            if script_path is not None:
                script_path.unlink(missing_ok=True)
            if cache_dir is not None:
                shutil.rmtree(cache_dir, ignore_errors=True)

        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(detail or "macOS Vision OCR failed.")

        try:
            payload = json.loads(completed.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise RuntimeError("macOS Vision OCR returned invalid JSON.") from exc
        if not isinstance(payload, list):
            raise RuntimeError("macOS Vision OCR returned an unexpected response.")
        return payload


class TesseractOcr:
    name = "tesseract"

    def __init__(self) -> None:
        binary = find_binary("tesseract")
        if binary is None:
            raise OcrEngineUnavailable("Tesseract OCR is not installed.")
        self.binary = binary

    def recognize_batch(self, image_paths: list[Path]) -> list[dict]:
        results: list[dict] = []
        for image_path in image_paths:
            command = [self.binary, str(image_path), "stdout", "-l", "chi_sim+eng"]
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if completed.returncode != 0:
                results.append(
                    {
                        "path": str(image_path),
                        "status": "failed",
                        "text": "",
                        "confidence": 0.0,
                        "boxes": [],
                        "error": completed.stderr.strip() or "Tesseract OCR failed.",
                    }
                )
            else:
                results.append(
                    {
                        "path": str(image_path),
                        "status": "ok",
                        "text": completed.stdout.strip(),
                        "confidence": None,
                        "boxes": [],
                        "error": "",
                    }
                )
        return results


def available_engine_name() -> str | None:
    if platform.system() == "Darwin" and shutil.which("swift"):
        return MacOSVisionOcr.name
    if find_binary("tesseract"):
        return TesseractOcr.name
    return None


def create_ocr_engine():
    if platform.system() == "Darwin" and shutil.which("swift"):
        return MacOSVisionOcr()
    if find_binary("tesseract"):
        return TesseractOcr()
    raise OcrEngineUnavailable(
        "No OCR engine found. Install PaddleOCR/Tesseract, or run on macOS with Swift available."
    )
