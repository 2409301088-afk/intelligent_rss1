"""Video I/O, validation, H.264 encoding, and model path utilities."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
REPORTS_DIR = BASE_DIR / "reports"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for _dir in (MODELS_DIR, DATA_DIR, OUTPUT_DIR, REPORTS_DIR, SCREENSHOTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


@dataclass
class VideoMetadata:
    """Validated properties of an input video file."""

    path: str
    valid: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0
    fps_is_fallback: bool = False
    frame_count: int = 0
    duration_seconds: float = 0.0
    error: str = ""


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe filename preserving extension."""
    name = Path(filename).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._")
    suffix = Path(name).suffix.lower()
    if not stem:
        stem = f"file_{int(time.time())}"
    return f"{stem}{suffix}"


def save_uploaded_file(uploaded_file: Any, target_dir: Path, prefix: str = "") -> Path:
    """Persist a Streamlit UploadedFile (or file-like object) safely to disk."""
    if uploaded_file is None:
        raise ValueError("No file was uploaded.")

    raw_name = getattr(uploaded_file, "name", "uploaded_media.mp4")
    safe_name = sanitize_filename(raw_name)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    final_name = f"{prefix}{timestamp}_{safe_name}" if prefix else f"{timestamp}_{safe_name}"
    target_dir.mkdir(parents=True, exist_ok=True)
    dest_path = target_dir / final_name

    if hasattr(uploaded_file, "getbuffer"):
        data = uploaded_file.getbuffer()
        if len(data) == 0:
            raise ValueError("Uploaded file is empty (0 bytes).")
        with open(dest_path, "wb") as f:
            f.write(data)
    elif hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        data = uploaded_file.read()
        if not data:
            raise ValueError("Uploaded file is empty (0 bytes).")
        with open(dest_path, "wb") as f:
            f.write(data)
    else:
        raise TypeError("Unsupported uploaded file object.")

    return dest_path


def validate_video_file(video_path: str | Path, fallback_fps: float = 30.0) -> VideoMetadata:
    """Inspect and validate a video file with OpenCV."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        return VideoMetadata(path=str(path), valid=False, error=f"Video file not found: {path}")

    if path.stat().st_size == 0:
        return VideoMetadata(path=str(path), valid=False, error="Video file is empty (0 bytes).")

    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        return VideoMetadata(
            path=str(path),
            valid=False,
            error=f"Unsupported video format '{path.suffix}'. Supported: MP4, AVI, MOV.",
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return VideoMetadata(
                path=str(path),
                valid=False,
                error="OpenCV could not open the video file. It may be corrupted or use an unsupported codec.",
            )

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            return VideoMetadata(
                path=str(path),
                valid=False,
                error="Failed to read the first frame from the video.",
            )

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        fps_is_fallback = False
        if math.isnan(raw_fps) or math.isinf(raw_fps) or raw_fps <= 0.1 or raw_fps > 240.0:
            fps = float(fallback_fps)
            fps_is_fallback = True
        else:
            fps = raw_fps

        # Some containers report frame_count <= 0; count manually only if small, otherwise mark 0
        if frame_count <= 0:
            counted = 1
            while counted < 10000:
                ok, _ = cap.read()
                if not ok:
                    break
                counted += 1
            frame_count = counted

        duration_seconds = frame_count / fps if fps > 0 and frame_count > 0 else 0.0

        return VideoMetadata(
            path=str(path),
            valid=True,
            width=width,
            height=height,
            fps=fps,
            fps_is_fallback=fps_is_fallback,
            frame_count=frame_count,
            duration_seconds=duration_seconds,
        )
    finally:
        cap.release()


def extract_preview_frame(video_path: str | Path, frame_index: int = 0) -> Optional[np.ndarray]:
    """Read a single BGR frame from the video at frame_index."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        return frame if ret else None
    finally:
        cap.release()


def draw_calibration_grid(frame_bgr: np.ndarray, step: int = 100) -> np.ndarray:
    """Overlay pixel coordinate gridlines and labels on a BGR frame for calibration reference."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    grid_color = (200, 200, 200)
    text_color = (0, 255, 255)

    for x in range(0, w, step):
        cv2.line(annotated, (x, 0), (x, h), grid_color, 1, cv2.LINE_AA)
        cv2.putText(
            annotated,
            str(x),
            (x + 3, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
            cv2.LINE_AA,
        )
    for y in range(0, h, step):
        cv2.line(annotated, (0, y), (w, y), grid_color, 1, cv2.LINE_AA)
        cv2.putText(
            annotated,
            str(y),
            (4, max(18, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
            cv2.LINE_AA,
        )
    return annotated


def find_ffmpeg_executable() -> Optional[str]:
    """Locate FFmpeg executable via system PATH or imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception as exc:
        logger.warning("imageio-ffmpeg unavailable: %s", exc)
    return None


class H264VideoWriter:
    """Context-managed video writer producing browser-playable H.264 MP4 output."""

    def __init__(self, output_path: str | Path, fps: float, width: int, height: int) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, float(fps))
        self.width = int(width)
        self.height = int(height)
        self._even_w = self.width if self.width % 2 == 0 else self.width + 1
        self._even_h = self.height if self.height % 2 == 0 else self.height + 1

        self._ffmpeg_exe = find_ffmpeg_executable()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._cv_writer: Optional[cv2.VideoWriter] = None
        self._temp_avi_path: Optional[Path] = None
        self._frames_written = 0
        self._closed = False
        self.backend = "none"

        self._open()

    def _open(self) -> None:
        if self._ffmpeg_exe:
            cmd = [
                self._ffmpeg_exe,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self._even_w}x{self._even_h}",
                "-r",
                f"{self.fps:.3f}",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=creationflags,
                )
                self.backend = "ffmpeg-libx264"
                return
            except Exception as exc:
                logger.warning("FFmpeg pipe init failed (%s); falling back to OpenCV.", exc)
                self._proc = None

        # Fallback: OpenCV VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._cv_writer = cv2.VideoWriter(
            str(self.output_path), fourcc, self.fps, (self.width, self.height)
        )
        if not self._cv_writer.isOpened():
            raise RuntimeError(f"Failed to initialize VideoWriter for {self.output_path}")
        self.backend = "opencv-mp4v"

    def write(self, frame_bgr: np.ndarray) -> None:
        """Write a single BGR frame."""
        if self._closed:
            raise RuntimeError("Cannot write to a closed H264VideoWriter.")

        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))

        if self._proc is not None and self._proc.stdin is not None:
            if self._even_w != self.width or self._even_h != self.height:
                frame_bgr = cv2.copyMakeBorder(
                    frame_bgr,
                    0,
                    self._even_h - self.height,
                    0,
                    self._even_w - self.width,
                    cv2.BORDER_CONSTANT,
                    value=(0, 0, 0),
                )
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
                self._frames_written += 1
            except BrokenPipeError as exc:
                stderr_msg = ""
                if self._proc.stderr:
                    stderr_msg = self._proc.stderr.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"FFmpeg video encoding pipe broke: {stderr_msg}") from exc
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)
            self._frames_written += 1

    def close(self) -> None:
        """Finalize video stream and release resources."""
        if self._closed:
            return
        self._closed = True

        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                _, stderr_data = self._proc.communicate(timeout=120)
                if self._proc.returncode != 0:
                    err_txt = stderr_data.decode("utf-8", errors="ignore") if stderr_data else ""
                    raise RuntimeError(f"FFmpeg exited with code {self._proc.returncode}: {err_txt}")
            finally:
                self._proc = None

        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "H264VideoWriter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            self.close()
        except Exception as close_exc:
            if exc_type is None:
                raise close_exc
            logger.error("Error while closing H264VideoWriter: %s", close_exc)


def resolve_vehicle_model_path() -> Tuple[Optional[Path], str]:
    """Find an existing YOLO11 vehicle model weight file in models/."""
    candidates = [
        MODELS_DIR / "yolo11n.pt",
        MODELS_DIR / "yolov11n.pt",
        MODELS_DIR / "yolo11s.pt",
        MODELS_DIR / "yolov11s.pt",
    ]
    for path in candidates:
        if path.exists() and path.is_file() and path.stat().st_size > 1024:
            return path, f"Found model weights: {path.name}"
    return None, (
        "No YOLO11 vehicle model found in `models/` (expected `yolo11n.pt` or `yolov11n.pt`)."
    )


def resolve_pothole_model_path(custom_path: Optional[str | Path] = None) -> Tuple[Optional[Path], str]:
    """Find a custom pothole detection YOLO weight file."""
    if custom_path:
        p = Path(custom_path)
        if p.exists() and p.is_file() and p.stat().st_size > 1024:
            return p, f"Using custom pothole model: {p.name}"
        return None, f"Specified pothole model path does not exist: {p}"

    candidates = [
        MODELS_DIR / "best.pt",
        MODELS_DIR / "pothole_best.pt",
        MODELS_DIR / "pothole.pt",
    ]
    for path in candidates:
        if path.exists() and path.is_file() and path.stat().st_size > 1024:
            return path, f"Found pothole weights: {path.name}"

    return None, (
        "Custom pothole model `models/best.pt` was not found. "
        "Please place a trained pothole YOLO `.pt` file in `models/best.pt` or upload one in the UI."
    )


def download_yolo11_weights(target_name: str = "yolo11n.pt") -> Path:
    """Download official Ultralytics YOLO11 weights into the models/ folder."""
    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / target_name
    if dest.exists() and dest.stat().st_size > 1024:
        return dest

    # Ultralytics accepts 'yolo11n.pt' and downloads to CWD if given a bare filename.
    canonical = "yolo11n.pt" if target_name == "yolov11n.pt" else target_name
    cwd_before = Path.cwd()
    try:
        os.chdir(MODELS_DIR)
        YOLO(canonical)
        downloaded = MODELS_DIR / canonical
        if target_name != canonical and downloaded.exists() and not dest.exists():
            shutil.copy2(downloaded, dest)
    finally:
        os.chdir(cwd_before)

    if not dest.exists():
        raise FileNotFoundError(f"Failed to download YOLO11 weights to {dest}")
    return dest


def load_yolo_model(model_path: str | Path) -> Any:
    """Load an Ultralytics YOLO model from disk with clear error reporting."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "The `ultralytics` package is not installed. Run `pip install ultralytics`."
        ) from exc

    return YOLO(str(path))
