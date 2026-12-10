"""Pothole detection module for images and videos using custom trained YOLO weights."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.vehicle_counting import reset_tracker_state
from src.vehicle_detection import draw_detection_box
from src.video_utils import (
    H264VideoWriter,
    OUTPUT_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    VideoMetadata,
    validate_video_file,
)

POTHOLE_BOX_COLOR: Tuple[int, int, int] = (38, 92, 249)  # High-visibility orange-red (BGR)

POTHOLE_TRAINING_GUIDE = """
### How to Add or Train a Pothole Detection Model (`best.pt`)

General COCO weights (`yolo11n.pt`) are trained on 80 everyday object classes (cars, buses, people, etc.) and **cannot detect road potholes**. To enable real pothole detection:

1. **Option A — Use Pre-Trained Pothole YOLO Weights:**
   - Download or export a custom YOLO11/YOLOv8 pothole detection `.pt` file (trained on datasets such as *RDD2022*, *Roboflow Pothole Dataset*, or *Kaggle Pothole Detection*).
   - Place the file at `models/best.pt` (or upload it directly via the Pothole Detection page).

2. **Option B — Train Your Own YOLO11 Pothole Model (Python / CLI):**
   ```powershell
   # Prepare a YOLO-format dataset with data.yaml (classes: ['pothole'])
   yolo detect train model=yolo11n.pt data=path/to/pothole_data.yaml epochs=50 imgsz=640
   # Copy runs/detect/train/weights/best.pt -> models/best.pt
   ```
"""


@dataclass
class PotholeImageResult:
    """Structured output from pothole detection on a single road image."""

    input_image_path: str
    output_image_path: str
    processed_at: str
    processing_time_s: float
    image_width: int
    image_height: int
    conf_threshold: float
    pothole_count: int
    avg_confidence: float
    detections: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class PotholeVideoResult:
    """Structured output from pothole detection on a road video."""

    input_video_path: str
    output_video_path: str
    video_metadata: VideoMetadata
    processed_at: str
    processing_time_s: float
    total_frames_read: int
    processed_frames: int
    frame_skip: int
    effective_fps: float
    conf_threshold: float
    total_frame_detections: int
    unique_tracked_potholes: int
    max_potholes_in_frame: int
    avg_confidence: float
    per_frame_records: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    encoder_backend: str = ""


def validate_pothole_model(model: Any) -> Tuple[bool, str]:
    """Verify the loaded YOLO model is not a standard COCO vehicle-only model."""
    names_obj = getattr(model, "names", None)
    if not names_obj:
        return True, "Loaded custom YOLO model."

    if isinstance(names_obj, dict):
        class_names = [str(v).lower() for v in names_obj.values()]
    elif isinstance(names_obj, (list, tuple)):
        class_names = [str(v).lower() for v in names_obj]
    else:
        return True, "Loaded custom YOLO model."

    has_pothole_like = any(
        any(tok in name for tok in ("pothole", "crack", "damage", "hole", "road_defect", "distress"))
        for name in class_names
    )
    looks_like_coco80 = (
        len(class_names) == 80 and "person" in class_names and "car" in class_names and not has_pothole_like
    )
    if looks_like_coco80:
        return False, (
            "The selected model contains standard 80-class COCO labels (person, car, etc.) "
            "and does NOT include a pothole class. Please load custom pothole weights (best.pt)."
        )
    return True, f"Validated custom model classes: {', '.join(class_names[:10])}"


def detect_potholes_in_image(
    image_path: str | Path,
    model: Any,
    output_path: Optional[str | Path] = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    imgsz: int = 640,
) -> PotholeImageResult:
    """Detect potholes in a road image and save the annotated output image."""
    start_time = time.perf_counter()
    in_path = Path(image_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Image file not found: {in_path}")
    if in_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension '{in_path.suffix}'. Supported: JPG, PNG, BMP, WEBP."
        )
    if model is None:
        raise ValueError("Pothole detection model is not loaded.")

    is_valid_model, msg = validate_pothole_model(model)
    if not is_valid_model:
        raise ValueError(msg)

    frame = cv2.imread(str(in_path))
    if frame is None:
        raise ValueError(f"OpenCV could not decode image: {in_path}")

    h, w = frame.shape[:2]
    if output_path is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"pothole_image_{stamp}.jpg"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=frame,
        conf=float(conf_threshold),
        iou=float(iou_threshold),
        imgsz=int(imgsz),
        verbose=False,
    )

    annotated = frame.copy()
    detections: List[Dict[str, Any]] = []
    confidences: List[float] = []
    names_map = getattr(model, "names", {}) or {}

    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy()

        for idx, (box_coords, cls_id, conf) in enumerate(zip(xyxy_arr, cls_arr, conf_arr), start=1):
            x1, y1, x2, y2 = [int(round(v)) for v in box_coords]
            conf_val = float(conf)
            cls_label = str(names_map.get(int(cls_id), "Pothole")).title()
            draw_detection_box(
                annotated,
                (x1, y1, x2, y2),
                f"{cls_label} #{idx} {conf_val:.2f}",
                POTHOLE_BOX_COLOR,
            )
            confidences.append(conf_val)
            detections.append(
                {
                    "id": idx,
                    "label": cls_label,
                    "confidence": round(conf_val, 4),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "area_px": max(0, (x2 - x1) * (y2 - y1)),
                }
            )

    # HUD banner
    cv2.rectangle(annotated, (10, 10), (310, 44), (15, 23, 42), -1)
    cv2.putText(
        annotated,
        f"Potholes Detected: {len(detections)}",
        (20, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (241, 245, 249),
        2,
        cv2.LINE_AA,
    )

    if not cv2.imwrite(str(output_path), annotated):
        raise RuntimeError(f"Failed to save annotated image to {output_path}")

    warnings: List[str] = []
    if len(detections) == 0:
        warnings.append("No potholes detected in this image at the selected confidence threshold.")

    elapsed = time.perf_counter() - start_time
    return PotholeImageResult(
        input_image_path=str(in_path),
        output_image_path=str(output_path),
        processed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        processing_time_s=round(elapsed, 2),
        image_width=w,
        image_height=h,
        conf_threshold=conf_threshold,
        pothole_count=len(detections),
        avg_confidence=round(float(np.mean(confidences)) if confidences else 0.0, 4),
        detections=detections,
        warnings=warnings,
    )


def detect_potholes_in_video(
    video_path: str | Path,
    model: Any,
    output_path: Optional[str | Path] = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    imgsz: int = 640,
    frame_skip: int = 1,
    fps_override: Optional[float] = None,
    max_frames: Optional[int] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> PotholeVideoResult:
    """Detect and track potholes across road video frames and save an H.264 MP4."""
    start_time = time.perf_counter()
    meta = validate_video_file(video_path)
    if not meta.valid:
        raise ValueError(meta.error)
    if model is None:
        raise ValueError("Pothole detection model is not loaded.")

    is_valid_model, msg = validate_pothole_model(model)
    if not is_valid_model:
        raise ValueError(msg)

    frame_skip = max(1, int(frame_skip))
    base_fps = float(fps_override) if fps_override and fps_override > 0 else meta.fps
    effective_fps = max(1.0, base_fps / frame_skip)

    if output_path is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"pothole_video_{stamp}.mp4"
    output_path = Path(output_path)

    warnings: List[str] = []
    if meta.fps_is_fallback and not fps_override:
        warnings.append(
            f"Input video FPS metadata was invalid; defaulted to {meta.fps:.1f} FPS."
        )

    reset_tracker_state(model)
    names_map = getattr(model, "names", {}) or {}
    unique_ids: set[int] = set()
    confidences: List[float] = []
    per_frame_records: List[Dict[str, Any]] = []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total_est = meta.frame_count if meta.frame_count > 0 else 0
    if max_frames and total_est > 0:
        total_est = min(total_est, max_frames)

    frames_read = 0
    processed_frames = 0
    total_frame_detections = 0
    max_in_frame = 0
    encoder_backend = ""

    try:
        with H264VideoWriter(output_path, effective_fps, meta.width, meta.height) as writer:
            encoder_backend = writer.backend
            while True:
                if max_frames and frames_read >= max_frames:
                    break
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if frames_read % frame_skip != 0:
                    frames_read += 1
                    continue

                timestamp_s = frames_read / base_fps
                results = model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=float(conf_threshold),
                    iou=float(iou_threshold),
                    imgsz=int(imgsz),
                    verbose=False,
                )

                annotated = frame.copy()
                frame_potholes = 0

                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes
                    xyxy_arr = boxes.xyxy.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)
                    conf_arr = boxes.conf.cpu().numpy()
                    id_arr = (
                        boxes.id.cpu().numpy().astype(int)
                        if boxes.id is not None
                        else np.full(len(cls_arr), -1, dtype=int)
                    )

                    for box_coords, cls_id, conf, track_id in zip(
                        xyxy_arr, cls_arr, conf_arr, id_arr
                    ):
                        x1, y1, x2, y2 = [int(round(v)) for v in box_coords]
                        conf_val = float(conf)
                        tid = int(track_id)
                        cls_label = str(names_map.get(int(cls_id), "Pothole")).title()
                        if tid >= 0:
                            unique_ids.add(tid)
                            label = f"ID {tid} | {cls_label} {conf_val:.2f}"
                        else:
                            label = f"{cls_label} {conf_val:.2f}"

                        draw_detection_box(annotated, (x1, y1, x2, y2), label, POTHOLE_BOX_COLOR)
                        confidences.append(conf_val)
                        frame_potholes += 1
                        total_frame_detections += 1

                max_in_frame = max(max_in_frame, frame_potholes)
                per_frame_records.append(
                    {
                        "frame": frames_read,
                        "timestamp_s": round(timestamp_s, 3),
                        "potholes_in_frame": frame_potholes,
                        "cumulative_unique_potholes": len(unique_ids),
                    }
                )

                cv2.rectangle(annotated, (10, 10), (410, 48), (15, 23, 42), -1)
                cv2.putText(
                    annotated,
                    f"Potholes Now: {frame_potholes} | Unique: {len(unique_ids)}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (241, 245, 249),
                    2,
                    cv2.LINE_AA,
                )

                writer.write(annotated)
                processed_frames += 1
                frames_read += 1

                if progress_callback and (processed_frames % 5 == 0 or processed_frames == 1):
                    ratio = min(1.0, frames_read / total_est) if total_est > 0 else 0.5
                    progress_callback(
                        ratio,
                        f"Detecting potholes: frame {frames_read}"
                        + (f" / {total_est}" if total_est > 0 else ""),
                    )
    finally:
        cap.release()
        reset_tracker_state(model)

    if processed_frames == 0:
        raise RuntimeError("No frames were processed from the uploaded video.")

    if total_frame_detections == 0:
        warnings.append("No potholes detected in this video at the selected confidence threshold.")

    elapsed = time.perf_counter() - start_time
    if progress_callback:
        progress_callback(1.0, "Pothole video analysis completed.")

    return PotholeVideoResult(
        input_video_path=str(video_path),
        output_video_path=str(output_path),
        video_metadata=meta,
        processed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        processing_time_s=round(elapsed, 2),
        total_frames_read=frames_read,
        processed_frames=processed_frames,
        frame_skip=frame_skip,
        effective_fps=round(effective_fps, 2),
        conf_threshold=conf_threshold,
        total_frame_detections=total_frame_detections,
        unique_tracked_potholes=len(unique_ids),
        max_potholes_in_frame=max_in_frame,
        avg_confidence=round(float(np.mean(confidences)) if confidences else 0.0, 4),
        per_frame_records=per_frame_records,
        warnings=warnings,
        encoder_backend=encoder_backend,
    )
