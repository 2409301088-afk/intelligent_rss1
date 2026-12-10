"""Vehicle detection module using Ultralytics YOLO11 and OpenCV."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.video_utils import (
    H264VideoWriter,
    OUTPUT_DIR,
    VideoMetadata,
    validate_video_file,
)

# Standard COCO class IDs for road vehicles
VEHICLE_CLASS_IDS: Dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

VEHICLE_DISPLAY_NAMES: Dict[str, str] = {
    "car": "Car",
    "motorcycle": "Motorcycle",
    "bus": "Bus",
    "truck": "Truck",
    "bicycle": "Bicycle",
}

# BGR colors per vehicle class
VEHICLE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (246, 130, 59),        # Traffic blue
    "motorcycle": (34, 197, 94),  # Safety green
    "bus": (245, 158, 11),        # Amber
    "truck": (239, 68, 68),       # Red-orange
    "bicycle": (168, 85, 247),    # Purple
}


@dataclass
class VehicleDetectionResult:
    """Structured output from a vehicle detection run."""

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
    imgsz: int
    total_detections: int
    class_counts: Dict[str, int] = field(default_factory=dict)
    avg_confidence: float = 0.0
    max_vehicles_in_frame: int = 0
    avg_vehicles_per_frame: float = 0.0
    per_frame_records: List[Dict[str, Any]] = field(default_factory=list)
    detection_records: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    encoder_backend: str = ""


def draw_detection_box(
    frame: np.ndarray,
    xyxy: Tuple[int, int, int, int],
    label: str,
    color: Tuple[int, int, int],
) -> None:
    """Draw a bounding box with a readable filled label banner."""
    x1, y1, x2, y2 = xyxy
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    top_y = max(y1, th + baseline + 6)
    cv2.rectangle(
        frame,
        (x1, top_y - th - baseline - 6),
        (x1 + tw + 8, top_y),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 4, top_y - baseline - 3),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def run_vehicle_detection(
    video_path: str | Path,
    model: Any,
    output_path: Optional[str | Path] = None,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    imgsz: int = 640,
    frame_skip: int = 1,
    fps_override: Optional[float] = None,
    max_frames: Optional[int] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> VehicleDetectionResult:
    """Run YOLO11 vehicle detection on a video and write an H.264 annotated MP4."""
    start_time = time.perf_counter()
    meta = validate_video_file(video_path)
    if not meta.valid:
        raise ValueError(meta.error)

    if model is None:
        raise ValueError("YOLO vehicle detection model is not loaded.")

    frame_skip = max(1, int(frame_skip))
    base_fps = float(fps_override) if fps_override and fps_override > 0 else meta.fps
    effective_fps = max(1.0, base_fps / frame_skip)

    if output_path is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"vehicle_detection_{stamp}.mp4"
    output_path = Path(output_path)

    class_counts: Dict[str, int] = {name: 0 for name in VEHICLE_CLASS_IDS.values()}
    per_frame_records: List[Dict[str, Any]] = []
    detection_records: List[Dict[str, Any]] = []
    confidences: List[float] = []
    warnings: List[str] = []

    if meta.fps_is_fallback and not fps_override:
        warnings.append(
            f"Input video FPS metadata was invalid; defaulted to {meta.fps:.1f} FPS."
        )

    target_classes = list(VEHICLE_CLASS_IDS.keys())
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total_est = meta.frame_count if meta.frame_count > 0 else 0
    if max_frames and total_est > 0:
        total_est = min(total_est, max_frames)

    frames_read = 0
    processed_frames = 0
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
                results = model.predict(
                    source=frame,
                    conf=float(conf_threshold),
                    iou=float(iou_threshold),
                    imgsz=int(imgsz),
                    classes=target_classes,
                    verbose=False,
                )

                annotated = frame.copy()
                frame_class_counts = {name: 0 for name in VEHICLE_CLASS_IDS.values()}
                frame_total = 0

                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes
                    xyxy_arr = boxes.xyxy.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)
                    conf_arr = boxes.conf.cpu().numpy()

                    for box_coords, cls_id, conf in zip(xyxy_arr, cls_arr, conf_arr):
                        cls_name = VEHICLE_CLASS_IDS.get(int(cls_id))
                        if not cls_name:
                            continue
                        x1, y1, x2, y2 = [int(round(v)) for v in box_coords]
                        conf_val = float(conf)
                        color = VEHICLE_COLORS.get(cls_name, (59, 130, 246))
                        display_name = VEHICLE_DISPLAY_NAMES.get(cls_name, cls_name.title())
                        draw_detection_box(
                            annotated,
                            (x1, y1, x2, y2),
                            f"{display_name} {conf_val:.2f}",
                            color,
                        )

                        class_counts[cls_name] += 1
                        frame_class_counts[cls_name] += 1
                        frame_total += 1
                        confidences.append(conf_val)

                        if len(detection_records) < 5000:
                            detection_records.append(
                                {
                                    "frame": frames_read,
                                    "timestamp_s": round(timestamp_s, 3),
                                    "vehicle_class": display_name,
                                    "confidence": round(conf_val, 4),
                                    "x1": x1,
                                    "y1": y1,
                                    "x2": x2,
                                    "y2": y2,
                                }
                            )

                max_in_frame = max(max_in_frame, frame_total)
                per_frame_records.append(
                    {
                        "frame": frames_read,
                        "timestamp_s": round(timestamp_s, 3),
                        "total_vehicles": frame_total,
                        **{VEHICLE_DISPLAY_NAMES[k]: v for k, v in frame_class_counts.items()},
                    }
                )

                # Compact HUD banner
                cv2.rectangle(annotated, (10, 10), (310, 44), (15, 23, 42), -1)
                cv2.putText(
                    annotated,
                    f"Frame {frames_read} | Vehicles: {frame_total}",
                    (20, 33),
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
                        f"Detecting vehicles: frame {frames_read}"
                        + (f" / {total_est}" if total_est > 0 else ""),
                    )
    finally:
        cap.release()

    if processed_frames == 0:
        raise RuntimeError("No frames were processed from the uploaded video.")

    total_detections = sum(class_counts.values())
    if total_detections == 0:
        warnings.append(
            "No vehicles (car, motorcycle, bus, truck, bicycle) were detected at the selected confidence threshold."
        )

    elapsed = time.perf_counter() - start_time
    if progress_callback:
        progress_callback(1.0, "Vehicle detection completed.")

    return VehicleDetectionResult(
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
        imgsz=imgsz,
        total_detections=total_detections,
        class_counts={VEHICLE_DISPLAY_NAMES[k]: v for k, v in class_counts.items()},
        avg_confidence=round(float(np.mean(confidences)) if confidences else 0.0, 4),
        max_vehicles_in_frame=max_in_frame,
        avg_vehicles_per_frame=round(total_detections / processed_frames, 2),
        per_frame_records=per_frame_records,
        detection_records=detection_records,
        warnings=warnings,
        encoder_backend=encoder_backend,
    )
