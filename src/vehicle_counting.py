"""Vehicle counting and tracking module using YOLO11 and ByteTrack."""

from __future__ import annotations

import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.vehicle_detection import (
    VEHICLE_CLASS_IDS,
    VEHICLE_COLORS,
    VEHICLE_DISPLAY_NAMES,
    draw_detection_box,
)
from src.video_utils import (
    H264VideoWriter,
    OUTPUT_DIR,
    VideoMetadata,
    validate_video_file,
)


@dataclass
class VehicleCountingResult:
    """Structured output from YOLO11 + ByteTrack vehicle counting."""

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
    min_track_frames: int
    unique_vehicle_count: int
    raw_ids_observed: int
    unique_by_class: Dict[str, int] = field(default_factory=dict)
    track_table: List[Dict[str, Any]] = field(default_factory=list)
    per_frame_records: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    encoder_backend: str = ""


def reset_tracker_state(model: Any) -> None:
    """Reset Ultralytics predictor/tracker state before starting a new video."""
    if hasattr(model, "predictor") and model.predictor is not None:
        if hasattr(model.predictor, "trackers"):
            model.predictor.trackers = []
        model.predictor = None


def run_vehicle_counting(
    video_path: str | Path,
    model: Any,
    output_path: Optional[str | Path] = None,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    imgsz: int = 640,
    frame_skip: int = 1,
    min_track_frames: int = 3,
    draw_trails: bool = True,
    fps_override: Optional[float] = None,
    max_frames: Optional[int] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> VehicleCountingResult:
    """Track vehicles across frames with ByteTrack and count unique IDs per category."""
    start_time = time.perf_counter()
    meta = validate_video_file(video_path)
    if not meta.valid:
        raise ValueError(meta.error)

    if model is None:
        raise ValueError("YOLO model is not loaded.")

    frame_skip = max(1, int(frame_skip))
    min_track_frames = max(1, int(min_track_frames))
    base_fps = float(fps_override) if fps_override and fps_override > 0 else meta.fps
    effective_fps = max(1.0, base_fps / frame_skip)

    if output_path is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"vehicle_tracking_{stamp}.mp4"
    output_path = Path(output_path)

    warnings: List[str] = []
    if meta.fps_is_fallback and not fps_override:
        warnings.append(
            f"Input video FPS metadata was invalid; defaulted to {meta.fps:.1f} FPS."
        )

    reset_tracker_state(model)
    target_classes = list(VEHICLE_CLASS_IDS.keys())

    # Per-track tracking accumulators
    track_classes: Dict[int, Counter[str]] = defaultdict(Counter)
    track_confs: Dict[int, List[float]] = defaultdict(list)
    track_first_t: Dict[int, float] = {}
    track_last_t: Dict[int, float] = {}
    track_frames_count: Dict[int, int] = defaultdict(int)
    track_trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=25))

    qualified_ids: set[int] = set()
    per_frame_records: List[Dict[str, Any]] = []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total_est = meta.frame_count if meta.frame_count > 0 else 0
    if max_frames and total_est > 0:
        total_est = min(total_est, max_frames)

    frames_read = 0
    processed_frames = 0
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
                    classes=target_classes,
                    verbose=False,
                )

                annotated = frame.copy()
                active_class_counts = {name: 0 for name in VEHICLE_CLASS_IDS.values()}
                active_total = 0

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
                        cls_name = VEHICLE_CLASS_IDS.get(int(cls_id))
                        if not cls_name:
                            continue

                        x1, y1, x2, y2 = [int(round(v)) for v in box_coords]
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)
                        conf_val = float(conf)
                        tid = int(track_id)

                        active_total += 1
                        active_class_counts[cls_name] += 1
                        color = VEHICLE_COLORS.get(cls_name, (59, 130, 246))
                        display_name = VEHICLE_DISPLAY_NAMES.get(cls_name, cls_name.title())

                        if tid >= 0:
                            track_classes[tid][cls_name] += 1
                            track_confs[tid].append(conf_val)
                            track_frames_count[tid] += 1
                            if tid not in track_first_t:
                                track_first_t[tid] = timestamp_s
                            track_last_t[tid] = timestamp_s
                            track_trails[tid].append((cx, cy))

                            if track_frames_count[tid] >= min_track_frames:
                                qualified_ids.add(tid)

                            if draw_trails and len(track_trails[tid]) >= 2:
                                pts = np.array(track_trails[tid], dtype=np.int32).reshape((-1, 1, 2))
                                cv2.polylines(annotated, [pts], False, color, 2, cv2.LINE_AA)

                            label = f"ID {tid} | {display_name} {conf_val:.2f}"
                        else:
                            label = f"{display_name} {conf_val:.2f}"

                        draw_detection_box(annotated, (x1, y1, x2, y2), label, color)

                per_frame_records.append(
                    {
                        "frame": frames_read,
                        "timestamp_s": round(timestamp_s, 3),
                        "active_vehicles": active_total,
                        "cumulative_unique_vehicles": len(qualified_ids),
                        **{VEHICLE_DISPLAY_NAMES[k]: v for k, v in active_class_counts.items()},
                    }
                )

                # HUD overlay
                cv2.rectangle(annotated, (10, 10), (410, 48), (15, 23, 42), -1)
                cv2.putText(
                    annotated,
                    f"Active: {active_total} | Unique Tracked: {len(qualified_ids)}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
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
                        f"Tracking & counting: frame {frames_read}"
                        + (f" / {total_est}" if total_est > 0 else ""),
                    )
    finally:
        cap.release()
        reset_tracker_state(model)

    if processed_frames == 0:
        raise RuntimeError("No frames were processed from the uploaded video.")

    unique_by_class: Dict[str, int] = {
        VEHICLE_DISPLAY_NAMES[k]: 0 for k in VEHICLE_CLASS_IDS.values()
    }
    track_table: List[Dict[str, Any]] = []

    for tid in sorted(qualified_ids):
        majority_cls = track_classes[tid].most_common(1)[0][0]
        display_cls = VEHICLE_DISPLAY_NAMES.get(majority_cls, majority_cls.title())
        unique_by_class[display_cls] = unique_by_class.get(display_cls, 0) + 1
        first_t = track_first_t[tid]
        last_t = track_last_t[tid]
        track_table.append(
            {
                "track_id": tid,
                "vehicle_class": display_cls,
                "frames_tracked": track_frames_count[tid],
                "first_seen_s": round(first_t, 2),
                "last_seen_s": round(last_t, 2),
                "duration_s": round(max(0.0, last_t - first_t), 2),
                "avg_confidence": round(float(np.mean(track_confs[tid])), 3),
            }
        )

    raw_ids_observed = len(track_frames_count)
    if raw_ids_observed == 0:
        warnings.append("No vehicles were tracked in the video.")
    elif len(qualified_ids) < raw_ids_observed:
        dropped = raw_ids_observed - len(qualified_ids)
        warnings.append(
            f"Filtered {dropped} transient track ID(s) seen in fewer than {min_track_frames} frame(s)."
        )

    elapsed = time.perf_counter() - start_time
    if progress_callback:
        progress_callback(1.0, "Vehicle counting and tracking completed.")

    return VehicleCountingResult(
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
        min_track_frames=min_track_frames,
        unique_vehicle_count=len(qualified_ids),
        raw_ids_observed=raw_ids_observed,
        unique_by_class=unique_by_class,
        track_table=track_table,
        per_frame_records=per_frame_records,
        warnings=warnings,
        encoder_backend=encoder_backend,
    )
