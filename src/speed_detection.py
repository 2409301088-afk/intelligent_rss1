"""Vehicle speed estimation module using YOLO11, ByteTrack, and OpenCV calibration."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.vehicle_counting import reset_tracker_state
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
class SpeedCalibrationConfig:
    """Camera/road calibration settings for converting pixel motion to meters."""

    mode: str = "uncalibrated"  # "linear", "perspective", or "uncalibrated"
    known_distance_m: float = 0.0
    pixel_distance: float = 0.0
    line_point_1: Optional[Tuple[float, float]] = None
    line_point_2: Optional[Tuple[float, float]] = None
    src_points: Optional[List[Tuple[float, float]]] = None  # 4 image points (TL, TR, BR, BL)
    real_width_m: float = 0.0
    real_length_m: float = 0.0
    fps_override: Optional[float] = None
    camera_height_m: Optional[float] = None
    camera_tilt_deg: Optional[float] = None

    @property
    def is_calibrated(self) -> bool:
        if self.mode == "linear":
            return self.meters_per_pixel is not None and self.meters_per_pixel > 0
        if self.mode == "perspective":
            return (
                self.src_points is not None
                and len(self.src_points) == 4
                and self.real_width_m > 0
                and self.real_length_m > 0
            )
        return False

    @property
    def meters_per_pixel(self) -> Optional[float]:
        if self.mode != "linear" or self.known_distance_m <= 0:
            return None
        px_dist = self.pixel_distance
        if (px_dist <= 0) and self.line_point_1 and self.line_point_2:
            px_dist = math.hypot(
                self.line_point_2[0] - self.line_point_1[0],
                self.line_point_2[1] - self.line_point_1[1],
            )
        if px_dist <= 0:
            return None
        return float(self.known_distance_m) / float(px_dist)

    def build_homography(self) -> Optional[np.ndarray]:
        """Compute 3x3 perspective transform matrix from image pixels to ground meters."""
        if self.mode != "perspective" or not self.is_calibrated or self.src_points is None:
            return None
        src = np.array(self.src_points, dtype=np.float32)
        dst = np.array(
            [
                [0.0, 0.0],
                [float(self.real_width_m), 0.0],
                [float(self.real_width_m), float(self.real_length_m)],
                [0.0, float(self.real_length_m)],
            ],
            dtype=np.float32,
        )
        # Ensure non-degenerate quadrilateral
        if cv2.contourArea(src) < 100.0:
            raise ValueError(
                "Perspective calibration points form a degenerate or too-small polygon."
            )
        return cv2.getPerspectiveTransform(src, dst)


@dataclass
class SpeedDetectionResult:
    """Structured output from vehicle speed estimation."""

    input_video_path: str
    output_video_path: str
    video_metadata: VideoMetadata
    processed_at: str
    processing_time_s: float
    total_frames_read: int
    processed_frames: int
    frame_skip: int
    effective_fps: float
    fps_used: float
    calibration_mode: str
    is_calibrated: bool
    calibration_summary: str
    tracked_vehicle_count: int
    vehicles_with_speed: int
    average_speed_kmh: Optional[float]
    median_speed_kmh: Optional[float]
    max_speed_kmh: Optional[float]
    average_uncalibrated_px_s: Optional[float] = None
    vehicle_speed_table: List[Dict[str, Any]] = field(default_factory=list)
    per_frame_records: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    encoder_backend: str = ""


def _transform_point_to_meters(
    pt: Tuple[float, float],
    calibration: SpeedCalibrationConfig,
    homography: Optional[np.ndarray],
) -> Tuple[float, float]:
    """Map an image pixel point (x, y) to ground-plane meters (or pixels if uncalibrated)."""
    if calibration.mode == "perspective" and homography is not None:
        arr = np.array([[[pt[0], pt[1]]]], dtype=np.float32)
        warped = cv2.perspectiveTransform(arr, homography)[0][0]
        return float(warped[0]), float(warped[1])
    if calibration.mode == "linear" and calibration.meters_per_pixel is not None:
        mpp = calibration.meters_per_pixel
        return float(pt[0]) * mpp, float(pt[1]) * mpp
    return float(pt[0]), float(pt[1])


def _point_in_calibration_zone(
    pt: Tuple[float, float], src_points: Optional[List[Tuple[float, float]]]
) -> bool:
    """Check whether an image point lies near/inside the perspective calibration quad."""
    if not src_points or len(src_points) != 4:
        return True
    poly = np.array(src_points, dtype=np.float32)
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= -25.0


def run_speed_detection(
    video_path: str | Path,
    model: Any,
    calibration: Optional[SpeedCalibrationConfig] = None,
    output_path: Optional[str | Path] = None,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    imgsz: int = 640,
    frame_skip: int = 1,
    smoothing_window: int = 5,
    min_dt_seconds: float = 0.20,
    max_plausible_kmh: float = 200.0,
    min_track_samples: int = 3,
    draw_calibration_overlay: bool = True,
    max_frames: Optional[int] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> SpeedDetectionResult:
    """Estimate vehicle speeds using YOLO11 + ByteTrack + calibrated displacement."""
    start_time = time.perf_counter()
    meta = validate_video_file(video_path)
    if not meta.valid:
        raise ValueError(meta.error)
    if model is None:
        raise ValueError("YOLO model is not loaded.")

    if calibration is None:
        calibration = SpeedCalibrationConfig(mode="uncalibrated")

    homography: Optional[np.ndarray] = None
    if calibration.mode == "perspective" and calibration.is_calibrated:
        homography = calibration.build_homography()

    frame_skip = max(1, int(frame_skip))
    base_fps = (
        float(calibration.fps_override)
        if calibration.fps_override and calibration.fps_override > 0
        else meta.fps
    )
    effective_fps = max(1.0, base_fps / frame_skip)

    if output_path is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"speed_estimation_{stamp}.mp4"
    output_path = Path(output_path)

    warnings: List[str] = []
    if meta.fps_is_fallback and not calibration.fps_override:
        warnings.append(
            f"Input video FPS metadata was invalid; defaulted to {meta.fps:.1f} FPS. "
            "Provide an exact FPS in calibration for reliable timing."
        )

    is_calibrated = calibration.is_calibrated
    if not is_calibrated:
        calibration_summary = (
            "Uncalibrated mode: no real-world distance/perspective mapping provided. "
            "Displaying uncalibrated pixel motion (px/s) only."
        )
        warnings.append(
            "Calibration is not configured. Reported motion values are UNCALIBRATED pixel-speed "
            "estimates (px/s), not accurate real-world km/h."
        )
    elif calibration.mode == "linear":
        mpp = calibration.meters_per_pixel or 0.0
        calibration_summary = (
            f"Linear calibration: {calibration.known_distance_m:.2f} m mapped to "
            f"{calibration.known_distance_m / mpp:.1f} px ({mpp:.5f} m/px) at {base_fps:.2f} FPS."
        )
    else:
        calibration_summary = (
            f"Perspective homography: {calibration.real_width_m:.2f} m x "
            f"{calibration.real_length_m:.2f} m ground plane at {base_fps:.2f} FPS."
        )

    reset_tracker_state(model)
    target_classes = list(VEHICLE_CLASS_IDS.keys())

    # History of (timestamp_s, x_world_or_px, y_world_or_px, x_px, y_px) per track ID
    pos_history: Dict[int, Deque[Tuple[float, float, float, float, float]]] = defaultdict(
        lambda: deque(maxlen=max(6, smoothing_window * 2))
    )
    raw_speed_history: Dict[int, Deque[float]] = defaultdict(
        lambda: deque(maxlen=max(3, smoothing_window))
    )
    ema_speed: Dict[int, float] = {}
    all_filtered_speeds: Dict[int, List[float]] = defaultdict(list)
    track_total_dist: Dict[int, float] = defaultdict(float)
    track_prev_world: Dict[int, Tuple[float, float]] = {}
    track_first_t: Dict[int, float] = {}
    track_last_t: Dict[int, float] = {}
    track_classes: Dict[int, Counter[str]] = defaultdict(Counter)
    track_frames_seen: Dict[int, int] = defaultdict(int)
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
    ema_alpha = 0.35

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

                # Draw calibration reference overlay if requested
                if draw_calibration_overlay and is_calibrated:
                    if calibration.mode == "perspective" and calibration.src_points:
                        pts = np.array(calibration.src_points, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(annotated, [pts], True, (34, 197, 94), 2, cv2.LINE_AA)
                    elif (
                        calibration.mode == "linear"
                        and calibration.line_point_1
                        and calibration.line_point_2
                    ):
                        p1 = (int(calibration.line_point_1[0]), int(calibration.line_point_1[1]))
                        p2 = (int(calibration.line_point_2[0]), int(calibration.line_point_2[1]))
                        cv2.line(annotated, p1, p2, (34, 197, 94), 2, cv2.LINE_AA)

                frame_speeds: List[float] = []
                active_count = 0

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
                        # Bottom-center ground contact point
                        anchor_x = (x1 + x2) / 2.0
                        anchor_y = float(y2)
                        tid = int(track_id)
                        active_count += 1
                        color = VEHICLE_COLORS.get(cls_name, (59, 130, 246))
                        display_name = VEHICLE_DISPLAY_NAMES.get(cls_name, cls_name.title())

                        speed_label = ""
                        if tid >= 0:
                            track_classes[tid][cls_name] += 1
                            track_frames_seen[tid] += 1
                            if tid not in track_first_t:
                                track_first_t[tid] = timestamp_s
                            track_last_t[tid] = timestamp_s

                            wx, wy = _transform_point_to_meters(
                                (anchor_x, anchor_y), calibration, homography
                            )
                            in_zone = (
                                _point_in_calibration_zone((anchor_x, anchor_y), calibration.src_points)
                                if calibration.mode == "perspective"
                                else True
                            )

                            if tid in track_prev_world and in_zone:
                                step_dist = math.hypot(
                                    wx - track_prev_world[tid][0],
                                    wy - track_prev_world[tid][1],
                                )
                                # Filter tiny sub-pixel jitter from total path accumulation
                                if (is_calibrated and step_dist > 0.05) or (
                                    not is_calibrated and step_dist > 1.5
                                ):
                                    track_total_dist[tid] += step_dist
                            if in_zone:
                                track_prev_world[tid] = (wx, wy)
                                pos_history[tid].append((timestamp_s, wx, wy, anchor_x, anchor_y))

                            # Look back across window for a reference sample with dt >= min_dt_seconds
                            hist = pos_history[tid]
                            ref_sample = None
                            for candidate in hist:
                                if (timestamp_s - candidate[0]) >= min_dt_seconds:
                                    ref_sample = candidate
                                    break
                            if ref_sample is None and len(hist) >= 2:
                                candidate = hist[0]
                                if (timestamp_s - candidate[0]) > 1e-4:
                                    ref_sample = candidate

                            if ref_sample is not None and in_zone:
                                dt = timestamp_s - ref_sample[0]
                                px_disp = math.hypot(anchor_x - ref_sample[3], anchor_y - ref_sample[4])
                                world_disp = math.hypot(wx - ref_sample[1], wy - ref_sample[2])

                                if dt > 1e-4:
                                    if px_disp < 2.5:
                                        inst_val = 0.0
                                    elif is_calibrated:
                                        inst_val = (world_disp / dt) * 3.6
                                    else:
                                        inst_val = world_disp / dt  # px/s

                                    # Spike rejection
                                    valid_sample = (
                                        (inst_val <= max_plausible_kmh)
                                        if is_calibrated
                                        else (inst_val <= 2500.0)
                                    )
                                    if valid_sample:
                                        raw_speed_history[tid].append(inst_val)
                                        med_val = float(np.median(raw_speed_history[tid]))
                                        prev_ema = ema_speed.get(tid, med_val)
                                        smoothed = ema_alpha * med_val + (1.0 - ema_alpha) * prev_ema
                                        ema_speed[tid] = smoothed
                                        all_filtered_speeds[tid].append(smoothed)
                                        frame_speeds.append(smoothed)

                            if tid in ema_speed and len(all_filtered_speeds[tid]) >= 1:
                                val = ema_speed[tid]
                                if is_calibrated:
                                    speed_label = f" | {val:.1f} km/h"
                                else:
                                    speed_label = f" | {val:.0f} px/s (Uncal)"
                            else:
                                speed_label = " | Measuring..."

                            full_label = f"ID {tid} {display_name}{speed_label}"
                        else:
                            full_label = f"{display_name} {float(conf):.2f}"

                        draw_detection_box(annotated, (x1, y1, x2, y2), full_label, color)

                per_frame_records.append(
                    {
                        "frame": frames_read,
                        "timestamp_s": round(timestamp_s, 3),
                        "active_vehicles": active_count,
                        "mean_instant_speed": round(float(np.mean(frame_speeds)), 2)
                        if frame_speeds
                        else None,
                    }
                )

                # HUD banner
                mode_tag = "CALIBRATED" if is_calibrated else "UNCALIBRATED"
                avg_now = f"{np.mean(frame_speeds):.1f} km/h" if (frame_speeds and is_calibrated) else (
                    f"{np.mean(frame_speeds):.0f} px/s" if frame_speeds else "N/A"
                )
                cv2.rectangle(annotated, (10, 10), (470, 48), (15, 23, 42), -1)
                cv2.putText(
                    annotated,
                    f"Speed [{mode_tag}] | Active: {active_count} | Avg: {avg_now}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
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
                        f"Estimating speeds: frame {frames_read}"
                        + (f" / {total_est}" if total_est > 0 else ""),
                    )
    finally:
        cap.release()
        reset_tracker_state(model)

    if processed_frames == 0:
        raise RuntimeError("No frames were processed from the uploaded video.")

    vehicle_speed_table: List[Dict[str, Any]] = []
    track_avg_speeds: List[float] = []

    for tid in sorted(track_frames_seen.keys()):
        speeds = all_filtered_speeds.get(tid, [])
        if len(speeds) < min_track_samples:
            continue
        majority_cls = track_classes[tid].most_common(1)[0][0]
        display_cls = VEHICLE_DISPLAY_NAMES.get(majority_cls, majority_cls.title())
        avg_v = float(np.mean(speeds))
        max_v = float(np.max(speeds))
        min_v = float(np.min(speeds))
        dur = max(0.0, track_last_t[tid] - track_first_t[tid])
        track_avg_speeds.append(avg_v)

        row: Dict[str, Any] = {
            "track_id": tid,
            "vehicle_class": display_cls,
            "samples": len(speeds),
            "duration_s": round(dur, 2),
            "calibration_status": "Calibrated" if is_calibrated else "Uncalibrated",
        }
        if is_calibrated:
            row["distance_m"] = round(track_total_dist[tid], 2)
            row["avg_speed_kmh"] = round(avg_v, 2)
            row["min_speed_kmh"] = round(min_v, 2)
            row["max_speed_kmh"] = round(max_v, 2)
        else:
            row["distance_px"] = round(track_total_dist[tid], 1)
            row["avg_speed_px_s"] = round(avg_v, 1)
            row["min_speed_px_s"] = round(min_v, 1)
            row["max_speed_px_s"] = round(max_v, 1)
        vehicle_speed_table.append(row)

    if not track_avg_speeds:
        warnings.append(
            "No tracked vehicles met the minimum observation threshold for speed calculation."
        )

    elapsed = time.perf_counter() - start_time
    if progress_callback:
        progress_callback(1.0, "Speed estimation completed.")

    return SpeedDetectionResult(
        input_video_path=str(video_path),
        output_video_path=str(output_path),
        video_metadata=meta,
        processed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        processing_time_s=round(elapsed, 2),
        total_frames_read=frames_read,
        processed_frames=processed_frames,
        frame_skip=frame_skip,
        effective_fps=round(effective_fps, 2),
        fps_used=round(base_fps, 2),
        calibration_mode=calibration.mode if is_calibrated else "uncalibrated",
        is_calibrated=is_calibrated,
        calibration_summary=calibration_summary,
        tracked_vehicle_count=len(track_frames_seen),
        vehicles_with_speed=len(vehicle_speed_table),
        average_speed_kmh=round(float(np.mean(track_avg_speeds)), 2)
        if (is_calibrated and track_avg_speeds)
        else None,
        median_speed_kmh=round(float(np.median(track_avg_speeds)), 2)
        if (is_calibrated and track_avg_speeds)
        else None,
        max_speed_kmh=round(float(np.max([r["max_speed_kmh"] for r in vehicle_speed_table])), 2)
        if (is_calibrated and vehicle_speed_table)
        else None,
        average_uncalibrated_px_s=round(float(np.mean(track_avg_speeds)), 1)
        if (not is_calibrated and track_avg_speeds)
        else None,
        vehicle_speed_table=vehicle_speed_table,
        per_frame_records=per_frame_records,
        warnings=warnings,
        encoder_backend=encoder_backend,
    )
