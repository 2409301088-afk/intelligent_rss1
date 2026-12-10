"""Traffic density estimation and time-series analysis from real detection/tracking data."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.vehicle_counting import VehicleCountingResult
from src.vehicle_detection import VEHICLE_DISPLAY_NAMES, VehicleDetectionResult


@dataclass
class TrafficThresholds:
    """Configurable thresholds for classifying traffic density."""

    low_max_avg_per_frame: float = 3.0
    medium_max_avg_per_frame: float = 7.0
    interval_seconds: float = 5.0

    def classify(self, avg_vehicles_per_frame: float) -> str:
        if avg_vehicles_per_frame <= self.low_max_avg_per_frame:
            return "Low"
        if avg_vehicles_per_frame <= self.medium_max_avg_per_frame:
            return "Medium"
        return "High"


@dataclass
class TrafficAnalysisResult:
    """Structured traffic analysis computed from actual video processing outputs."""

    analyzed_at: str
    input_video_path: str
    source_module: str
    count_basis: str
    video_duration_s: float
    processed_frames: int
    total_vehicles: int
    class_distribution: Dict[str, int] = field(default_factory=dict)
    class_percentages: Dict[str, float] = field(default_factory=dict)
    avg_vehicles_per_frame: float = 0.0
    peak_vehicles_in_frame: int = 0
    vehicles_per_minute: Optional[float] = None
    density_level: str = "Low"
    thresholds: TrafficThresholds = field(default_factory=TrafficThresholds)
    time_interval_records: List[Dict[str, Any]] = field(default_factory=list)
    per_frame_series: List[Dict[str, Any]] = field(default_factory=list)
    summary_text: str = ""
    limitations: List[str] = field(default_factory=list)


def analyze_traffic(
    counting_result: Optional[VehicleCountingResult] = None,
    detection_result: Optional[VehicleDetectionResult] = None,
    thresholds: Optional[TrafficThresholds] = None,
) -> TrafficAnalysisResult:
    """Compute traffic density, class breakdown, and time-interval metrics."""
    if counting_result is None and detection_result is None:
        raise ValueError(
            "No vehicle detection or tracking results available. "
            "Run Vehicle Counting & Tracking or Vehicle Detection first."
        )

    if thresholds is None:
        thresholds = TrafficThresholds()

    if thresholds.low_max_avg_per_frame >= thresholds.medium_max_avg_per_frame:
        raise ValueError(
            "Threshold error: Low threshold must be strictly less than Medium threshold."
        )

    interval_s = max(1.0, float(thresholds.interval_seconds))
    display_classes = list(VEHICLE_DISPLAY_NAMES.values())

    if counting_result is not None:
        source_module = "Vehicle Counting & Tracking (YOLO11 + ByteTrack)"
        count_basis = "Unique Tracked Vehicles"
        input_video_path = counting_result.input_video_path
        records = counting_result.per_frame_records
        class_distribution = {
            cls: int(counting_result.unique_by_class.get(cls, 0)) for cls in display_classes
        }
        total_vehicles = int(counting_result.unique_vehicle_count)
        processed_frames = counting_result.processed_frames
        active_key = "active_vehicles"
    else:
        assert detection_result is not None
        source_module = "Vehicle Detection (YOLO11)"
        count_basis = "Frame-Level Vehicle Detections"
        input_video_path = detection_result.input_video_path
        records = detection_result.per_frame_records
        class_distribution = {
            cls: int(detection_result.class_counts.get(cls, 0)) for cls in display_classes
        }
        total_vehicles = int(detection_result.total_detections)
        processed_frames = detection_result.processed_frames
        active_key = "total_vehicles"

    if not records:
        raise ValueError("Source processing result contains no frame-level records.")

    timestamps = [float(r["timestamp_s"]) for r in records]
    active_counts = [int(r[active_key]) for r in records]
    max_t = max(timestamps) if timestamps else 0.0
    video_duration_s = max(
        max_t,
        (counting_result.video_metadata.duration_seconds if counting_result else detection_result.video_metadata.duration_seconds),
    )

    avg_per_frame = float(np.mean(active_counts)) if active_counts else 0.0
    peak_in_frame = int(np.max(active_counts)) if active_counts else 0
    density_level = thresholds.classify(avg_per_frame)

    vehicles_per_minute: Optional[float] = None
    if counting_result is not None and video_duration_s > 0:
        vehicles_per_minute = round((total_vehicles / video_duration_s) * 60.0, 2)

    dist_sum = sum(class_distribution.values())
    class_percentages = {
        cls: round((cnt / dist_sum) * 100.0, 1) if dist_sum > 0 else 0.0
        for cls, cnt in class_distribution.items()
    }

    # Build time-interval bins
    n_bins = max(1, int(math.ceil((max_t + 1e-6) / interval_s)))
    time_interval_records: List[Dict[str, Any]] = []
    prev_cum_unique = 0

    for b in range(n_bins):
        start_s = b * interval_s
        end_s = (b + 1) * interval_s
        if b < n_bins - 1:
            bin_recs = [r for r in records if start_s <= float(r["timestamp_s"]) < end_s]
        else:
            bin_recs = [r for r in records if start_s <= float(r["timestamp_s"]) <= end_s + 1e-6]

        if not bin_recs:
            continue

        bin_active = [int(r[active_key]) for r in bin_recs]
        bin_avg = float(np.mean(bin_active))
        bin_peak = int(np.max(bin_active))
        bin_density = thresholds.classify(bin_avg)

        entry: Dict[str, Any] = {
            "interval": f"{start_s:.0f}s - {end_s:.0f}s",
            "start_s": round(start_s, 1),
            "end_s": round(end_s, 1),
            "frames_analyzed": len(bin_recs),
            "avg_active_vehicles": round(bin_avg, 2),
            "peak_vehicles": bin_peak,
            "density_level": bin_density,
        }

        if counting_result is not None:
            cum_end = int(bin_recs[-1].get("cumulative_unique_vehicles", prev_cum_unique))
            entry["new_unique_vehicles"] = max(0, cum_end - prev_cum_unique)
            prev_cum_unique = cum_end

        for cls in display_classes:
            entry[f"avg_{cls.lower()}"] = round(
                float(np.mean([int(r.get(cls, 0)) for r in bin_recs])), 2
            )

        time_interval_records.append(entry)

    per_frame_series = [
        {
            "frame": r["frame"],
            "timestamp_s": r["timestamp_s"],
            "active_vehicles": int(r[active_key]),
            **{cls: int(r.get(cls, 0)) for cls in display_classes},
        }
        for r in records
    ]

    dominant_cls = max(class_distribution.items(), key=lambda kv: kv[1])[0] if dist_sum > 0 else "None"
    dominant_cnt = class_distribution.get(dominant_cls, 0)

    flow_note = (
        f" Estimated traffic flow rate is {vehicles_per_minute:.1f} unique vehicles/minute."
        if vehicles_per_minute is not None
        else ""
    )
    summary_text = (
        f"Analyzed {processed_frames} frames (~{video_duration_s:.1f}s) from {source_module}. "
        f"Overall traffic density is categorized as {density_level} based on an average of "
        f"{avg_per_frame:.2f} concurrent vehicles per frame (peak: {peak_in_frame}). "
        f"Total {count_basis.lower()}: {total_vehicles}, led by {dominant_cls} ({dominant_cnt})."
        f"{flow_note}"
    )

    limitations = [
        "Traffic density thresholds (Low / Medium / High) depend on road geometry, number of visible lanes, camera field-of-view, and mounting angle.",
        "Heavy occlusion or night-time glare can cause missed detections and underestimate concurrent vehicle density.",
        "Short video clips (< 30s) may reflect momentary platoons rather than sustained road congestion.",
    ]
    if counting_result is None:
        limitations.append(
            "Counts are based on frame-level detections because ByteTrack counting has not been run yet; run Vehicle Counting & Tracking for unique vehicle totals."
        )

    return TrafficAnalysisResult(
        analyzed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        input_video_path=input_video_path,
        source_module=source_module,
        count_basis=count_basis,
        video_duration_s=round(video_duration_s, 2),
        processed_frames=processed_frames,
        total_vehicles=total_vehicles,
        class_distribution=class_distribution,
        class_percentages=class_percentages,
        avg_vehicles_per_frame=round(avg_per_frame, 2),
        peak_vehicles_in_frame=peak_in_frame,
        vehicles_per_minute=vehicles_per_minute,
        density_level=density_level,
        thresholds=thresholds,
        time_interval_records=time_interval_records,
        per_frame_series=per_frame_series,
        summary_text=summary_text,
        limitations=limitations,
    )
