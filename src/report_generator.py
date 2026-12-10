"""CSV and PDF report generation from actual road safety analysis results."""

from __future__ import annotations

import csv
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.pothole_detection import PotholeImageResult, PotholeVideoResult
from src.speed_detection import SpeedDetectionResult
from src.traffic_analysis import TrafficAnalysisResult
from src.vehicle_counting import VehicleCountingResult
from src.vehicle_detection import VehicleDetectionResult
from src.video_utils import REPORTS_DIR


@dataclass
class SystemReportBundle:
    """Container holding actual outputs from any executed system modules."""

    detection_result: Optional[VehicleDetectionResult] = None
    counting_result: Optional[VehicleCountingResult] = None
    speed_result: Optional[SpeedDetectionResult] = None
    pothole_image_result: Optional[PotholeImageResult] = None
    pothole_video_result: Optional[PotholeVideoResult] = None
    traffic_result: Optional[TrafficAnalysisResult] = None

    def has_any_data(self) -> bool:
        return any(
            x is not None
            for x in (
                self.detection_result,
                self.counting_result,
                self.speed_result,
                self.pothole_image_result,
                self.pothole_video_result,
                self.traffic_result,
            )
        )


def build_summary_rows(bundle: SystemReportBundle) -> List[Dict[str, str]]:
    """Create flat key-value rows summarizing all executed modules."""
    rows: List[Dict[str, str]] = [
        {"Section": "Report Metadata", "Metric": "Generated At", "Value": time.strftime("%Y-%m-%d %H:%M:%S")},
    ]

    if bundle.detection_result is not None:
        d = bundle.detection_result
        rows.extend(
            [
                {"Section": "Vehicle Detection", "Metric": "Input Video", "Value": Path(d.input_video_path).name},
                {"Section": "Vehicle Detection", "Metric": "Processed Frames", "Value": str(d.processed_frames)},
                {"Section": "Vehicle Detection", "Metric": "Total Frame Detections", "Value": str(d.total_detections)},
                {"Section": "Vehicle Detection", "Metric": "Avg Confidence", "Value": f"{d.avg_confidence:.2%}"},
                {
                    "Section": "Vehicle Detection",
                    "Metric": "Detections by Class",
                    "Value": ", ".join(f"{k}: {v}" for k, v in d.class_counts.items()),
                },
            ]
        )

    if bundle.counting_result is not None:
        c = bundle.counting_result
        rows.extend(
            [
                {"Section": "Vehicle Counting & Tracking", "Metric": "Input Video", "Value": Path(c.input_video_path).name},
                {"Section": "Vehicle Counting & Tracking", "Metric": "Unique Tracked Vehicles", "Value": str(c.unique_vehicle_count)},
                {
                    "Section": "Vehicle Counting & Tracking",
                    "Metric": "Unique Counts by Class",
                    "Value": ", ".join(f"{k}: {v}" for k, v in c.unique_by_class.items()),
                },
            ]
        )

    if bundle.speed_result is not None:
        s = bundle.speed_result
        if s.is_calibrated:
            avg_txt = f"{s.average_speed_kmh:.2f} km/h" if s.average_speed_kmh is not None else "N/A"
            max_txt = f"{s.max_speed_kmh:.2f} km/h" if s.max_speed_kmh is not None else "N/A"
        else:
            avg_txt = (
                f"{s.average_uncalibrated_px_s:.1f} px/s (Uncalibrated)"
                if s.average_uncalibrated_px_s is not None
                else "N/A"
            )
            max_txt = "N/A (Uncalibrated)"
        rows.extend(
            [
                {"Section": "Speed Detection", "Metric": "Calibration Mode", "Value": s.calibration_mode.title()},
                {"Section": "Speed Detection", "Metric": "Calibration Details", "Value": s.calibration_summary},
                {"Section": "Speed Detection", "Metric": "Vehicles With Speed", "Value": str(s.vehicles_with_speed)},
                {"Section": "Speed Detection", "Metric": "Average Speed", "Value": avg_txt},
                {"Section": "Speed Detection", "Metric": "Max Speed", "Value": max_txt},
            ]
        )

    if bundle.pothole_image_result is not None:
        pi = bundle.pothole_image_result
        rows.extend(
            [
                {"Section": "Pothole Detection (Image)", "Metric": "Input Image", "Value": Path(pi.input_image_path).name},
                {"Section": "Pothole Detection (Image)", "Metric": "Potholes Detected", "Value": str(pi.pothole_count)},
                {"Section": "Pothole Detection (Image)", "Metric": "Avg Confidence", "Value": f"{pi.avg_confidence:.2%}"},
            ]
        )

    if bundle.pothole_video_result is not None:
        pv = bundle.pothole_video_result
        rows.extend(
            [
                {"Section": "Pothole Detection (Video)", "Metric": "Input Video", "Value": Path(pv.input_video_path).name},
                {"Section": "Pothole Detection (Video)", "Metric": "Unique Tracked Potholes", "Value": str(pv.unique_tracked_potholes)},
                {"Section": "Pothole Detection (Video)", "Metric": "Total Frame Detections", "Value": str(pv.total_frame_detections)},
            ]
        )

    if bundle.traffic_result is not None:
        t = bundle.traffic_result
        rows.extend(
            [
                {"Section": "Traffic Analysis", "Metric": "Density Category", "Value": t.density_level},
                {"Section": "Traffic Analysis", "Metric": "Avg Concurrent Vehicles / Frame", "Value": f"{t.avg_vehicles_per_frame:.2f}"},
                {"Section": "Traffic Analysis", "Metric": "Peak Vehicles in Frame", "Value": str(t.peak_vehicles_in_frame)},
                {
                    "Section": "Traffic Analysis",
                    "Metric": "Flow Rate (veh/min)",
                    "Value": f"{t.vehicles_per_minute:.2f}" if t.vehicles_per_minute is not None else "N/A",
                },
                {"Section": "Traffic Analysis", "Metric": "Summary", "Value": t.summary_text},
            ]
        )

    return rows


def generate_csv_report(
    bundle: SystemReportBundle, output_path: Optional[str | Path] = None
) -> Tuple[Path, str]:
    """Generate a structured CSV report containing executive summary and detailed tables."""
    if not bundle.has_any_data():
        raise ValueError("Cannot generate report: no module results available yet.")

    if output_path is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = REPORTS_DIR / f"road_safety_report_{stamp}.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    buf = io.StringIO()
    writer = csv.writer(buf)

    writer.writerow(["INTELLIGENT ROAD SAFETY VISION SYSTEM - REPORT"])
    writer.writerow(["Generated At", time.strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow([])

    writer.writerow(["=== EXECUTIVE SUMMARY ==="])
    writer.writerow(["Section", "Metric", "Value"])
    for row in build_summary_rows(bundle):
        writer.writerow([row["Section"], row["Metric"], row["Value"]])
    writer.writerow([])

    if bundle.counting_result is not None and bundle.counting_result.track_table:
        writer.writerow(["=== UNIQUE TRACKED VEHICLES (BYTETRACK) ==="])
        cols = list(bundle.counting_result.track_table[0].keys())
        writer.writerow(cols)
        for item in bundle.counting_result.track_table:
            writer.writerow([item.get(c, "") for c in cols])
        writer.writerow([])

    if bundle.speed_result is not None and bundle.speed_result.vehicle_speed_table:
        writer.writerow(["=== VEHICLE SPEED ESTIMATION TABLE ==="])
        cols = list(bundle.speed_result.vehicle_speed_table[0].keys())
        writer.writerow(cols)
        for item in bundle.speed_result.vehicle_speed_table:
            writer.writerow([item.get(c, "") for c in cols])
        writer.writerow([])

    if bundle.traffic_result is not None and bundle.traffic_result.time_interval_records:
        writer.writerow(["=== TRAFFIC ANALYSIS BY TIME INTERVAL ==="])
        cols = list(bundle.traffic_result.time_interval_records[0].keys())
        writer.writerow(cols)
        for item in bundle.traffic_result.time_interval_records:
            writer.writerow([item.get(c, "") for c in cols])
        writer.writerow([])

    if bundle.pothole_image_result is not None and bundle.pothole_image_result.detections:
        writer.writerow(["=== POTHOLE IMAGE DETECTIONS ==="])
        cols = list(bundle.pothole_image_result.detections[0].keys())
        writer.writerow(cols)
        for item in bundle.pothole_image_result.detections:
            writer.writerow([item.get(c, "") for c in cols])
        writer.writerow([])

    csv_text = buf.getvalue()
    output_path.write_text(csv_text, encoding="utf-8")
    return output_path, csv_text


def _render_class_chart(class_counts: Dict[str, int], title: str) -> Optional[io.BytesIO]:
    """Render a clean Matplotlib bar chart to an in-memory PNG buffer."""
    if not class_counts or sum(class_counts.values()) == 0:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 2.8), dpi=150)
    labels = list(class_counts.keys())
    values = list(class_counts.values())
    bar_colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"][: len(labels)]
    bars = ax.bar(labels, values, color=bar_colors, edgecolor="#0F172A", linewidth=0.6)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Count", fontsize=9, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{int(h)}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0F172A",
        )
    fig.tight_layout()
    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png")
    plt.close(fig)
    img_buf.seek(0)
    return img_buf


def _render_traffic_series_chart(traffic_res: TrafficAnalysisResult) -> Optional[io.BytesIO]:
    """Render active vehicles over time as a Matplotlib line chart."""
    if not traffic_res.per_frame_series:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 2.6), dpi=150)
    t_vals = [r["timestamp_s"] for r in traffic_res.per_frame_series]
    v_vals = [r["active_vehicles"] for r in traffic_res.per_frame_series]
    ax.plot(t_vals, v_vals, color="#2563EB", linewidth=1.8, label="Active Vehicles")
    ax.fill_between(t_vals, v_vals, color="#2563EB", alpha=0.15)
    ax.set_title("Traffic Density Over Time (Vehicles per Frame)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)", fontsize=9)
    ax.set_ylabel("Vehicles in Frame", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png")
    plt.close(fig)
    img_buf.seek(0)
    return img_buf


def _styled_table(data: List[List[str]], col_widths: Optional[List[float]] = None) -> Table:
    """Create a consistently styled ReportLab table."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    bundle: SystemReportBundle, output_path: Optional[str | Path] = None
) -> Tuple[Path, bytes]:
    """Generate a formatted PDF report with ReportLab and return path + bytes."""
    if not bundle.has_any_data():
        raise ValueError("Cannot generate PDF report: no module results available yet.")

    if output_path is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = REPORTS_DIR / f"road_safety_report_{stamp}.pdf"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pdf_buf = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buf,
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=9.5,
        textColor=colors.HexColor("#1E293B"),
        leading=13,
    )

    story: List[Any] = [
        Paragraph("Intelligent Road Safety Vision System", title_style),
        Paragraph(
            f"Automated AI Road Monitoring & Safety Report | Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            body_style,
        ),
        Spacer(1, 12),
    ]

    # Executive Summary Table
    story.append(Paragraph("1. Executive Summary", heading_style))
    summary_data = [["Module / Section", "Metric", "Result"]]
    for r in build_summary_rows(bundle)[1:]:
        summary_data.append(
            [
                Paragraph(r["Section"], body_style),
                Paragraph(r["Metric"], body_style),
                Paragraph(r["Value"], body_style),
            ]
        )
    story.append(_styled_table(summary_data, col_widths=[1.7 * inch, 1.9 * inch, 3.4 * inch]))
    story.append(Spacer(1, 10))

    # Chart: Vehicle Distribution (prefer unique counting, fallback to detection)
    dist_source = None
    dist_title = ""
    if bundle.counting_result is not None:
        dist_source = bundle.counting_result.unique_by_class
        dist_title = "Unique Tracked Vehicles by Category (ByteTrack)"
    elif bundle.detection_result is not None:
        dist_source = bundle.detection_result.class_counts
        dist_title = "Vehicle Frame Detections by Category (YOLO11)"

    if dist_source:
        chart_buf = _render_class_chart(dist_source, dist_title)
        if chart_buf:
            story.append(Paragraph("2. Vehicle Distribution", heading_style))
            story.append(RLImage(chart_buf, width=6.2 * inch, height=2.8 * inch))
            story.append(Spacer(1, 8))

    # Speed Estimation Table
    if bundle.speed_result is not None:
        s = bundle.speed_result
        story.append(Paragraph("3. Vehicle Speed Estimation Summary", heading_style))
        story.append(Paragraph(s.calibration_summary, body_style))
        story.append(Spacer(1, 6))
        if s.vehicle_speed_table:
            unit = "km/h" if s.is_calibrated else "px/s"
            spd_key = "avg_speed_kmh" if s.is_calibrated else "avg_speed_px_s"
            max_key = "max_speed_kmh" if s.is_calibrated else "max_speed_px_s"
            dist_key = "distance_m" if s.is_calibrated else "distance_px"
            dist_unit = "m" if s.is_calibrated else "px"
            rows = [["ID", "Class", f"Avg ({unit})", f"Max ({unit})", f"Dist ({dist_unit})", "Duration (s)", "Samples"]]
            for item in s.vehicle_speed_table[:25]:
                rows.append(
                    [
                        str(item["track_id"]),
                        str(item["vehicle_class"]),
                        str(item.get(spd_key, "")),
                        str(item.get(max_key, "")),
                        str(item.get(dist_key, "")),
                        str(item["duration_s"]),
                        str(item["samples"]),
                    ]
                )
            story.append(_styled_table(rows))
            story.append(Spacer(1, 8))

    # Pothole Summary
    if bundle.pothole_image_result is not None or bundle.pothole_video_result is not None:
        story.append(Paragraph("4. Pothole Detection Summary", heading_style))
        if bundle.pothole_image_result is not None:
            pi = bundle.pothole_image_result
            story.append(
                Paragraph(
                    f"Image Analysis ({Path(pi.input_image_path).name}): {pi.pothole_count} pothole(s) detected "
                    f"(avg confidence {pi.avg_confidence:.2%}).",
                    body_style,
                )
            )
        if bundle.pothole_video_result is not None:
            pv = bundle.pothole_video_result
            story.append(
                Paragraph(
                    f"Video Analysis ({Path(pv.input_video_path).name}): {pv.unique_tracked_potholes} unique tracked "
                    f"pothole(s), {pv.total_frame_detections} total frame detections (avg confidence {pv.avg_confidence:.2%}).",
                    body_style,
                )
            )
        story.append(Spacer(1, 8))

    # Traffic Analysis
    if bundle.traffic_result is not None:
        t = bundle.traffic_result
        story.append(Paragraph("5. Traffic Analysis", heading_style))
        story.append(Paragraph(t.summary_text, body_style))
        story.append(Spacer(1, 6))
        t_chart = _render_traffic_series_chart(t)
        if t_chart:
            story.append(RLImage(t_chart, width=6.2 * inch, height=2.6 * inch))
            story.append(Spacer(1, 6))
        if t.time_interval_records:
            t_rows = [["Interval", "Avg Active", "Peak", "Density"]]
            for rec in t.time_interval_records[:20]:
                t_rows.append(
                    [
                        str(rec["interval"]),
                        str(rec["avg_active_vehicles"]),
                        str(rec["peak_vehicles"]),
                        str(rec["density_level"]),
                    ]
                )
            story.append(_styled_table(t_rows, col_widths=[1.8 * inch, 1.6 * inch, 1.4 * inch, 1.8 * inch]))

    doc.build(story)
    pdf_bytes = pdf_buf.getvalue()
    output_path.write_bytes(pdf_bytes)
    return output_path, pdf_bytes
