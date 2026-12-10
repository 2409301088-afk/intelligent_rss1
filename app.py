"""Intelligent Road Safety Vision System - Streamlit Application."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.pothole_detection import (
    POTHOLE_TRAINING_GUIDE,
    PotholeImageResult,
    PotholeVideoResult,
    detect_potholes_in_image,
    detect_potholes_in_video,
    validate_pothole_model,
)
from src.report_generator import (
    SystemReportBundle,
    build_summary_rows,
    generate_csv_report,
    generate_pdf_report,
)
from src.speed_detection import (
    SpeedCalibrationConfig,
    SpeedDetectionResult,
    run_speed_detection,
)
from src.traffic_analysis import (
    TrafficAnalysisResult,
    TrafficThresholds,
    analyze_traffic,
)
from src.vehicle_counting import VehicleCountingResult, run_vehicle_counting
from src.vehicle_detection import VehicleDetectionResult, run_vehicle_detection
from src.video_utils import (
    DATA_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    draw_calibration_grid,
    download_yolo11_weights,
    extract_preview_frame,
    load_yolo_model,
    resolve_pothole_model_path,
    resolve_vehicle_model_path,
    save_uploaded_file,
    validate_video_file,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Intelligent Road Safety Vision System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0A1128;
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #1D4ED8 100%);
        border: 1px solid #3B82F6;
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0 0 0.35rem 0;
        letter-spacing: 0.3px;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #CBD5E1;
        margin: 0;
    }
    .kpi-card {
        background-color: #111C3A;
        border: 1px solid #1E3A8A;
        border-top: 3px solid #3B82F6;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .kpi-card.safety {
        border-top-color: #10B981;
    }
    .kpi-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #94A3B8;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    .status-card {
        background-color: #111C3A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    .badge-ok {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid #10B981;
        border-radius: 999px;
        padding: 0.15rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-wait {
        display: inline-block;
        background: rgba(59, 130, 246, 0.16);
        color: #60A5FA;
        border: 1px solid #3B82F6;
        border-radius: 999px;
        padding: 0.15rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-warn {
        display: inline-block;
        background: rgba(245, 158, 11, 0.16);
        color: #FBBF24;
        border: 1px solid #F59E0B;
        border-radius: 999px;
        padding: 0.15rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .density-pill {
        display: inline-block;
        padding: 0.35rem 0.95rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(17, 28, 58, 0.85)",
    plot_bgcolor="rgba(10, 17, 40, 0.85)",
    font=dict(color="#E2E8F0"),
)


# ---------------------------------------------------------------------------
# Session State & Cached Resources
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "active_video_path": None,
        "active_video_name": None,
        "detection_result": None,
        "counting_result": None,
        "speed_result": None,
        "pothole_image_result": None,
        "pothole_video_result": None,
        "traffic_result": None,
        "custom_pothole_model_path": None,
        "run_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def record_history(module: str, target_name: str, summary: str, timestamp: str) -> None:
    st.session_state["run_history"].insert(
        0,
        {
            "Timestamp": timestamp,
            "Module": module,
            "Input": target_name,
            "Summary": summary,
        },
    )
    st.session_state["run_history"] = st.session_state["run_history"][:15]


@st.cache_resource(show_spinner="Loading YOLO model into memory...")
def get_cached_yolo_model(model_path: str, mtime: float) -> Any:
    """Cache loaded YOLO weights; mtime busts cache if the weight file changes."""
    _ = mtime
    return load_yolo_model(model_path)


def ensure_vehicle_model() -> Optional[Any]:
    """Resolve and load the YOLO11 vehicle model, offering one-click download if missing."""
    model_path, status_msg = resolve_vehicle_model_path()
    if model_path is None:
        st.warning(status_msg)
        if st.button("⬇️ Download Official YOLO11n Weights (`yolo11n.pt`)", key="dl_yolo11"):
            try:
                with st.spinner("Downloading `yolo11n.pt` into `models/`..."):
                    downloaded = download_yolo11_weights("yolo11n.pt")
                st.success(f"Downloaded `{downloaded.name}` successfully!")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to download YOLO11 weights: {exc}")
        return None
    try:
        return get_cached_yolo_model(str(model_path), model_path.stat().st_mtime)
    except Exception as exc:
        st.error(f"Error loading vehicle model `{model_path.name}`: {exc}")
        return None


def select_or_upload_video(page_key: str) -> Optional[Path]:
    """Reusable video upload + validation + preview widget."""
    uploaded = st.file_uploader(
        "Upload Road Video (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
        key=f"uploader_{page_key}",
        help="Upload a traffic or road footage video for AI analysis.",
    )

    if uploaded is not None:
        upload_sig = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.get(f"last_upload_sig_{page_key}") != upload_sig:
            try:
                saved_path = save_uploaded_file(uploaded, DATA_DIR, prefix="vid_")
                meta = validate_video_file(saved_path)
                if not meta.valid:
                    st.error(f"Invalid video file: {meta.error}")
                    return None
                st.session_state["active_video_path"] = str(saved_path)
                st.session_state["active_video_name"] = uploaded.name
                st.session_state[f"last_upload_sig_{page_key}"] = upload_sig
            except Exception as exc:
                st.error(f"Failed to process uploaded video: {exc}")
                return None

    active_path_str = st.session_state.get("active_video_path")
    if not active_path_str:
        st.info("Upload an MP4, AVI, or MOV road video above to get started.")
        return None

    active_path = Path(active_path_str)
    meta = validate_video_file(active_path)
    if not meta.valid:
        st.error(f"Active video is invalid or missing: {meta.error}")
        return None

    st.caption(
        f"**Active Video:** `{st.session_state.get('active_video_name', active_path.name)}` "
        f"| Resolution: `{meta.width}x{meta.height}` | FPS: `{meta.fps:.2f}` "
        f"| Frames: `{meta.frame_count}` | Duration: `{meta.duration_seconds:.1f}s`"
    )
    if meta.fps_is_fallback:
        st.warning(
            "Video FPS metadata was unavailable or invalid; defaulted to 30.0 FPS. "
            "You can adjust FPS in module settings if needed."
        )

    with st.expander("Preview Uploaded Input Video", expanded=False):
        st.video(str(active_path))

    return active_path


def render_kpi_card(label: str, value: str, subtext: str = "", safety: bool = False) -> None:
    cls_name = "kpi-card safety" if safety else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls_name}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def page_home_dashboard() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🚦 Intelligent Road Safety Vision System</div>
            <p class="hero-subtitle">
                End-to-end Python computer vision platform powered by YOLO11, ByteTrack, OpenCV,
                and Streamlit for vehicle detection, multi-object tracking, calibrated speed estimation,
                pothole inspection, traffic density analytics, and automated PDF/CSV reporting.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    det: Optional[VehicleDetectionResult] = st.session_state["detection_result"]
    cnt: Optional[VehicleCountingResult] = st.session_state["counting_result"]
    spd: Optional[SpeedDetectionResult] = st.session_state["speed_result"]
    pot_img: Optional[PotholeImageResult] = st.session_state["pothole_image_result"]
    pot_vid: Optional[PotholeVideoResult] = st.session_state["pothole_video_result"]
    trf: Optional[TrafficAnalysisResult] = st.session_state["traffic_result"]

    # Top KPI row (strictly real results or honest empty states)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if det is not None:
            render_kpi_card("Vehicles Detected", f"{det.total_detections:,}", f"Across {det.processed_frames} frames")
        else:
            render_kpi_card("Vehicles Detected", "—", "Run Vehicle Detection")
    with c2:
        if cnt is not None:
            render_kpi_card("Unique Tracked", f"{cnt.unique_vehicle_count:,}", "ByteTrack unique IDs", safety=True)
        else:
            render_kpi_card("Unique Tracked", "—", "Run Counting & Tracking")
    with c3:
        if spd is not None:
            if spd.is_calibrated and spd.average_speed_kmh is not None:
                render_kpi_card("Avg Speed", f"{spd.average_speed_kmh:.1f} km/h", f"{spd.vehicles_with_speed} tracked vehicles", safety=True)
            elif not spd.is_calibrated and spd.average_uncalibrated_px_s is not None:
                render_kpi_card("Avg Motion", f"{spd.average_uncalibrated_px_s:.0f} px/s", "Uncalibrated estimate")
            else:
                render_kpi_card("Avg Speed", "0.0", "No valid speed tracks")
        else:
            render_kpi_card("Avg Speed", "—", "Run Speed Detection")
    with c4:
        pothole_total = 0
        pothole_sub = "Run Pothole Detection"
        if pot_vid is not None:
            pothole_total += pot_vid.unique_tracked_potholes
            pothole_sub = f"Video: {pot_vid.unique_tracked_potholes} unique"
        if pot_img is not None:
            pothole_total += pot_img.pothole_count
            pothole_sub = (
                f"Img: {pot_img.pothole_count} | Vid: {pot_vid.unique_tracked_potholes}"
                if pot_vid is not None
                else f"Image: {pot_img.pothole_count} detected"
            )
        val_str = f"{pothole_total:,}" if (pot_img is not None or pot_vid is not None) else "—"
        render_kpi_card("Potholes Detected", val_str, pothole_sub)
    with c5:
        if trf is not None:
            render_kpi_card("Traffic Density", trf.density_level, f"{trf.avg_vehicles_per_frame:.2f} avg veh/frame", safety=True)
        else:
            render_kpi_card("Traffic Density", "—", "Run Traffic Analysis")

    st.subheader("Module Status Overview")
    veh_model_path, _ = resolve_vehicle_model_path()
    pot_model_path, _ = resolve_pothole_model_path(st.session_state.get("custom_pothole_model_path"))

    modules_info = [
        (
            "🚗 Vehicle Detection",
            "Completed" if det else ("Ready" if veh_model_path else "Needs Weights"),
            f"Last run: {det.processed_at} ({det.total_detections} detections)" if det else (f"Model: {veh_model_path.name}" if veh_model_path else "Download yolo11n.pt"),
        ),
        (
            "🔢 Counting & Tracking",
            "Completed" if cnt else ("Ready" if veh_model_path else "Needs Weights"),
            f"Last run: {cnt.processed_at} ({cnt.unique_vehicle_count} unique)" if cnt else "YOLO11 + ByteTrack ID assignment",
        ),
        (
            "⏱️ Speed Estimation",
            "Completed" if spd else ("Ready" if veh_model_path else "Needs Weights"),
            f"Mode: {spd.calibration_mode.title()} ({spd.processed_at})" if spd else "Supports linear & perspective calibration",
        ),
        (
            "🕳️ Pothole Detection",
            "Completed" if (pot_img or pot_vid) else ("Ready" if pot_model_path else "Model Missing"),
            f"Weights: {pot_model_path.name}" if pot_model_path else "Requires custom models/best.pt",
        ),
        (
            "📊 Traffic Analysis",
            "Completed" if trf else ("Ready" if (cnt or det) else "Waiting for Data"),
            f"Density: {trf.density_level} ({trf.analyzed_at})" if trf else "Requires detection or tracking output",
        ),
        (
            "📄 Reports & Exports",
            "Ready" if any([det, cnt, spd, pot_img, pot_vid, trf]) else "Waiting for Data",
            "CSV & ReportLab PDF export ready" if any([det, cnt, spd, pot_img, pot_vid, trf]) else "Run at least one module first",
        ),
    ]

    cols = st.columns(3)
    for idx, (m_title, status, detail) in enumerate(modules_info):
        with cols[idx % 3]:
            if status == "Completed":
                badge = '<span class="badge-ok">● Completed</span>'
            elif status == "Ready":
                badge = '<span class="badge-wait">● Ready</span>'
            else:
                badge = f'<span class="badge-warn">● {status}</span>'
            st.markdown(
                f"""
                <div class="status-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
                        <strong>{m_title}</strong>
                        {badge}
                    </div>
                    <div style="font-size:0.84rem;color:#94A3B8;">{detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Recent Processing Results")
    history = st.session_state.get("run_history", [])
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
    else:
        st.info(
            "No videos or images have been processed in this session yet. "
            "Use the sidebar navigation to upload road footage and run any analysis module."
        )


def page_vehicle_detection(conf: float, iou: float, imgsz: int, frame_skip: int) -> None:
    st.header("🚗 Vehicle Detection (YOLO11)")
    st.write("Detect Cars, Motorcycles, Buses, Trucks, and Bicycles in uploaded road videos.")

    model = ensure_vehicle_model()
    video_path = select_or_upload_video("veh_det")
    if model is None or video_path is None:
        return

    if st.button("▶️ Start Vehicle Detection", type="primary"):
        progress_bar = st.progress(0.0, text="Initializing vehicle detection...")
        try:
            result = run_vehicle_detection(
                video_path=video_path,
                model=model,
                conf_threshold=conf,
                iou_threshold=iou,
                imgsz=imgsz,
                frame_skip=frame_skip,
                progress_callback=lambda r, msg: progress_bar.progress(min(1.0, max(0.0, r)), text=msg),
            )
            st.session_state["detection_result"] = result
            record_history(
                "Vehicle Detection",
                Path(video_path).name,
                f"{result.total_detections} detections across {result.processed_frames} frames",
                result.processed_at,
            )
            st.success(
                f"Vehicle detection finished in {result.processing_time_s:.2f}s "
                f"(encoder: `{result.encoder_backend}`)."
            )
        except Exception as exc:
            st.error(f"Vehicle detection failed: {exc}")

    res: Optional[VehicleDetectionResult] = st.session_state.get("detection_result")
    if res is not None:
        for w in res.warnings:
            st.warning(w)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Detections", f"{res.total_detections:,}")
        m2.metric("Processed Frames", f"{res.processed_frames:,}")
        m3.metric("Avg Confidence", f"{res.avg_confidence:.2%}")
        m4.metric("Peak Vehicles / Frame", f"{res.max_vehicles_in_frame}")

        st.subheader("Processed Vehicle Detection Video")
        if Path(res.output_video_path).exists():
            st.video(res.output_video_path)
            with open(res.output_video_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Processed Video",
                    data=f.read(),
                    file_name=Path(res.output_video_path).name,
                    mime="video/mp4",
                )
        else:
            st.warning("Processed output video file is no longer on disk.")

        col_a, col_b = st.columns(2)
        with col_a:
            df_counts = pd.DataFrame(
                {"Vehicle Class": list(res.class_counts.keys()), "Detections": list(res.class_counts.values())}
            )
            fig = px.bar(
                df_counts,
                x="Vehicle Class",
                y="Detections",
                color="Vehicle Class",
                title="Detections by Vehicle Class (Frame-Level)",
            )
            fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with col_b:
            df_frames = pd.DataFrame(res.per_frame_records)
            if not df_frames.empty:
                fig_ts = px.line(
                    df_frames,
                    x="timestamp_s",
                    y="total_vehicles",
                    title="Vehicles Detected per Frame Over Time",
                    labels={"timestamp_s": "Time (s)", "total_vehicles": "Vehicles"},
                )
                fig_ts.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_ts, use_container_width=True)

        if res.detection_records:
            with st.expander("Detection Log Sample (up to 5,000 rows)"):
                st.dataframe(pd.DataFrame(res.detection_records), use_container_width=True, hide_index=True)


def page_vehicle_counting(conf: float, iou: float, imgsz: int, frame_skip: int) -> None:
    st.header("🔢 Vehicle Counting & Tracking (YOLO11 + ByteTrack)")
    st.write(
        "Assign persistent tracking IDs across frames using ByteTrack to count unique vehicles "
        "without double-counting the same vehicle in every frame."
    )

    model = ensure_vehicle_model()
    video_path = select_or_upload_video("veh_cnt")
    if model is None or video_path is None:
        return

    c_opt1, c_opt2 = st.columns(2)
    with c_opt1:
        min_track_frames = st.slider(
            "Minimum Tracked Frames to Count as Unique Vehicle",
            min_value=1,
            max_value=15,
            value=3,
            help="Filters out brief 1–2 frame flicker detections from inflating unique counts.",
        )
    with c_opt2:
        draw_trails = st.checkbox("Draw Vehicle Trajectory Trails", value=True)

    with st.expander("ℹ️ Tracking Accuracy & ID Switching Notes"):
        st.markdown(
            """
            - **ByteTrack** associates detections across consecutive frames using Kalman filtering and IoU matching.
            - **Occasional ID switches:** When vehicles heavily overlap (occlusions), pass behind poles/trees, or leave and re-enter the frame, a vehicle may receive a new tracking ID.
            - Increasing `Minimum Tracked Frames` reduces spurious IDs, while lower `frame_skip` improves ID stability.
            """
        )

    if st.button("▶️ Start Counting & Tracking", type="primary"):
        progress_bar = st.progress(0.0, text="Initializing ByteTrack tracking...")
        try:
            result = run_vehicle_counting(
                video_path=video_path,
                model=model,
                conf_threshold=conf,
                iou_threshold=iou,
                imgsz=imgsz,
                frame_skip=frame_skip,
                min_track_frames=min_track_frames,
                draw_trails=draw_trails,
                progress_callback=lambda r, msg: progress_bar.progress(min(1.0, max(0.0, r)), text=msg),
            )
            st.session_state["counting_result"] = result
            record_history(
                "Counting & Tracking",
                Path(video_path).name,
                f"{result.unique_vehicle_count} unique vehicles counted",
                result.processed_at,
            )
            st.success(f"Tracking completed in {result.processing_time_s:.2f}s.")
        except Exception as exc:
            st.error(f"Vehicle counting failed: {exc}")

    res: Optional[VehicleCountingResult] = st.session_state.get("counting_result")
    if res is not None:
        for w in res.warnings:
            st.warning(w)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Unique Vehicles", f"{res.unique_vehicle_count:,}")
        m2.metric("Raw Track IDs Seen", f"{res.raw_ids_observed:,}")
        m3.metric("Processed Frames", f"{res.processed_frames:,}")
        m4.metric("Processing Time", f"{res.processing_time_s:.1f}s")

        st.subheader("Processed Tracking Output Video")
        if Path(res.output_video_path).exists():
            st.video(res.output_video_path)
            with open(res.output_video_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Tracking Video",
                    data=f.read(),
                    file_name=Path(res.output_video_path).name,
                    mime="video/mp4",
                )
        else:
            st.warning("Processed tracking video file is no longer on disk.")

        col1, col2 = st.columns(2)
        with col1:
            df_cat = pd.DataFrame(
                {"Vehicle Category": list(res.unique_by_class.keys()), "Unique Count": list(res.unique_by_class.values())}
            )
            st.subheader("Vehicle Counting Summary Table")
            st.dataframe(df_cat, use_container_width=True, hide_index=True)

            fig = px.bar(
                df_cat,
                x="Vehicle Category",
                y="Unique Count",
                color="Vehicle Category",
                title="Unique Vehicles by Category",
            )
            fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            df_pf = pd.DataFrame(res.per_frame_records)
            if not df_pf.empty:
                fig_cum = px.line(
                    df_pf,
                    x="timestamp_s",
                    y=["cumulative_unique_vehicles", "active_vehicles"],
                    title="Cumulative Unique Count vs. Active Vehicles",
                    labels={"timestamp_s": "Time (s)", "value": "Count", "variable": "Metric"},
                )
                fig_cum.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_cum, use_container_width=True)

        if res.track_table:
            st.subheader("Individual Tracked Vehicle Table")
            st.dataframe(pd.DataFrame(res.track_table), use_container_width=True, hide_index=True)


def page_speed_detection(conf: float, iou: float, imgsz: int, frame_skip: int) -> None:
    st.header("⏱️ Vehicle Speed Detection & Calibration")
    st.write(
        "Estimates vehicle speed using `Speed (km/h) = Distance (m) / Time (s) × 3.6` "
        "from ByteTrack trajectories, actual frame timestamps, and camera calibration."
    )

    model = ensure_vehicle_model()
    video_path = select_or_upload_video("spd_det")
    if model is None or video_path is None:
        return

    meta = validate_video_file(video_path)
    preview_bgr = extract_preview_frame(video_path, 0)

    st.subheader("1. Camera & Road Distance Calibration")
    cal_mode_label = st.radio(
        "Calibration Method",
        [
            "Linear Distance Calibration (Known Real Distance & Pixel Distance)",
            "Perspective Transformation (4-Point Road Plane Homography)",
            "Uncalibrated Mode (Pixel Motion Only — Not Real-World km/h)",
        ],
        horizontal=False,
    )

    col_fps, col_win, col_max, col_min_samples = st.columns(4)
    with col_fps:
        fps_override = st.number_input(
            "Video FPS",
            min_value=1.0,
            max_value=240.0,
            value=float(round(meta.fps, 2)),
            step=0.5,
            help="Actual recording FPS used to calculate elapsed time between frames.",
        )
    with col_win:
        smoothing_window = st.slider("Smoothing Window (samples)", 3, 15, 6)
    with col_max:
        max_plausible_kmh = st.number_input("Outlier Cap (km/h)", 40.0, 350.0, 180.0, step=10.0)
    with col_min_samples:
        min_samples = st.slider("Min Speed Samples / ID", 2, 15, 3)

    cal_config = SpeedCalibrationConfig(mode="uncalibrated", fps_override=fps_override)
    preview_overlay_bgr = preview_bgr.copy() if preview_bgr is not None else None

    if cal_mode_label.startswith("Linear"):
        lin_sub = st.radio(
            "Specify Pixel Span By:",
            ["Two Reference Coordinates (x1, y1) → (x2, y2)", "Direct Pixel Distance"],
            horizontal=True,
        )
        known_m = st.number_input(
            "Known Real-World Distance (meters)",
            min_value=0.1,
            max_value=1000.0,
            value=10.0,
            step=0.5,
            help="e.g., length of a road lane marking, crosswalk span, or distance between two poles.",
        )
        if lin_sub.startswith("Two"):
            w, h = max(100, meta.width), max(100, meta.height)
            pcol1, pcol2, pcol3, pcol4 = st.columns(4)
            x1 = pcol1.number_input("Point 1 X (px)", 0, w, int(w * 0.3))
            y1 = pcol2.number_input("Point 1 Y (px)", 0, h, int(h * 0.6))
            x2 = pcol3.number_input("Point 2 X (px)", 0, w, int(w * 0.7))
            y2 = pcol4.number_input("Point 2 Y (px)", 0, h, int(h * 0.6))
            px_dist = math.hypot(x2 - x1, y2 - y1)
            st.caption(f"Computed pixel distance: **{px_dist:.1f} px** ({known_m / px_dist:.5f} m/px)" if px_dist > 0 else "Pixel distance must be > 0.")
            cal_config = SpeedCalibrationConfig(
                mode="linear",
                known_distance_m=known_m,
                pixel_distance=px_dist,
                line_point_1=(float(x1), float(y1)),
                line_point_2=(float(x2), float(y2)),
                fps_override=fps_override,
            )
            if preview_overlay_bgr is not None and px_dist > 0:
                cv2.line(preview_overlay_bgr, (int(x1), int(y1)), (int(x2), int(y2)), (34, 197, 94), 3, cv2.LINE_AA)
                cv2.circle(preview_overlay_bgr, (int(x1), int(y1)), 6, (0, 255, 255), -1)
                cv2.circle(preview_overlay_bgr, (int(x2), int(y2)), 6, (0, 255, 255), -1)
        else:
            px_dist = st.number_input(
                "Corresponding Pixel Distance (px)",
                min_value=1.0,
                max_value=float(max(meta.width, meta.height) * 2),
                value=float(round(max(50.0, meta.width * 0.25), 1)),
                step=5.0,
            )
            st.caption(f"Scale: **{known_m / px_dist:.5f} meters/pixel**")
            cal_config = SpeedCalibrationConfig(
                mode="linear",
                known_distance_m=known_m,
                pixel_distance=px_dist,
                fps_override=fps_override,
            )
        st.info(
            "Note: Linear pixel-to-meter scaling is most accurate when vehicles travel roughly perpendicular "
            "to the camera at uniform depth. For angled highway/CCTV views, use Perspective Transformation."
        )

    elif cal_mode_label.startswith("Perspective"):
        w, h = max(100, meta.width), max(100, meta.height)
        st.caption(
            "Enter 4 road-plane corner coordinates in clockwise order (Top-Left, Top-Right, Bottom-Right, Bottom-Left) "
            "corresponding to a real-world rectangular road zone."
        )
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        tl_x = r1c1.number_input("TL X", 0, w, int(w * 0.35))
        tl_y = r1c2.number_input("TL Y", 0, h, int(h * 0.45))
        tr_x = r1c3.number_input("TR X", 0, w, int(w * 0.65))
        tr_y = r1c4.number_input("TR Y", 0, h, int(h * 0.45))

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        br_x = r2c1.number_input("BR X", 0, w, int(w * 0.85))
        br_y = r2c2.number_input("BR Y", 0, h, int(h * 0.88))
        bl_x = r2c3.number_input("BL X", 0, w, int(w * 0.15))
        bl_y = r2c4.number_input("BL Y", 0, h, int(h * 0.88))

        d1, d2 = st.columns(2)
        real_w_m = d1.number_input("Road Zone Width (meters)", 1.0, 200.0, 7.5, step=0.5)
        real_l_m = d2.number_input("Road Zone Length (meters)", 1.0, 500.0, 25.0, step=1.0)

        src_pts = [
            (float(tl_x), float(tl_y)),
            (float(tr_x), float(tr_y)),
            (float(br_x), float(br_y)),
            (float(bl_x), float(bl_y)),
        ]
        cal_config = SpeedCalibrationConfig(
            mode="perspective",
            src_points=src_pts,
            real_width_m=real_w_m,
            real_length_m=real_l_m,
            fps_override=fps_override,
        )
        if preview_overlay_bgr is not None:
            pts_np = np.array(src_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(preview_overlay_bgr, [pts_np], True, (34, 197, 94), 3, cv2.LINE_AA)
            for idx_pt, pt in enumerate(["TL", "TR", "BR", "BL"]):
                cv2.putText(
                    preview_overlay_bgr,
                    pt,
                    (int(src_pts[idx_pt][0]) + 4, int(src_pts[idx_pt][1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
    else:
        st.warning(
            "**Uncalibrated Mode Active:** Without real-world spatial calibration, pixel movement cannot be "
            "accurately converted into km/h because perspective depth and camera focal length vary. "
            "Results will be labeled as **Uncalibrated (px/s)**."
        )

    if preview_overlay_bgr is not None:
        show_grid = st.checkbox("Show Pixel Coordinate Grid on Frame Preview", value=True)
        vis = draw_calibration_grid(preview_overlay_bgr, step=max(80, meta.width // 10)) if show_grid else preview_overlay_bgr
        st.image(
            cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
            caption="Calibration Reference Frame (pixel coordinates)",
            use_container_width=True,
        )

    if st.button("▶️ Start Speed Estimation", type="primary"):
        if cal_mode_label.startswith("Linear") and not cal_config.is_calibrated:
            st.error("Linear calibration requires a non-zero pixel distance and real-world distance > 0.")
        else:
            progress_bar = st.progress(0.0, text="Initializing speed estimation...")
            try:
                result = run_speed_detection(
                    video_path=video_path,
                    model=model,
                    calibration=cal_config,
                    conf_threshold=conf,
                    iou_threshold=iou,
                    imgsz=imgsz,
                    frame_skip=frame_skip,
                    smoothing_window=smoothing_window,
                    max_plausible_kmh=max_plausible_kmh,
                    min_track_samples=min_samples,
                    progress_callback=lambda r, msg: progress_bar.progress(min(1.0, max(0.0, r)), text=msg),
                )
                st.session_state["speed_result"] = result
                spd_msg = (
                    f"Avg {result.average_speed_kmh:.1f} km/h ({result.calibration_mode})"
                    if result.is_calibrated and result.average_speed_kmh is not None
                    else f"Uncalibrated avg {result.average_uncalibrated_px_s or 0:.0f} px/s"
                )
                record_history("Speed Detection", Path(video_path).name, spd_msg, result.processed_at)
                st.success(f"Speed estimation completed in {result.processing_time_s:.2f}s.")
            except Exception as exc:
                st.error(f"Speed estimation failed: {exc}")

    res: Optional[SpeedDetectionResult] = st.session_state.get("speed_result")
    if res is not None:
        for w in res.warnings:
            st.warning(w)
        st.info(res.calibration_summary)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Vehicles With Speed", f"{res.vehicles_with_speed}")
        if res.is_calibrated:
            m2.metric("Average Speed", f"{res.average_speed_kmh:.2f} km/h" if res.average_speed_kmh is not None else "N/A")
            m3.metric("Median Speed", f"{res.median_speed_kmh:.2f} km/h" if res.median_speed_kmh is not None else "N/A")
            m4.metric("Max Recorded Speed", f"{res.max_speed_kmh:.2f} km/h" if res.max_speed_kmh is not None else "N/A")
        else:
            m2.metric("Avg Pixel Motion (Uncal)", f"{res.average_uncalibrated_px_s:.1f} px/s" if res.average_uncalibrated_px_s is not None else "N/A")
            m3.metric("Calibration Status", "Uncalibrated")
            m4.metric("FPS Used", f"{res.fps_used:.2f}")

        st.subheader("Processed Speed Estimation Video")
        if Path(res.output_video_path).exists():
            st.video(res.output_video_path)
            with open(res.output_video_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Speed Video",
                    data=f.read(),
                    file_name=Path(res.output_video_path).name,
                    mime="video/mp4",
                )
        else:
            st.warning("Processed speed video file is no longer on disk.")

        if res.vehicle_speed_table:
            df_spd = pd.DataFrame(res.vehicle_speed_table)
            st.subheader("Per-Vehicle Speed Table")
            st.dataframe(df_spd, use_container_width=True, hide_index=True)

            y_col = "avg_speed_kmh" if res.is_calibrated else "avg_speed_px_s"
            y_label = "Average Speed (km/h)" if res.is_calibrated else "Uncalibrated Motion (px/s)"
            fig = px.bar(
                df_spd,
                x=df_spd["track_id"].astype(str),
                y=y_col,
                color="vehicle_class",
                title=f"Estimated Speed by Vehicle ID ({y_label})",
                labels={"x": "Track ID", y_col: y_label},
            )
            fig.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)


def page_pothole_detection(conf: float, iou: float, imgsz: int, frame_skip: int) -> None:
    st.header("🕳️ Pothole Detection (Custom YOLO Model)")
    st.write("Detect road surface potholes in images and videos using dedicated custom trained weights (`best.pt`).")

    with st.expander("⚙️ Pothole Model Weights Configuration (`models/best.pt`)", expanded=True):
        custom_pt = st.file_uploader(
            "Upload Custom Pothole YOLO Weights (.pt)",
            type=["pt"],
            key="pothole_weights_uploader",
            help="Upload a custom-trained pothole detection YOLO .pt file (e.g., best.pt).",
        )
        if custom_pt is not None:
            sig = f"{custom_pt.name}_{custom_pt.size}"
            if st.session_state.get("last_pothole_pt_sig") != sig:
                saved_pt = MODELS_DIR / "best.pt"
                saved_pt.write_bytes(custom_pt.getbuffer())
                st.session_state["custom_pothole_model_path"] = str(saved_pt)
                st.session_state["last_pothole_pt_sig"] = sig
                st.success(f"Saved custom weights to `models/best.pt` ({custom_pt.name}).")

        pot_path, pot_status = resolve_pothole_model_path(st.session_state.get("custom_pothole_model_path"))
        if pot_path is None:
            st.error(pot_status)
            st.markdown(POTHOLE_TRAINING_GUIDE)
            return

        try:
            pot_model = get_cached_yolo_model(str(pot_path), pot_path.stat().st_mtime)
            is_valid_pot, val_msg = validate_pothole_model(pot_model)
            if not is_valid_pot:
                st.error(val_msg)
                st.markdown(POTHOLE_TRAINING_GUIDE)
                return
            st.success(f"Pothole model ready: `{pot_path.name}` — {val_msg}")
        except Exception as exc:
            st.error(f"Failed to load pothole model: {exc}")
            return

    pot_conf = st.slider("Pothole Confidence Threshold", 0.05, 0.95, min(0.25, conf), 0.05)

    tab_img, tab_vid = st.tabs(["🖼️ Road Image Detection", "🎥 Road Video Detection"])

    with tab_img:
        img_file = st.file_uploader(
            "Upload Road Image (JPG, PNG, BMP, WEBP)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="pothole_img_uploader",
        )
        if img_file is not None:
            img_sig = f"{img_file.name}_{img_file.size}"
            if st.session_state.get("last_pot_img_sig") != img_sig:
                saved_img = save_uploaded_file(img_file, DATA_DIR, prefix="pot_img_")
                st.session_state["active_pot_img_path"] = str(saved_img)
                st.session_state["last_pot_img_sig"] = img_sig
            saved_img = Path(st.session_state["active_pot_img_path"])
            col_orig, col_res = st.columns(2)
            with col_orig:
                st.image(Image.open(saved_img), caption="Uploaded Road Image", use_container_width=True)

            if st.button("🔍 Detect Potholes in Image", type="primary"):
                try:
                    img_res = detect_potholes_in_image(
                        image_path=saved_img,
                        model=pot_model,
                        conf_threshold=pot_conf,
                        iou_threshold=iou,
                        imgsz=imgsz,
                    )
                    st.session_state["pothole_image_result"] = img_res
                    record_history(
                        "Pothole Detection (Image)",
                        img_file.name,
                        f"{img_res.pothole_count} pothole(s) detected",
                        img_res.processed_at,
                    )
                except Exception as exc:
                    st.error(f"Image pothole detection failed: {exc}")

            pi: Optional[PotholeImageResult] = st.session_state.get("pothole_image_result")
            if pi is not None:
                with col_res:
                    st.image(pi.output_image_path, caption="Annotated Pothole Detection", use_container_width=True)
                for w in pi.warnings:
                    st.warning(w)
                c1, c2, c3 = st.columns(3)
                c1.metric("Potholes Detected", f"{pi.pothole_count}")
                c2.metric("Avg Confidence", f"{pi.avg_confidence:.2%}")
                c3.metric("Processing Time", f"{pi.processing_time_s:.2f}s")
                if pi.detections:
                    st.dataframe(pd.DataFrame(pi.detections), use_container_width=True, hide_index=True)
                with open(pi.output_image_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download Annotated Image",
                        data=f.read(),
                        file_name=Path(pi.output_image_path).name,
                        mime="image/jpeg",
                    )

    with tab_vid:
        vid_path = select_or_upload_video("pothole_vid")
        if vid_path is not None and st.button("▶️ Start Pothole Video Detection", type="primary"):
            progress_bar = st.progress(0.0, text="Running pothole detection on video...")
            try:
                vid_res = detect_potholes_in_video(
                    video_path=vid_path,
                    model=pot_model,
                    conf_threshold=pot_conf,
                    iou_threshold=iou,
                    imgsz=imgsz,
                    frame_skip=frame_skip,
                    progress_callback=lambda r, msg: progress_bar.progress(min(1.0, max(0.0, r)), text=msg),
                )
                st.session_state["pothole_video_result"] = vid_res
                record_history(
                    "Pothole Detection (Video)",
                    Path(vid_path).name,
                    f"{vid_res.unique_tracked_potholes} unique potholes ({vid_res.total_frame_detections} frame hits)",
                    vid_res.processed_at,
                )
                st.success(f"Pothole video analysis finished in {vid_res.processing_time_s:.2f}s.")
            except Exception as exc:
                st.error(f"Video pothole detection failed: {exc}")

        pv: Optional[PotholeVideoResult] = st.session_state.get("pothole_video_result")
        if pv is not None:
            for w in pv.warnings:
                st.warning(w)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Unique Tracked Potholes", f"{pv.unique_tracked_potholes}")
            m2.metric("Total Frame Detections", f"{pv.total_frame_detections}")
            m3.metric("Max in Single Frame", f"{pv.max_potholes_in_frame}")
            m4.metric("Avg Confidence", f"{pv.avg_confidence:.2%}")
            st.video(pv.output_video_path)
            with open(pv.output_video_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Pothole Video",
                    data=f.read(),
                    file_name=Path(pv.output_video_path).name,
                    mime="video/mp4",
                )


def page_traffic_analysis(conf: float, iou: float, imgsz: int, frame_skip: int) -> None:
    st.header("📊 Traffic Analysis & Density Estimation")
    st.write("Analyze vehicle distribution, time-interval trends, and traffic density from actual detection/tracking runs.")

    cnt: Optional[VehicleCountingResult] = st.session_state.get("counting_result")
    det: Optional[VehicleDetectionResult] = st.session_state.get("detection_result")

    if cnt is None and det is None:
        st.warning(
            "No vehicle detection or tracking results exist in this session yet. "
            "Run **Vehicle Counting & Tracking** (recommended) or **Vehicle Detection** first."
        )
        active_vid = st.session_state.get("active_video_path")
        if active_vid and Path(active_vid).exists():
            st.info(f"Active video ready: `{Path(active_vid).name}`")
            if st.button("⚡ Run Counting & Tracking Now for Traffic Analysis", type="primary"):
                model = ensure_vehicle_model()
                if model is not None:
                    pbar = st.progress(0.0, text="Tracking vehicles for traffic analysis...")
                    cnt = run_vehicle_counting(
                        active_vid,
                        model,
                        conf_threshold=conf,
                        iou_threshold=iou,
                        imgsz=imgsz,
                        frame_skip=frame_skip,
                        progress_callback=lambda r, msg: pbar.progress(min(1.0, max(0.0, r)), text=msg),
                    )
                    st.session_state["counting_result"] = cnt
                    st.rerun()
        return

    st.subheader("Configurable Density Thresholds")
    t1, t2, t3 = st.columns(3)
    with t1:
        low_max = st.number_input(
            "Low Density Max (avg vehicles/frame)",
            min_value=0.5,
            max_value=50.0,
            value=3.0,
            step=0.5,
        )
    with t2:
        med_max = st.number_input(
            "Medium Density Max (avg vehicles/frame)",
            min_value=1.0,
            max_value=100.0,
            value=7.0,
            step=0.5,
        )
    with t3:
        interval_s = st.number_input(
            "Time Bin Interval (seconds)",
            min_value=1.0,
            max_value=120.0,
            value=5.0,
            step=1.0,
        )

    if st.button("📈 Run / Refresh Traffic Analysis", type="primary"):
        try:
            trf_res = analyze_traffic(
                counting_result=cnt,
                detection_result=det,
                thresholds=TrafficThresholds(
                    low_max_avg_per_frame=low_max,
                    medium_max_avg_per_frame=med_max,
                    interval_seconds=interval_s,
                ),
            )
            st.session_state["traffic_result"] = trf_res
            record_history(
                "Traffic Analysis",
                Path(trf_res.input_video_path).name,
                f"Density: {trf_res.density_level} ({trf_res.avg_vehicles_per_frame:.2f} veh/frame)",
                trf_res.analyzed_at,
            )
        except Exception as exc:
            st.error(f"Traffic analysis error: {exc}")

    # Auto-run once if source exists and thresholds are valid
    if st.session_state.get("traffic_result") is None and low_max < med_max:
        try:
            st.session_state["traffic_result"] = analyze_traffic(
                counting_result=cnt,
                detection_result=det,
                thresholds=TrafficThresholds(low_max, med_max, interval_s),
            )
        except Exception:
            pass

    trf: Optional[TrafficAnalysisResult] = st.session_state.get("traffic_result")
    if trf is None:
        return

    badge_colors = {
        "Low": ("#10B981", "rgba(16, 185, 129, 0.18)"),
        "Medium": ("#F59E0B", "rgba(245, 158, 11, 0.18)"),
        "High": ("#EF4444", "rgba(239, 68, 68, 0.18)"),
    }
    fg, bg = badge_colors.get(trf.density_level, ("#3B82F6", "rgba(59,130,246,0.18)"))
    st.markdown(
        f'<span class="density-pill" style="color:{fg};background:{bg};border:1px solid {fg};">'
        f'Traffic Density: {trf.density_level}</span>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.info(trf.summary_text)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Total ({trf.count_basis})", f"{trf.total_vehicles:,}")
    m2.metric("Avg Vehicles / Frame", f"{trf.avg_vehicles_per_frame:.2f}")
    m3.metric("Peak Concurrent Vehicles", f"{trf.peak_vehicles_in_frame}")
    m4.metric(
        "Flow Rate (veh/min)",
        f"{trf.vehicles_per_minute:.1f}" if trf.vehicles_per_minute is not None else "N/A",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        df_dist = pd.DataFrame(
            {
                "Class": list(trf.class_distribution.keys()),
                "Count": list(trf.class_distribution.values()),
            }
        )
        fig_pie = px.pie(
            df_dist,
            names="Class",
            values="Count",
            title=f"Vehicle Distribution ({trf.count_basis})",
            hole=0.42,
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        df_series = pd.DataFrame(trf.per_frame_series)
        if not df_series.empty:
            fig_line = px.area(
                df_series,
                x="timestamp_s",
                y="active_vehicles",
                title="Traffic Density Over Time (Active Vehicles per Frame)",
                labels={"timestamp_s": "Time (seconds)", "active_vehicles": "Active Vehicles"},
            )
            fig_line.add_hline(y=trf.thresholds.low_max_avg_per_frame, line_dash="dot", line_color="#10B981", annotation_text="Low Max")
            fig_line.add_hline(y=trf.thresholds.medium_max_avg_per_frame, line_dash="dot", line_color="#F59E0B", annotation_text="Medium Max")
            fig_line.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig_line, use_container_width=True)

    if trf.time_interval_records:
        st.subheader("Time-Interval Traffic Statistics")
        df_bins = pd.DataFrame(trf.time_interval_records)
        st.dataframe(df_bins, use_container_width=True, hide_index=True)

        fig_bins = px.bar(
            df_bins,
            x="interval",
            y="avg_active_vehicles",
            color="density_level",
            title="Average Active Vehicles by Time Interval",
            color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
        )
        fig_bins.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_bins, use_container_width=True)

    with st.expander("⚠️ Threshold & Methodology Limitations"):
        for lim in trf.limitations:
            st.markdown(f"- {lim}")


def page_reports_and_results() -> None:
    st.header("📄 Reports & Results")
    st.write("Review consolidated road safety metrics and export real CSV and PDF reports.")

    bundle = SystemReportBundle(
        detection_result=st.session_state.get("detection_result"),
        counting_result=st.session_state.get("counting_result"),
        speed_result=st.session_state.get("speed_result"),
        pothole_image_result=st.session_state.get("pothole_image_result"),
        pothole_video_result=st.session_state.get("pothole_video_result"),
        traffic_result=st.session_state.get("traffic_result"),
    )

    if not bundle.has_any_data():
        st.info(
            "No analysis results are available yet. Run at least one module "
            "(Vehicle Detection, Counting & Tracking, Speed Detection, Pothole Detection, or Traffic Analysis) "
            "to generate downloadable CSV and PDF reports."
        )
        return

    st.subheader("Executive Summary Preview")
    summary_rows = build_summary_rows(bundle)
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    col_csv, col_pdf = st.columns(2)
    with col_csv:
        if st.button("📊 Generate CSV Report", type="primary"):
            try:
                csv_path, csv_text = generate_csv_report(bundle)
                st.session_state["last_csv_report"] = (str(csv_path), csv_text)
                st.success(f"CSV report saved to `reports/{csv_path.name}`.")
            except Exception as exc:
                st.error(f"CSV generation failed: {exc}")

        if "last_csv_report" in st.session_state:
            cpath, ctext = st.session_state["last_csv_report"]
            st.download_button(
                "⬇️ Download CSV Report",
                data=ctext.encode("utf-8"),
                file_name=Path(cpath).name,
                mime="text/csv",
            )

    with col_pdf:
        if st.button("📑 Generate PDF Report (ReportLab)", type="primary"):
            try:
                with st.spinner("Rendering charts and building PDF report..."):
                    pdf_path, pdf_bytes = generate_pdf_report(bundle)
                st.session_state["last_pdf_report"] = (str(pdf_path), pdf_bytes)
                st.success(f"PDF report saved to `reports/{pdf_path.name}`.")
            except Exception as exc:
                st.error(f"PDF generation failed: {exc}")

        if "last_pdf_report" in st.session_state:
            ppath, pbytes = st.session_state["last_pdf_report"]
            st.download_button(
                "⬇️ Download PDF Report",
                data=pbytes,
                file_name=Path(ppath).name,
                mime="application/pdf",
            )


def page_about_project() -> None:
    st.header("ℹ️ About Project")
    st.markdown(
        """
        ### Intelligent Road Safety Vision System
        A 100% Python computer vision & AI road safety analytics platform designed for real-world traffic and road condition monitoring.

        #### Core Architecture & Modules
        1. **Vehicle Detection (`src/vehicle_detection.py`)**: Uses Ultralytics **YOLO11** to detect Cars, Motorcycles, Buses, Trucks, and Bicycles with confidence filtering and color-coded overlays.
        2. **Vehicle Counting & Tracking (`src/vehicle_counting.py`)**: Pairs YOLO11 with **ByteTrack** (`bytetrack.yaml`) to assign persistent tracking IDs across frames and avoid duplicate per-frame counting.
        3. **Vehicle Speed Detection (`src/speed_detection.py`)**: Computes calibrated vehicle velocity using:
           $$\\text{Speed (km/h)} = \\frac{\\text{Distance (meters)}}{\\text{Time (seconds)}} \\times 3.6$$
           Supports **2-Point Linear Calibration**, **4-Point Perspective Homography (`cv2.getPerspectiveTransform`)**, multi-frame timestamp windows, median + EMA smoothing, and outlier spike rejection.
        4. **Pothole Detection (`src/pothole_detection.py`)**: Dedicated inference pipeline for custom-trained road defect YOLO weights (`models/best.pt`) supporting both road images and videos.
        5. **Traffic Analysis (`src/traffic_analysis.py`)**: Computes class distributions, flow rates, time-binned vehicle activity, and configurable Low / Medium / High density classification.
        6. **Reports & Results (`src/report_generator.py`)**: Generates downloadable CSV spreadsheets and formatted **ReportLab** PDF reports with embedded Matplotlib visualizations.

        #### Key Limitations & Responsible Engineering
        - **Speed Accuracy:** Uncalibrated camera views cannot produce true real-world km/h values; always calibrate using known lane markings or road dimensions.
        - **Tracking ID Stability:** Severe occlusions or low frame rates can cause occasional ByteTrack ID switches.
        - **Pothole Detection:** Requires dedicated pothole-trained YOLO weights (`best.pt`); COCO vehicle weights cannot detect potholes.
        """
    )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()

    with st.sidebar:
        st.markdown("## 🚦 Road Safety AI")
        st.caption("Python • Streamlit • YOLO11 • ByteTrack • OpenCV")
        page = st.radio(
            "Navigation",
            [
                "🏠 Home Dashboard",
                "🚗 Vehicle Detection",
                "🔢 Vehicle Counting & Tracking",
                "⏱️ Speed Detection",
                "🕳️ Pothole Detection",
                "📊 Traffic Analysis",
                "📄 Reports & Results",
                "ℹ️ About Project",
            ],
        )

        st.divider()
        st.markdown("### ⚙️ Inference Settings")
        conf = st.slider("Confidence Threshold", 0.10, 0.90, 0.35, 0.05)
        iou = st.slider("NMS IoU Threshold", 0.10, 0.90, 0.45, 0.05)
        imgsz = st.select_slider("Inference Image Size", options=[320, 416, 480, 640, 800], value=640)
        frame_skip = st.select_slider(
            "Frame Skip (Laptop Optimization)",
            options=[1, 2, 3, 5],
            value=1,
            help="Process every Nth frame. Higher values run faster on CPU laptops.",
        )

        st.divider()
        st.markdown("### 🧠 Model Status")
        veh_path, _ = resolve_vehicle_model_path()
        pot_path, _ = resolve_pothole_model_path(st.session_state.get("custom_pothole_model_path"))
        st.write(f"Vehicle Model: {'✅ ' + veh_path.name if veh_path else '⚠️ Missing'}")
        st.write(f"Pothole Model: {'✅ ' + pot_path.name if pot_path else '⚠️ Missing (best.pt)'}")

    if page == "🏠 Home Dashboard":
        page_home_dashboard()
    elif page == "🚗 Vehicle Detection":
        page_vehicle_detection(conf, iou, imgsz, frame_skip)
    elif page == "🔢 Vehicle Counting & Tracking":
        page_vehicle_counting(conf, iou, imgsz, frame_skip)
    elif page == "⏱️ Speed Detection":
        page_speed_detection(conf, iou, imgsz, frame_skip)
    elif page == "🕳️ Pothole Detection":
        page_pothole_detection(conf, iou, imgsz, frame_skip)
    elif page == "📊 Traffic Analysis":
        page_traffic_analysis(conf, iou, imgsz, frame_skip)
    elif page == "📄 Reports & Results":
        page_reports_and_results()
    elif page == "ℹ️ About Project":
        page_about_project()


if __name__ == "__main__":
    main()
