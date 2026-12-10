# Intelligent Road Safety Vision System

An end-to-end **Python**, **AI**, and **Computer Vision** web application built with **Streamlit**, **Ultralytics YOLO11**, **ByteTrack**, **OpenCV**, **Plotly**, **ImageIO-FFmpeg**, and **ReportLab** for automated road traffic monitoring and safety inspection.

---

## 1. Project Introduction

Road safety monitoring requires continuous analysis of traffic volume, vehicle speeds, road surface defects (potholes), and congestion levels. The **Intelligent Road Safety Vision System** provides an interactive, 100% Python-based dashboard where users can upload road videos and images, run deep-learning detection and multi-object tracking, calibrate camera geometry for speed estimation, analyze traffic density over time, and export structured CSV and PDF safety reports.

---

## 2. Aim and Objectives

- **Aim:** Develop a modular, practical, and browser-accessible road safety vision system implemented entirely in Python.
- **Objectives:**
  1. Detect multiple road vehicle categories (**Car**, **Motorcycle**, **Bus**, **Truck**, **Bicycle**) using **YOLO11**.
  2. Track vehicles across video frames with **ByteTrack** to assign unique IDs and prevent duplicate frame-by-frame counting.
  3. Estimate vehicle speed in **km/h** using real frame timestamps, camera calibration (linear distance or 4-point perspective homography), and multi-frame smoothing.
  4. Detect road **potholes** in both images and videos using a dedicated custom-trained YOLO model (`best.pt`).
  5. Classify **traffic density** (`Low`, `Medium`, `High`) using configurable thresholds and visualize traffic distribution over time.
  6. Generate downloadable **CSV** and **PDF** reports summarizing real analysis results.

---

## 3. Key Features

- **Home Dashboard:** Real-time session KPIs, module status indicators, and processing history (never displays hardcoded or fake metrics).
- **Vehicle Detection (`src/vehicle_detection.py`):** Frame-by-frame YOLO11 inference, color-coded bounding boxes, confidence scores, per-class counts, and H.264 MP4 output.
- **Vehicle Counting & Tracking (`src/vehicle_counting.py`):** YOLO11 + ByteTrack persistent IDs, trajectory trails, minimum-frame flicker filtering, and unique category tables.
- **Vehicle Speed Detection (`src/speed_detection.py`):**
  - Supports **2-Point Linear Calibration** and **4-Point Perspective Homography (`cv2.getPerspectiveTransform`)**.
  - Explicitly labels results as **Uncalibrated (`px/s`)** when calibration is not configured.
  - Applies rolling median + exponential moving average (EMA) smoothing and outlier capping.
- **Pothole Detection (`src/pothole_detection.py`):** Supports custom-trained YOLO `.pt` weights (`models/best.pt` or UI upload) for both images and videos, with validation to ensure COCO vehicle weights are never misrepresented as pothole detectors.
- **Traffic Analysis (`src/traffic_analysis.py`):** Computes vehicle distributions, flow rates (vehicles/min), time-interval congestion bins, and Low/Medium/High density classification.
- **Reports & Results (`src/report_generator.py`):** Exports multi-section **CSV** files and **ReportLab PDF** documents with embedded Matplotlib charts.
- **Laptop Performance Optimization:** Cached YOLO models (`@st.cache_resource`), configurable `imgsz`, confidence thresholds, and optional frame skipping (`1x`–`5x`).

---

## 4. Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python (3.11 / 3.12 / 3.13) |
| Web Frontend & Dashboard | Streamlit |
| Backend Processing | Python (`src/` modules) |
| Object Detection | Ultralytics YOLO11 |
| Multi-Object Tracking | ByteTrack (`bytetrack.yaml`) |
| Video & Image Processing | OpenCV (`cv2`), Pillow |
| Numerical & Data Processing | NumPy, Pandas, SciPy |
| Interactive Visualizations | Plotly, Matplotlib |
| Browser-Compatible Video Encoding | FFmpeg (`imageio-ffmpeg`, `libx264`) |
| PDF Report Generation | ReportLab |

---

## 5. Software Requirements

- **Operating System:** Windows 10 / Windows 11 (64-bit) — also compatible with Linux/macOS
- **Python:** Python 3.11+ (tested on Python 3.13)
- **RAM:** 8 GB minimum recommended (16 GB preferred for HD video)
- **Disk Space:** ~2 GB free for virtual environment, PyTorch, and YOLO weights
- **FFmpeg:** Bundled automatically via `imageio-ffmpeg` (no separate system FFmpeg installation required)

---

## 6. Installation & Setup (Windows PowerShell)

### Step 1: Install Python
Download Python 3.11+ from [python.org](https://www.python.org/downloads/windows/) and check **"Add python.exe to PATH"** during installation. Verify in PowerShell:

```powershell
python --version
```

### Step 2: Navigate to the Project Folder
```powershell
cd F:\Intelligent-Road-Safety-System
```

### Step 3: Create and Activate a Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script activation, run once:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### Step 4: Install Dependencies
Upgrade `pip` and install PyTorch (CPU build recommended for standard Windows laptops without NVIDIA GPU) and project requirements:

```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

*(If you have an NVIDIA GPU with CUDA installed, omit the `--index-url` line and install standard CUDA PyTorch from pytorch.org.)*

---

## 7. Project Folder Structure

```text
Intelligent-Road-Safety-System/
│
├── .streamlit/
│   └── config.toml           # Dark navy theme & upload size config
├── app.py                    # Main Streamlit web dashboard
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── video_utils.py        # Video validation, H.264 writer, model loaders
│   ├── vehicle_detection.py  # YOLO11 vehicle detection pipeline
│   ├── vehicle_counting.py   # YOLO11 + ByteTrack unique counting
│   ├── speed_detection.py    # Calibrated speed estimation & smoothing
│   ├── pothole_detection.py  # Custom-weight pothole image/video inference
│   ├── traffic_analysis.py   # Density & time-interval analytics
│   └── report_generator.py   # CSV & ReportLab PDF export
│
├── models/                   # Place yolo11n.pt and custom best.pt here
├── data/                     # Saved uploaded input media
├── output/                   # Annotated output videos & images
├── reports/                  # Generated CSV & PDF reports
└── screenshots/              # Optional documentation screenshots
```

---

## 8. Model Setup

### A. Vehicle Detection & Tracking Model (`yolo11n.pt`)
- The system looks for `models/yolo11n.pt` (or `models/yolov11n.pt`).
- If missing, click **"Download Official YOLO11n Weights"** inside the Streamlit app, or run:
  ```powershell
  python -c "from src.video_utils import download_yolo11_weights; download_yolo11_weights('yolo11n.pt')"
  ```

### B. Pothole Detection Model (`best.pt`)
General COCO weights (`yolo11n.pt`) **cannot** detect potholes. You must provide custom-trained YOLO weights:
1. Obtain or train a pothole detection YOLO model (`best.pt`) using a labeled pothole dataset (e.g., *RDD2022* or *Roboflow Pothole Dataset*):
   ```powershell
   yolo detect train model=yolo11n.pt data=path\to\pothole_data.yaml epochs=50 imgsz=640
   ```
2. Copy the trained weights to `models\best.pt` or upload the `.pt` file directly in the **Pothole Detection** page.

---

## 9. How to Run the Application

From the activated virtual environment in PowerShell:

```powershell
streamlit run app.py
```

Streamlit will open the dashboard automatically in your browser (usually at `http://localhost:8501`).

---

## 10. How to Use Each Module & Speed Calibration

1. **Vehicle Detection:** Upload an `.mp4`, `.avi`, or `.mov` video and click **Start Vehicle Detection** to view annotated video output and class statistics.
2. **Vehicle Counting & Tracking:** Run ByteTrack tracking to assign persistent IDs and generate unique counts per vehicle category.
3. **Speed Detection:**
   - **Linear Calibration:** Measure a known real-world distance (in meters, e.g., a 10 m lane segment or crosswalk) and enter its matching pixel distance or two `(x, y)` coordinates using the frame coordinate grid preview.
   - **Perspective Transformation (Recommended for Angled Cameras):** Enter 4 corner coordinates `(TL, TR, BR, BL)` of a rectangular road region and specify its real-world width and length in meters. OpenCV `cv2.getPerspectiveTransform` maps bottom-center vehicle coordinates to ground-plane meters.
   - **Speed Formula:**
     $$\text{Speed (km/h)} = \frac{\text{Distance (meters)}}{\text{Time (seconds)}} \times 3.6$$
   - **Uncalibrated Mode:** If no calibration is provided, outputs are explicitly labeled as **Uncalibrated (`px/s`)**.
4. **Pothole Detection:** Upload road images or videos once `models/best.pt` is configured.
5. **Traffic Analysis:** Configure `Low` / `Medium` / `High` thresholds and time bin interval (seconds) to analyze traffic density from actual detection/tracking runs.
6. **Reports & Results:** Export a structured **CSV** or formatted **PDF** safety report into `reports/`.

---

## 11. Limitations & Future Scope

### Limitations
- **Camera Perspective & Calibration:** Linear pixel-per-meter scaling assumes constant camera depth; angled CCTV views require 4-point perspective calibration for accurate ground-plane distances.
- **ID Switches:** Heavy vehicle occlusions, motion blur, or high frame-skip settings can cause ByteTrack to reassign tracking IDs.
- **Density Thresholds:** Fixed average-vehicles-per-frame thresholds depend on road lane count, camera field-of-view, and clip duration.
- **CPU Inference Speed:** Standard laptops without NVIDIA GPUs process high-resolution videos more slowly; use `Frame Skip = 2` or `3` and `imgsz = 416` or `480` for faster throughput.

### Future Scope
- Multi-camera RTSP live stream support.
- Automated lane segmentation and region-of-interest (ROI) speed zones.
- License plate / helmet violation detection extensions.
- Cloud database logging and real-time alert notifications.
