# 🚗 SteerVision

[![CI](https://github.com/anushka-n2204/SteerVision/actions/workflows/ci.yml/badge.svg)](https://github.com/anushka-n2204/SteerVision/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Real-time autonomous driving perception HUD powered by **YOLOv8**, **ByteTrack**, **ego-lane detection**, and **trajectory prediction**, streamed live over **FastAPI + WebSockets**.

---

## 🎬 Preview

| Synthetic Road Demo (Lane & Tracking) | Street Scene Detection |
| :---: | :---: |
| ![SteerVision Demo](docs/demo_preview.gif) | ![SteerVision Street Detection](docs/street_preview.jpg) |

---

## 📖 Overview

**SteerVision** is an end-to-end autonomous vehicle perception pipeline and dark telemetry HUD. It processes dashcam videos, KITTI-style image sequences, single road images, or a built-in synthetic demo clip to deliver:

- **Road Actor Detection & Persistent Tracking** — identifies cars, pedestrians, cyclists, motorcycles, buses, and trucks with unified COCO/KITTI class mapping and ByteTrack IDs (`persist=True`).
- **Velocity & Motion Forecasting** — computes per-object speed (`px/s`), draws historical motion trails, and projects predicted future centers.
- **Ego-Lane Detection & Drift Telemetry** — highlights the drivable corridor using a built-in **Classical CV** backend (HLS color masking + Sobel-X/Canny edges + trapezoidal ROI + Hough lines + EMA temporal smoothing) or custom **YOLOv8-seg** lane weights, reporting lateral offset and lane status (`Centered`, `Drift Left`, `Drift Right`, `Partial`, `Searching`).
- **Live Web HUD & H.264 Playback** — streams annotated frames, KPI metrics, lateral drift gauge, real-time canvas charts, and a tracked-objects table via WebSockets, then saves playable/downloadable `.mp4` or `.png` outputs.

---

## 🏗️ Architecture

```
Video / Image / KITTI Seq / Built-in Demo
                  │
                  ▼
      AVPerceptionPipeline (av_dashboard_project.py)
        ├── YOLOv8 + ByteTrack (clean-frame detection & persistent IDs)
        ├── Motion Estimator (velocity in px/s, trail history, horizon forecast)
        └── LaneDetector (lane_detection.py: Classical CV or YOLOv8-seg)
                  │
        ┌─────────┴──────────┐
        ▼                    ▼
 FastAPI + WebSocket      CLI Mode
 (app.py -> /ws/run)      (outputs/*.mp4, *.png)
        │
        ▼
 SteerVision HUD (web/index.html, styles.css, app.js)
```

---

## 📁 Project Structure

```
SteerVision/
├── app.py                    # FastAPI server, REST endpoints & /ws/run WebSocket stream
├── web/                      # Custom dark AV HUD frontend (HTML/CSS/JS)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── av_dashboard_project.py   # Core AVPerceptionPipeline & local CLI runner
├── lane_detection.py         # Classical CV & YOLOv8-seg lane detection backends
├── tests/
│   ├── test_pipeline.py      # Unit & end-to-end perception pipeline tests
│   └── test_api.py           # FastAPI & WebSocket integration tests
├── requirements.txt          # Python dependencies
├── .gitignore
├── data/                     # Optional: local videos, images, or KITTI sequences
└── outputs/                  # Annotated MP4/PNG outputs saved here
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/anushka-n2204/SteerVision.git
cd SteerVision
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Launch the SteerVision Web HUD

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser:
- Select **Demo** and click **Start** to test immediately with a built-in synthetic road clip (no dataset required).
- Or choose **Upload** / **Local** (for files placed in `data/`) to inspect real dashcam footage or street images.

### 3. Run via CLI (Headless Batch Processing)

```bash
# Auto-discover media in data/ and save annotated output to outputs/
.venv/bin/python av_dashboard_project.py

# Process a specific driving video
.venv/bin/python av_dashboard_project.py --input path/to/drive.mp4 --output outputs/result.mp4

# Process a KITTI image sequence folder
.venv/bin/python av_dashboard_project.py --input path/to/kitti/image_2 --fps 10

# Use custom YOLOv8-seg lane weights instead of built-in classical CV
.venv/bin/python av_dashboard_project.py --input drive.mp4 --lane-mode yolo-seg --lane-model path/to/lane_seg.pt
```

### 4. Run Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## 🌐 API & WebSocket Endpoints

| Endpoint | Method / Protocol | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the SteerVision HUD web UI |
| `/api/health` | `GET` | Health check (`{"status": "ok"}`) |
| `/api/media` | `GET` | Lists videos and images available in `data/` |
| `/api/upload` | `POST` | Uploads media safely into `data/uploads/` |
| `/api/demo` | `POST` | Generates `data/demo_drive.mp4` |
| `/ws/run` | `WebSocket` | Streams JPEG frames, telemetry JSON, and completion URL |
| `/outputs/{filename}` | `GET` | Serves saved `.mp4` / `.png` outputs for playback and download |

---

## 🖥️ CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input`, `-i` | Auto (`data/`) | Video file, image, or frame directory |
| `--output`, `-o` | `outputs/...` | Output video or image path |
| `--model` | `yolov8n.pt` | YOLOv8 detection weights |
| `--tracker` | `bytetrack.yaml` | Ultralytics tracker configuration |
| `--conf` | `0.25` | Detection/segmentation confidence threshold |
| `--lane-mode` | `cv` | Lane backend: `cv`, `yolo-seg`, or `off` |
| `--lane-model` | `None` | Custom YOLOv8-seg weights (required for `yolo-seg`) |
| `--fps` | `10.0` | Fallback FPS for image sequence directories |
| `--trail-length` | `30` | Maximum trajectory points stored per track ID |
| `--prediction-horizon` | `5` | Frames ahead to project predicted object center |
| `--all-classes` | `False` | Display all model classes instead of road actors only |
| `--max-frames` | `None` | Optional cap on frames processed |
| `--no-save` | `False` | Run inference without writing output files |

---

## 🛠️ Tech Stack

- **Perception & Tracking:** Python 3.10+, Ultralytics YOLOv8, ByteTrack (`lap`), PyTorch, TorchVision
- **Computer Vision:** OpenCV (`opencv-python-headless`), NumPy, Pillow
- **Backend & Streaming:** FastAPI, Uvicorn, WebSockets
- **Frontend:** Semantic HTML5, Modern CSS Grid, Vanilla ES Modules + HTML5 Canvas

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
