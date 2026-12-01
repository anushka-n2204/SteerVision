"""FastAPI backend serving the Autonomous Vehicle HUD and WebSocket perception stream."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from av_dashboard_project import (
    AVPerceptionPipeline,
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    create_demo_road_video,
    open_video_writer,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="SteerVision — AV Perception HUD")
WEB_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _safe_resolve_under(root: Path, relative_path: str) -> Path:
    """Resolve a relative path and verify it stays strictly within `root`."""
    root_resolved = root.resolve()
    candidate = (root_resolved / relative_path).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError("Invalid path outside allowed directory.")
    return candidate


def _list_media_files(data_dir: Path = DATA_DIR) -> List[Dict[str, str]]:
    """List supported videos, images, and image directories inside `data/`."""
    if not data_dir.exists():
        return []
    supported = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
    items: List[Dict[str, str]] = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported:
            kind = "image" if path.suffix.lower() in IMAGE_EXTENSIONS else "video"
            items.append(
                {
                    "path": str(path.relative_to(data_dir)),
                    "name": path.name,
                    "kind": kind,
                }
            )
    return items


@app.get("/")
async def index() -> FileResponse:
    """Serve the custom AV HUD dashboard HTML."""
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend assets not found.")
    return FileResponse(str(index_file))


@app.get("/api/health")
async def health() -> Dict[str, str]:
    """Simple health probe."""
    return {"status": "ok"}


@app.get("/api/media")
async def list_media() -> Dict[str, Any]:
    """Return available local media in `data/`."""
    return {"media": _list_media_files(DATA_DIR)}


@app.post("/api/demo")
async def generate_demo() -> Dict[str, str]:
    """Ensure the built-in synthetic road clip exists in `data/demo_drive.mp4`."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    demo_path = DATA_DIR / "demo_drive.mp4"
    await asyncio.to_thread(create_demo_road_video, demo_path)
    return {"path": "demo_drive.mp4", "kind": "video"}


@app.post("/api/upload")
async def upload_media(file: UploadFile = File(...)) -> JSONResponse:
    """Upload a video or image into `data/uploads/`."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    safe_name = Path(file.filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in (VIDEO_EXTENSIONS | IMAGE_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Use mp4/avi/mov/mkv or png/jpg.",
        )

    uploads_dir = DATA_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = _safe_resolve_under(DATA_DIR, f"uploads/{safe_name}")
    content = await file.read()
    dest.write_bytes(content)

    kind = "image" if suffix in IMAGE_EXTENSIONS else "video"
    return JSONResponse(
        {"path": f"uploads/{safe_name}", "name": safe_name, "kind": kind}
    )


@app.get("/outputs/{filename}")
async def get_output(filename: str) -> FileResponse:
    """Serve generated output media from `outputs/`."""
    safe_name = Path(filename).name
    target = _safe_resolve_under(OUTPUTS_DIR, safe_name)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found.")
    media_type = "image/png" if target.suffix.lower() == ".png" else "video/mp4"
    return FileResponse(str(target), media_type=media_type, filename=safe_name)


def _encode_frame_jpeg(frame: np.ndarray, quality: int = 80) -> str:
    """Encode a BGR frame to a base64 JPEG data URL."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_frame_payload(
    res: Any,
    total_frames: int,
    fps: float,
    inference_ms: float,
) -> Dict[str, Any]:
    """Serialize FrameResult + base64 JPEG frame for WebSocket transport."""
    speeds = [o.velocity_px_per_sec for o in res.objects]
    class_counts: Dict[str, int] = {}
    objects_payload = []
    for obj in res.objects:
        class_counts[obj.label] = class_counts.get(obj.label, 0) + 1
        objects_payload.append(
            {
                "id": obj.track_id,
                "label": obj.label,
                "speed_px_s": round(obj.velocity_px_per_sec, 1),
                "center": list(obj.center),
                "predicted": list(obj.predicted_center) if obj.predicted_center else None,
            }
        )

    return {
        "type": "frame",
        "frame_index": res.frame_index,
        "total_frames": total_frames,
        "fps": round(fps, 1),
        "inference_ms": round(inference_ms, 1),
        "object_count": len(res.objects),
        "avg_speed_px_s": round(float(np.mean(speeds)) if speeds else 0.0, 1),
        "max_speed_px_s": round(float(np.max(speeds)) if speeds else 0.0, 1),
        "lane_status": res.lane.lane_status,
        "lateral_offset_px": (
            round(float(res.lane.lateral_offset_px), 1)
            if res.lane.lateral_offset_px is not None
            else None
        ),
        "class_counts": class_counts,
        "objects": objects_payload,
        "image": _encode_frame_jpeg(res.annotated_frame),
    }


def _stream_perception_sync(
    config: Dict[str, Any],
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue,
    stop_event: threading.Event,
) -> None:
    """Run AVPerceptionPipeline synchronously in a worker thread and push frames to queue."""
    try:
        source = config.get("source", "demo")
        if source == "demo":
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            input_path = create_demo_road_video(DATA_DIR / "demo_drive.mp4")
        else:
            rel_path = str(config.get("media_path") or "")
            if not rel_path:
                raise ValueError("Please select or upload a media file.")
            input_path = _safe_resolve_under(DATA_DIR, rel_path)
            if not input_path.exists():
                raise FileNotFoundError(f"Media not found: {rel_path}")

        det_model = str(config.get("model") or "yolov8n.pt")
        conf = float(config.get("conf", 0.25))
        lane_mode = str(config.get("lane_mode", "cv"))
        lane_model = config.get("lane_model") or None
        trail_length = int(config.get("trail_length", 30))
        prediction_horizon = int(config.get("prediction_horizon", 5))
        include_all_classes = bool(config.get("include_all_classes", False))
        max_frames_raw = int(config.get("max_frames", 0) or 0)
        max_frames: Optional[int] = max_frames_raw if max_frames_raw > 0 else None

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        is_image = input_path.suffix.lower() in IMAGE_EXTENSIONS

        pipeline = AVPerceptionPipeline(
            det_model=det_model,
            conf=conf,
            lane_mode=lane_mode,
            lane_model=lane_model,
            trail_length=trail_length,
            prediction_horizon=prediction_horizon,
            include_all_classes=include_all_classes,
            fps=10.0,
        )

        if is_image:
            frame = cv2.imread(str(input_path))
            if frame is None:
                raise RuntimeError(f"Failed to read image: {input_path.name}")
            t0 = time.perf_counter()
            res = pipeline.process_frame(frame)
            inf_ms = (time.perf_counter() - t0) * 1000.0
            out_name = f"{input_path.stem}_hud.png"
            cv2.imwrite(str(OUTPUTS_DIR / out_name), res.annotated_frame)
            payload = _build_frame_payload(res, total_frames=1, fps=1.0, inference_ms=inf_ms)
            loop.call_soon_threadsafe(queue.put_nowait, payload)
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {
                    "type": "complete",
                    "kind": "image",
                    "output_name": out_name,
                    "output_url": f"/outputs/{out_name}",
                    "stopped": False,
                },
            )
            return

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {input_path.name}")

        writer: Optional[cv2.VideoWriter] = None
        out_name = f"{input_path.stem}_hud.mp4"
        out_path = OUTPUTS_DIR / out_name
        try:
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            fps = float(video_fps) if video_fps and video_fps > 0 else 10.0
            pipeline.fps = fps
            total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            total_frames = min(total_raw, max_frames) if (total_raw and max_frames) else (max_frames or total_raw)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = open_video_writer(out_path, fps, width, height)

            processed = 0
            while not stop_event.is_set():
                if max_frames is not None and processed >= max_frames:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                t0 = time.perf_counter()
                res = pipeline.process_frame(frame)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                writer.write(res.annotated_frame)
                processed += 1

                payload = _build_frame_payload(
                    res, total_frames=total_frames, fps=fps, inference_ms=inf_ms
                )
                loop.call_soon_threadsafe(queue.put_nowait, payload)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        loop.call_soon_threadsafe(
            queue.put_nowait,
            {
                "type": "complete",
                "kind": "video",
                "output_name": out_name,
                "output_url": f"/outputs/{out_name}",
                "stopped": stop_event.is_set(),
            },
        )
    except Exception as exc:
        loop.call_soon_threadsafe(
            queue.put_nowait, {"type": "error", "message": str(exc)}
        )
    finally:
        loop.call_soon_threadsafe(queue.put_nowait, None)


@app.websocket("/ws/run")
async def websocket_run(websocket: WebSocket) -> None:
    """WebSocket endpoint streaming annotated frames and telemetry JSON in real time."""
    await websocket.accept()
    stop_event = threading.Event()

    try:
        raw_msg = await websocket.receive_text()
        config = json.loads(raw_msg)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        worker = threading.Thread(
            target=_stream_perception_sync,
            args=(config, loop, queue, stop_event),
            daemon=True,
        )
        worker.start()

        async def _listen_for_stop() -> None:
            try:
                while True:
                    msg = await websocket.receive_text()
                    data = json.loads(msg)
                    if data.get("action") == "stop":
                        stop_event.set()
                        break
            except (WebSocketDisconnect, Exception):
                stop_event.set()

        listener_task = asyncio.create_task(_listen_for_stop())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                await websocket.send_json(item)
        finally:
            stop_event.set()
            listener_task.cancel()
    except WebSocketDisconnect:
        stop_event.set()
