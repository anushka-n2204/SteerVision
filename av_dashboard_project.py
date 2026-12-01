"""Autonomous Vehicle perception pipeline: detection, tracking, lanes, and trajectory."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from lane_detection import LaneDetectionResult, LaneDetector, create_lane_detector

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

# Uniform display name and BGR color table covering both COCO and KITTI labels.
CLASS_STYLE_MAP: Dict[str, Tuple[str, Tuple[int, int, int]]] = {
    "car": ("Car", (0, 255, 0)),
    "person": ("Pedestrian", (255, 90, 90)),
    "pedestrian": ("Pedestrian", (255, 90, 90)),
    "bicycle": ("Cyclist", (0, 165, 255)),
    "cyclist": ("Cyclist", (0, 165, 255)),
    "motorcycle": ("Motorcycle", (0, 220, 255)),
    "motorbike": ("Motorcycle", (0, 220, 255)),
    "bus": ("Bus", (255, 200, 0)),
    "truck": ("Truck", (200, 100, 255)),
    "van": ("Van", (120, 255, 180)),
    "tram": ("Tram", (180, 180, 255)),
}


@dataclass
class TrackedObject:
    """Single tracked road actor with velocity and predicted future center."""

    track_id: Optional[int]
    label: str
    color: Tuple[int, int, int]
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    velocity_px_per_frame: float
    velocity_px_per_sec: float
    predicted_center: Optional[Tuple[int, int]]


@dataclass
class FrameResult:
    """Annotated frame and structured perception telemetry for one frame."""

    frame_index: int
    annotated_frame: np.ndarray
    objects: List[TrackedObject]
    lane: LaneDetectionResult


def resolve_class_style(
    raw_name: str, include_all_classes: bool = False
) -> Optional[Tuple[str, Tuple[int, int, int]]]:
    """Map a model class name to a canonical display label and BGR color."""
    key = raw_name.strip().lower()
    if key in CLASS_STYLE_MAP:
        return CLASS_STYLE_MAP[key]
    if include_all_classes:
        return raw_name.title(), (0, 255, 255)
    return None


class AVPerceptionPipeline:
    """Stateful perception pipeline for road object tracking, lane overlay, and prediction."""

    def __init__(
        self,
        det_model: str = "yolov8n.pt",
        tracker: str = "bytetrack.yaml",
        conf: float = 0.25,
        lane_mode: str = "cv",
        lane_model: Optional[str] = None,
        trail_length: int = 30,
        prediction_horizon: int = 5,
        include_all_classes: bool = False,
        fps: float = 10.0,
    ) -> None:
        self.model_det = YOLO(det_model)
        self.tracker = tracker
        self.conf = conf
        self.lane_detector: LaneDetector = create_lane_detector(
            mode=lane_mode, lane_model=lane_model, conf=conf
        )
        self.trail_length = max(2, trail_length)
        self.prediction_horizon = max(1, prediction_horizon)
        self.include_all_classes = include_all_classes
        self.fps = fps if fps > 0 else 10.0

        self.prev_centers: Dict[int, Tuple[int, int]] = {}
        self.trajectories: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=self.trail_length)
        )
        self.frame_index = 0

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """Run object tracking, lane detection, velocity/trajectory prediction, and HUD rendering."""
        self.frame_index += 1

        # Run tracking on the clean frame before overlaying lane graphics.
        det_results = self.model_det.track(
            frame,
            tracker=self.tracker,
            conf=self.conf,
            persist=True,
            verbose=False,
        )
        lane_result = self.lane_detector.detect(frame)
        vis_frame = lane_result.overlay.copy()

        tracked_objects: List[TrackedObject] = []
        boxes = det_results[0].boxes if det_results else None
        model_names = self.model_det.names

        if boxes is not None:
            for det in boxes:
                cls_id = int(det.cls[0])
                raw_name = (
                    model_names.get(cls_id, str(cls_id))
                    if isinstance(model_names, dict)
                    else str(model_names[cls_id])
                )
                style = resolve_class_style(
                    raw_name, include_all_classes=self.include_all_classes
                )
                if style is None:
                    continue

                label, color = style
                xmin, ymin, xmax, ymax = map(int, det.xyxy[0].tolist())
                cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2
                track_id = int(det.id.item()) if det.id is not None else None

                vel_px_frame, vel_px_sec, pred_center = self._update_track_motion(
                    track_id, (cx, cy)
                )

                obj = TrackedObject(
                    track_id=track_id,
                    label=label,
                    color=color,
                    bbox=(xmin, ymin, xmax, ymax),
                    center=(cx, cy),
                    velocity_px_per_frame=vel_px_frame,
                    velocity_px_per_sec=vel_px_sec,
                    predicted_center=pred_center,
                )
                tracked_objects.append(obj)
                self._draw_object(vis_frame, obj)

        self._draw_hud(vis_frame, tracked_objects, lane_result)
        return FrameResult(
            frame_index=self.frame_index,
            annotated_frame=vis_frame,
            objects=tracked_objects,
            lane=lane_result,
        )

    def _update_track_motion(
        self, track_id: Optional[int], center: Tuple[int, int]
    ) -> Tuple[float, float, Optional[Tuple[int, int]]]:
        """Update trajectory history and compute velocity + predicted next position."""
        if track_id is None:
            return 0.0, 0.0, None

        cx, cy = center
        if track_id in self.prev_centers:
            px, py = self.prev_centers[track_id]
            vel_px_frame = float(np.hypot(cx - px, cy - py))
        else:
            vel_px_frame = 0.0

        self.prev_centers[track_id] = center
        trail = self.trajectories[track_id]
        trail.append(center)

        pred_center: Optional[Tuple[int, int]] = None
        if len(trail) >= 2:
            # Average the last few frame deltas to smooth single-frame bounding box jitter.
            window = min(4, len(trail) - 1)
            dx_avg = (trail[-1][0] - trail[-1 - window][0]) / window
            dy_avg = (trail[-1][1] - trail[-1 - window][1]) / window
            pred_center = (
                int(cx + dx_avg * self.prediction_horizon),
                int(cy + dy_avg * self.prediction_horizon),
            )

        return vel_px_frame, vel_px_frame * self.fps, pred_center

    def _draw_object(self, frame: np.ndarray, obj: TrackedObject) -> None:
        """Draw bounding box, trajectory trail, predicted point, and label."""
        xmin, ymin, xmax, ymax = obj.bbox
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), obj.color, 2)

        if obj.track_id is not None:
            trail = self.trajectories[obj.track_id]
            for i in range(1, len(trail)):
                cv2.line(frame, trail[i - 1], trail[i], (255, 255, 0), 2)
            if obj.predicted_center is not None:
                cv2.arrowedLine(
                    frame, obj.center, obj.predicted_center, (0, 0, 255), 2, tipLength=0.3
                )
                cv2.circle(frame, obj.predicted_center, 5, (0, 0, 255), -1)

        id_part = f" ID:{obj.track_id}" if obj.track_id is not None else ""
        text = f"{obj.label}{id_part} {obj.velocity_px_per_sec:.0f}px/s"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, 0.5, 1)
        pill_top = max(0, ymin - th - baseline - 6)
        pill_bottom = max(th + baseline + 6, ymin)
        cv2.rectangle(
            frame, (xmin, pill_top), (xmin + tw + 8, pill_bottom), obj.color, -1
        )
        cv2.putText(
            frame,
            text,
            (xmin + 4, pill_bottom - baseline - 3),
            font,
            0.5,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    def _draw_hud(
        self,
        frame: np.ndarray,
        objects: List[TrackedObject],
        lane: LaneDetectionResult,
    ) -> None:
        """Draw a compact status bar in the top-left corner."""
        offset_str = (
            f"{lane.lateral_offset_px:+.0f}px"
            if lane.lateral_offset_px is not None
            else "N/A"
        )
        hud_lines = [
            f"Frame: {self.frame_index} | Objects: {len(objects)}",
            f"Lane: {lane.lane_status} (Offset: {offset_str})",
        ]
        box_w, box_h = 340, 56
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, dst=frame)

        for idx, line in enumerate(hud_lines):
            cv2.putText(
                frame,
                line,
                (20, 32 + idx * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )


def _discover_default_input(data_dir: Path) -> Path:
    """Locate a default video or image sequence inside `data/`."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"No --input specified and '{data_dir}' does not exist. "
            "Pass --input <video_or_image_dir> or add media to data/."
        )

    for candidate in sorted(data_dir.rglob("*")):
        if candidate.is_file() and candidate.suffix.lower() in VIDEO_EXTENSIONS:
            return candidate

    image_dirs = sorted(
        {
            p.parent
            for p in data_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }
    )
    if image_dirs:
        return image_dirs[0]

    raise FileNotFoundError(
        f"No supported videos or images found in '{data_dir}'. "
        "Add a video/KITTI images to data/ or pass --input <path>."
    )


def _iter_frames_from_path(
    input_path: Path, default_fps: float
) -> Tuple[Iterable[np.ndarray], float, Tuple[int, int], bool]:
    """Return frame iterator, fps, (width, height), and is_single_image flag."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_dir():
        image_files = sorted(
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_files:
            raise FileNotFoundError(f"No image files found in directory: {input_path}")
        first = cv2.imread(str(image_files[0]))
        if first is None:
            raise RuntimeError(f"Failed to read first image: {image_files[0]}")
        h, w = first.shape[:2]

        def _dir_iter() -> Iterable[np.ndarray]:
            for img_path in image_files:
                img = cv2.imread(str(img_path))
                if img is not None:
                    if img.shape[:2] != (h, w):
                        img = cv2.resize(img, (w, h))
                    yield img

        return _dir_iter(), default_fps, (w, h), False

    if input_path.suffix.lower() in IMAGE_EXTENSIONS:
        img = cv2.imread(str(input_path))
        if img is None:
            raise RuntimeError(f"Failed to read image: {input_path}")
        h, w = img.shape[:2]
        return iter([img]), default_fps, (w, h), True

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {input_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = video_fps if video_fps and video_fps > 0 else default_fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _video_iter() -> Iterable[np.ndarray]:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
        finally:
            cap.release()

    return _video_iter(), fps, (w, h), False


def open_video_writer(
    output_path: Path, fps: float, width: int, height: int
) -> cv2.VideoWriter:
    """Open a VideoWriter, preferring browser-compatible H.264 ('avc1') before 'mp4v'."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc_code in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*fourcc_code),
            fps,
            (width, height),
        )
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Failed to open VideoWriter for: {output_path}")


def create_demo_road_video(
    target_path: Path, num_frames: int = 45, fps: float = 15.0
) -> Path:
    """Generate a synthetic driving clip with moving lane perspective for local testing."""
    width, height = 640, 360
    writer = open_video_writer(target_path, fps, width, height)
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 42, dtype=np.uint8)
            cv2.rectangle(frame, (0, 0), (width, int(height * 0.56)), (170, 140, 110), -1)
            drift = int(35 * np.sin(i / 7.0))

            cv2.line(
                frame,
                (140 + drift, int(height * 0.96)),
                (275 + drift // 2, int(height * 0.60)),
                (245, 245, 245),
                7,
            )
            cv2.line(
                frame,
                (500 + drift, int(height * 0.96)),
                (365 + drift // 2, int(height * 0.60)),
                (40, 220, 245),
                7,
            )

            dash_offset = (i * 12) % 60
            for y_start in range(int(height * 0.62) + dash_offset, height, 60):
                y_end = min(height, y_start + 28)
                t0 = (y_start - height * 0.60) / (height * 0.36)
                t1 = (y_end - height * 0.60) / (height * 0.36)
                x0 = int(320 + drift * (0.5 + 0.5 * t0))
                x1 = int(320 + drift * (0.5 + 0.5 * t1))
                cv2.line(frame, (x0, y_start), (x1, y_end), (210, 210, 210), 4)

            writer.write(frame)
    finally:
        writer.release()

    return target_path


def run_pipeline(args: argparse.Namespace) -> Path:
    """Execute the AV perception pipeline according to parsed CLI arguments."""
    input_path = (
        Path(args.input) if args.input else _discover_default_input(Path("data"))
    )
    frames, fps, (width, height), is_single_image = _iter_frames_from_path(
        input_path, default_fps=args.fps
    )

    if args.output:
        output_path = Path(args.output)
    elif is_single_image:
        output_path = Path("outputs") / f"{input_path.stem}_output.png"
    else:
        output_path = Path("outputs") / f"{input_path.stem}_dashboard.mp4"

    if not args.no_save:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    pipeline = AVPerceptionPipeline(
        det_model=args.model,
        tracker=args.tracker,
        conf=args.conf,
        lane_mode=args.lane_mode,
        lane_model=args.lane_model,
        trail_length=args.trail_length,
        prediction_horizon=args.prediction_horizon,
        include_all_classes=args.all_classes,
        fps=fps,
    )

    writer: Optional[cv2.VideoWriter] = None
    if not args.no_save and not is_single_image:
        writer = open_video_writer(output_path, fps, width, height)

    processed = 0
    try:
        for frame in frames:
            if args.max_frames is not None and processed >= args.max_frames:
                break
            result = pipeline.process_frame(frame)
            processed += 1

            if not args.no_save:
                if is_single_image:
                    cv2.imwrite(str(output_path), result.annotated_frame)
                elif writer is not None:
                    writer.write(result.annotated_frame)
    finally:
        if writer is not None:
            writer.release()

    print(f"Processed {processed} frame(s) from '{input_path}'.")
    if not args.no_save:
        print(f"Output saved to '{output_path}'.")
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for local execution."""
    parser = argparse.ArgumentParser(
        description="Autonomous Vehicle Perception Pipeline (YOLOv8 + ByteTrack + Lane Detection)"
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default=None,
        help="Path to input video, image, or frame directory (default: auto-detect in data/).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Path to output video/image (default: saved under outputs/).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLOv8 detection model weights (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        help="Ultralytics tracker config (default: bytetrack.yaml).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection/segmentation confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--lane-mode",
        choices=["cv", "yolo-seg", "off"],
        default="cv",
        help="Lane detection backend: 'cv' (classical HLS+Sobel+Hough), 'yolo-seg', or 'off'.",
    )
    parser.add_argument(
        "--lane-model",
        type=str,
        default=None,
        help="Path to custom lane YOLOv8-seg weights (required if --lane-mode yolo-seg).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Fallback FPS for image sequence directories (default: 10.0).",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=30,
        help="Maximum trajectory trail points kept per tracked object (default: 30).",
    )
    parser.add_argument(
        "--prediction-horizon",
        type=int,
        default=5,
        help="Frames ahead to project predicted object center (default: 5).",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Display all detected model classes instead of filtering to road actors.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on number of frames to process.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run inference without writing output media to disk.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
