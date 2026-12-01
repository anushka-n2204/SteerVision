"""Lane detection backends for the Autonomous Vehicle Dashboard pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

import cv2
import numpy as np

Point = Tuple[int, int]
LineSegment = Tuple[Point, Point]


@dataclass
class LaneDetectionResult:
    """Output of running lane detection on a single BGR frame."""

    overlay: np.ndarray
    left_line: Optional[LineSegment] = None
    right_line: Optional[LineSegment] = None
    lateral_offset_px: Optional[float] = None
    lane_status: str = "Unavailable"


class LaneDetector(Protocol):
    """Protocol implemented by all lane detection backends."""

    def detect(self, frame: np.ndarray) -> LaneDetectionResult:
        """Detect lanes on a BGR frame and return an annotated result."""
        ...


@dataclass
class _LaneLineState:
    """Exponential moving average state for one lane boundary."""

    slope: Optional[float] = None
    intercept: Optional[float] = None
    stale_frames: int = 0

    def update(
        self,
        measurement: Optional[Tuple[float, float]],
        alpha: float,
        max_stale_frames: int,
    ) -> Optional[Tuple[float, float]]:
        if measurement is None:
            if self.slope is not None and self.stale_frames < max_stale_frames:
                self.stale_frames += 1
                return self.slope, self.intercept  # type: ignore[return-value]
            self.slope = None
            self.intercept = None
            return None

        meas_slope, meas_intercept = measurement
        if self.slope is None or self.intercept is None:
            self.slope = meas_slope
            self.intercept = meas_intercept
        else:
            self.slope = alpha * meas_slope + (1.0 - alpha) * self.slope
            self.intercept = alpha * meas_intercept + (1.0 - alpha) * self.intercept
        self.stale_frames = 0
        return self.slope, self.intercept


class ClassicalLaneDetector:
    """HLS + Sobel + Hough lane detector with temporal EMA smoothing."""

    def __init__(
        self,
        ema_alpha: float = 0.35,
        max_stale_frames: int = 6,
        min_abs_slope: float = 0.35,
        max_abs_slope: float = 2.5,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.max_stale_frames = max_stale_frames
        self.min_abs_slope = min_abs_slope
        self.max_abs_slope = max_abs_slope
        self._left_state = _LaneLineState()
        self._right_state = _LaneLineState()

    def detect(self, frame: np.ndarray) -> LaneDetectionResult:
        """Detect left/right ego-lane boundaries and overlay drivable area."""
        height, width = frame.shape[:2]
        y_bottom = int(height * 0.96)
        y_top = int(height * 0.62)

        edge_mask = self._extract_lane_edges(frame)
        roi_mask = self._apply_trapezoid_roi(edge_mask, width, height, y_top, y_bottom)
        lines = cv2.HoughLinesP(
            roi_mask,
            rho=1,
            theta=np.pi / 180,
            threshold=30,
            minLineLength=max(20, int(height * 0.04)),
            maxLineGap=max(30, int(height * 0.08)),
        )

        left_fit, right_fit = self._fit_left_right_lanes(lines, width)
        left_smooth = self._left_state.update(left_fit, self.ema_alpha, self.max_stale_frames)
        right_smooth = self._right_state.update(right_fit, self.ema_alpha, self.max_stale_frames)

        left_seg = self._line_to_segment(left_smooth, y_bottom, y_top, width)
        right_seg = self._line_to_segment(right_smooth, y_bottom, y_top, width)

        overlay = frame.copy()
        lateral_offset, lane_status = self._draw_lane_overlay(
            overlay, left_seg, right_seg, width
        )
        return LaneDetectionResult(
            overlay=overlay,
            left_line=left_seg,
            right_line=right_seg,
            lateral_offset_px=lateral_offset,
            lane_status=lane_status,
        )

    def _extract_lane_edges(self, frame: np.ndarray) -> np.ndarray:
        """Combine HLS white/yellow lane color thresholding with Sobel-X edges."""
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hls = cv2.cvtColor(blurred, cv2.COLOR_BGR2HLS)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

        # White lane markings: high lightness, moderate saturation.
        white_mask = cv2.inRange(hls, np.array([0, 195, 0]), np.array([180, 255, 255]))
        # Yellow lane markings: hue ~15-38 in OpenCV's [0, 180] scale.
        yellow_mask = cv2.inRange(hls, np.array([15, 70, 90]), np.array([38, 255, 255]))
        color_mask = cv2.bitwise_or(white_mask, yellow_mask)

        # Directional Sobel-X highlights lane borders under varied lighting.
        sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
        max_val = np.max(sobel_x)
        if max_val > 0:
            scaled_sobel = np.uint8(255 * sobel_x / max_val)
            grad_mask = cv2.inRange(scaled_sobel, 35, 255)
        else:
            grad_mask = np.zeros_like(gray)

        # Keep strong color pixels or edges near bright road markings.
        edges = cv2.Canny(gray, 50, 150)
        combined = cv2.bitwise_or(color_mask, cv2.bitwise_and(grad_mask, edges))
        return combined

    @staticmethod
    def _apply_trapezoid_roi(
        mask: np.ndarray, width: int, height: int, y_top: int, y_bottom: int
    ) -> np.ndarray:
        """Mask out everything outside the forward road trapezoid."""
        polygon = np.array(
            [
                [
                    (int(width * 0.08), y_bottom),
                    (int(width * 0.38), y_top),
                    (int(width * 0.62), y_top),
                    (int(width * 0.92), y_bottom),
                ]
            ],
            dtype=np.int32,
        )
        roi = np.zeros_like(mask)
        cv2.fillPoly(roi, polygon, 255)
        return cv2.bitwise_and(mask, roi)

    def _fit_left_right_lanes(
        self, lines: Optional[np.ndarray], width: int
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        """Separate Hough segments into left and right lane lines via length-weighted fit."""
        if lines is None:
            return None, None

        left_candidates: list[Tuple[float, float, float]] = []
        right_candidates: list[Tuple[float, float, float]] = []
        mid_x = width * 0.5

        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            if x1 == x2:
                continue
            slope = (y2 - y1) / (x2 - x1)
            abs_slope = abs(slope)
            if abs_slope < self.min_abs_slope or abs_slope > self.max_abs_slope:
                continue

            intercept = y1 - slope * x1
            length = float(np.hypot(x2 - x1, y2 - y1))
            seg_mid_x = (x1 + x2) * 0.5

            # In image coordinates (y downward), left lane has negative slope, right has positive.
            if slope < 0 and seg_mid_x < mid_x * 1.1:
                left_candidates.append((slope, intercept, length))
            elif slope > 0 and seg_mid_x > mid_x * 0.9:
                right_candidates.append((slope, intercept, length))

        return self._weighted_average(left_candidates), self._weighted_average(right_candidates)

    @staticmethod
    def _weighted_average(
        candidates: list[Tuple[float, float, float]]
    ) -> Optional[Tuple[float, float]]:
        if not candidates:
            return None
        total_weight = sum(w for _, _, w in candidates)
        if total_weight <= 0:
            return None
        slope = sum(s * w for s, _, w in candidates) / total_weight
        intercept = sum(b * w for _, b, w in candidates) / total_weight
        return slope, intercept

    @staticmethod
    def _line_to_segment(
        fit: Optional[Tuple[float, float]], y_bottom: int, y_top: int, width: int
    ) -> Optional[LineSegment]:
        if fit is None:
            return None
        slope, intercept = fit
        if abs(slope) < 1e-4:
            return None
        x_bottom = int((y_bottom - intercept) / slope)
        x_top = int((y_top - intercept) / slope)
        # Guard against wildly off-screen extrapolations.
        if abs(x_bottom) > width * 2 or abs(x_top) > width * 2:
            return None
        return (x_bottom, y_bottom), (x_top, y_top)

    @staticmethod
    def _draw_lane_overlay(
        overlay: np.ndarray,
        left_seg: Optional[LineSegment],
        right_seg: Optional[LineSegment],
        width: int,
    ) -> Tuple[Optional[float], str]:
        """Render ego-lane polygon and boundaries; return lateral offset and status."""
        if left_seg is not None and right_seg is not None:
            # Ensure left boundary is genuinely left of right boundary at bottom.
            if left_seg[0][0] < right_seg[0][0]:
                poly = np.array(
                    [left_seg[0], left_seg[1], right_seg[1], right_seg[0]], dtype=np.int32
                )
                mask_layer = overlay.copy()
                cv2.fillPoly(mask_layer, [poly], (40, 180, 80))
                cv2.addWeighted(mask_layer, 0.25, overlay, 0.75, 0, dst=overlay)

                cv2.line(overlay, left_seg[0], left_seg[1], (0, 255, 120), 4)
                cv2.line(overlay, right_seg[0], right_seg[1], (0, 255, 120), 4)

                lane_center_x = (left_seg[0][0] + right_seg[0][0]) * 0.5
                offset_px = (width * 0.5) - lane_center_x
                drift_threshold = width * 0.06
                if offset_px > drift_threshold:
                    status = "Drift Right"
                elif offset_px < -drift_threshold:
                    status = "Drift Left"
                else:
                    status = "Centered"
                return offset_px, status

        drawn = False
        if left_seg is not None:
            cv2.line(overlay, left_seg[0], left_seg[1], (0, 220, 180), 4)
            drawn = True
        if right_seg is not None:
            cv2.line(overlay, right_seg[0], right_seg[1], (0, 220, 180), 4)
            drawn = True

        return None, ("Partial" if drawn else "Searching")


class YoloSegLaneDetector:
    """YOLOv8 segmentation backend for custom lane/drivable-area models."""

    def __init__(self, model_path: str, conf: float = 0.25) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf = conf

    def detect(self, frame: np.ndarray) -> LaneDetectionResult:
        """Run segmentation model, safely resize masks, and blend onto frame."""
        height, width = frame.shape[:2]
        results = self.model.predict(frame, imgsz=640, conf=self.conf, verbose=False)
        overlay = frame.copy()

        masks = results[0].masks if results else None
        if masks is None or len(masks.data) == 0:
            return LaneDetectionResult(overlay=overlay, lane_status="Searching")

        # Merge all predicted masks and resize to match the input frame resolution.
        combined = masks.data.max(dim=0).values.cpu().numpy()
        binary_mask = (combined > 0.5).astype(np.uint8)
        resized_mask = cv2.resize(
            binary_mask, (width, height), interpolation=cv2.INTER_NEAREST
        )

        color_layer = overlay.copy()
        color_layer[resized_mask == 1] = (40, 180, 80)
        cv2.addWeighted(color_layer, 0.35, overlay, 0.65, 0, dst=overlay)
        return LaneDetectionResult(overlay=overlay, lane_status="Segmented")


class NoOpLaneDetector:
    """Pass-through lane detector when lane detection is disabled."""

    def detect(self, frame: np.ndarray) -> LaneDetectionResult:
        return LaneDetectionResult(overlay=frame.copy(), lane_status="Off")


def create_lane_detector(
    mode: str = "cv",
    lane_model: Optional[str] = None,
    conf: float = 0.25,
) -> LaneDetector:
    """Factory returning the configured lane detection backend."""
    normalized = mode.lower().strip()
    if normalized == "cv":
        return ClassicalLaneDetector()
    if normalized == "yolo-seg":
        if not lane_model:
            raise ValueError(
                "--lane-model must be provided when --lane-mode is 'yolo-seg' "
                "(e.g., path to a custom lane/drivable-area YOLOv8-seg checkpoint)."
            )
        return YoloSegLaneDetector(model_path=lane_model, conf=conf)
    if normalized == "off":
        return NoOpLaneDetector()
    raise ValueError(f"Unsupported lane mode '{mode}'. Choose from: cv, yolo-seg, off.")
