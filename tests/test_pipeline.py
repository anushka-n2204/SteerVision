"""Unit and integration tests for lane detection and AV perception pipeline."""

from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

import av_dashboard_project as avp
from lane_detection import (
    ClassicalLaneDetector,
    NoOpLaneDetector,
    YoloSegLaneDetector,
    create_lane_detector,
)


def _make_road_frame(width: int = 640, height: int = 360, shift_x: int = 0) -> np.ndarray:
    """Create a synthetic dark road frame with left and right lane markings."""
    frame = np.full((height, width, 3), 45, dtype=np.uint8)
    # Left white lane line
    cv2.line(
        frame,
        (int(width * 0.22) + shift_x, int(height * 0.95)),
        (int(width * 0.43) + shift_x, int(height * 0.62)),
        (245, 245, 245),
        8,
    )
    # Right yellow lane line
    cv2.line(
        frame,
        (int(width * 0.78) + shift_x, int(height * 0.95)),
        (int(width * 0.57) + shift_x, int(height * 0.62)),
        (40, 220, 245),
        8,
    )
    return frame


class LaneDetectionTests(unittest.TestCase):
    def test_classical_detector_finds_both_lanes_and_centered_status(self) -> None:
        detector = ClassicalLaneDetector()
        frame = _make_road_frame()
        res = detector.detect(frame)

        self.assertIsNotNone(res.left_line)
        self.assertIsNotNone(res.right_line)
        self.assertIsNotNone(res.lateral_offset_px)
        self.assertEqual(res.lane_status, "Centered")
        self.assertEqual(res.overlay.shape, frame.shape)

    def test_classical_detector_detects_drift(self) -> None:
        detector = ClassicalLaneDetector()
        # Shift lane markings left -> vehicle appears drifted right of lane center.
        frame = _make_road_frame(shift_x=-80)
        res = detector.detect(frame)
        self.assertEqual(res.lane_status, "Drift Right")

    def test_classical_detector_handles_blank_frame_and_temporal_hold(self) -> None:
        detector = ClassicalLaneDetector(max_stale_frames=2)
        blank = np.zeros((360, 640, 3), dtype=np.uint8)

        # Before any detection, blank frame should search cleanly without crashing.
        res_initial = detector.detect(blank)
        self.assertEqual(res_initial.lane_status, "Searching")

        # After seeing a road frame, a 1-frame dropout holds previous smoothed lanes.
        detector.detect(_make_road_frame())
        res_held = detector.detect(blank)
        self.assertIsNotNone(res_held.left_line)
        self.assertIsNotNone(res_held.right_line)

        # After exceeding max_stale_frames, stale lanes expire.
        detector.detect(blank)
        res_expired = detector.detect(blank)
        self.assertEqual(res_expired.lane_status, "Searching")

    def test_yolo_seg_detector_handles_none_masks_and_resizes_masks(self) -> None:
        mock_model = MagicMock()
        with patch("ultralytics.YOLO", return_value=mock_model):
            detector = YoloSegLaneDetector("dummy-lane-seg.pt")

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Case 1: masks is None -> must not raise AttributeError.
        mock_model.predict.return_value = [SimpleNamespace(masks=None)]
        res_empty = detector.detect(frame)
        self.assertEqual(res_empty.lane_status, "Searching")

        # Case 2: mask tensor has different spatial resolution (384x640 vs 720x1280).
        small_mask = torch.zeros((2, 384, 640), dtype=torch.float32)
        small_mask[0, 200:360, 200:440] = 1.0
        mock_model.predict.return_value = [
            SimpleNamespace(masks=SimpleNamespace(data=small_mask))
        ]
        res_seg = detector.detect(frame)
        self.assertEqual(res_seg.lane_status, "Segmented")
        self.assertEqual(res_seg.overlay.shape, frame.shape)

    def test_create_lane_detector_validation(self) -> None:
        self.assertIsInstance(create_lane_detector("off"), NoOpLaneDetector)
        with self.assertRaises(ValueError):
            create_lane_detector("yolo-seg", lane_model=None)
        with self.assertRaises(ValueError):
            create_lane_detector("invalid-mode")


class PipelineTests(unittest.TestCase):
    def test_class_style_mapping_coco_and_kitti(self) -> None:
        self.assertEqual(avp.resolve_class_style("person")[0], "Pedestrian")
        self.assertEqual(avp.resolve_class_style("bicycle")[0], "Cyclist")
        self.assertEqual(avp.resolve_class_style("car")[0], "Car")
        self.assertEqual(avp.resolve_class_style("Cyclist")[0], "Cyclist")
        self.assertIsNone(avp.resolve_class_style("banana"))
        self.assertEqual(
            avp.resolve_class_style("banana", include_all_classes=True)[0], "Banana"
        )

    def test_non_contiguous_tensor_ids_and_none_id_do_not_crash(self) -> None:
        mock_yolo = MagicMock()
        mock_yolo.names = {0: "person", 2: "car", 41: "cup"}

        # Simulate non-contiguous ByteTrack tensor IDs (e.g. 5, 12) + untracked None ID.
        box_car = SimpleNamespace(
            cls=torch.tensor([2]),
            id=torch.tensor([5.0]),
            xyxy=torch.tensor([[100.0, 150.0, 200.0, 240.0]]),
        )
        box_ped = SimpleNamespace(
            cls=torch.tensor([0]),
            id=torch.tensor([12.0]),
            xyxy=torch.tensor([[300.0, 160.0, 340.0, 260.0]]),
        )
        box_untracked = SimpleNamespace(
            cls=torch.tensor([2]),
            id=None,
            xyxy=torch.tensor([[420.0, 180.0, 500.0, 250.0]]),
        )
        box_ignored = SimpleNamespace(
            cls=torch.tensor([41]),
            id=torch.tensor([99.0]),
            xyxy=torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
        )
        mock_yolo.track.return_value = [
            SimpleNamespace(boxes=[box_car, box_ped, box_untracked, box_ignored])
        ]

        with patch.object(avp, "YOLO", return_value=mock_yolo):
            pipeline = avp.AVPerceptionPipeline(lane_mode="cv", fps=10.0)

        frame = _make_road_frame()
        res1 = pipeline.process_frame(frame)
        self.assertEqual(len(res1.objects), 3)
        self.assertEqual([o.label for o in res1.objects], ["Car", "Pedestrian", "Car"])
        self.assertEqual([o.track_id for o in res1.objects], [5, 12, None])

        # Verify persist=True was passed to Ultralytics tracker.
        _, kwargs = mock_yolo.track.call_args
        self.assertTrue(kwargs.get("persist"))

        # Move car by +10px in x on frame 2 -> velocity should be 10 * 10 = 100 px/s.
        box_car_moved = SimpleNamespace(
            cls=torch.tensor([2]),
            id=torch.tensor([5.0]),
            xyxy=torch.tensor([[110.0, 150.0, 210.0, 240.0]]),
        )
        mock_yolo.track.return_value = [SimpleNamespace(boxes=[box_car_moved])]
        res2 = pipeline.process_frame(frame)
        self.assertAlmostEqual(res2.objects[0].velocity_px_per_frame, 10.0, places=3)
        self.assertAlmostEqual(res2.objects[0].velocity_px_per_sec, 100.0, places=3)
        self.assertIsNotNone(res2.objects[0].predicted_center)
        self.assertGreater(res2.objects[0].predicted_center[0], res2.objects[0].center[0])

    def test_run_pipeline_end_to_end_video_and_image_dir(self) -> None:
        mock_yolo = MagicMock()
        mock_yolo.names = {2: "car"}
        mock_yolo.track.return_value = [SimpleNamespace(boxes=[])]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            video_in = tmp / "sample.mp4"
            video_out = tmp / "out.mp4"

            writer = cv2.VideoWriter(
                str(video_in), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360)
            )
            for _ in range(3):
                writer.write(_make_road_frame())
            writer.release()

            args = argparse.Namespace(
                input=str(video_in),
                output=str(video_out),
                model="yolov8n.pt",
                tracker="bytetrack.yaml",
                conf=0.25,
                lane_mode="cv",
                lane_model=None,
                fps=10.0,
                trail_length=30,
                prediction_horizon=5,
                all_classes=False,
                max_frames=None,
                no_save=False,
            )
            with patch.object(avp, "YOLO", return_value=mock_yolo):
                out_path = avp.run_pipeline(args)

            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)

            # Also verify image directory mode.
            img_dir = tmp / "kitti_seq"
            img_dir.mkdir()
            for idx in range(2):
                cv2.imwrite(str(img_dir / f"{idx:06d}.png"), _make_road_frame())
            seq_out = tmp / "seq_out.mp4"
            args.input = str(img_dir)
            args.output = str(seq_out)
            with patch.object(avp, "YOLO", return_value=mock_yolo):
                seq_path = avp.run_pipeline(args)
            self.assertTrue(seq_path.exists())
            self.assertGreater(seq_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
