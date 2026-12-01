"""Integration tests for the FastAPI backend and WebSocket perception stream."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app as backend_app
import av_dashboard_project as avp


class FastAPIBackendTests(unittest.TestCase):
    def test_health_index_media_upload_and_path_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "data"
            outputs_dir = tmp / "outputs"
            data_dir.mkdir()
            outputs_dir.mkdir()

            with (
                patch.object(backend_app, "DATA_DIR", data_dir),
                patch.object(backend_app, "OUTPUTS_DIR", outputs_dir),
            ):
                client = TestClient(backend_app.app)

                # Index + health + static
                self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
                resp_idx = client.get("/")
                self.assertEqual(resp_idx.status_code, 200)
                self.assertIn("SteerVision", resp_idx.text)

                # Demo generation + media listing
                resp_demo = client.post("/api/demo")
                self.assertEqual(resp_demo.status_code, 200)
                self.assertEqual(resp_demo.json()["path"], "demo_drive.mp4")
                resp_media = client.get("/api/media")
                self.assertEqual(len(resp_media.json()["media"]), 1)

                # Upload validation (reject unsupported extension)
                bad_upload = client.post(
                    "/api/upload",
                    files={"file": ("malware.exe", b"1234", "application/octet-stream")},
                )
                self.assertEqual(bad_upload.status_code, 400)

                # Valid upload
                good_upload = client.post(
                    "/api/upload",
                    files={"file": ("clip.png", b"\x89PNG\r\n\x1a\n", "image/png")},
                )
                self.assertEqual(good_upload.status_code, 200)
                self.assertEqual(good_upload.json()["path"], "uploads/clip.png")

                # Path traversal protection helper
                with self.assertRaises(ValueError):
                    backend_app._safe_resolve_under(data_dir, "../etc/passwd")

    def test_websocket_streams_frames_and_saves_output(self) -> None:
        mock_yolo = MagicMock()
        mock_yolo.names = {2: "car"}
        mock_yolo.track.return_value = [SimpleNamespace(boxes=[])]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "data"
            outputs_dir = tmp / "outputs"
            data_dir.mkdir()
            outputs_dir.mkdir()

            with (
                patch.object(backend_app, "DATA_DIR", data_dir),
                patch.object(backend_app, "OUTPUTS_DIR", outputs_dir),
                patch.object(avp, "YOLO", return_value=mock_yolo),
            ):
                client = TestClient(backend_app.app)
                with client.websocket_connect("/ws/run") as ws:
                    ws.send_text(
                        json.dumps(
                            {
                                "source": "demo",
                                "lane_mode": "cv",
                                "max_frames": 3,
                            }
                        )
                    )
                    messages = []
                    while True:
                        msg = ws.receive_json()
                        messages.append(msg)
                        if msg["type"] in ("complete", "error"):
                            break

                frame_msgs = [m for m in messages if m["type"] == "frame"]
                self.assertEqual(len(frame_msgs), 3)
                self.assertTrue(frame_msgs[0]["image"].startswith("data:image/jpeg;base64,"))
                self.assertEqual(messages[-1]["type"], "complete")
                self.assertEqual(messages[-1]["kind"], "video")

                # Output file should also be downloadable via /outputs/...
                out_resp = client.get(messages[-1]["output_url"])
                self.assertEqual(out_resp.status_code, 200)
                self.assertGreater(len(out_resp.content), 0)


if __name__ == "__main__":
    unittest.main()
