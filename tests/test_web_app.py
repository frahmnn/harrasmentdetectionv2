import unittest
import shutil
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import app as web_app
from video_renderer import RULE_KEYS


class FakeCapture:
    def __init__(self, _path):
        self.frames = [np.zeros((66, 64, 3), dtype=np.uint8) for _ in range(2)]

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == web_app.cv2.CAP_PROP_FPS:
            return 10.0
        if prop == web_app.cv2.CAP_PROP_FRAME_COUNT:
            return len(self.frames)
        return 0

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop()

    def release(self):
        pass


class FakeAnalyzer:
    def __init__(self, _model, fps):
        self.fps = fps
        self.frame_idx = 0

    def process_frame(self, _frame):
        self.frame_idx += 1
        return {
            "frame_idx": self.frame_idx,
            "scores": [],
            "statuses": [],
        }

    def finalize(self):
        return {
            "total_frames": self.frame_idx,
            "fps": self.fps,
            "weights": {},
            "max_scores": {f"c{i}": 0.0 for i in range(1, 7)},
            "incidents": [],
            "pair_summaries": [],
        }


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(web_app.app)

    def test_home_serves_camera_and_video_choices(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("File video", response.text)
        self.assertIn("Kamera WLAN", response.text)
        self.assertIn("USB webcam", response.text)
        self.assertIn('id="camera-power"', response.text)
        self.assertIn('id="start-webcam"', response.text)
        self.assertIn('id="camera-off"', response.text)
        self.assertIn('deviceId: { exact: deviceId }', response.text)

    def test_summary_status_displays_peak_ema_when_current_ema_is_absent(self):
        source = (web_app.WEB_ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("item.peak_ema ?? item.ema_score ?? 0", source)
        self.assertIn('item.peak_ema != null ? "skor puncak" : "skor"', source)

    def test_health_does_not_load_model(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertIn("model_loaded", response.json())

    def test_wlan_requires_a_supported_stream_url(self):
        response = self.client.post(
            "/api/camera",
            json={"source_type": "wlan", "source_value": "not-a-camera-url"},
        )
        self.assertEqual(response.status_code, 400)

    def test_api_requires_token_when_configured(self):
        with patch.object(web_app, "ACCESS_TOKEN", "test-token"):
            denied = self.client.post("/api/camera", json={"source_type": "browser"})
            allowed = self.client.post(
                "/api/camera",
                json={"source_type": "wlan", "source_value": "not-a-camera-url"},
                headers={"Authorization": "Bearer test-token"},
            )
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(allowed.status_code, 400)

    def test_video_rejects_unsupported_extension_before_processing(self):
        response = self.client.post(
            "/api/video",
            files={"video": ("clip.txt", b"not a video", "text/plain")},
        )
        self.assertEqual(response.status_code, 415)

    def test_video_upload_runs_through_job_lifecycle(self):
        with (
            patch.object(web_app, "_get_model", return_value=object()),
            patch.object(web_app, "_reset_model_tracker"),
            patch.object(web_app, "SixVoteAnalyzer", FakeAnalyzer),
            patch.object(web_app.cv2, "VideoCapture", FakeCapture),
        ):
            submitted = self.client.post(
                "/api/video",
                files={"video": ("clip.mp4", b"test video bytes", "video/mp4")},
            )
            job_id = submitted.json()["job_id"]
            status = self.client.get(f"/api/video/{job_id}").json()
        self.assertEqual(submitted.status_code, 200)
        self.assertEqual(status["status"], "done")
        self.assertEqual(status["report"]["total_frames"], 2)
        self.assertEqual(len(status["videos"]), 6)
        for video in status["videos"]:
            downloaded = self.client.get(video["url"])
            self.assertEqual(downloaded.status_code, 200)
            self.assertEqual(downloaded.headers["content-type"], "video/mp4")
            self.assertGreater(len(downloaded.content), 100)
        output_dir = web_app.jobs[job_id]["output_dir"]
        shutil.rmtree(output_dir, ignore_errors=True)

    def test_browser_camera_frame_and_stop_lifecycle(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        encoded_ok, encoded = web_app.cv2.imencode(".jpg", image)
        self.assertTrue(encoded_ok)
        with (
            patch.object(web_app, "_get_model", return_value=object()),
            patch.object(web_app, "_reset_model_tracker"),
            patch.object(web_app, "SixVoteAnalyzer", FakeAnalyzer),
        ):
            started = self.client.post(
                "/api/camera", json={"source_type": "browser"}
            )
            session_id = started.json()["session_id"]
            frame = self.client.post(
                f"/api/camera/{session_id}/frame",
                content=encoded.tobytes(),
                headers={"Content-Type": "image/jpeg"},
            )
            stopped = self.client.delete(f"/api/camera/{session_id}")
        self.assertEqual(started.status_code, 200)
        self.assertEqual(frame.status_code, 200)
        self.assertEqual(stopped.json()["summary"]["total_frames"], 1)

    def test_video_download_rejects_unknown_score_channel(self):
        response = self.client.get("/api/video/nonexistent/download/unknown")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
