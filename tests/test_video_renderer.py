import unittest
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from video_renderer import RULE_KEYS, SixRuleVideoWriters


class VideoRendererTests(unittest.TestCase):
    def test_writes_six_distinct_playable_rule_videos(self):
        frame = np.zeros((67, 65, 3), dtype=np.uint8)
        frame_result = {
            "frame_idx": 0,
            "timestamp_sec": 0.0,
            "scores": [{"actor_id": 1, "target_id": 2, **{key: 0.4 for key in RULE_KEYS}}],
            "statuses": [],
            "tracks": [
                {"track_id": 1, "center": [15, 30], "bbox": [4, 5, 25, 60],
                 "trail": [[10, 30], [15, 30]], "heading": [1, 0],
                 "speed_h": 0.2, "arm_vecs_h": {"left": [0.1, 0.1], "right": None},
                 "shoulder_axis_unit": [1, 0]},
                {"track_id": 2, "center": [45, 30], "bbox": [34, 5, 56, 60],
                 "trail": [[40, 30], [45, 30]], "heading": [-1, 0],
                 "speed_h": 0.1, "arm_vecs_h": {"left": None, "right": None},
                 "shoulder_axis_unit": [1, 0]},
            ],
        }
        with TemporaryDirectory() as output_dir:
            videos = SixRuleVideoWriters(output_dir, "../../input sample.mp4", 15, frame)
            videos.write(frame, frame_result)
            videos.close()

            self.assertEqual(set(videos.paths), set(RULE_KEYS))
            for path in videos.paths.values():
                self.assertTrue(path.is_file())
                capture = cv2.VideoCapture(str(path))
                try:
                    self.assertTrue(capture.isOpened())
                    ok, output_frame = capture.read()
                    self.assertTrue(ok)
                    self.assertEqual(output_frame.shape[:2], (66, 64))
                finally:
                    capture.release()


if __name__ == "__main__":
    unittest.main()
