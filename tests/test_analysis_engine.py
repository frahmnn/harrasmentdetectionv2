import unittest

import numpy as np

from analysis_engine import RULE_KEYS, SixVoteAnalyzer


class TensorLike:
    def __init__(self, value):
        self.value = np.asarray(value)

    def int(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.value.tolist()

    def numpy(self):
        return self.value


class FakeResult:
    def __init__(self):
        centers = (55.0, 80.0)
        poses = []
        boxes = []
        for center_x in centers:
            points = np.zeros((17, 2), dtype=np.float64)
            points[:, 0] = center_x
            points[:, 1] = 50.0
            points[0] = [center_x, 10.0]
            points[1] = [center_x - 2, 9.0]
            points[2] = [center_x + 2, 9.0]
            points[3] = [center_x - 5, 11.0]
            points[4] = [center_x + 5, 11.0]
            points[5] = [center_x - 10, 20.0]
            points[6] = [center_x + 10, 20.0]
            points[7] = [center_x - 14, 35.0]
            points[8] = [center_x + 14, 35.0]
            points[9] = [center_x - 18, 45.0]
            points[10] = [center_x + 18, 45.0]
            points[11] = [center_x - 7, 52.0]
            points[12] = [center_x + 7, 52.0]
            points[13] = [center_x - 6, 70.0]
            points[14] = [center_x + 6, 70.0]
            points[15] = [center_x - 6, 100.0]
            points[16] = [center_x + 6, 100.0]
            poses.append(points)
            boxes.append([center_x - 20, 0, center_x + 20, 110])
        self.boxes = type(
            "Boxes",
            (),
            {
                "id": TensorLike([1, 2]),
                "xyxy": TensorLike(boxes),
            },
        )()
        self.keypoints = type(
            "Keypoints",
            (),
            {
                "xy": TensorLike(poses),
                "conf": TensorLike(np.ones((2, 17), dtype=np.float64)),
            },
        )()


class FakeModel:
    def track(self, frame, persist, verbose):
        return [FakeResult()]


class AnalysisEngineTests(unittest.TestCase):
    def test_one_shared_pass_returns_all_six_scores(self):
        analyzer = SixVoteAnalyzer(FakeModel(), fps=30)
        result = analyzer.process_frame(np.zeros((120, 120, 3), dtype=np.uint8))
        self.assertEqual(len(result["scores"]), 2)
        self.assertEqual(set(result["scores"][0]), {
            "actor_id", "target_id", "dist_h", *RULE_KEYS
        })
        summary = analyzer.finalize()
        self.assertEqual(set(summary["max_scores"]), set(RULE_KEYS))
        self.assertEqual(summary["total_frames"], 1)


if __name__ == "__main__":
    unittest.main()
