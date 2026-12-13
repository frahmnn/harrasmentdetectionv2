import unittest
import json
from pathlib import Path

notebook_path = Path(__file__).resolve().parents[1] / "Analisis_Gabungan_Enam_Suara.ipynb"
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
runtime_cell = next(
    cell
    for cell in notebook["cells"]
    if "six-vote-runtime" in cell.get("metadata", {}).get("tags", [])
)
runtime = {}
exec(compile("".join(runtime_cell["source"]), str(notebook_path), "exec"), runtime)
config_cell = next(
    cell
    for cell in notebook["cells"]
    if cell.get("cell_type") == "code"
    and "FUSION_RULE_WEIGHTS = {" in "".join(cell.get("source", []))
)
exec(compile("".join(config_cell["source"]), str(notebook_path), "exec"), runtime)
tracker_cell = next(
    cell
    for cell in notebook["cells"]
    if cell.get("cell_type") == "code"
    and "class TemporalPairFusionTracker:" in "".join(cell.get("source", []))
)
exec(compile("".join(tracker_cell["source"]), str(notebook_path), "exec"), runtime)

FUSION_RULE_WEIGHTS = runtime["FUSION_RULE_WEIGHTS"]
RULE_KEYS = runtime["RULE_KEYS"]
fuse_pair_frame_scores = runtime["fuse_pair_frame_scores"]
normalize_rule_weights = runtime["normalize_rule_weights"]
open_capture = runtime["open_capture"]
score_rule5_contacts = runtime["score_rule5_contacts"]
score_rule6_defensive_response = runtime["score_rule6_defensive_response"]


class SixVoteRuntimeTests(unittest.TestCase):
    def test_default_weights_cover_six_rules_and_normalize(self):
        self.assertEqual(set(normalize_rule_weights()), set(RULE_KEYS))
        self.assertAlmostEqual(sum(normalize_rule_weights().values()), 1.0)
        self.assertAlmostEqual(FUSION_RULE_WEIGHTS["c5"], 0.22)

    def test_fusion_rewards_contact_more_than_proximity_only(self):
        contact = fuse_pair_frame_scores({"c5": 0.8})
        proximity = fuse_pair_frame_scores({"c1": 0.8})
        self.assertGreater(contact["frame_fused"], proximity["frame_fused"])
        self.assertTrue(proximity["proximity_damped"])

    def test_weights_reject_invalid_values(self):
        invalid = dict(FUSION_RULE_WEIGHTS)
        invalid["c6"] = -0.1
        with self.assertRaises(ValueError):
            normalize_rule_weights(invalid)

    def test_temporal_tracker_keeps_all_six_rule_scores(self):
        tracker = runtime["TemporalPairFusionTracker"](fps=30)
        frame = tracker.update(
            0,
            0.0,
            [{"actor_id": 1, "target_id": 2, "dist_h": 0.5, "c5": 0.9}],
        )
        self.assertEqual(set(frame[0]["ema_rules"]), set(RULE_KEYS))

    def test_contact_score_uses_shared_kinematics_and_hold(self):
        subjects = [
            {"track_id": 1, "wrists": {"left": [10, 0], "right": None}, "elbows": {}},
            {"track_id": 2, "wrists": {}, "elbows": {}},
        ]
        kinematics = {
            1: {"smoothed_center": [0, 0], "height_scale": 10, "dyn_speed_h": 1},
            2: {"smoothed_center": [10, 0], "height_scale": 10, "dyn_speed_h": 0},
        }
        state = {}
        scores = []
        for frame in range(1, 8):
            scores.append(score_rule5_contacts(subjects, kinematics, state, frame, 30)[(1, 2)])
        self.assertGreater(scores[-1], scores[0])

    def test_defensive_score_tracks_shielding_in_shared_map(self):
        subjects = [
            {"track_id": 1, "nose": None, "wrists": {}, "elbows": {}},
            {"track_id": 2, "nose": [10, 0], "wrists": {"left": [10, 0], "right": None}, "elbows": {}},
        ]
        kinematics = {
            1: {"smoothed_center": [0, 0], "height_scale": 10, "vel_vec_h": [0, 0]},
            2: {"smoothed_center": [10, 0], "height_scale": 10, "vel_vec_h": [0, 0]},
        }
        score = score_rule6_defensive_response(subjects, kinematics, {}, 1, 30)[(1, 2)]
        self.assertGreaterEqual(score, 0.5)

    def test_capture_rejects_unknown_source_type(self):
        with self.assertRaises(ValueError):
            open_capture("unknown", "source")


if __name__ == "__main__":
    unittest.main()
