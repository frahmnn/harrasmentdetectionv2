"""Six-signal video analysis engine extracted from the merged prototype notebook."""

import json
import math
import os
from collections import defaultdict, deque

import numpy as np


# Source notebook cell 1
# === GRUP FONDASI (shared buffer lintas Rule 1, Rule 2, Rule 3, dan Rule 4) ===
INPUT_FOLDER = "input_videos"
OUTPUT_FOLDER = "output_videos"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

# Indeks keypoint rangka kaku utama dan mata kaki (COCO-Pose)
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16
KP_CONF_THRESH = 0.5

# Konstanta proporsi antropometri tubuh manusia dewasa (Drillis & Contini / Winter)
RATIO_SHOULDER_ANKLE = 0.68  # Jarak sendi bahu ke mata kaki ≈ 68% total tinggi badan
RATIO_TORSO = 0.30           # Panjang batang tubuh (bahu ke pinggul) ≈ 30% total tinggi badan

# Parameter buffer lintasan dan pemulusan dasar per track_id
TRAJECTORY_BUFFER_SECONDS = 1.5
SMOOTH_FRAMES = 8            # ~0.27 s pada 30 FPS
SCALE_EMA_ALPHA = 0.20       # Meredam lonjakan h_scale saat cabang estimasi keypoint berganti

# === GRUP EKSTENSI RULE 2 (arah jalan / heading & histeresis gerak) ===
DT_HEADING_SEC = 0.5
MIN_HEADING_DT_RATIO = 0.5   # Minimal 50% dari DT_HEADING_SEC (0.25 s) saat pemanasan
MIN_WALK_SPEED = 0.25        # Masuk status WALK >= 0.25 H/s (≈ 0.40 m/s pada H_rata2 = 160.5 cm)
MIN_WALK_STOP_SPEED = 0.18   # Histeresis turun ke IDLE < 0.18 H/s (≈ 0.29 m/s)
HEADING_EMA_ALPHA = 0.30     # Bobot pemulusan EMA vektor arah jalan saat WALK

# === GRUP EKSTENSI RULE 3 (dinamika dorong/mundur & jangkauan lengan) ===
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10

DT_DYN_SEC = 0.40            # Jeda diferensiasi vektor kecepatan torso 2D
MIN_DYN_DT_RATIO = 0.5       # Minimal 50% dari DT_DYN_SEC (0.20 s) saat pemanasan
VEL_EMA_ALPHA = 0.35         # Bobot pemulusan EMA vektor kecepatan torso 2D
ARM_EMA_ALPHA = 0.40         # Bobot pemulusan EMA vektor posisi lengan relatif
ELBOW_REACH_WEIGHT = 0.80    # Faktor atenuasi cadangan siku saat pergelangan tangan tertutup
ACTIVE_VEL_VIS_MIN = 0.18    # Ambang laju visualisasi gerak (≈ 0.29 m/s pada H_rata2 = 160.5 cm)

# === GRUP EKSTENSI RULE 4 (memori arah pra-henti, sumbu bahu, & dinding opsional) ===
DT_BLOCK_HEADING_SEC = 0.50       # Jeda diferensiasi arah jalan cabang blokade
MIN_BLOCK_DT_RATIO = 0.5          # Minimal 50% dari DT_BLOCK_HEADING_SEC (0.25 s)
PRIOR_HEADING_MAX_AGE_SEC = 2.25  # Batas umur memori arah pra-henti saat target diam (2.0–2.5 s)
SHOULDER_EMA_ALPHA = 0.35         # Bobot pemulusan EMA sumbu garis bahu 2D (tahan balik tanda ±s)
MIN_SHOULDER_SPAN_H = 0.06        # Bentang piksel bahu minimum (0.06 H ≈ 9.6 cm) cegah vektor acak

# Daftar segmen dinding statis opsional per kamera untuk Jalur 4B (pempojokan ke dinding)
# Contoh bila diaktifkan: [((x1, y1), (x2, y2))] atau [{"p1": (x1, y1), "p2": (x2, y2), "normal": (nx, ny)}]
OBSTACLE_SEGMENTS = None

# Source notebook cell 2
def _parse_obstacle_segment(seg):
    """
    Mengurai satu definisi segmen dinding statis 2D menjadi titik ujung (p1, p2)
    dan vektor normal satuan opsional yang mengarah ke ruang terbuka koridor.
    """
    if isinstance(seg, dict):
        p1 = np.asarray(seg["p1"], dtype=np.float64)
        p2 = np.asarray(seg["p2"], dtype=np.float64)
        raw_normal = seg.get("normal")
    else:
        p1 = np.asarray(seg[0], dtype=np.float64)
        p2 = np.asarray(seg[1], dtype=np.float64)
        raw_normal = None

    explicit_normal = None
    if raw_normal is not None:
        n_arr = np.asarray(raw_normal, dtype=np.float64)
        n_norm = float(np.linalg.norm(n_arr))
        if n_norm > 1e-6 and np.all(np.isfinite(n_arr)):
            explicit_normal = n_arr / n_norm

    return p1, p2, explicit_normal


def compute_nearest_wall_info(point_xy, h_scale, obstacle_segments):
    """
    Menghitung jarak tegak lurus ternormalisasi (satuan H) dari titik pusat torso
    ke segmen dinding statis terdekat beserta vektor normal ke ruang terbuka.
    Mengembalikan None jika obstacle_segments bernilai None atau kosong.
    """
    if not obstacle_segments:
        return None

    pt = np.asarray(point_xy, dtype=np.float64)
    scale = max(float(h_scale), 1e-6)
    best = None

    for seg_idx, seg in enumerate(obstacle_segments):
        p1, p2, explicit_normal = _parse_obstacle_segment(seg)
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            continue

        seg_vec = p2 - p1
        seg_len_sq = float(np.dot(seg_vec, seg_vec))
        if seg_len_sq < 1e-6:
            continue

        t = float(np.clip(np.dot(pt - p1, seg_vec) / seg_len_sq, 0.0, 1.0))
        closest_pt = p1 + t * seg_vec
        diff = pt - closest_pt
        dist_px = float(np.linalg.norm(diff))
        dist_h = dist_px / scale

        if explicit_normal is not None:
            normal_unit = explicit_normal
        else:
            seg_len = float(np.sqrt(seg_len_sq))
            normal_unit = np.array([-seg_vec[1] / seg_len, seg_vec[0] / seg_len], dtype=np.float64)
            if float(np.dot(normal_unit, diff)) < 0.0:
                normal_unit = -normal_unit

        if best is None or dist_h < best["dist_h"]:
            best = {
                "seg_idx": int(seg_idx),
                "dist_h": round(dist_h, 4),
                "closest_pt": closest_pt,
                "normal_unit": normal_unit,
            }

    return best


def extract_subject_metrics(keypoints_xy, keypoints_conf, bbox, conf_thresh=KP_CONF_THRESH):
    """
    Mengekstrak metrik dasar ('center', 'height_scale', 'bbox') sekaligus kunci aditif
    Rule 3 ('wrists', 'elbows') dan Rule 4 ('shoulders') dalam satu pemindaian keypoint.
    """
    def is_valid(idx):
        pt = keypoints_xy[idx]
        return bool(
            keypoints_conf[idx] >= conf_thresh
            and np.isfinite(pt[0])
            and np.isfinite(pt[1])
        )

    # --- 1. TITIK PUSAT TORSO (C_i) ---
    torso_indices = [KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP]
    valid_torso_pts = [keypoints_xy[i] for i in torso_indices if is_valid(i)]

    if len(valid_torso_pts) >= 2:
        torso_center = np.mean(valid_torso_pts, axis=0).astype(np.float64)
    else:
        x1, y1, x2, y2 = bbox
        torso_center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float64)

    # --- 2. SKALA TINGGI LOKAL (H_i) ---
    shoulders_list = [keypoints_xy[i] for i in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER) if is_valid(i)]
    hips = [keypoints_xy[i] for i in (KP_LEFT_HIP, KP_RIGHT_HIP) if is_valid(i)]
    ankles = [keypoints_xy[i] for i in (KP_LEFT_ANKLE, KP_RIGHT_ANKLE) if is_valid(i)]

    bbox_height = max(float(bbox[3] - bbox[1]), 1e-6)
    estimated_height = bbox_height

    if shoulders_list and ankles:
        mid_shoulder = np.mean(shoulders_list, axis=0)
        mid_ankle = np.mean(ankles, axis=0)
        dist_shoulder_ankle = float(np.linalg.norm(mid_shoulder - mid_ankle))
        estimated_height = max(dist_shoulder_ankle / RATIO_SHOULDER_ANKLE, 1e-6)
    elif shoulders_list and hips:
        mid_shoulder = np.mean(shoulders_list, axis=0)
        mid_hip = np.mean(hips, axis=0)
        dist_torso = float(np.linalg.norm(mid_shoulder - mid_hip))
        if dist_torso > 0.15 * bbox_height:
            estimated_height = max(dist_torso / RATIO_TORSO, 1e-6)

    # --- 3. SENDI LENGAN ATAS (EKSTENSI RULE 3) ---
    wrists = {
        "left": np.asarray(keypoints_xy[KP_LEFT_WRIST], dtype=np.float64)
        if is_valid(KP_LEFT_WRIST)
        else None,
        "right": np.asarray(keypoints_xy[KP_RIGHT_WRIST], dtype=np.float64)
        if is_valid(KP_RIGHT_WRIST)
        else None,
    }
    elbows = {
        "left": np.asarray(keypoints_xy[KP_LEFT_ELBOW], dtype=np.float64)
        if is_valid(KP_LEFT_ELBOW)
        else None,
        "right": np.asarray(keypoints_xy[KP_RIGHT_ELBOW], dtype=np.float64)
        if is_valid(KP_RIGHT_ELBOW)
        else None,
    }

    # --- 4. SENDI BAHU KIRI/KANAN (EKSTENSI RULE 4) ---
    shoulders = {
        "left": np.asarray(keypoints_xy[KP_LEFT_SHOULDER], dtype=np.float64)
        if is_valid(KP_LEFT_SHOULDER)
        else None,
        "right": np.asarray(keypoints_xy[KP_RIGHT_SHOULDER], dtype=np.float64)
        if is_valid(KP_RIGHT_SHOULDER)
        else None,
    }

    return {
        "center": torso_center,
        "height_scale": float(estimated_height),
        "bbox": np.asarray(bbox, dtype=np.float64),
        "wrists": wrists,
        "elbows": elbows,
        "shoulders": shoulders,
    }


class SharedKinematicsBuffer:
    """
    Buffer terpadu lintas Rule 1–4: menghitung satu kali histori lintasan terhalus
    dan skala tinggi EMA per track_id, lalu memperbarui cabang fitur khusus Rule 2,
    Rule 3, dan Rule 4 menggunakan nama kunci asli tiap modul tanpa bentrok.
    """
    def __init__(self, fps=30.0, obstacle_segments=OBSTACLE_SEGMENTS):
        self.fps = max(float(fps), 1e-6)
        self.obstacle_segments = obstacle_segments
        self.max_buffer_frames = max(2, int(round(TRAJECTORY_BUFFER_SECONDS * self.fps)))

        # Jendela diferensiasi per cabang rule
        self.dt_heading_frames = max(1, int(round(DT_HEADING_SEC * self.fps)))
        self.min_heading_dt_sec = MIN_HEADING_DT_RATIO * DT_HEADING_SEC
        self.dt_dyn_frames = max(1, int(round(DT_DYN_SEC * self.fps)))
        self.min_dyn_dt_sec = MIN_DYN_DT_RATIO * DT_DYN_SEC
        self.dt_block_heading_frames = max(1, int(round(DT_BLOCK_HEADING_SEC * self.fps)))
        self.min_block_dt_sec = MIN_BLOCK_DT_RATIO * DT_BLOCK_HEADING_SEC

        # State fondasi tunggal (dipakai bersama oleh Rule 1–4)
        self.raw_history = defaultdict(deque)
        self.smooth_history = defaultdict(deque)
        self.smooth_scale = {}

        # State khusus Rule 2
        self.last_heading = {}
        self.last_motion_state = {}

        # State khusus Rule 3
        self.smooth_vel = {}
        self.smooth_arms = {}
        self.prev_arm_sources = {}

        # State khusus Rule 4
        self.last_block_motion_state = {}
        self.prior_heading_state = {}
        self.smooth_shoulder_axis = {}

    def _prune_stale_tracks(self, frame_idx):
        stale_ids = [
            tid for tid, hist in self.raw_history.items()
            if not hist or (frame_idx - hist[-1][0]) > self.max_buffer_frames
        ]
        for tid in stale_ids:
            self.raw_history.pop(tid, None)
            self.smooth_history.pop(tid, None)
            self.smooth_scale.pop(tid, None)
            self.last_heading.pop(tid, None)
            self.last_motion_state.pop(tid, None)
            self.smooth_vel.pop(tid, None)
            self.smooth_arms.pop(tid, None)
            self.prev_arm_sources.pop(tid, None)
            self.last_block_motion_state.pop(tid, None)
            self.prior_heading_state.pop(tid, None)
            self.smooth_shoulder_axis.pop(tid, None)

    @staticmethod
    def _find_reference_sample(smooth_hist, target_frame):
        return min(smooth_hist, key=lambda item: abs(item[0] - target_frame))

    def _update_base_track(self, tid, frame_idx, sub):
        center = np.asarray(sub["center"], dtype=np.float64)
        raw_h_scale = max(float(sub["height_scale"]), 1e-6)

        prev_scale = self.smooth_scale.get(tid, raw_h_scale)
        h_scale = SCALE_EMA_ALPHA * raw_h_scale + (1.0 - SCALE_EMA_ALPHA) * prev_scale
        self.smooth_scale[tid] = h_scale

        raw_hist = self.raw_history[tid]
        raw_hist.append((frame_idx, center, h_scale))
        while len(raw_hist) > 1 and (frame_idx - raw_hist[0][0]) > self.max_buffer_frames:
            raw_hist.popleft()

        recent_centers = [item[1] for item in list(raw_hist)[-SMOOTH_FRAMES:]]
        smoothed_center = np.mean(recent_centers, axis=0)

        smooth_hist = self.smooth_history[tid]
        smooth_hist.append((frame_idx, smoothed_center, h_scale))
        while len(smooth_hist) > 1 and (frame_idx - smooth_hist[0][0]) > self.max_buffer_frames:
            smooth_hist.popleft()

        return smoothed_center, float(h_scale), smooth_hist

    def _update_rule2_heading(self, tid, frame_idx, smoothed_center, h_scale, smooth_hist):
        target_frame = frame_idx - self.dt_heading_frames
        ref_frame, ref_center, _ = self._find_reference_sample(smooth_hist, target_frame)
        dt_sec = (frame_idx - ref_frame) / self.fps

        if dt_sec < self.min_heading_dt_sec:
            self.last_motion_state[tid] = "IDLE"
            return (
                np.zeros(2, dtype=np.float64),
                round(dt_sec, 3),
                0.0,
                "WARMUP",
                None,
                self.last_heading.get(tid, None),
            )

        disp_vec = smoothed_center - ref_center
        disp_norm = float(np.linalg.norm(disp_vec))
        speed_h = disp_norm / (h_scale * dt_sec)

        prev_state = self.last_motion_state.get(tid, "IDLE")
        speed_thresh = MIN_WALK_STOP_SPEED if prev_state == "WALK" else MIN_WALK_SPEED

        if speed_h >= speed_thresh and disp_norm > 1e-6:
            motion_state = "WALK"
            raw_heading = disp_vec / disp_norm
            prev_heading = self.last_heading.get(tid)

            if prev_heading is not None and prev_state == "WALK":
                blended = (
                    HEADING_EMA_ALPHA * raw_heading
                    + (1.0 - HEADING_EMA_ALPHA) * prev_heading
                )
                blend_norm = float(np.linalg.norm(blended))
                active_heading = blended / blend_norm if blend_norm > 1e-6 else raw_heading
            else:
                active_heading = raw_heading

            self.last_heading[tid] = active_heading
        else:
            motion_state = "IDLE"
            active_heading = None

        self.last_motion_state[tid] = motion_state
        return (
            disp_vec,
            round(dt_sec, 3),
            round(float(speed_h), 3),
            motion_state,
            active_heading,
            self.last_heading.get(tid, None),
        )

    def _update_rule3_velocity(self, tid, frame_idx, smoothed_center, h_scale, smooth_hist):
        target_frame = frame_idx - self.dt_dyn_frames
        ref_frame, ref_center, _ = self._find_reference_sample(smooth_hist, target_frame)
        dt_sec = (frame_idx - ref_frame) / self.fps

        if dt_sec < self.min_dyn_dt_sec:
            self.smooth_vel.pop(tid, None)
            return (
                np.zeros(2, dtype=np.float64),
                np.zeros(2, dtype=np.float64),
                round(dt_sec, 3),
                0.0,
                "WARMUP",
            )

        disp_vec = smoothed_center - ref_center
        raw_vel_h = disp_vec / (h_scale * dt_sec)
        prev_vel = self.smooth_vel.get(tid)
        if prev_vel is not None:
            vel_vec_h = VEL_EMA_ALPHA * raw_vel_h + (1.0 - VEL_EMA_ALPHA) * prev_vel
        else:
            vel_vec_h = raw_vel_h
        self.smooth_vel[tid] = vel_vec_h

        speed_h = float(np.linalg.norm(vel_vec_h))
        motion_state = "MOVING" if speed_h >= ACTIVE_VEL_VIS_MIN else "STATIONARY"
        return disp_vec, vel_vec_h, round(dt_sec, 3), round(speed_h, 3), motion_state

    def _update_rule3_arms(self, tid, smoothed_center, h_scale, wrists, elbows):
        prev_vecs = self.smooth_arms.get(tid, {"left": None, "right": None})
        prev_srcs = self.prev_arm_sources.get(tid, {"left": "none", "right": "none"})
        curr_vecs = {}
        curr_srcs = {}

        for side in ("left", "right"):
            wrist_pt = wrists.get(side)
            elbow_pt = elbows.get(side)

            if wrist_pt is not None:
                raw_vec = (wrist_pt - smoothed_center) / h_scale
                src = "wrist"
            elif elbow_pt is not None:
                raw_vec = ((elbow_pt - smoothed_center) / h_scale) * ELBOW_REACH_WEIGHT
                src = "elbow"
            else:
                curr_vecs[side] = None
                curr_srcs[side] = "none"
                continue

            if prev_vecs.get(side) is not None and prev_srcs.get(side) == src:
                curr_vecs[side] = (
                    ARM_EMA_ALPHA * raw_vec + (1.0 - ARM_EMA_ALPHA) * prev_vecs[side]
                )
            else:
                curr_vecs[side] = raw_vec
            curr_srcs[side] = src

        self.smooth_arms[tid] = curr_vecs
        self.prev_arm_sources[tid] = curr_srcs
        return curr_vecs, curr_srcs

    def _update_rule4_prestop(self, tid, frame_idx, smoothed_center, h_scale, smooth_hist):
        target_frame = frame_idx - self.dt_block_heading_frames
        ref_frame, ref_center, _ = self._find_reference_sample(smooth_hist, target_frame)
        dt_sec = (frame_idx - ref_frame) / self.fps

        if dt_sec < self.min_block_dt_sec:
            self.last_block_motion_state[tid] = "IDLE"
            return (
                np.zeros(2, dtype=np.float64),
                round(dt_sec, 3),
                0.0,
                "WARMUP",
                None,
                None,
                None,
            )

        disp_vec = smoothed_center - ref_center
        disp_norm = float(np.linalg.norm(disp_vec))
        speed_h = disp_norm / (h_scale * dt_sec)

        prev_state = self.last_block_motion_state.get(tid, "IDLE")
        speed_thresh = MIN_WALK_STOP_SPEED if prev_state == "WALK" else MIN_WALK_SPEED

        if speed_h >= speed_thresh and disp_norm > 1e-6:
            motion_state = "WALK"
            raw_heading = disp_vec / disp_norm
            saved = self.prior_heading_state.get(tid)

            if saved is not None and prev_state == "WALK":
                blended = (
                    HEADING_EMA_ALPHA * raw_heading
                    + (1.0 - HEADING_EMA_ALPHA) * saved["heading"]
                )
                blend_norm = float(np.linalg.norm(blended))
                active_heading = blended / blend_norm if blend_norm > 1e-6 else raw_heading
            else:
                active_heading = raw_heading

            self.prior_heading_state[tid] = {
                "heading": active_heading,
                "last_walk_frame": frame_idx,
            }
            prior_heading = active_heading
            heading_age_sec = 0.0
        else:
            motion_state = "IDLE"
            active_heading = None
            saved = self.prior_heading_state.get(tid)
            if saved is not None:
                age_sec = (frame_idx - saved["last_walk_frame"]) / self.fps
                if age_sec <= PRIOR_HEADING_MAX_AGE_SEC:
                    prior_heading = saved["heading"]
                    heading_age_sec = round(float(age_sec), 3)
                else:
                    self.prior_heading_state.pop(tid, None)
                    prior_heading = None
                    heading_age_sec = None
            else:
                prior_heading = None
                heading_age_sec = None

        self.last_block_motion_state[tid] = motion_state
        return (
            disp_vec,
            round(dt_sec, 3),
            round(float(speed_h), 3),
            motion_state,
            active_heading,
            prior_heading,
            heading_age_sec,
        )

    def _update_rule4_shoulder_axis(self, tid, h_scale, shoulders):
        left_pt = shoulders.get("left")
        right_pt = shoulders.get("right")
        if left_pt is None or right_pt is None:
            self.smooth_shoulder_axis.pop(tid, None)
            return None, None

        shoulder_vec = right_pt - left_pt
        span_px = float(np.linalg.norm(shoulder_vec))
        span_h = span_px / max(h_scale, 1e-6)
        if span_h < MIN_SHOULDER_SPAN_H or span_px < 1e-6:
            self.smooth_shoulder_axis.pop(tid, None)
            return None, round(float(span_h), 4)

        raw_axis = shoulder_vec / span_px
        prev_axis = self.smooth_shoulder_axis.get(tid)
        if prev_axis is not None:
            if float(np.dot(raw_axis, prev_axis)) < 0.0:
                raw_axis = -raw_axis
            blended = SHOULDER_EMA_ALPHA * raw_axis + (1.0 - SHOULDER_EMA_ALPHA) * prev_axis
            blend_norm = float(np.linalg.norm(blended))
            axis_unit = blended / blend_norm if blend_norm > 1e-6 else raw_axis
        else:
            axis_unit = raw_axis

        self.smooth_shoulder_axis[tid] = axis_unit
        return axis_unit, round(float(span_h), 4)

    def update(self, frame_idx, subjects):
        self._prune_stale_tracks(frame_idx)
        kinematics_by_id = {}

        for sub in subjects:
            tid = int(sub["track_id"])
            smoothed_center, h_scale, smooth_hist = self._update_base_track(tid, frame_idx, sub)

            disp_vec, dt_sec, speed_h, motion_state, heading, last_heading = (
                self._update_rule2_heading(tid, frame_idx, smoothed_center, h_scale, smooth_hist)
            )
            dyn_disp_vec, vel_vec_h, dyn_dt_sec, dyn_speed_h, dyn_motion_state = (
                self._update_rule3_velocity(tid, frame_idx, smoothed_center, h_scale, smooth_hist)
            )
            arm_vecs_h, arm_sources = self._update_rule3_arms(
                tid, smoothed_center, h_scale, sub["wrists"], sub["elbows"]
            )
            (
                block_disp_vec,
                block_dt_sec,
                block_speed_h,
                block_motion_state,
                active_heading,
                prior_heading,
                heading_age_sec,
            ) = self._update_rule4_prestop(
                tid, frame_idx, smoothed_center, h_scale, smooth_hist
            )
            shoulder_axis_unit, shoulder_span_h = self._update_rule4_shoulder_axis(
                tid, h_scale, sub["shoulders"]
            )
            nearest_wall = compute_nearest_wall_info(
                smoothed_center, h_scale, self.obstacle_segments
            )

            kinematics_by_id[tid] = {
                # Kunci fondasi (Rule 1–4)
                "track_id": tid,
                "smoothed_center": smoothed_center,
                "height_scale": h_scale,
                "trail": [item[1] for item in smooth_hist],
                # Kunci cabang Rule 2
                "disp_vec": disp_vec,
                "dt_sec": dt_sec,
                "speed_h": speed_h,
                "is_moving": motion_state == "WALK",
                "motion_state": motion_state,
                "heading": heading,
                "last_heading": last_heading,
                # Kunci cabang Rule 3
                "dyn_disp_vec": dyn_disp_vec,
                "dyn_dt_sec": dyn_dt_sec,
                "vel_vec_h": vel_vec_h,
                "dyn_speed_h": dyn_speed_h,
                "dyn_motion_state": dyn_motion_state,
                "arm_vecs_h": arm_vecs_h,
                "arm_sources": arm_sources,
                # Kunci cabang Rule 4
                "block_disp_vec": block_disp_vec,
                "block_dt_sec": block_dt_sec,
                "block_speed_h": block_speed_h,
                "block_motion_state": block_motion_state,
                "active_heading": active_heading,
                "prior_heading": prior_heading,
                "heading_age_sec": heading_age_sec,
                "shoulder_axis_unit": shoulder_axis_unit,
                "shoulder_span_h": shoulder_span_h,
                "nearest_wall": nearest_wall,
            }

        return kinematics_by_id

# Source notebook cell 3
# === RULE 1: INTRUSI ZONA INTIM (normalisasi skala antropometri H_pair, acuan H_rata2 = 160.5 cm) ===
R1_INTIMATE_CORE_H = 0.28     # <= 0.28 H (≈ 0.45 m, fase intim dekat Hall) -> skor penuh 1.0
R1_PERSONAL_OUTER_H = 0.75    # >= 0.75 H (≈ 1.20 m, batas luar zona personal) -> skor turun ke 0.0
R1_APPROACH_BOOST_MAX = 0.15  # Tambahan proporsional saat aktor mendekat cepat ke target

# === RULE 2: DEVIASI LINTASAN & PEMBUNTUTAN / SHADOWING (pasangan berarah i -> j) ===
R2_MIN_DIST_H = 0.30          # Jarak bawah area pembuntutan (≈ 0.48 m)
R2_MAX_DIST_H = 1.80          # Batas atas jarak pembuntutan efektif (≈ 2.89 m)
R2_MIN_ACTOR_SPEED_H = 0.20   # Laju minimum aktor (H/s, ≈ 0.32 m/s) agar tidak memicu orang diam
R2_REAR_COS_MIN = 0.25        # Minimum cos(sudut) posisi aktor di belakang arah gerak target
R2_ALIGN_COS_MIN = 0.35       # Minimum keselarasan arah jalan aktor terhadap arah target / garis pandang

# === RULE 3: ASIMETRI AGENSI & DINAMIKA DORONG / MUNDUR (pasangan berarah i -> j) ===
R3_MAX_DIST_H = 1.15          # Jarak interaksi lengan/dorong maksimum (≈ 1.85 m)
R3_PUSH_SPEED_REF_H = 0.70    # Skala acuan laju dorong aktor mendekati target (H/s)
R3_RETREAT_SPEED_REF_H = 0.60 # Skala acuan laju mundur/menjauh target dari aktor (H/s)
R3_ARM_REACH_REF_H = 0.38     # Panjang jangkauan lengan ternormalisasi ke arah target (≈ 0.61 m)
R3_ARM_COS_MIN = 0.25         # Minimum keselarasan vektor lengan aktor menuju torso target

# === RULE 4: BLOKADE FRONTAL & PEMPOJOKAN (versi strict vs terkalibrasi) ===
# Parameter versi strict (pembanding diagnostik penyebab 0.0000)
R4_STRICT_ALONG_MIN_H = 0.10
R4_STRICT_ALONG_MAX_H = 1.10
R4_STRICT_LAT_MAX_H = 0.30
R4_STRICT_AXIS_DOT_MAX = 0.35 # |dot(shoulder_axis_unit, u_target)| <= 0.35 (~70°-90° tegak lurus)

# Parameter versi terkalibrasi (gerbang lunak Jalur 4A + Jalur 4B opsional)
R4_MAX_DIST_H = 1.25          # Jangkauan longitudinal maksimum blokade (≈ 2.01 m)
R4_ALONG_ZERO_H = -0.05       # Toleransi kecil geseran estimasi pusat torso di depan garis target
R4_ALONG_FULL_H = 0.22        # Mulai skor penuh longitudinal (≈ 0.35 m di depan target)
R4_ALONG_DECAY_START_H = 0.75 # Mulai peluruhan lembut jarak longitudinal hingga R4_MAX_DIST_H
R4_CORRIDOR_HALF_W_H = 0.45   # Setengah lebar koridor blokade lateral (≈ 0.72 m)
R4_CORRIDOR_CORE_W_H = 0.18   # Inti sumbu tengah koridor tempat faktor lateral tetap 1.0
R4_PROX_FALLBACK_H = 0.85     # Jarak dekat saat target diam tanpa memori arah (≈ 1.36 m)
R4_STATIC_DIR_PRIOR = 0.55    # Bobot konservatif saat memakai fallback garis pandang statis
R4_NO_SHOULDER_PRIOR = 0.50   # Bobot cadangan jika salah satu keypoint bahu aktor teroklusi
R4_WALL_PIN_DIST_H = 0.55     # Jarak maksimum target ke dinding pada Jalur 4B (≈ 0.88 m)
R4_WALL_ESCAPE_COS_MIN = 0.30 # Keselarasan posisi aktor menutup normal ruang terbuka dinding

# Ambang visualisasi overlay pasangan di video Step 2
STEP2_VIS_PAIR_MIN = 0.20

# Source notebook cell 4
import json


def _unit_vec(vec):
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-6 or not np.all(np.isfinite(arr)):
        return None, 0.0
    return arr / norm, norm


def _clamp01(val):
    return float(np.clip(float(val), 0.0, 1.0))


def score_rule1_intimate_zone(kin_i, kin_j, dist_h, los_ji):
    """
    Skor intrusi zona intim untuk pasangan berarah (aktor i -> target j).
    los_ji adalah vektor satuan dari target j menuju aktor i, sehingga arah
    mendekatnya aktor i ke target j adalah -los_ji.
    """
    if dist_h >= R1_PERSONAL_OUTER_H:
        return 0.0, {"base_prox": 0.0, "closing_speed_h": 0.0}

    if dist_h <= R1_INTIMATE_CORE_H:
        base_prox = 1.0
    else:
        span = max(R1_PERSONAL_OUTER_H - R1_INTIMATE_CORE_H, 1e-6)
        base_prox = (R1_PERSONAL_OUTER_H - dist_h) / span

    closing_speed_h = max(0.0, float(np.dot(kin_i["vel_vec_h"], -los_ji)))
    approach_bonus = R1_APPROACH_BOOST_MAX * _clamp01(closing_speed_h / R3_PUSH_SPEED_REF_H)
    c1 = _clamp01(base_prox * (1.0 - R1_APPROACH_BOOST_MAX) + base_prox * approach_bonus)
    return round(c1, 4), {
        "base_prox": round(float(base_prox), 4),
        "closing_speed_h": round(float(closing_speed_h), 4),
    }


def score_rule2_shadowing(kin_i, kin_j, dist_h, los_ji):
    """
    Skor pembuntutan / shadowing berarah (aktor i mengikuti target j).
    Vektor dari aktor i menuju target j adalah u_ij = -los_ji.
    """
    if dist_h < R2_MIN_DIST_H or dist_h > R2_MAX_DIST_H:
        return 0.0, {"rear_cos": 0.0, "align_cos": 0.0}

    actor_speed = float(kin_i["speed_h"])
    if actor_speed < R2_MIN_ACTOR_SPEED_H:
        return 0.0, {"rear_cos": 0.0, "align_cos": 0.0}

    actor_dir = kin_i["heading"] if kin_i["heading"] is not None else kin_i["last_heading"]
    if actor_dir is None:
        return 0.0, {"rear_cos": 0.0, "align_cos": 0.0}

    target_dir = kin_j["heading"] if kin_j["heading"] is not None else kin_j["prior_heading"]
    u_ij = -los_ji  # Arah dari aktor i ke target j

    if target_dir is not None:
        # Aktor berada di belakang target jika vektor (target -> aktor) berlawanan dengan target_dir
        rear_cos = float(np.dot(los_ji, -target_dir))
        align_cos = float(np.dot(actor_dir, target_dir))
    else:
        # Fallback ketika target baru berhenti: nilai apakah aktor aktif bergerak lurus menuju target
        rear_cos = float(np.dot(actor_dir, u_ij))
        align_cos = rear_cos

    if rear_cos <= R2_REAR_COS_MIN or align_cos <= R2_ALIGN_COS_MIN:
        return 0.0, {
            "rear_cos": round(rear_cos, 4),
            "align_cos": round(align_cos, 4),
        }

    rear_term = _clamp01((rear_cos - R2_REAR_COS_MIN) / (1.0 - R2_REAR_COS_MIN))
    align_term = _clamp01((align_cos - R2_ALIGN_COS_MIN) / (1.0 - R2_ALIGN_COS_MIN))
    dist_term = _clamp01((R2_MAX_DIST_H - dist_h) / max(R2_MAX_DIST_H - R2_MIN_DIST_H, 1e-6))
    speed_term = _clamp01(actor_speed / max(MIN_WALK_SPEED * 2.0, 1e-6))
    dir_weight = 1.0 if target_dir is not None else 0.70

    c2 = _clamp01(dir_weight * (0.35 * rear_term + 0.35 * align_term + 0.30 * dist_term) * speed_term)
    return round(c2, 4), {
        "rear_cos": round(rear_cos, 4),
        "align_cos": round(align_cos, 4),
    }


def score_rule3_agency_asymmetry(kin_i, kin_j, dist_h, los_ji):
    """
    Skor asimetri agensi berarah (aktor i menekan/menjangkau, target j mundur/terdesak).
    """
    if dist_h > R3_MAX_DIST_H:
        return 0.0, {"push_h": 0.0, "retreat_h": 0.0, "arm_score": 0.0}

    u_ij = -los_ji  # Arah dari aktor i menuju target j
    push_h = max(0.0, float(np.dot(kin_i["vel_vec_h"], u_ij)))
    retreat_h = max(0.0, float(np.dot(kin_j["vel_vec_h"], u_ij)))
    asymmetry_norm = _clamp01(
        0.55 * (push_h / R3_PUSH_SPEED_REF_H)
        + 0.45 * (retreat_h / R3_RETREAT_SPEED_REF_H)
    )

    arm_score = 0.0
    for side in ("left", "right"):
        arm_vec = kin_i["arm_vecs_h"].get(side)
        if arm_vec is None:
            continue
        arm_unit, arm_len = _unit_vec(arm_vec)
        if arm_unit is None:
            continue
        arm_cos = float(np.dot(arm_unit, u_ij))
        if arm_cos > R3_ARM_COS_MIN:
            reach_term = _clamp01(arm_len / R3_ARM_REACH_REF_H)
            cos_term = _clamp01((arm_cos - R3_ARM_COS_MIN) / (1.0 - R3_ARM_COS_MIN))
            arm_score = max(arm_score, reach_term * cos_term)

    dist_weight = _clamp01(1.0 - max(0.0, dist_h - 0.35) / max(R3_MAX_DIST_H - 0.35, 1e-6))
    c3 = _clamp01(dist_weight * max(asymmetry_norm, 0.70 * arm_score, 0.55 * asymmetry_norm + 0.45 * arm_score))
    return round(c3, 4), {
        "push_h": round(float(push_h), 4),
        "retreat_h": round(float(retreat_h), 4),
        "arm_score": round(float(arm_score), 4),
    }


def score_rule4_blocking(kin_i, kin_j, rel_ji, dist_h, h_pair, los_ji):
    """
    Mengevaluasi blokade frontal (Jalur 4A) dan pempojokan ke dinding (Jalur 4B).
    Mengembalikan (c4_calibrated, c4_strict, detail_dict) termasuk alasan gerbang strict.
    """
    if dist_h > R4_MAX_DIST_H:
        return 0.0, 0.0, {"heading_src": "none", "strict_block_reason": "out_of_range"}

    # --- 1. Penentuan arah acuan target j (aktif -> memori pra-henti -> fallback statis) ---
    heading_src = "none"
    dir_reliability = 0.0
    u_target = None

    if kin_j["active_heading"] is not None:
        u_target = kin_j["active_heading"]
        heading_src = "active"
        dir_reliability = 1.0
    elif kin_j["prior_heading"] is not None:
        u_target = kin_j["prior_heading"]
        heading_src = "prior"
        age = 0.0 if kin_j["heading_age_sec"] is None else float(kin_j["heading_age_sec"])
        dir_reliability = _clamp01(1.0 - 0.35 * (age / max(PRIOR_HEADING_MAX_AGE_SEC, 1e-6)))
    elif dist_h <= R4_PROX_FALLBACK_H:
        u_target = los_ji
        heading_src = "static_fallback"
        dir_reliability = R4_STATIC_DIR_PRIOR
    else:
        return 0.0, 0.0, {"heading_src": "none", "strict_block_reason": "no_heading"}

    along_h = float(np.dot(rel_ji, u_target)) / h_pair
    perp_vec = rel_ji - (along_h * h_pair) * u_target
    lat_h = float(np.linalg.norm(perp_vec)) / h_pair
    s_axis_i = kin_i["shoulder_axis_unit"]

    # --- 2. Evaluasi pembanding Rule 4 strict (gerbang biner lama) ---
    strict_reason = "passed"
    c4_strict = 0.0
    if heading_src not in ("active", "prior"):
        strict_reason = "no_heading"
    elif not (R4_STRICT_ALONG_MIN_H <= along_h <= R4_STRICT_ALONG_MAX_H and lat_h <= R4_STRICT_LAT_MAX_H):
        strict_reason = "out_of_cone"
    elif s_axis_i is None or abs(float(np.dot(s_axis_i, u_target))) > R4_STRICT_AXIS_DOT_MAX:
        strict_reason = "shoulder_gate"
    else:
        broadside_strict = 1.0 - abs(float(np.dot(s_axis_i, u_target)))
        long_strict = _clamp01(1.0 - along_h / R4_STRICT_ALONG_MAX_H)
        lat_strict = _clamp01(1.0 - lat_h / R4_STRICT_LAT_MAX_H)
        c4_strict = round(_clamp01(dir_reliability * broadside_strict * long_strict * lat_strict), 4)

    # --- 3. Evaluasi Jalur 4A terkalibrasi (gerbang lunak koridor depan + orientasi bahu) ---
    if along_h <= R4_ALONG_ZERO_H or along_h >= R4_MAX_DIST_H:
        long_soft = 0.0
    elif along_h < R4_ALONG_FULL_H:
        long_soft = (along_h - R4_ALONG_ZERO_H) / max(R4_ALONG_FULL_H - R4_ALONG_ZERO_H, 1e-6)
    elif along_h <= R4_ALONG_DECAY_START_H:
        long_soft = 1.0
    else:
        long_soft = (R4_MAX_DIST_H - along_h) / max(R4_MAX_DIST_H - R4_ALONG_DECAY_START_H, 1e-6)

    if lat_h >= R4_CORRIDOR_HALF_W_H:
        lat_soft = 0.0
    elif lat_h <= R4_CORRIDOR_CORE_W_H:
        lat_soft = 1.0
    else:
        lat_soft = (R4_CORRIDOR_HALF_W_H - lat_h) / max(R4_CORRIDOR_HALF_W_H - R4_CORRIDOR_CORE_W_H, 1e-6)

    if s_axis_i is not None:
        broadside_soft = _clamp01(1.0 - 0.65 * abs(float(np.dot(s_axis_i, u_target))))
    else:
        broadside_soft = R4_NO_SHOULDER_PRIOR

    # Faktor menahan posisi (aktor diam menghalangi atau bergerak menutup jalur target)
    actor_closing = max(0.0, float(np.dot(kin_i["vel_vec_h"], -u_target)))
    standoff_bonus = 0.80 + 0.20 * _clamp01(
        max(actor_closing / R3_PUSH_SPEED_REF_H, 1.0 - float(kin_i["block_speed_h"]) / 0.60)
    )
    score_4a = _clamp01(dir_reliability * long_soft * lat_soft * broadside_soft * standoff_bonus)

    # --- 4. Evaluasi Jalur 4B opsional (pempojokan ke dinding jika OBSTACLE_SEGMENTS aktif) ---
    score_4b = 0.0
    wall_info = kin_j["nearest_wall"]
    if wall_info is not None and float(wall_info["dist_h"]) <= R4_WALL_PIN_DIST_H:
        escape_cos = float(np.dot(los_ji, wall_info["normal_unit"]))
        if escape_cos > R4_WALL_ESCAPE_COS_MIN:
            wall_closeness = _clamp01(1.0 - float(wall_info["dist_h"]) / R4_WALL_PIN_DIST_H)
            actor_pin = _clamp01(1.0 - dist_h / R4_MAX_DIST_H)
            escape_block = _clamp01(
                (escape_cos - R4_WALL_ESCAPE_COS_MIN) / (1.0 - R4_WALL_ESCAPE_COS_MIN)
            )
            score_4b = _clamp01(wall_closeness * actor_pin * escape_block)

    c4_cal = round(max(score_4a, score_4b), 4)
    return c4_cal, c4_strict, {
        "heading_src": heading_src,
        "along_h": round(along_h, 4),
        "lat_h": round(lat_h, 4),
        "score_4a": round(score_4a, 4),
        "score_4b": round(score_4b, 4),
        "strict_block_reason": strict_reason,
    }


def evaluate_frame_raw_scores(kinematics_map):
    """
    Menghitung skor mentah c1, c2, c3, c4 (dan pembanding c4_strict) untuk seluruh
    pasangan berarah (actor_id = i, target_id = j) dengan i != j pada satu frame.
    """
    tids = sorted(kinematics_map.keys())
    pair_records = []

    for actor_id in tids:
        kin_i = kinematics_map[actor_id]
        for target_id in tids:
            if actor_id == target_id:
                continue
            kin_j = kinematics_map[target_id]

            rel_ji = kin_i["smoothed_center"] - kin_j["smoothed_center"]
            los_ji, dist_px = _unit_vec(rel_ji)
            if los_ji is None:
                continue

            h_pair = max(0.5 * (float(kin_i["height_scale"]) + float(kin_j["height_scale"])), 1e-6)
            dist_h = dist_px / h_pair

            c1, d1 = score_rule1_intimate_zone(kin_i, kin_j, dist_h, los_ji)
            c2, d2 = score_rule2_shadowing(kin_i, kin_j, dist_h, los_ji)
            c3, d3 = score_rule3_agency_asymmetry(kin_i, kin_j, dist_h, los_ji)
            c4, c4_strict, d4 = score_rule4_blocking(kin_i, kin_j, rel_ji, dist_h, h_pair, los_ji)

            pair_records.append({
                "actor_id": int(actor_id),
                "target_id": int(target_id),
                "dist_h": round(float(dist_h), 4),
                "h_pair_px": round(float(h_pair), 2),
                "c1": c1,
                "c2": c2,
                "c3": c3,
                "c4": c4,
                "c4_strict": c4_strict,
                "diag": {
                    "r1": d1,
                    "r2": d2,
                    "r3": d3,
                    "r4": d4,
                },
            })

    return pair_records

# Source notebook cell 5
"""Runtime helpers shared by the six-vote analysis notebook."""

import math
import os

RULE_KEYS = ("c1", "c2", "c3", "c4", "c5", "c6")


def _clamp01(value):
    return min(1.0, max(0.0, float(value)))


def normalize_rule_weights(weights=None):
    """Validate and normalize editable weights for the six configured rules."""
    if weights is None:
        weights = FUSION_RULE_WEIGHTS
    missing = set(RULE_KEYS) - set(weights)
    extra = set(weights) - set(RULE_KEYS)
    if missing or extra:
        raise ValueError(f"Expected weights for {RULE_KEYS}; missing={sorted(missing)}, extra={sorted(extra)}")
    values = {key: float(weights[key]) for key in RULE_KEYS}
    if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
        raise ValueError("Rule weights must be finite, non-negative numbers.")
    total = sum(values.values())
    if total <= 0.0:
        raise ValueError("At least one rule weight must be greater than zero.")
    return {key: value / total for key, value in values.items()}


def fuse_pair_frame_scores(pair_rec, weights=None):
    """Combine six per-frame rule scores, preserving the proximity-only dampener."""
    if weights is None:
        weights = FUSION_RULE_WEIGHTS
    normalized_weights = normalize_rule_weights(weights)
    scores = {}
    for key in RULE_KEYS:
        value = float(pair_rec.get(key, 0.0))
        if not math.isfinite(value):
            raise ValueError(f"{key} must be a finite score.")
        scores[key] = _clamp01(value)

    active_min = float(FUSION_RULE_ACTIVE_MIN)
    if not 0.0 <= active_min <= 1.0:
        raise ValueError("active_min must be between 0 and 1.")
    active_rules = [key for key in RULE_KEYS if scores[key] >= active_min]
    behavior_peak = max(scores[key] for key in RULE_KEYS if key != "c1")
    base_score = sum(normalized_weights[key] * scores[key] for key in RULE_KEYS)
    synergy_bonus = min(
        FUSION_SYNERGY_MAX,
        FUSION_SYNERGY_PER_EXTRA * max(0, len(active_rules) - 1),
    ) * behavior_peak

    proximity_damped = (
        scores["c1"] >= active_min
        and behavior_peak < FUSION_BEHAVIOR_SUPPORT_MIN
    )
    raw_score = base_score + synergy_bonus
    if proximity_damped:
        raw_score *= FUSION_PROX_ONLY_DAMP

    return {
        "frame_fused": round(_clamp01(raw_score), 4),
        "base_score": round(base_score, 4),
        "synergy_bonus": round(synergy_bonus, 4),
        "active_rule_count": len(active_rules),
        "proximity_damped": proximity_damped,
        "scores": scores,
    }


def _center_distance(a, b):
    return math.dist(tuple(map(float, a)), tuple(map(float, b)))


def _vector_sub(a, b):
    return tuple(float(x) - float(y) for x, y in zip(a, b))


def _point_to_segment_distance(point, start, end):
    p = tuple(map(float, point))
    a = tuple(map(float, start))
    b = tuple(map(float, end))
    segment = _vector_sub(b, a)
    length_squared = sum(value * value for value in segment)
    if length_squared <= 1e-12:
        return _center_distance(p, a)
    offset = _vector_sub(p, a)
    t = _clamp01(sum(x * y for x, y in zip(offset, segment)) / length_squared)
    nearest = tuple(a[i] + t * segment[i] for i in range(len(a)))
    return _center_distance(p, nearest)


def score_rule5_contacts(subjects, kinematics_map, state, frame_idx, fps):
    """Estimate directed hand-to-torso contact with persistence and motion support."""
    fps = max(float(fps), 1e-6)
    subject_by_id = {int(item["track_id"]): item for item in subjects}
    pair_scores = {}
    seen = set()

    for actor_id, actor in kinematics_map.items():
        actor_id = int(actor_id)
        actor_subject = subject_by_id.get(actor_id)
        if actor_subject is None:
            continue
        h_actor = max(float(actor["height_scale"]), 1e-6)
        hands = actor_subject.get("wrists", {})
        elbows = actor_subject.get("elbows", {})

        for target_id, target in kinematics_map.items():
            target_id = int(target_id)
            if actor_id == target_id:
                continue
            target_subject = subject_by_id.get(target_id)
            if target_subject is None:
                continue
            h_target = max(float(target["height_scale"]), 1e-6)
            pair_height = 0.5 * (h_actor + h_target)
            center_gap_h = _center_distance(
                actor["smoothed_center"], target["smoothed_center"]
            ) / max(pair_height, 1e-6)
            if center_gap_h > 1.65 or max(h_actor, h_target) / min(h_actor, h_target) > 1.65:
                continue

            target_center = target["smoothed_center"]
            shoulders = target_subject.get("shoulders", {})
            hips = target_subject.get("hips", {})
            shoulder_points = [shoulders.get(side) for side in ("left", "right")]
            shoulder_points = [point for point in shoulder_points if point is not None]
            hip_points = [hips.get(side) for side in ("left", "right")]
            hip_points = [point for point in hip_points if point is not None]
            torso_top = (
                tuple(sum(float(point[i]) for point in shoulder_points) / len(shoulder_points) for i in range(2))
                if shoulder_points
                else (float(target_center[0]), float(target_center[1]) - 0.15 * h_target)
            )
            torso_bottom = (
                tuple(sum(float(point[i]) for point in hip_points) / len(hip_points) for i in range(2))
                if hip_points
                else (float(target_center[0]), float(target_center[1]) + 0.15 * h_target)
            )
            target_radius_h = 0.14
            best_contact = 0.0
            for side in ("left", "right"):
                point = hands.get(side)
                source_weight = 1.0
                if point is None:
                    point = elbows.get(side)
                    source_weight = 0.75
                if point is None:
                    continue
                gap_h = (
                    _point_to_segment_distance(point, torso_top, torso_bottom) / h_target
                    - target_radius_h
                )
                proximity = _clamp01(1.0 - max(0.0, gap_h) / 0.28)
                best_contact = max(best_contact, proximity * source_weight)

            key = (actor_id, target_id)
            seen.add(key)
            old = state.get(key, {"frames": 0, "last_frame": frame_idx - 1})
            if frame_idx - old["last_frame"] <= max(2, round(0.20 * fps)):
                hold_frames = old["frames"] + 1 if best_contact >= 0.35 else 0
            else:
                hold_frames = 1 if best_contact >= 0.35 else 0
            old["frames"] = hold_frames
            old["last_frame"] = int(frame_idx)
            state[key] = old

            speed_h = max(0.0, float(actor.get("dyn_speed_h", 0.0)))
            motion_factor = 0.35 + 0.65 * _clamp01(speed_h / 1.0)
            persistence = _clamp01(hold_frames / max(1.0, 0.20 * fps))
            pair_scores[key] = _clamp01(best_contact * motion_factor * persistence)

    for key in list(state):
        if key not in seen and frame_idx - state[key]["last_frame"] > max(2, round(1.0 * fps)):
            del state[key]
    return pair_scores


def score_rule6_defensive_response(subjects, kinematics_map, state, frame_idx, fps):
    """Score shielding and outward acceleration for each directed actor/target pair."""
    fps = max(float(fps), 1e-6)
    subject_by_id = {int(item["track_id"]): item for item in subjects}
    pair_scores = {}
    seen = set()

    for actor_id, actor in kinematics_map.items():
        actor_id = int(actor_id)
        for target_id, target in kinematics_map.items():
            target_id = int(target_id)
            if actor_id == target_id:
                continue
            actor_subject = subject_by_id.get(actor_id)
            target_subject = subject_by_id.get(target_id)
            if actor_subject is None or target_subject is None:
                continue

            actor_center = actor["smoothed_center"]
            target_center = target["smoothed_center"]
            h = max(float(target["height_scale"]), 1e-6)
            away, separation = _vector_sub(target_center, actor_center), _center_distance(target_center, actor_center)
            if separation / h > 1.5:
                continue
            away_unit = tuple(value / max(separation, 1e-6) for value in away)

            nose = target_subject.get("nose")
            wrists = target_subject.get("wrists", {})
            shield = 0.0
            if nose is not None:
                head_gap = [
                    _center_distance(point, nose) / h
                    for point in wrists.values()
                    if point is not None
                ]
                if head_gap:
                    shield = _clamp01(1.0 - min(head_gap) / 0.38)
                    if len([gap for gap in head_gap if gap <= 0.38]) > 1:
                        shield = min(1.0, shield + 0.15)

            key = (actor_id, target_id)
            previous = state.get(key)
            escape = 0.0
            current_velocity = tuple(map(float, target.get("vel_vec_h", (0.0, 0.0))))
            if previous is not None:
                dt = max((frame_idx - previous["frame"]) / fps, 1.0 / fps)
                acceleration = tuple(
                    (value - old_value) / dt
                    for value, old_value in zip(current_velocity, previous["velocity"])
                )
                outward_accel = sum(value * direction for value, direction in zip(acceleration, away_unit))
                escape = _clamp01((outward_accel - 0.65) / (1.80 - 0.65))
            state[key] = {"frame": int(frame_idx), "velocity": current_velocity}
            seen.add(key)

            crowd_count = 0
            for other_id, other in kinematics_map.items():
                if int(other_id) in (actor_id, target_id):
                    continue
                other_h = max(float(other["height_scale"]), 1e-6)
                if _center_distance(target_center, other["smoothed_center"]) / other_h <= 1.5:
                    crowd_count += 1
            crowd_factor = 1.0 - min(1.0, crowd_count / 8.0) * 0.55
            pair_scores[key] = _clamp01((0.52 * shield + 0.48 * escape) * crowd_factor)

    for key in list(state):
        if key not in seen and frame_idx - state[key]["frame"] > max(2, round(1.5 * fps)):
            del state[key]
    return pair_scores


def open_capture(source_type, source_value):
    """Open a video file, local camera index, or network-camera URL."""
    if source_type == "video":
        source = os.fspath(source_value)
        if not os.path.isfile(source):
            raise FileNotFoundError(f"Video file does not exist: {source}")
    elif source_type in ("usb", "internal"):
        try:
            source = int(source_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Local camera source must be a numeric device index.") from exc
        if source < 0:
            raise ValueError("Local camera index cannot be negative.")
    elif source_type == "wlan":
        source = str(source_value).strip()
        if not source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError("Network camera source must be an RTSP(S) or HTTP(S) URL.")
    else:
        raise ValueError("source_type must be video, usb, internal, or wlan.")

    import cv2

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open {source_type} capture source.")
    return capture


def source_fps(capture, default=30.0):
    import cv2

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    return fps if math.isfinite(fps) and fps > 1e-3 else float(default)


# Source notebook cell 6
# Bobot awal dapat diubah di sini; normalisasi otomatis dilakukan saat fusi.
RULE_KEYS = ("c1", "c2", "c3", "c4", "c5", "c6")
FUSION_RULE_WEIGHTS = {
    "c1": 0.14,  # Proksemika: konteks, tetapi kurang spesifik jika berdiri sendiri.
    "c2": 0.15,  # Deviasi lintasan / pembuntutan.
    "c3": 0.17,  # Asimetri agensi dan jangkauan lengan.
    "c4": 0.17,  # Blokade / pempojokan.
    "c5": 0.22,  # Kontak fisik: sinyal visual paling langsung.
    "c6": 0.15,  # Postur defensif / respons menghindar.
}
assert set(FUSION_RULE_WEIGHTS) == set(RULE_KEYS)
assert abs(sum(FUSION_RULE_WEIGHTS.values()) - 1.0) < 1e-9

FUSION_RULE_ACTIVE_MIN = 0.20
FUSION_SYNERGY_PER_EXTRA = 0.11
FUSION_SYNERGY_MAX = 0.22
FUSION_BEHAVIOR_SUPPORT_MIN = 0.15
FUSION_PROX_ONLY_DAMP = 0.55
FUSION_EMA_ALPHA = 0.35
FUSION_GAP_GRACE_SEC = 0.35
FUSION_MISS_DECAY = 0.88
FUSION_STATE_TTL_SEC = 2.00
FUSION_WATCH_ON = 0.24
FUSION_WATCH_OFF = 0.16
FUSION_WATCH_MIN_SEC = 0.25
FUSION_ALERT_ON = 0.42
FUSION_ALERT_OFF = 0.30
FUSION_ALERT_MIN_SEC = 0.40
FUSION_ALERT_MIN_RULES = 2


# Temporal fusion tracker from source notebook
class TemporalPairFusionTracker:
    """
    Pelacak fusi temporal berarah per pasangan (actor_id, target_id) dengan
    pemulusan EMA, toleransi jeda oklusi, histeresis WATCH/ALERT, serta
    perekaman segmen insiden kontigu.
    """
    def __init__(self, fps=30.0):
        self.fps = max(float(fps), 1e-6)
        self.watch_min_frames = max(1, int(round(FUSION_WATCH_MIN_SEC * self.fps)))
        self.alert_min_frames = max(1, int(round(FUSION_ALERT_MIN_SEC * self.fps)))
        self.gap_grace_frames = max(1, int(round(FUSION_GAP_GRACE_SEC * self.fps)))
        self.ttl_frames = max(self.gap_grace_frames + 1, int(round(FUSION_STATE_TTL_SEC * self.fps)))

        self.states = {}
        self.incidents = []
        self.pair_summaries = {}

    def _close_incident(self, st, end_frame, end_sec):
        inc = st.get("open_incident")
        if inc is None:
            return
        count = max(1, int(inc["frame_count"]))
        mean_rules = {
            k: round(inc["rule_sum"][k] / count, 4) for k in RULE_KEYS
        }
        dominant_rule = max(RULE_KEYS, key=lambda k: mean_rules[k])
        self.incidents.append({
            "actor_id": int(inc["actor_id"]),
            "target_id": int(inc["target_id"]),
            "start_frame": int(inc["start_frame"]),
            "end_frame": int(end_frame),
            "start_sec": round(float(inc["start_sec"]), 3),
            "end_sec": round(float(end_sec), 3),
            "duration_sec": round(float((end_frame - inc["start_frame"] + 1) / self.fps), 3),
            "peak_state": inc["peak_state"],
            "peak_ema": round(float(inc["peak_ema"]), 4),
            "dominant_rule": dominant_rule,
            "mean_rule_scores": mean_rules,
            "mean_asymmetry_gap": round(float(inc["asym_sum"] / count), 4),
        })
        st["open_incident"] = None

    def _ensure_pair_summary(self, pair_key):
        if pair_key not in self.pair_summaries:
            self.pair_summaries[pair_key] = {
                "actor_id": int(pair_key[0]),
                "target_id": int(pair_key[1]),
                "observed_frames": 0,
                "watch_frames": 0,
                "alert_frames": 0,
                "peak_ema": 0.0,
                "peak_frame": 0,
                "peak_rule_ema": {k: 0.0 for k in RULE_KEYS},
            }
        return self.pair_summaries[pair_key]

    def update(self, frame_idx, timestamp_sec, pair_records):
        # 1. Hitung fusi spasial semua pasangan pada frame ini untuk referensi arah balik
        spatial_by_pair = {}
        raw_by_pair = {}
        for rec in pair_records:
            key = (int(rec["actor_id"]), int(rec["target_id"]))
            spatial_by_pair[key] = fuse_pair_frame_scores(rec)
            raw_by_pair[key] = rec

        observed_keys = set(spatial_by_pair.keys())
        frame_outputs = []

        # 2. Perbarui pasangan yang teramati pada frame ini
        for key in sorted(observed_keys):
            actor_id, target_id = key
            sp = spatial_by_pair[key]
            rev_sp = spatial_by_pair.get((target_id, actor_id))
            rev_fused = rev_sp["frame_fused"] if rev_sp is not None else 0.0
            asymmetry_gap = round(float(sp["frame_fused"] - rev_fused), 4)

            st = self.states.get(key)
            if st is None:
                st = {
                    "ema_score": sp["frame_fused"],
                    "ema_rules": dict(sp["scores"]),
                    "watch_streak": 0,
                    "alert_streak": 0,
                    "miss_streak": 0,
                    "status": "NORMAL",
                    "last_frame": int(frame_idx),
                    "last_sec": float(timestamp_sec),
                    "open_incident": None,
                }
                self.states[key] = st
            else:
                alpha = FUSION_EMA_ALPHA
                st["ema_score"] = alpha * sp["frame_fused"] + (1.0 - alpha) * st["ema_score"]
                for k in RULE_KEYS:
                    st["ema_rules"][k] = alpha * sp["scores"][k] + (1.0 - alpha) * st["ema_rules"][k]
                st["miss_streak"] = 0
                st["last_frame"] = int(frame_idx)
                st["last_sec"] = float(timestamp_sec)

            ema_score = float(st["ema_score"])
            ema_active_rules = sum(
                1 for k in RULE_KEYS if st["ema_rules"][k] >= FUSION_RULE_ACTIVE_MIN
            )

            # Hitung durasi persistensi di atas ambang masuk
            if ema_score >= FUSION_WATCH_ON:
                st["watch_streak"] += 1
            elif ema_score < FUSION_WATCH_OFF:
                st["watch_streak"] = 0

            if ema_score >= FUSION_ALERT_ON and ema_active_rules >= FUSION_ALERT_MIN_RULES:
                st["alert_streak"] += 1
            elif ema_score < FUSION_ALERT_OFF:
                st["alert_streak"] = 0

            # Transisi mesin status dengan histeresis
            prev_status = st["status"]
            if prev_status == "NORMAL":
                if st["alert_streak"] >= self.alert_min_frames:
                    new_status = "ALERT"
                elif st["watch_streak"] >= self.watch_min_frames:
                    new_status = "WATCH"
                else:
                    new_status = "NORMAL"
            elif prev_status == "WATCH":
                if st["alert_streak"] >= self.alert_min_frames:
                    new_status = "ALERT"
                elif ema_score < FUSION_WATCH_OFF:
                    new_status = "NORMAL"
                else:
                    new_status = "WATCH"
            else:  # ALERT
                if ema_score < FUSION_WATCH_OFF:
                    new_status = "NORMAL"
                elif ema_score < FUSION_ALERT_OFF:
                    new_status = "WATCH"
                else:
                    new_status = "ALERT"
            st["status"] = new_status

            # Kelola segmen insiden kontigu untuk WATCH / ALERT
            if new_status in ("WATCH", "ALERT"):
                inc = st["open_incident"]
                if inc is None:
                    st["open_incident"] = {
                        "actor_id": actor_id,
                        "target_id": target_id,
                        "start_frame": int(frame_idx),
                        "start_sec": float(timestamp_sec),
                        "peak_state": new_status,
                        "peak_ema": ema_score,
                        "frame_count": 1,
                        "rule_sum": {k: float(st["ema_rules"][k]) for k in RULE_KEYS},
                        "asym_sum": float(asymmetry_gap),
                    }
                else:
                    if new_status == "ALERT":
                        inc["peak_state"] = "ALERT"
                    if ema_score > inc["peak_ema"]:
                        inc["peak_ema"] = ema_score
                    inc["frame_count"] += 1
                    for k in RULE_KEYS:
                        inc["rule_sum"][k] += float(st["ema_rules"][k])
                    inc["asym_sum"] += float(asymmetry_gap)
            elif st["open_incident"] is not None:
                self._close_incident(st, frame_idx, timestamp_sec)

            # Ringkasan kumulatif pasangan
            ps = self._ensure_pair_summary(key)
            ps["observed_frames"] += 1
            if new_status == "WATCH":
                ps["watch_frames"] += 1
            elif new_status == "ALERT":
                ps["alert_frames"] += 1
            if ema_score > ps["peak_ema"]:
                ps["peak_ema"] = round(ema_score, 4)
                ps["peak_frame"] = int(frame_idx)
            for k in RULE_KEYS:
                if st["ema_rules"][k] > ps["peak_rule_ema"][k]:
                    ps["peak_rule_ema"][k] = round(float(st["ema_rules"][k]), 4)

            dominant_rule = max(RULE_KEYS, key=lambda k: st["ema_rules"][k])
            frame_outputs.append({
                "actor_id": actor_id,
                "target_id": target_id,
                "dist_h": float(raw_by_pair[key]["dist_h"]),
                "frame_fused": sp["frame_fused"],
                "ema_score": round(ema_score, 4),
                "ema_rules": {k: round(float(st["ema_rules"][k]), 4) for k in RULE_KEYS},
                "ema_active_rules": int(ema_active_rules),
                "asymmetry_gap": asymmetry_gap,
                "proximity_damped": sp["proximity_damped"],
                "status": new_status,
                "dominant_rule": dominant_rule,
                "watch_streak": int(st["watch_streak"]),
                "alert_streak": int(st["alert_streak"]),
            })

        # 3. Peluruhan halus dan pemangkasan pasangan yang tidak teramati
        stale_keys = []
        for key, st in self.states.items():
            if key in observed_keys:
                continue
            st["miss_streak"] += 1
            st["ema_score"] *= FUSION_MISS_DECAY
            for k in RULE_KEYS:
                st["ema_rules"][k] *= FUSION_MISS_DECAY

            if st["miss_streak"] > self.gap_grace_frames:
                st["watch_streak"] = 0
                st["alert_streak"] = 0
                if st["open_incident"] is not None:
                    self._close_incident(st, st["last_frame"], st["last_sec"])
                    st["status"] = "NORMAL"

            if st["miss_streak"] > self.ttl_frames:
                stale_keys.append(key)

        for key in stale_keys:
            st = self.states.pop(key)
            if st["open_incident"] is not None:
                self._close_incident(st, st["last_frame"], st["last_sec"])

        return frame_outputs

    def finalize(self):
        for st in self.states.values():
            if st["open_incident"] is not None:
                self._close_incident(st, st["last_frame"], st["last_sec"])
        ordered_incidents = sorted(
            self.incidents,
            key=lambda item: (item["start_frame"], -item["peak_ema"]),
        )
        ordered_pairs = sorted(
            self.pair_summaries.values(),
            key=lambda item: item["peak_ema"],
            reverse=True,
        )
        return ordered_incidents, ordered_pairs


class SixVoteAnalyzer:
    """Run all six scores on each frame using one shared subject/tracking pass."""

    def __init__(self, model, fps=30.0, obstacle_segments=None):
        self.model = model
        self.fps = max(float(fps), 1.0)
        self.buffer = SharedKinematicsBuffer(
            fps=self.fps,
            obstacle_segments=OBSTACLE_SEGMENTS if obstacle_segments is None else obstacle_segments,
        )
        self.fusion = TemporalPairFusionTracker(fps=self.fps)
        self.contact_state = {}
        self.defensive_state = {}
        self.frame_idx = 0
        self.max_scores = {key: 0.0 for key in RULE_KEYS}
        self.last_frame = {"scores": [], "statuses": []}

    @staticmethod
    def _extract_subjects(result):
        if (
            result is None
            or result.boxes is None
            or result.boxes.id is None
            or result.keypoints is None
            or result.keypoints.conf is None
        ):
            return []

        track_ids = result.boxes.id.int().cpu().tolist()
        keypoints_xy = result.keypoints.xy.cpu().numpy()
        keypoints_conf = result.keypoints.conf.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        subjects = []

        for idx, track_id in enumerate(track_ids):
            metrics = extract_subject_metrics(keypoints_xy[idx], keypoints_conf[idx], boxes[idx])
            metrics["track_id"] = int(track_id)
            metrics["hips"] = {
                "left": np.asarray(keypoints_xy[idx][KP_LEFT_HIP], dtype=np.float64)
                if keypoints_conf[idx][KP_LEFT_HIP] >= KP_CONF_THRESH
                and np.isfinite(keypoints_xy[idx][KP_LEFT_HIP]).all()
                else None,
                "right": np.asarray(keypoints_xy[idx][KP_RIGHT_HIP], dtype=np.float64)
                if keypoints_conf[idx][KP_RIGHT_HIP] >= KP_CONF_THRESH
                and np.isfinite(keypoints_xy[idx][KP_RIGHT_HIP]).all()
                else None,
            }
            nose_idx = 0
            metrics["nose"] = (
                np.asarray(keypoints_xy[idx][nose_idx], dtype=np.float64)
                if keypoints_conf[idx][nose_idx] >= KP_CONF_THRESH
                and np.isfinite(keypoints_xy[idx][nose_idx]).all()
                else None
            )
            subjects.append(metrics)
        return subjects

    def process_frame(self, frame):
        results = self.model.track(frame, persist=True, verbose=False)
        result = results[0] if results else None
        subjects = self._extract_subjects(result)
        kinematics_map = self.buffer.update(self.frame_idx, subjects)
        pair_records = evaluate_frame_raw_scores(kinematics_map)
        c5_scores = score_rule5_contacts(
            subjects, kinematics_map, self.contact_state, self.frame_idx, self.fps
        )
        c6_scores = score_rule6_defensive_response(
            subjects, kinematics_map, self.defensive_state, self.frame_idx, self.fps
        )

        records_by_pair = {
            (int(record["actor_id"]), int(record["target_id"])): record
            for record in pair_records
        }
        for pair_key in set(c5_scores) | set(c6_scores):
            if pair_key in records_by_pair:
                continue
            actor_id, target_id = pair_key
            actor, target = kinematics_map[actor_id], kinematics_map[target_id]
            pair_height = max(
                0.5 * (actor["height_scale"] + target["height_scale"]), 1e-6
            )
            dist_h = float(
                np.linalg.norm(actor["smoothed_center"] - target["smoothed_center"])
                / pair_height
            )
            records_by_pair[pair_key] = {
                "actor_id": actor_id,
                "target_id": target_id,
                "dist_h": dist_h,
                "c1": 0.0,
                "c2": 0.0,
                "c3": 0.0,
                "c4": 0.0,
                "diag": {},
            }

        for pair_key, record in records_by_pair.items():
            record["c5"] = float(c5_scores.get(pair_key, 0.0))
            record["c6"] = float(c6_scores.get(pair_key, 0.0))
            for key in RULE_KEYS:
                self.max_scores[key] = max(
                    self.max_scores[key], float(record.get(key, 0.0))
                )

        ordered_records = [
            records_by_pair[key] for key in sorted(records_by_pair)
        ]
        timestamp = self.frame_idx / self.fps
        statuses = self.fusion.update(self.frame_idx, timestamp, ordered_records)
        subjects_by_id = {int(subject["track_id"]): subject for subject in subjects}
        self.last_frame = {
            "frame_idx": self.frame_idx,
            "timestamp_sec": round(timestamp, 3),
            "scores": [
                {
                    "actor_id": record["actor_id"],
                    "target_id": record["target_id"],
                    "dist_h": round(float(record.get("dist_h", 0.0)), 4),
                    **{
                        key: round(float(record.get(key, 0.0)), 4)
                        for key in RULE_KEYS
                    },
                }
                for record in ordered_records
            ],
            "statuses": statuses,
            "tracks": [
                {
                    "track_id": int(track_id),
                    "center": kin["smoothed_center"].tolist(),
                    "bbox": subjects_by_id[track_id]["bbox"].tolist(),
                    "trail": [point.tolist() for point in kin["trail"]],
                    "heading": (
                        kin["heading"].tolist()
                        if kin.get("heading") is not None
                        else None
                    ),
                    "speed_h": float(kin.get("speed_h", 0.0)),
                    "arm_vecs_h": {
                        side: vector.tolist() if vector is not None else None
                        for side, vector in kin.get("arm_vecs_h", {}).items()
                    },
                    "shoulder_axis_unit": (
                        kin["shoulder_axis_unit"].tolist()
                        if kin.get("shoulder_axis_unit") is not None
                        else None
                    ),
                }
                for track_id, kin in kinematics_map.items()
            ],
        }
        self.frame_idx += 1
        return self.last_frame

    def finalize(self):
        incidents, pairs = self.fusion.finalize()
        return {
            "total_frames": self.frame_idx,
            "fps": round(self.fps, 3),
            "weights": normalize_rule_weights(FUSION_RULE_WEIGHTS),
            "max_scores": {
                key: round(value, 4) for key, value in self.max_scores.items()
            },
            "incidents": incidents,
            "pair_summaries": pairs,
        }
