from collections import deque
from pathlib import Path
import re

import cv2
import numpy as np


RULE_VIDEO_INFO = {
    "c1": ("Intrusi Zona Intim", (30, 30, 230)),
    "c2": ("Deviasi Lintasan / Membuntuti", (220, 180, 30)),
    "c3": ("Asimetri Agensi", (220, 40, 220)),
    "c4": ("Blokade / Pempojokan", (0, 150, 255)),
    "c5": ("Kontak Fisik", (255, 80, 180)),
    "c6": ("Respons Defensif / Menghindar", (0, 210, 255)),
}
RULE_KEYS = tuple(RULE_VIDEO_INFO)


def _safe_stem(value):
    stem = Path(value).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return stem[:80] or "video"


def create_rule_video_writers(output_dir, source_name, fps, frame_size):
    """Create six distinct mp4v writers; clean partial outputs on failure."""
    width, height = map(int, frame_size)
    width -= width % 2
    height -= height % 2
    if width < 2 or height < 2:
        raise ValueError("Video frame dimensions are too small to encode.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(source_name)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writers = {}
    paths = {}
    try:
        for key in RULE_KEYS:
            path = output_dir / f"{stem}_{key}_final.mp4"
            writer = cv2.VideoWriter(
                str(path), fourcc, max(float(fps), 1.0), (width, height)
            )
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(
                    f"OpenCV tidak dapat membuat video hasil {key.upper()}."
                )
            writers[key] = writer
            paths[key] = path
    except Exception:
        for writer in writers.values():
            writer.release()
        for path in paths.values():
            path.unlink(missing_ok=True)
        raise
    return writers, paths, (width, height)


def _draw_label(frame, text, origin, color):
    x, y = map(int, origin)
    y = max(18, min(frame.shape[0] - 4, y))
    cv2.putText(
        frame,
        text,
        (max(2, x), y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (12, 12, 12),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (max(2, x), y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        1,
        cv2.LINE_AA,
    )


def _draw_c5_sparkline(frame, values, alert_threshold=0.5):
    """Mini c5 timeline adapted from the original contact-analysis notebook."""
    h_img, w_img = frame.shape[:2]
    box_w = min(220, max(90, w_img - 24))
    box_h = min(56, max(32, h_img // 6))
    x0, y0 = 12, max(12, h_img - box_h - 12)
    x1, y1 = x0 + box_w, y0 + box_h
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0.0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (120, 120, 120), 1)
    threshold_y = int(round(y1 - 4 - alert_threshold * (box_h - 8)))
    cv2.line(frame, (x0 + 2, threshold_y), (x1 - 2, threshold_y), (0, 140, 255), 1)
    if len(values) >= 2:
        span_x, span_y = max(box_w - 8, 1), max(box_h - 8, 1)
        start = max(0, 90 - len(values))
        pts = [
            (
                int(round(x0 + 4 + ((start + i) / 89) * span_x)),
                int(round(y1 - 4 - float(np.clip(value, 0.0, 1.0)) * span_y)),
            )
            for i, value in enumerate(values)
        ]
        line_color = (0, 0, 255) if values[-1] >= alert_threshold else (80, 240, 120)
        cv2.polylines(
            frame, [np.asarray(pts, dtype=np.int32)], False, line_color, 2
        )


def render_rule_video_frame(frame, frame_result, rule_key, score_history=None):
    if rule_key not in RULE_VIDEO_INFO:
        raise ValueError(f"Unknown score channel: {rule_key}")
    title, color = RULE_VIDEO_INFO[rule_key]
    canvas = frame.copy()
    if canvas.shape[1] % 2 or canvas.shape[0] % 2:
        canvas = canvas[: canvas.shape[0] - canvas.shape[0] % 2,
                        : canvas.shape[1] - canvas.shape[1] % 2]

    scores = frame_result.get("scores", [])
    tracks = {int(track["track_id"]): track for track in frame_result.get("tracks", [])}
    pair_status = {
        (int(item["actor_id"]), int(item["target_id"])): item
        for item in frame_result.get("statuses", [])
    }

    for track_id, track in tracks.items():
        x1, y1, x2, y2 = (int(round(v)) for v in track["bbox"])
        center = tuple(int(round(v)) for v in track["center"])
        height = max(y2 - y1, 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (225, 225, 225), 1)
        cv2.circle(canvas, center, 4, color, -1)
        _draw_label(canvas, f"ID:{track_id}", (x1, y1 - 7), color)

        if rule_key == "c1":
            cv2.circle(canvas, center, max(4, int(0.28 * height)), (100, 100, 255), 1)
        elif rule_key == "c2":
            trail = np.asarray(track.get("trail", []), dtype=np.int32)
            if len(trail) >= 2:
                cv2.polylines(canvas, [trail.reshape((-1, 1, 2))], False, color, 2)
            heading = track.get("heading")
            if heading:
                tip = (
                    int(center[0] + float(heading[0]) * 0.3 * height),
                    int(center[1] + float(heading[1]) * 0.3 * height),
                )
                cv2.arrowedLine(canvas, center, tip, color, 2, tipLength=0.25)
        elif rule_key == "c3":
            for vector in track.get("arm_vecs_h", {}).values():
                if vector is not None:
                    endpoint = (
                        int(center[0] + float(vector[0]) * height),
                        int(center[1] + float(vector[1]) * height),
                    )
                    cv2.arrowedLine(canvas, center, endpoint, color, 2, tipLength=0.3)
        elif rule_key == "c4":
            axis = track.get("shoulder_axis_unit")
            if axis:
                half_span = max(3, int(0.12 * height))
                dx, dy = int(axis[0] * half_span), int(axis[1] * half_span)
                cv2.line(
                    canvas,
                    (center[0] - dx, center[1] - dy),
                    (center[0] + dx, center[1] + dy),
                    color,
                    3,
                )

    selected_scores = sorted(
        (item for item in scores if float(item.get(rule_key, 0.0)) > 0),
        key=lambda item: float(item.get(rule_key, 0.0)),
        reverse=True,
    )[:8]
    for item in selected_scores:
        actor_id, target_id = int(item["actor_id"]), int(item["target_id"])
        actor, target = tracks.get(actor_id), tracks.get(target_id)
        if actor is None or target is None:
            continue
        start = tuple(int(round(v)) for v in actor["center"])
        end = tuple(int(round(v)) for v in target["center"])
        value = float(item.get(rule_key, 0.0))
        status = pair_status.get((actor_id, target_id), {}).get("status", "")
        thickness = 3 if status == "ALERT" else 2
        cv2.line(canvas, start, end, color, thickness)
        label = f"{rule_key.upper()} {value:.2f}"
        if rule_key == "c1" and "dist_h" in item:
            label += f" d={float(item['dist_h']):.2f}H"
        _draw_label(
            canvas,
            label,
            ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2 - 5),
            color,
        )

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], 42), (16, 20, 25), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
    headline = (
        f"FINAL {rule_key.upper()} | {title} | "
        f"Frame {frame_result.get('frame_idx', 0)} "
        f"({frame_result.get('timestamp_sec', 0.0):.2f}s)"
    )
    cv2.putText(
        canvas,
        headline,
        (12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        2,
        cv2.LINE_AA,
    )
    if rule_key == "c5" and score_history is not None:
        _draw_c5_sparkline(canvas, score_history)
    return canvas


class SixRuleVideoWriters:
    def __init__(self, output_dir, source_name, fps, first_frame):
        size = (first_frame.shape[1], first_frame.shape[0])
        self.writers, self.paths, self.frame_size = create_rule_video_writers(
            output_dir, source_name, fps, size
        )
        self.c5_history = deque(maxlen=90)
        self.closed = False

    def write(self, frame, frame_result):
        if self.closed:
            raise RuntimeError("Video writers are already closed.")
        width = frame.shape[1] - frame.shape[1] % 2
        height = frame.shape[0] - frame.shape[0] % 2
        if (width, height) != self.frame_size:
            raise ValueError("Frame dimensions changed during video processing.")
        frame = frame[:height, :width]
        c5_scores = [float(item.get("c5", 0.0)) for item in frame_result.get("scores", [])]
        self.c5_history.append(max(c5_scores, default=0.0))
        for key, writer in self.writers.items():
            annotated = render_rule_video_frame(
                frame, frame_result, key, self.c5_history
            )
            writer.write(annotated)

    def close(self):
        if self.closed:
            return
        for writer in self.writers.values():
            writer.release()
        self.closed = True
