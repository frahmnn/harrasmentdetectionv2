import hmac
import json
import os
import secrets
import socket
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from analysis_engine import SixVoteAnalyzer, open_capture, source_fps
from video_renderer import RULE_VIDEO_INFO, SixRuleVideoWriters


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_CAMERA_FRAME_BYTES = 4 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ACCESS_TOKEN = os.getenv("APP_ACCESS_TOKEN", "")

app = FastAPI(title="Analisis Enam Suara", docs_url=None, redoc_url=None)
model = None
model_lock = threading.Lock()
mode_lock = threading.Lock()
sessions = {}
jobs = {}
state_lock = threading.Lock()


@dataclass
class CameraSession:
    session_id: str
    source_type: str
    analyzer: SixVoteAnalyzer
    source_label: str
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    latest: dict = field(default_factory=dict)
    error: str | None = None
    frame_count: int = 0
    started_at: float = field(default_factory=time.time)
    finished: bool = False


class CameraStartRequest(BaseModel):
    source_type: str
    source_value: str | None = None


async def require_access(request: Request):
    if not ACCESS_TOKEN:
        client_host = request.client.host if request.client else ""
        request_host = (request.url.hostname or "").lower()
        local_client = client_host in {"127.0.0.1", "::1", "localhost", "testclient"}
        local_host = request_host in {
            "127.0.0.1",
            "::1",
            "localhost",
            "testserver",
        }
        if not (local_client and local_host):
            raise HTTPException(
                status_code=403,
                detail="Atur APP_ACCESS_TOKEN sebelum mengakses aplikasi dari jaringan.",
            )
        return
    token = request.headers.get("authorization", "")
    if not hmac.compare_digest(token, f"Bearer {ACCESS_TOKEN}"):
        raise HTTPException(status_code=401, detail="Masukkan access token aplikasi yang valid.")


def _get_model():
    global model
    if model is not None:
        return model
    with model_lock:
        if model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Library Ultralytics belum terpasang. Jalankan pip install -r requirements.txt."
                ) from exc
            model = YOLO(os.getenv("YOLO_POSE_MODEL", "yolov8n-pose.pt"))
    return model


def _reset_model_tracker(loaded_model):
    predictor = getattr(loaded_model, "predictor", None)
    trackers = getattr(predictor, "trackers", None) if predictor is not None else None
    if trackers:
        for tracker in trackers:
            tracker.reset()


def _safe_wlan_source(value):
    url = (value or "").strip()
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"rtsp", "rtsps", "http", "https"} or not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="URL kamera WLAN harus memakai rtsp://, rtsps://, http://, atau https://.",
        )
    try:
        default_port = (
            443
            if parsed.scheme.lower() in {"rtsps", "https"}
            else 80
            if parsed.scheme.lower() == "http"
            else 554
        )
        port = parsed.port or default_port
        socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Nama host kamera tidak dapat ditemukan.") from exc
    return url


def _json_frame(frame_result):
    return {
        key: value
        for key, value in frame_result.items()
        if key != "annotated_frame"
    }


def _expire_old_state():
    cutoff = time.time() - 3600
    with state_lock:
        for key, job in list(jobs.items()):
            if job.get("updated_at", time.time()) < cutoff and job["status"] in {
                "done",
                "error",
            }:
                output_dir = job.get("output_dir")
                if output_dir:
                    shutil.rmtree(output_dir, ignore_errors=True)
                del jobs[key]
        for key, session in list(sessions.items()):
            if session.finished and session.started_at < cutoff:
                del sessions[key]


@app.get("/")
async def home():
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "access_token_required": bool(ACCESS_TOKEN),
    }


def _run_video_job(job_id, path):
    capture = None
    video_writers = None
    output_dir = None
    completed = False
    try:
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise RuntimeError("File video tidak dapat dibuka atau codec tidak didukung.")
        fps = source_fps(capture)
        frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        loaded_model = _get_model()
        _reset_model_tracker(loaded_model)
        analyzer = SixVoteAnalyzer(loaded_model, fps=fps)
        output_dir = tempfile.mkdtemp(prefix="six-vote-videos-")
        frame_result = {}
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            with model_lock:
                frame_result = analyzer.process_frame(frame)
            if video_writers is None:
                video_writers = SixRuleVideoWriters(
                    output_dir,
                    jobs[job_id]["filename"],
                    fps,
                    frame,
                )
            video_writers.write(frame, frame_result)
            frame_result = {
                key: value
                for key, value in frame_result.items()
                if key != "tracks"
            }
            if analyzer.frame_idx % 5 == 0:
                with state_lock:
                    jobs[job_id].update(
                        {
                            "status": "processing",
                            "progress": (
                                min(0.99, analyzer.frame_idx / frame_total)
                                if frame_total > 0
                                else None
                            ),
                            "processed_frames": analyzer.frame_idx,
                            "latest": frame_result,
                            "updated_at": time.time(),
                        }
                    )
        if analyzer.frame_idx == 0:
            raise RuntimeError("Video tidak memiliki frame yang dapat dibaca.")
        video_writers.close()
        videos = [
            {
                "rule_key": key,
                "label": RULE_VIDEO_INFO[key][0],
                "filename": path.name,
                "url": f"/api/video/{job_id}/download/{key}",
                "size_bytes": path.stat().st_size,
            }
            for key, path in video_writers.paths.items()
        ]
        report = analyzer.finalize()
        report["videos"] = videos
        with state_lock:
            jobs[job_id].update(
                {
                    "status": "done",
                    "progress": 1.0,
                    "processed_frames": analyzer.frame_idx,
                    "latest": frame_result,
                    "report": report,
                    "videos": videos,
                    "video_paths": {
                        key: str(value)
                        for key, value in video_writers.paths.items()
                    },
                    "output_dir": output_dir,
                    "updated_at": time.time(),
                }
            )
        completed = True
    except Exception as exc:
        with state_lock:
            if job_id in jobs:
                jobs[job_id].update(
                    {"status": "error", "error": str(exc), "updated_at": time.time()}
                )
    finally:
        if video_writers is not None:
            video_writers.close()
        if output_dir and not completed:
            shutil.rmtree(output_dir, ignore_errors=True)
        if capture is not None:
            capture.release()
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        mode_lock.release()


@app.post("/api/video", dependencies=[Depends(require_access)])
async def submit_video(background_tasks: BackgroundTasks, video: UploadFile):
    _expire_old_state()
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Format video harus MP4, MOV, AVI, MKV, atau WebM.")
    if not mode_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Selesaikan analisis aktif sebelum memulai yang lain.")

    temp_path = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            while chunk := await video.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Ukuran video maksimum 500 MB.")
                temp_file.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="File video kosong.")
        job_id = secrets.token_urlsafe(16)
        with state_lock:
            jobs[job_id] = {
                "status": "queued",
                "progress": 0.0,
                "processed_frames": 0,
                "filename": Path(video.filename or "video").name,
                "updated_at": time.time(),
            }
        background_tasks.add_task(_run_video_job, job_id, temp_path)
        temp_path = None
        return {"job_id": job_id, "status": "queued"}
    finally:
        await video.close()
        if temp_path:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
            mode_lock.release()


@app.get("/api/video/{job_id}", dependencies=[Depends(require_access)])
async def video_job_status(job_id: str):
    _expire_old_state()
    with state_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job tidak ditemukan atau sudah kedaluwarsa.")
        public_keys = (
            "status",
            "progress",
            "processed_frames",
            "filename",
            "latest",
            "report",
            "videos",
            "error",
        )
        return {key: job[key] for key in public_keys if key in job}


@app.get(
    "/api/video/{job_id}/download/{rule_key}",
    dependencies=[Depends(require_access)],
)
async def download_rule_video(job_id: str, rule_key: str):
    _expire_old_state()
    if rule_key not in RULE_VIDEO_INFO:
        raise HTTPException(status_code=404, detail="Video kanal tidak ditemukan.")
    with state_lock:
        job = jobs.get(job_id)
        path = job.get("video_paths", {}).get(rule_key) if job else None
        filename = Path(path).name if path else None
    if not path or not Path(path).is_file():
        raise HTTPException(status_code=404, detail="Video hasil tidak tersedia atau sudah kedaluwarsa.")
    return FileResponse(path, media_type="video/mp4", filename=filename)


def _run_wlan_camera(session):
    capture = None
    last_frame_at = time.monotonic()
    try:
        capture = open_capture("wlan", session.source_label)
        session.analyzer.fps = source_fps(capture)
        session.analyzer.buffer = session.analyzer.buffer.__class__(
            fps=session.analyzer.fps
        )
        session.analyzer.fusion = session.analyzer.fusion.__class__(
            fps=session.analyzer.fps
        )
        while not session.stop_event.is_set():
            ok, frame = capture.read()
            if not ok:
                if time.monotonic() - last_frame_at > 15:
                    session.error = "Kamera WLAN tidak mengirimkan frame selama 15 detik."
                    break
                time.sleep(0.05)
                continue
            with model_lock:
                frame_result = session.analyzer.process_frame(frame)
            session.latest = _json_frame(frame_result)
            session.frame_count = session.analyzer.frame_idx
            last_frame_at = time.monotonic()
    except Exception as exc:
        session.error = "Kamera WLAN tidak dapat dibuka atau prosesnya terputus."
    finally:
        if capture is not None:
            capture.release()
        session.finished = True
        session.stop_event.set()
        mode_lock.release()


@app.post("/api/camera", dependencies=[Depends(require_access)])
async def start_camera(body: CameraStartRequest):
    _expire_old_state()
    if body.source_type not in {"browser", "wlan"}:
        raise HTTPException(status_code=400, detail="Pilih webcam browser atau kamera WLAN.")
    source_label = "Webcam browser"
    if body.source_type == "wlan":
        source_label = _safe_wlan_source(body.source_value)
    if not mode_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Selesaikan analisis aktif sebelum memulai yang lain.")
    try:
        loaded_model = _get_model()
        _reset_model_tracker(loaded_model)
        analyzer = SixVoteAnalyzer(loaded_model, fps=5.0)
        session_id = secrets.token_urlsafe(18)
        camera_session = CameraSession(
            session_id=session_id,
            source_type=body.source_type,
            analyzer=analyzer,
            source_label=source_label,
        )
        sessions[session_id] = camera_session
        if body.source_type == "wlan":
            camera_session.thread = threading.Thread(
                target=_run_wlan_camera,
                args=(camera_session,),
                name=f"wlan-camera-{session_id[:8]}",
                daemon=True,
            )
            camera_session.thread.start()
        return {"session_id": session_id, "source_type": body.source_type}
    except Exception:
        mode_lock.release()
        raise


@app.post("/api/camera/{session_id}/frame", dependencies=[Depends(require_access)])
async def submit_camera_frame(session_id: str, request: Request):
    session = sessions.get(session_id)
    if session is None or session.source_type != "browser" or session.finished:
        raise HTTPException(status_code=404, detail="Sesi webcam tidak aktif.")
    body = await request.body()
    if not body or len(body) > MAX_CAMERA_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="Frame kamera kosong atau melebihi 4 MB.")
    frame_array = np.frombuffer(body, dtype=np.uint8)
    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=415, detail="Frame harus berupa JPEG atau PNG yang valid.")
    try:
        with model_lock:
            result = session.analyzer.process_frame(frame)
        session.latest = _json_frame(result)
        session.frame_count = session.analyzer.frame_idx
        return session.latest
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analisis frame gagal: {exc}") from exc


@app.get("/api/camera/{session_id}", dependencies=[Depends(require_access)])
async def camera_status(session_id: str):
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Sesi kamera tidak ditemukan.")
    return {
        "source_type": session.source_type,
        "frame_count": session.frame_count,
        "latest": session.latest,
        "finished": session.finished,
        "error": session.error,
    }


@app.delete("/api/camera/{session_id}", dependencies=[Depends(require_access)])
async def stop_camera(session_id: str):
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Sesi kamera tidak ditemukan.")
    session.stop_event.set()
    if session.thread is not None:
        await run_in_threadpool(session.thread.join, 3.0)
    session.finished = True
    if session.source_type == "browser" and mode_lock.locked():
        with model_lock:
            mode_lock.release()
    summary = session.analyzer.finalize() if session.frame_count else {}
    return {
        "summary": summary,
        "last_frame": session.latest,
        "error": session.error,
    }
