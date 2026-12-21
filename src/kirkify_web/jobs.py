"""Ephemeral session media store, single-GPU Job Queue, and TTL garbage collector."""

from __future__ import annotations

import base64
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import cv2
import numpy as np

from .config import AppConfig
from .engine import DetectedFaceInfo, KirkifyEngine
from .faces_store import SourceFaceStore
from .hardware import HardwareManager
from .schemas import CreateJobRequest, PreviewSwapRequest
from .video import VideoMetadata, extract_video_frame, probe_video, process_video_streaming

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".m4v"}

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


@dataclass
class EphemeralMedia:
    id: str
    filename: str
    kind: Literal["image", "video"]
    path: Path
    size_bytes: int
    width: int
    height: int
    created_at: float
    video_meta: VideoMetadata | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "created_at": self.created_at,
            "url": f"/api/v1/media/{self.id}",
            "video": self.video_meta.to_dict() if self.video_meta else None,
        }


@dataclass
class PreviewSnapshot:
    preview_id: str
    media_id: str
    timestamp: float
    created_at: float
    faces: list[DetectedFaceInfo]


@dataclass
class JobRecord:
    id: str
    media_id: str
    media_filename: str
    kind: Literal["image", "video"]
    request: CreateJobRequest
    status: JobStatus = "queued"
    stage: str = "queued"
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    source_label: str = ""
    output_path: Path | None = None
    output_filename: str | None = None
    output_mime: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    preview_frame: str | None = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self, include_preview: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "media_id": self.media_id,
            "media_filename": self.media_filename,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 1),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "source_label": self.source_label,
            "output_filename": self.output_filename,
            "output_mime": self.output_mime,
            "download_url": (
                f"/api/v1/jobs/{self.id}/download"
                if self.status == "completed" and self.output_path
                else None
            ),
            "stats": self.stats,
            "error": self.error,
        }
        if include_preview and self.preview_frame:
            d["preview_frame"] = self.preview_frame
        return d


class JobManager:
    """Manages ephemeral media uploads, preview caches, and single-GPU job queue."""

    def __init__(
        self,
        config: AppConfig,
        hardware: HardwareManager,
        engine: KirkifyEngine,
        faces_store: SourceFaceStore,
    ) -> None:
        self.config = config
        self.hardware = hardware
        self.engine = engine
        self.faces_store = faces_store

        self._lock = threading.RLock()
        self._media: dict[str, EphemeralMedia] = {}
        self._previews: dict[str, PreviewSnapshot] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._gc_thread: threading.Thread | None = None

    def start(self) -> None:
        # Always start with a clean ephemeral temp dir
        self.config.clear_temp_dir()
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="kirkify-job-worker"
        )
        self._worker_thread.start()
        self._gc_thread = threading.Thread(
            target=self._gc_loop, daemon=True, name="kirkify-temp-gc"
        )
        self._gc_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            for job in self._jobs.values():
                if job.status in ("queued", "running"):
                    job.cancel_event.set()
        self._queue.put("")  # wake worker
        self.config.clear_temp_dir()

    def add_listener(self, cb: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners.append(cb)

    def _emit(self, job: JobRecord, include_preview: bool = True) -> None:
        payload = job.to_dict(include_preview=include_preview)
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(payload)
            except Exception:
                pass

    # --- Ephemeral Media Management ---

    def save_uploaded_media(self, filename: str, content: bytes) -> EphemeralMedia:
        ext = Path(filename).suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            kind: Literal["image", "video"] = "image"
        elif ext in VIDEO_EXTENSIONS:
            kind = "video"
        else:
            raise ValueError(
                f"Nepodporovaný formát souboru ({ext}). Podporované: obrázky (JPG/PNG/WebP) a videa (MP4/MOV/MKV/WebM/AVI)."
            )

        media_id = uuid.uuid4().hex[:12]
        uploads_dir = self.config.temp_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = uploads_dir / f"{media_id}{ext}"
        dest.write_bytes(content)

        video_meta: VideoMetadata | None = None
        if kind == "image":
            img = cv2.imread(str(dest))
            if img is None:
                dest.unlink(missing_ok=True)
                raise ValueError("Nahraný obrázek se nepodařilo dekódovat.")
            h, w = img.shape[:2]
        else:
            try:
                video_meta = probe_video(dest, self.hardware)
                w, h = video_meta.width, video_meta.height
            except Exception as exc:
                dest.unlink(missing_ok=True)
                raise ValueError(f"Neplatné video: {exc}") from exc

        media = EphemeralMedia(
            id=media_id,
            filename=Path(filename).name,
            kind=kind,
            path=dest,
            size_bytes=len(content),
            width=w,
            height=h,
            created_at=time.time(),
            video_meta=video_meta,
        )
        with self._lock:
            self._media[media_id] = media
        return media

    def get_media(self, media_id: str) -> EphemeralMedia:
        with self._lock:
            media = self._media.get(media_id)
            if not media or not media.path.exists():
                raise FileNotFoundError(f"Médium '{media_id}' nebylo nalezeno (možná vypršelo).")
            return media

    def delete_media(self, media_id: str) -> None:
        with self._lock:
            media = self._media.pop(media_id, None)
            if media:
                media.path.unlink(missing_ok=True)
            stale_previews = [pid for pid, p in self._previews.items() if p.media_id == media_id]
            for pid in stale_previews:
                self._previews.pop(pid, None)

    def _load_media_frame(self, media: EphemeralMedia, timestamp: float = 0.0) -> np.ndarray:
        if media.kind == "image":
            img = cv2.imread(str(media.path))
            if img is None:
                raise RuntimeError("Nepodařilo se načíst obrázek.")
            return img
        return extract_video_frame(media.path, timestamp, self.hardware)

    def detect_media_faces(
        self,
        media_id: str,
        timestamp: float = 0.0,
        det_size: int | None = None,
        det_thresh: float | None = None,
        ai_provider: str | None = None,
    ) -> dict[str, Any]:
        media = self.get_media(media_id)
        frame = self._load_media_frame(media, timestamp)
        h, w = frame.shape[:2]

        infos = self.engine.detect_faces_info(
            frame,
            det_size=det_size,
            det_thresh=det_thresh,
            ai_provider=ai_provider,  # type: ignore[arg-type]
        )

        preview_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._previews[preview_id] = PreviewSnapshot(
                preview_id=preview_id,
                media_id=media_id,
                timestamp=timestamp,
                created_at=time.time(),
                faces=infos,
            )

        frame_b64: str | None = None
        if media.kind == "video":
            # Resize preview frame slightly if 4K so canvas loads instantaneously
            preview_img = frame
            if w > 1280:
                scale = 1280.0 / w
                preview_img = cv2.resize(
                    frame, (1280, max(1, int(h * scale))), interpolation=cv2.INTER_AREA
                )
            ok, buf = cv2.imencode(".jpg", preview_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                frame_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"

        return {
            "preview_id": preview_id,
            "media_id": media_id,
            "kind": media.kind,
            "timestamp": round(timestamp, 3),
            "width": w,
            "height": h,
            "frame_image": frame_b64,
            "faces": [info.to_public_dict() for info in infos],
            "engine": self.engine.get_runtime_status(),
        }

    def preview_swap_frame(self, media_id: str, req: PreviewSwapRequest) -> dict[str, Any]:
        t0 = time.monotonic()
        media = self.get_media(media_id)
        frame = self._load_media_frame(media, req.timestamp)
        settings = self.config.get_settings()

        source_face, source_label = self.faces_store.resolve_source_face(
            req.source_mode,
            [s.model_dump() for s in req.source_selections],
        )

        selected_indices = None if req.swap_all_faces else list(req.selected_face_indices)
        swapped, count = self.engine.swap_frame(
            frame,
            source_face,
            det_size=req.det_size or settings.det_size,
            det_thresh=req.det_thresh if req.det_thresh is not None else settings.det_thresh,
            ai_provider=req.ai_provider or settings.ai_provider,
            enhancer_mode=req.enhancer if req.enhancer is not None else settings.enhancer,
            enhancer_blend=(
                req.enhancer_blend if req.enhancer_blend is not None else settings.enhancer_blend
            ),
            mask_feather=(
                req.mask_feather if req.mask_feather is not None else settings.mask_feather
            ),
            color_match=(
                req.color_match if req.color_match is not None else settings.color_match
            ),
            selected_face_indices=selected_indices,
        )

        # Encode compact before/after JPEGs for instant UI comparison
        def _to_data_url(img: np.ndarray) -> str:
            h, w = img.shape[:2]
            if w > 1280:
                scale = 1280.0 / w
                img = cv2.resize(img, (1280, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            return f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}" if ok else ""

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "media_id": media_id,
            "timestamp": round(req.timestamp, 3),
            "source_label": source_label,
            "swapped_count": count,
            "elapsed_ms": elapsed_ms,
            "before_image": _to_data_url(frame),
            "after_image": _to_data_url(swapped),
            "engine": self.engine.get_runtime_status(),
        }

    # --- Job Queue Management ---

    def create_job(self, req: CreateJobRequest) -> JobRecord:
        media = self.get_media(req.media_id)
        if not self.engine.models.required_models_ready():
            raise RuntimeError(
                "Povinné AI modely (buffalo_l, inswapper_128) nejsou stažené. Otevři sekci Modely a stáhni je."
            )

        job_id = uuid.uuid4().hex[:12]
        job = JobRecord(
            id=job_id,
            media_id=media.id,
            media_filename=media.filename,
            kind=media.kind,
            request=req,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._queue.put(job_id)
        self._emit(job)
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict(include_preview=(j.status == "running")) for j in jobs]

    def get_job(self, job_id: str) -> JobRecord:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise FileNotFoundError(f"Úloha '{job_id}' nebyla nalezena.")
            return job

    def queue_summary(self) -> dict[str, int]:
        with self._lock:
            queued = sum(1 for j in self._jobs.values() if j.status == "queued")
            running = sum(1 for j in self._jobs.values() if j.status == "running")
            completed = sum(1 for j in self._jobs.values() if j.status == "completed")
            return {"queued": queued, "running": running, "completed": completed}

    def cancel_job(self, job_id: str) -> JobRecord:
        job = self.get_job(job_id)
        job.cancel_event.set()
        if job.status == "queued":
            job.status = "cancelled"
            job.stage = "cancelled"
            job.finished_at = time.time()
            self._emit(job, include_preview=False)
        return job

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job:
            job.cancel_event.set()
            if job.output_path:
                job.output_path.unlink(missing_ok=True)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not job_id:
                continue

            with self._lock:
                job = self._jobs.get(job_id)
            if not job or job.status == "cancelled" or job.cancel_event.is_set():
                continue

            self._execute_job(job)

    def _execute_job(self, job: JobRecord) -> None:
        job.status = "running"
        job.stage = "initializing"
        job.started_at = time.time()
        job.progress = 2.0
        self._emit(job, include_preview=False)

        try:
            media = self.get_media(job.media_id)
            req = job.request
            settings = self.config.get_settings()

            ai_provider = req.ai_provider or settings.ai_provider
            ffmpeg_accel = req.ffmpeg_accel or settings.ffmpeg_accel
            ffmpeg_hw_decode = (
                req.ffmpeg_hw_decode
                if req.ffmpeg_hw_decode is not None
                else settings.ffmpeg_hw_decode
            )
            det_size = req.det_size or settings.det_size
            det_thresh = req.det_thresh if req.det_thresh is not None else settings.det_thresh
            enhancer = req.enhancer if req.enhancer is not None else settings.enhancer
            enhancer_blend = (
                req.enhancer_blend if req.enhancer_blend is not None else settings.enhancer_blend
            )
            mask_feather = (
                req.mask_feather if req.mask_feather is not None else settings.mask_feather
            )
            color_match = (
                req.color_match if req.color_match is not None else settings.color_match
            )
            workers = req.workers or settings.workers
            video_codec = req.video_codec or settings.video_codec
            video_crf = req.video_crf if req.video_crf is not None else settings.video_crf

            # Ensure engine is loaded with chosen provider/detector params
            self.engine.ensure_core_loaded(
                ai_provider=ai_provider,
                det_size=det_size,
                det_thresh=det_thresh,
            )
            source_face, source_label = self.faces_store.resolve_source_face(
                req.source_mode,
                [s.model_dump() for s in req.source_selections],
            )
            job.source_label = source_label
            job.stage = "processing"
            job.progress = 5.0
            self._emit(job, include_preview=False)

            outputs_dir = self.config.temp_dir / "outputs"
            outputs_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(media.filename).stem

            if media.kind == "image":
                img = cv2.imread(str(media.path))
                if img is None:
                    raise RuntimeError("Nelze načíst zdrojový obrázek úlohy.")
                selected_indices = (
                    None if req.swap_all_faces else list(req.selected_face_indices)
                )
                t0 = time.monotonic()
                swapped, count = self.engine.swap_frame(
                    img,
                    source_face,
                    det_size=det_size,
                    det_thresh=det_thresh,
                    ai_provider=ai_provider,
                    enhancer_mode=enhancer,
                    enhancer_blend=enhancer_blend,
                    mask_feather=mask_feather,
                    color_match=color_match,
                    selected_face_indices=selected_indices,
                )
                fmt = req.image_format
                ext = ".jpg" if fmt == "jpg" else f".{fmt}"
                mime = {
                    "png": "image/png",
                    "jpg": "image/jpeg",
                    "webp": "image/webp",
                }[fmt]
                out_path = outputs_dir / f"{job.id}_{stem}_kirkified{ext}"
                params = (
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                    if fmt == "jpg"
                    else [int(cv2.IMWRITE_WEBP_QUALITY), 92]
                    if fmt == "webp"
                    else []
                )
                cv2.imwrite(str(out_path), swapped, params)

                job.output_path = out_path
                job.output_filename = f"{stem}_kirkified{ext}"
                job.output_mime = mime
                job.stats = {
                    "faces_swapped": count,
                    "elapsed_seconds": round(time.monotonic() - t0, 2),
                    "ai_mode": self.engine.get_runtime_status()["active_ai_mode"],
                    "enhancer": enhancer,
                }
            else:
                # Resolve identity embeddings for selective person tracking in video
                target_embeddings: list[np.ndarray] | None = None
                if not req.swap_all_faces and req.selected_face_indices:
                    target_embeddings = self._resolve_video_target_embeddings(
                        req.preview_id, req.selected_face_indices
                    )

                out_ext = f".{req.output_format}"
                mime = {
                    "mp4": "video/mp4",
                    "gif": "image/gif",
                    "webp": "image/webp",
                }[req.output_format]
                out_path = outputs_dir / f"{job.id}_{stem}_kirkified{out_ext}"

                # Pre-load sessions once before streaming frames (avoids per-frame locks/settings lookup)
                fa, swapper = self.engine.ensure_core_loaded(
                    ai_provider=ai_provider,
                    det_size=det_size,
                    det_thresh=det_thresh,
                )
                enh_session = (
                    self.engine.ensure_enhancer_loaded(enhancer, ai_provider=ai_provider)
                    if enhancer != "none"
                    else None
                )
                preloaded = (fa, swapper, enh_session)

                def _proc_frame(frame_bgr: np.ndarray) -> tuple[np.ndarray, int]:
                    return self.engine.swap_frame(
                        frame_bgr,
                        source_face,
                        det_size=det_size,
                        det_thresh=det_thresh,
                        ai_provider=ai_provider,
                        enhancer_mode=enhancer,
                        enhancer_blend=enhancer_blend,
                        mask_feather=mask_feather,
                        color_match=color_match,
                        target_embeddings=target_embeddings,
                        similarity_thresh=req.similarity_thresh,
                        mutate_in_place=True,
                        allow_det_fallback=(det_size > 640),
                        _preloaded=preloaded,
                    )

                def _on_prog(p: dict[str, Any]) -> None:
                    job.stage = p.get("stage", "processing")
                    job.progress = float(p.get("progress", job.progress))
                    preview = p.pop("preview_frame", None)
                    if preview:
                        job.preview_frame = preview
                    job.stats = {
                        **p,
                        "ai_mode": self.engine.get_runtime_status()["active_ai_mode"],
                        "enhancer": enhancer,
                    }
                    self._emit(job, include_preview=bool(preview))

                stats = process_video_streaming(
                    input_path=media.path,
                    output_path=out_path,
                    hardware=self.hardware,
                    frame_processor=_proc_frame,
                    frame_step=req.frame_step,
                    workers=workers,
                    ffmpeg_accel=ffmpeg_accel,
                    ffmpeg_hw_decode=ffmpeg_hw_decode,
                    vaapi_device=settings.vaapi_device,
                    output_format=req.output_format,
                    video_codec=video_codec,
                    video_crf=video_crf,
                    cancel_event=job.cancel_event,
                    on_progress=_on_prog,
                )
                job.output_path = out_path
                job.output_filename = f"{stem}_kirkified{out_ext}"
                job.output_mime = mime
                job.stats = {
                    **stats,
                    "ai_mode": self.engine.get_runtime_status()["active_ai_mode"],
                    "enhancer": enhancer,
                }

            job.status = "completed"
            job.stage = "completed"
            job.progress = 100.0
            job.finished_at = time.time()
            job.preview_frame = None
            self._emit(job, include_preview=False)

        except InterruptedError as exc:
            job.status = "cancelled"
            job.stage = "cancelled"
            job.error = str(exc)
            job.finished_at = time.time()
            job.preview_frame = None
            self._emit(job, include_preview=False)
        except Exception as exc:
            job.status = "failed"
            job.stage = "failed"
            job.error = str(exc)
            job.finished_at = time.time()
            job.preview_frame = None
            self._emit(job, include_preview=False)

    def _resolve_video_target_embeddings(
        self, preview_id: str | None, selected_indices: list[int]
    ) -> list[np.ndarray] | None:
        if not preview_id:
            return None
        with self._lock:
            snap = self._previews.get(preview_id)
        if not snap:
            return None
        allowed = set(selected_indices)
        embs = [
            f.embedding
            for f in snap.faces
            if f.index in allowed and f.embedding is not None
        ]
        return embs or None

    def _gc_loop(self) -> None:
        """Periodically remove expired ephemeral uploads, previews, and finished job outputs."""
        while not self._stop_event.wait(60.0):
            ttl = max(300, self.config.temp_ttl_seconds)
            now = time.time()
            with self._lock:
                active_media_ids = {
                    j.media_id
                    for j in self._jobs.values()
                    if j.status in ("queued", "running")
                }
                for mid, m in list(self._media.items()):
                    if mid in active_media_ids:
                        continue
                    if now - m.created_at > ttl:
                        self._media.pop(mid, None)
                        m.path.unlink(missing_ok=True)

                for pid, snap in list(self._previews.items()):
                    if now - snap.created_at > ttl:
                        self._previews.pop(pid, None)

                for jid, job in list(self._jobs.items()):
                    if job.status in ("completed", "failed", "cancelled"):
                        ref_time = job.finished_at or job.created_at
                        if now - ref_time > ttl:
                            self._jobs.pop(jid, None)
                            if job.output_path:
                                job.output_path.unlink(missing_ok=True)
