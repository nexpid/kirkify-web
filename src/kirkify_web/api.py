"""FastAPI application with REST /api/v1, WebSocket live updates, optional API key, and static UI."""

from __future__ import annotations

import asyncio
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import AppConfig
from .engine import KirkifyEngine
from .faces_store import SourceFaceStore
from .hardware import HardwareManager
from .jobs import JobManager
from .models import ModelManager
from .schemas import (
    CreateJobRequest,
    MediaDetectRequest,
    PreviewSwapRequest,
    SettingsPatch,
)


class EventBroadcaster:
    """Thread-safe bridge pushing background thread updates to async WebSocket clients."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[WebSocket] = set()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    def broadcast_from_thread(self, event_type: str, data: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self.broadcast(event_type, data), loop)

    async def broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        if not self._clients:
            return
        msg = {"type": event_type, "data": data}
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)


class AppContainer:
    """Holds all singleton services for dependency injection and testing."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.hardware = HardwareManager(vaapi_device=self.config.get_settings().vaapi_device)
        self.models = ModelManager(self.config)
        self.engine = KirkifyEngine(self.config, self.hardware, self.models)
        self.faces = SourceFaceStore(self.config, self.engine)
        self.jobs = JobManager(self.config, self.hardware, self.engine, self.faces)
        self.broadcaster = EventBroadcaster()

        self.models.add_listener(
            lambda data: self.broadcaster.broadcast_from_thread("model_update", data)
        )
        self.jobs.add_listener(
            lambda data: self.broadcaster.broadcast_from_thread("job_update", data)
        )


def _extract_api_key(request: Request) -> str:
    header_key = request.headers.get("x-api-key", "").strip()
    if header_key:
        return header_key
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.query_params.get("api_key", "").strip()


def _verify_key(expected: str, provided: str) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return secrets.compare_digest(expected, provided)


def create_app(container: AppContainer | None = None) -> FastAPI:
    ctx = container or AppContainer()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ctx.broadcaster.bind_loop(asyncio.get_running_loop())
        # Probe hardware in background thread so startup is snappy
        await asyncio.to_thread(ctx.hardware.detect_all)
        ctx.jobs.start()
        try:
            yield
        finally:
            ctx.jobs.stop()

    app = FastAPI(
        title="Kirkify Web API",
        version=__version__,
        description="REST & WebSocket API for HD Kirkify face-swapping with NVIDIA/Intel/AMD acceleration.",
        lifespan=lifespan,
    )
    app.state.ctx = ctx

    app.add_middleware(
        CORSMiddleware,
        allow_origins=ctx.config.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_api_key(request: Request) -> None:
        if not _verify_key(ctx.config.api_key, _extract_api_key(request)):
            raise HTTPException(status_code=401, detail="Neplatný nebo chybějící API klíč.")

    # --- Health & Auth ---

    @app.get("/api/v1/health", tags=["System"])
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "auth_required": bool(ctx.config.api_key),
            "models_ready": ctx.models.required_models_ready(),
            "queue": ctx.jobs.queue_summary(),
            "engine": ctx.engine.get_runtime_status(),
        }

    @app.get("/api/v1/auth/status", tags=["System"])
    async def auth_status(request: Request) -> dict[str, Any]:
        required = bool(ctx.config.api_key)
        authenticated = _verify_key(ctx.config.api_key, _extract_api_key(request))
        return {"auth_required": required, "authenticated": authenticated}

    # --- Hardware & Settings ---

    @app.get("/api/v1/hardware", tags=["System"], dependencies=[Depends(require_api_key)])
    async def get_hardware(refresh: bool = Query(default=False)) -> dict[str, Any]:
        vaapi_dev = ctx.config.get_settings().vaapi_device
        data = await asyncio.to_thread(ctx.hardware.detect_all, refresh, vaapi_dev)
        data["engine"] = ctx.engine.get_runtime_status()
        return data

    @app.get("/api/v1/settings", tags=["Settings"], dependencies=[Depends(require_api_key)])
    async def get_settings() -> dict[str, Any]:
        return ctx.config.get_settings().model_dump()

    @app.patch("/api/v1/settings", tags=["Settings"], dependencies=[Depends(require_api_key)])
    async def patch_settings(patch: SettingsPatch) -> dict[str, Any]:
        old = ctx.config.get_settings()
        updated = ctx.config.update_settings(patch.model_dump(exclude_none=True))
        if updated.vaapi_device != old.vaapi_device:
            await asyncio.to_thread(ctx.hardware.detect_all, True, updated.vaapi_device)
        if updated.ai_provider != old.ai_provider:
            ctx.engine.unload()
        return updated.model_dump()

    # --- AI Model Manager ---

    @app.get("/api/v1/models", tags=["Models"], dependencies=[Depends(require_api_key)])
    async def list_models() -> dict[str, Any]:
        return {
            "required_ready": ctx.models.required_models_ready(),
            "models": ctx.models.list_models(),
        }

    @app.post(
        "/api/v1/models/{model_id}/download",
        tags=["Models"],
        dependencies=[Depends(require_api_key)],
    )
    async def download_model(model_id: str) -> dict[str, Any]:
        try:
            return ctx.models.start_download(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post(
        "/api/v1/models/{model_id}/cancel",
        tags=["Models"],
        dependencies=[Depends(require_api_key)],
    )
    async def cancel_model_download(model_id: str) -> dict[str, Any]:
        return ctx.models.cancel_download(model_id)

    @app.delete(
        "/api/v1/models/{model_id}",
        tags=["Models"],
        dependencies=[Depends(require_api_key)],
    )
    async def delete_model(model_id: str) -> dict[str, Any]:
        try:
            ctx.engine.unload()
            return ctx.models.delete_model(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # --- Source Faces Library (Persistent) ---

    @app.get("/api/v1/faces", tags=["Source Faces"], dependencies=[Depends(require_api_key)])
    async def list_faces() -> dict[str, Any]:
        return ctx.faces.list_sources()

    @app.post("/api/v1/faces", tags=["Source Faces"], dependencies=[Depends(require_api_key)])
    async def upload_source_face(
        file: UploadFile = File(...),
        name: str | None = Form(default=None),
    ) -> dict[str, Any]:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Prázdný soubor.")
        try:
            return await asyncio.to_thread(
                ctx.faces.add_custom_source, file.filename or "face.jpg", content, name
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get(
        "/api/v1/faces/{source_id}/image",
        tags=["Source Faces"],
        dependencies=[Depends(require_api_key)],
    )
    async def get_source_face_image(source_id: str) -> FileResponse:
        try:
            path = ctx.faces.get_image_path(source_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path)

    @app.post(
        "/api/v1/faces/{source_id}/detect",
        tags=["Source Faces"],
        dependencies=[Depends(require_api_key)],
    )
    async def detect_source_face(source_id: str) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(ctx.faces.detect_source_faces, source_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete(
        "/api/v1/faces/{source_id}",
        tags=["Source Faces"],
        dependencies=[Depends(require_api_key)],
    )
    async def delete_source_face(source_id: str) -> dict[str, Any]:
        try:
            ctx.faces.delete_custom_source(source_id)
            return {"deleted": source_id}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Ephemeral Target Media & Preview ---

    @app.post("/api/v1/media", tags=["Target Media"], dependencies=[Depends(require_api_key)])
    async def upload_target_media(file: UploadFile = File(...)) -> dict[str, Any]:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Prázdný soubor.")
        try:
            media = await asyncio.to_thread(
                ctx.jobs.save_uploaded_media, file.filename or "upload.bin", content
            )
            return media.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get(
        "/api/v1/media/{media_id}",
        tags=["Target Media"],
        dependencies=[Depends(require_api_key)],
    )
    async def get_target_media(media_id: str) -> FileResponse:
        try:
            media = ctx.jobs.get_media(media_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(media.path, filename=media.filename)

    @app.delete(
        "/api/v1/media/{media_id}",
        tags=["Target Media"],
        dependencies=[Depends(require_api_key)],
    )
    async def delete_target_media(media_id: str) -> dict[str, Any]:
        ctx.jobs.delete_media(media_id)
        return {"deleted": media_id}

    @app.post(
        "/api/v1/media/{media_id}/detect",
        tags=["Target Media"],
        dependencies=[Depends(require_api_key)],
    )
    async def detect_media_faces(media_id: str, body: MediaDetectRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                ctx.jobs.detect_media_faces,
                media_id,
                body.timestamp,
                body.det_size,
                body.det_thresh,
                body.ai_provider,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/v1/media/{media_id}/preview-swap",
        tags=["Target Media"],
        dependencies=[Depends(require_api_key)],
    )
    async def preview_swap(media_id: str, body: PreviewSwapRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(ctx.jobs.preview_swap_frame, media_id, body)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Job Queue ---

    @app.post("/api/v1/jobs", tags=["Jobs"], dependencies=[Depends(require_api_key)])
    async def create_job(body: CreateJobRequest) -> dict[str, Any]:
        try:
            job = ctx.jobs.create_job(body)
            return job.to_dict(include_preview=False)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/jobs", tags=["Jobs"], dependencies=[Depends(require_api_key)])
    async def list_jobs() -> dict[str, Any]:
        return {"jobs": ctx.jobs.list_jobs(), "summary": ctx.jobs.queue_summary()}

    @app.get("/api/v1/jobs/{job_id}", tags=["Jobs"], dependencies=[Depends(require_api_key)])
    async def get_job(job_id: str) -> dict[str, Any]:
        try:
            return ctx.jobs.get_job(job_id).to_dict(include_preview=True)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post(
        "/api/v1/jobs/{job_id}/cancel",
        tags=["Jobs"],
        dependencies=[Depends(require_api_key)],
    )
    async def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return ctx.jobs.cancel_job(job_id).to_dict(include_preview=False)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/v1/jobs/{job_id}", tags=["Jobs"], dependencies=[Depends(require_api_key)])
    async def delete_job(job_id: str) -> dict[str, Any]:
        ctx.jobs.delete_job(job_id)
        return {"deleted": job_id}

    @app.get(
        "/api/v1/jobs/{job_id}/download",
        tags=["Jobs"],
        dependencies=[Depends(require_api_key)],
    )
    async def download_job_output(
        job_id: str,
        download: bool = Query(default=False),
    ) -> FileResponse:
        try:
            job = ctx.jobs.get_job(job_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if job.status != "completed" or not job.output_path or not job.output_path.exists():
            raise HTTPException(status_code=404, detail="Výstupní soubor není dostupný.")
        headers = {}
        if download and job.output_filename:
            headers["Content-Disposition"] = f'attachment; filename="{job.output_filename}"'
        return FileResponse(
            job.output_path,
            media_type=job.output_mime or "application/octet-stream",
            headers=headers,
        )

    # --- WebSocket Live Events ---

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        key = websocket.query_params.get("api_key", "").strip()
        if not key:
            key = websocket.headers.get("x-api-key", "").strip()
        if not _verify_key(ctx.config.api_key, key):
            await websocket.close(code=4401)
            return

        await ctx.broadcaster.connect(websocket)
        try:
            # Send initial snapshot
            await websocket.send_json(
                {
                    "type": "snapshot",
                    "data": {
                        "models": ctx.models.list_models(),
                        "jobs": ctx.jobs.list_jobs(),
                        "engine": ctx.engine.get_runtime_status(),
                    },
                }
            )
            while True:
                # Keepalive / ignore client pings
                await websocket.receive_text()
        except WebSocketDisconnect:
            ctx.broadcaster.disconnect(websocket)
        except Exception:
            ctx.broadcaster.disconnect(websocket)

    # --- Static Frontend UI ---

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_index() -> FileResponse:
            return FileResponse(static_dir / "index.html")
    else:

        @app.get("/", include_in_schema=False)
        async def fallback_root() -> JSONResponse:
            return JSONResponse({"message": "Kirkify Web API running", "docs": "/docs"})

    return app
