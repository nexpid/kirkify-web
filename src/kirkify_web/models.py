"""AI Model registry & downloader with progress tracking."""

from __future__ import annotations

import shutil
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import httpx

from .config import AppConfig

ModelStatus = Literal["not_installed", "downloading", "extracting", "installed", "error"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    category: Literal["detector", "swapper", "enhancer"]
    description: str
    required: bool
    size_mb: int
    url: str
    relative_path: str
    is_zip: bool = False
    extract_dir: str = ""
    check_file: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "buffalo_l": ModelSpec(
        id="buffalo_l",
        name="InsightFace buffalo_l",
        category="detector",
        description="Detekce obličejů, landmarky a rozpoznávání identity (povinný).",
        required=True,
        size_mb=275,
        url="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        relative_path="insightface/models/buffalo_l.zip",
        is_zip=True,
        extract_dir="insightface/models/buffalo_l",
        check_file="insightface/models/buffalo_l/det_10g.onnx",
    ),
    "inswapper_128": ModelSpec(
        id="inswapper_128",
        name="INSwapper 128 ONNX",
        category="swapper",
        description="Hlavní model pro výměnu obličejů (povinný).",
        required=True,
        size_mb=529,
        url="https://bk4vz20t6s.ufs.sh/f/5eVwDsd8R3jL5kumGF8R3jLVwUJfdOu8cQ4ymMqAFeW7zrEX",
        relative_path="inswapper_128.onnx",
        check_file="inswapper_128.onnx",
    ),
    "gfpgan_1.4": ModelSpec(
        id="gfpgan_1.4",
        name="GFPGAN 1.4 (HD Enhancer)",
        category="enhancer",
        description="AI rekonstrukce a doostření vyměněných obličejů do 512×512 HD (doporučeno).",
        required=False,
        size_mb=325,
        url="https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
        relative_path="gfpgan_1.4.onnx",
        check_file="gfpgan_1.4.onnx",
    ),
    "gpen_bfr_512": ModelSpec(
        id="gpen_bfr_512",
        name="GPEN-BFR 512 (HD Enhancer)",
        category="enhancer",
        description="Alternativní HD face restorer s přirozenější texturou pleti (512×512).",
        required=False,
        size_mb=271,
        url="https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gpen_bfr_512.onnx",
        relative_path="gpen_bfr_512.onnx",
        check_file="gpen_bfr_512.onnx",
    ),
}


@dataclass
class DownloadState:
    status: ModelStatus = "not_installed"
    progress: float = 0.0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    speed_mbps: float = 0.0
    error: str | None = None
    cancel_event: threading.Event | None = None


class ModelManager:
    """Manages local AI model files and background downloads."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._states: dict[str, DownloadState] = {}
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    def add_listener(self, cb: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners.append(cb)

    def _emit(self, model_id: str) -> None:
        payload = self.get_model_info(model_id)
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(payload)
            except Exception:
                pass

    def get_model_path(self, model_id: str) -> Path:
        spec = MODEL_REGISTRY[model_id]
        return self.config.models_dir / spec.check_file

    def is_installed(self, model_id: str) -> bool:
        if model_id not in MODEL_REGISTRY:
            return False
        path = self.get_model_path(model_id)
        return path.exists() and path.stat().st_size > 1024

    def required_models_ready(self) -> bool:
        return all(
            self.is_installed(mid)
            for mid, spec in MODEL_REGISTRY.items()
            if spec.required
        )

    def get_model_info(self, model_id: str) -> dict[str, Any]:
        spec = MODEL_REGISTRY[model_id]
        installed = self.is_installed(model_id)
        with self._lock:
            st = self._states.get(model_id)
            if st and st.status in ("downloading", "extracting", "error"):
                status = st.status
                progress = st.progress
                downloaded = st.downloaded_bytes
                total = st.total_bytes
                speed = st.speed_mbps
                error = st.error
            else:
                status = "installed" if installed else "not_installed"
                progress = 100.0 if installed else 0.0
                downloaded = self._actual_size(spec) if installed else 0
                total = downloaded
                speed = 0.0
                error = None

        return {
            "id": spec.id,
            "name": spec.name,
            "category": spec.category,
            "description": spec.description,
            "required": spec.required,
            "size_mb": spec.size_mb,
            "installed": installed,
            "status": status,
            "progress": round(progress, 1),
            "downloaded_bytes": downloaded,
            "total_bytes": total,
            "speed_mbps": round(speed, 2),
            "error": error,
            "path": str(self.get_model_path(model_id)),
        }

    def _actual_size(self, spec: ModelSpec) -> int:
        if spec.is_zip:
            target = self.config.models_dir / spec.extract_dir
            if target.is_dir():
                return sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
            return 0
        p = self.config.models_dir / spec.check_file
        return p.stat().st_size if p.exists() else 0

    def list_models(self) -> list[dict[str, Any]]:
        return [self.get_model_info(mid) for mid in MODEL_REGISTRY]

    def start_download(self, model_id: str) -> dict[str, Any]:
        if model_id not in MODEL_REGISTRY:
            raise KeyError(f"Neznámý model: {model_id}")
        with self._lock:
            st = self._states.get(model_id)
            if st and st.status in ("downloading", "extracting"):
                return self.get_model_info(model_id)
            cancel = threading.Event()
            self._states[model_id] = DownloadState(
                status="downloading",
                progress=0.0,
                cancel_event=cancel,
            )

        thread = threading.Thread(
            target=self._download_worker,
            args=(model_id, cancel),
            daemon=True,
            name=f"download-{model_id}",
        )
        thread.start()
        return self.get_model_info(model_id)

    def download_sync(self, model_id: str, progress_cb: Callable[[float, float], None] | None = None) -> None:
        """Blocking download for CLI usage."""
        if model_id not in MODEL_REGISTRY:
            raise KeyError(f"Neznámý model: {model_id}")
        if self.is_installed(model_id):
            return
        cancel = threading.Event()
        with self._lock:
            self._states[model_id] = DownloadState(
                status="downloading", progress=0.0, cancel_event=cancel
            )
        self._download_worker(model_id, cancel, cli_cb=progress_cb)
        st = self._states.get(model_id)
        if st and st.status == "error":
            raise RuntimeError(st.error or f"Stahování modelu {model_id} selhalo.")

    def cancel_download(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._states.get(model_id)
            if st and st.cancel_event:
                st.cancel_event.set()
        return self.get_model_info(model_id)

    def delete_model(self, model_id: str) -> dict[str, Any]:
        if model_id not in MODEL_REGISTRY:
            raise KeyError(f"Neznámý model: {model_id}")
        spec = MODEL_REGISTRY[model_id]
        with self._lock:
            st = self._states.get(model_id)
            if st and st.status in ("downloading", "extracting"):
                raise RuntimeError("Model se právě stahuje, nejprve stahování zruš.")
            self._states.pop(model_id, None)

        if spec.is_zip:
            target_dir = self.config.models_dir / spec.extract_dir
            shutil.rmtree(target_dir, ignore_errors=True)
            zip_file = self.config.models_dir / spec.relative_path
            if zip_file.exists():
                zip_file.unlink(missing_ok=True)
        else:
            p = self.config.models_dir / spec.relative_path
            p.unlink(missing_ok=True)

        self._emit(model_id)
        return self.get_model_info(model_id)

    def _download_worker(
        self,
        model_id: str,
        cancel: threading.Event,
        cli_cb: Callable[[float, float], None] | None = None,
    ) -> None:
        spec = MODEL_REGISTRY[model_id]
        dest = self.config.models_dir / spec.relative_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest.with_suffix(dest.suffix + ".part")

        try:
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0)) as client:
                with client.stream("GET", spec.url) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length") or 0)
                    downloaded = 0
                    start_t = time.monotonic()
                    last_emit = 0.0

                    with open(part_path, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                            if cancel.is_set():
                                raise InterruptedError("Stahování bylo zrušeno.")
                            f.write(chunk)
                            downloaded += len(chunk)
                            elapsed = max(0.001, time.monotonic() - start_t)
                            speed = (downloaded / (1024 * 1024)) / elapsed
                            pct = (downloaded / total * 100.0) if total > 0 else 0.0

                            with self._lock:
                                st = self._states[model_id]
                                st.downloaded_bytes = downloaded
                                st.total_bytes = total
                                st.speed_mbps = speed
                                st.progress = min(99.0 if spec.is_zip else 100.0, pct)

                            now = time.monotonic()
                            if now - last_emit >= 0.25:
                                last_emit = now
                                self._emit(model_id)
                                if cli_cb:
                                    cli_cb(pct, speed)

            if spec.is_zip:
                with self._lock:
                    st = self._states[model_id]
                    st.status = "extracting"
                    st.progress = 99.0
                self._emit(model_id)

                extract_target = self.config.models_dir / spec.extract_dir
                extract_target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(part_path, "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        # Flatten top-level buffalo_l/ folder if present in archive
                        parts = Path(member.filename).parts
                        if parts and parts[0] == "buffalo_l":
                            rel = Path(*parts[1:])
                        else:
                            rel = Path(*parts)
                        if not rel.parts:
                            continue
                        out_file = extract_target / rel
                        out_file.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member, "r") as src, open(out_file, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                part_path.unlink(missing_ok=True)
            else:
                part_path.replace(dest)

            with self._lock:
                st = self._states[model_id]
                st.status = "installed"
                st.progress = 100.0
                st.speed_mbps = 0.0
                st.error = None
            if cli_cb:
                cli_cb(100.0, 0.0)
            self._emit(model_id)

        except InterruptedError:
            part_path.unlink(missing_ok=True)
            with self._lock:
                self._states.pop(model_id, None)
            self._emit(model_id)
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            with self._lock:
                st = self._states.get(model_id) or DownloadState()
                st.status = "error"
                st.error = str(exc)
                st.speed_mbps = 0.0
                self._states[model_id] = st
            self._emit(model_id)
