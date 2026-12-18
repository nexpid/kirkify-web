"""Application configuration, directory layout, and persistent settings."""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

AIProviderMode = Literal[
    "auto",
    "cuda",
    "openvino_gpu",
    "openvino_cpu",
    "rocm",
    "directml",
    "cpu",
]
FFmpegAccelMode = Literal["auto", "nvenc", "qsv", "vaapi", "amf", "cpu"]
EnhancerMode = Literal["none", "gfpgan_1.4", "gpen_bfr_512"]
OutputCodec = Literal["h264", "h265"]


class ServerSettings(BaseModel):
    """Persistent user-configurable settings saved to data/config.json."""

    ai_provider: AIProviderMode = "auto"
    ffmpeg_accel: FFmpegAccelMode = "auto"
    ffmpeg_hw_decode: bool = True
    det_size: int = Field(default=640, ge=160, le=1280)
    det_thresh: float = Field(default=0.5, ge=0.1, le=0.95)
    enhancer: EnhancerMode = "gfpgan_1.4"
    enhancer_blend: float = Field(default=0.8, ge=0.0, le=1.0)
    mask_feather: float = Field(default=0.15, ge=0.0, le=0.5)
    color_match: bool = True
    workers: int = Field(default=4, ge=1, le=32)
    video_codec: OutputCodec = "h264"
    video_crf: int = Field(default=20, ge=10, le=40)
    vaapi_device: str = "/dev/dri/renderD128"


class AppConfig:
    """Central runtime configuration resolved from env vars and config.json."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.host: str = os.environ.get("KIRKIFY_HOST", "0.0.0.0")
        self.port: int = int(os.environ.get("KIRKIFY_PORT", "5475"))
        self.api_key: str = os.environ.get("KIRKIFY_API_KEY", "").strip()
        self.temp_ttl_seconds: int = int(os.environ.get("KIRKIFY_TEMP_TTL", "3600"))
        cors_raw = os.environ.get("KIRKIFY_CORS_ORIGINS", "*")
        self.cors_origins: list[str] = [
            o.strip() for o in cors_raw.split(",") if o.strip()
        ] or ["*"]

        # Resolve project root & data directory
        self.package_dir: Path = Path(__file__).resolve().parent
        self.project_root: Path = self._find_project_root()
        data_env = os.environ.get("KIRKIFY_DATA_DIR", "").strip()
        self.data_dir: Path = (
            Path(data_env).expanduser().resolve()
            if data_env
            else (self.project_root / "data").resolve()
        )
        self.models_dir: Path = self.data_dir / "models"
        self.insightface_dir: Path = self.models_dir / "insightface"
        self.faces_dir: Path = self.data_dir / "faces"
        self.temp_dir: Path = self.data_dir / "temp"
        self.config_path: Path = self.data_dir / "config.json"
        self.kirks_dir: Path = self._find_kirks_dir()

        self.ensure_dirs()
        self.settings: ServerSettings = self._load_settings()

    def _find_project_root(self) -> Path:
        # Layout: <root>/src/kirkify_web/config.py
        candidate = self.package_dir.parent.parent
        if (candidate / "pyproject.toml").exists() or (candidate / "assets").exists():
            return candidate
        return Path.cwd()

    def _find_kirks_dir(self) -> Path:
        candidates = [
            self.project_root / "assets" / "kirks",
            self.package_dir / "assets" / "kirks",
            Path.cwd() / "assets" / "kirks",
            Path.cwd() / "kirks",
        ]
        for path in candidates:
            if path.is_dir():
                return path
        fallback = self.project_root / "assets" / "kirks"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.insightface_dir.mkdir(parents=True, exist_ok=True)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def clear_temp_dir(self) -> None:
        """Delete all ephemeral uploads and job outputs."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def _load_settings(self) -> ServerSettings:
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                return ServerSettings.model_validate(raw)
            except Exception:
                pass
        settings = ServerSettings()
        self._save_settings_unlocked(settings)
        return settings

    def _save_settings_unlocked(self, settings: ServerSettings) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.config_path)

    def get_settings(self) -> ServerSettings:
        with self._lock:
            return self.settings.model_copy(deep=True)

    def update_settings(self, patch: dict) -> ServerSettings:
        with self._lock:
            merged = self.settings.model_dump()
            merged.update({k: v for k, v in patch.items() if v is not None})
            updated = ServerSettings.model_validate(merged)
            self.settings = updated
            self._save_settings_unlocked(updated)
            return updated.model_copy(deep=True)
