"""Pydantic schemas for REST /api/v1 requests and responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .config import AIProviderMode, EnhancerMode, FFmpegAccelMode, OutputCodec
from .video import VideoOutputFormat


class SettingsPatch(BaseModel):
    ai_provider: AIProviderMode | None = None
    ffmpeg_accel: FFmpegAccelMode | None = None
    ffmpeg_hw_decode: bool | None = None
    det_size: int | None = Field(default=None, ge=160, le=1280)
    det_thresh: float | None = Field(default=None, ge=0.1, le=0.95)
    enhancer: EnhancerMode | None = None
    enhancer_blend: float | None = Field(default=None, ge=0.0, le=1.0)
    mask_feather: float | None = Field(default=None, ge=0.0, le=0.5)
    color_match: bool | None = None
    workers: int | None = Field(default=None, ge=1, le=32)
    video_codec: OutputCodec | None = None
    video_crf: int | None = Field(default=None, ge=10, le=40)
    vaapi_device: str | None = None


class SourceFaceSelection(BaseModel):
    source_id: str
    face_index: int = Field(default=0, ge=0)


class MediaDetectRequest(BaseModel):
    timestamp: float = Field(default=0.0, ge=0.0)
    det_size: int | None = Field(default=None, ge=160, le=1280)
    det_thresh: float | None = Field(default=None, ge=0.1, le=0.95)
    ai_provider: AIProviderMode | None = None


class PreviewSwapRequest(BaseModel):
    timestamp: float = Field(default=0.0, ge=0.0)
    source_mode: Literal["kirk_hd_avg", "kirk_random", "selected"] = "kirk_hd_avg"
    source_selections: list[SourceFaceSelection] = Field(default_factory=list)
    swap_all_faces: bool = True
    selected_face_indices: list[int] = Field(default_factory=list)
    det_size: int | None = Field(default=None, ge=160, le=1280)
    det_thresh: float | None = Field(default=None, ge=0.1, le=0.95)
    ai_provider: AIProviderMode | None = None
    enhancer: EnhancerMode | None = None
    enhancer_blend: float | None = Field(default=None, ge=0.0, le=1.0)
    mask_feather: float | None = Field(default=None, ge=0.0, le=0.5)
    color_match: bool | None = None


class CreateJobRequest(BaseModel):
    media_id: str
    source_mode: Literal["kirk_hd_avg", "kirk_random", "selected"] = "kirk_hd_avg"
    source_selections: list[SourceFaceSelection] = Field(default_factory=list)
    swap_all_faces: bool = True
    selected_face_indices: list[int] = Field(default_factory=list)
    preview_id: str | None = None
    similarity_thresh: float = Field(default=0.36, ge=0.1, le=0.9)

    # Processing overrides (fall back to ServerSettings when None)
    ai_provider: AIProviderMode | None = None
    ffmpeg_accel: FFmpegAccelMode | None = None
    ffmpeg_hw_decode: bool | None = None
    det_size: int | None = Field(default=None, ge=160, le=1280)
    det_thresh: float | None = Field(default=None, ge=0.1, le=0.95)
    enhancer: EnhancerMode | None = None
    enhancer_blend: float | None = Field(default=None, ge=0.0, le=1.0)
    mask_feather: float | None = Field(default=None, ge=0.0, le=0.5)
    color_match: bool | None = None

    # Video options
    frame_step: int = Field(default=1, ge=1, le=30)
    workers: int | None = Field(default=None, ge=1, le=32)
    output_format: VideoOutputFormat = "mp4"
    video_codec: OutputCodec | None = None
    video_crf: int | None = Field(default=None, ge=10, le=40)
    image_format: Literal["png", "jpg", "webp"] = "png"
