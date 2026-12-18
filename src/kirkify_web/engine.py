"""Core HD Kirkify engine: FaceAnalysis, INSwapper, embedding averaging, color-matching & enhancer."""

from __future__ import annotations

import base64
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np

from .config import AIProviderMode, AppConfig, EnhancerMode
from .enhancer import ONNXFaceEnhancer, create_feathered_mask
from .hardware import HardwareManager
from .models import ModelManager


@dataclass
class DetectedFaceInfo:
    index: int
    bbox: list[float]  # [x1, y1, x2, y2] in pixels
    bbox_norm: list[float]  # [x1, y1, x2, y2] in [0..1]
    score: float
    thumbnail_b64: str
    embedding: np.ndarray | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "bbox": [round(v, 1) for v in self.bbox],
            "bbox_norm": [round(v, 4) for v in self.bbox_norm],
            "score": round(self.score, 3),
            "thumbnail": f"data:image/jpeg;base64,{self.thumbnail_b64}",
        }


def crop_face_thumbnail_b64(img_bgr: np.ndarray, bbox: np.ndarray, size: int = 128) -> str:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * 0.25
    pad_y = bh * 0.25
    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(w, int(x2 + pad_x))
    cy2 = min(h, int(y2 + pad_y))
    crop = img_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = img_bgr
    # Resize preserving aspect ratio into square pad or direct resize
    ch, cw = crop.shape[:2]
    scale = size / max(ch, cw, 1)
    nw = max(1, int(cw * scale))
    nh = max(1, int(ch * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def match_face_color_lab(
    swapped_bgr: np.ndarray, original_bgr: np.ndarray, bbox: np.ndarray, strength: float = 0.55
) -> np.ndarray:
    """Subtle Lab color-space alignment inside face bbox so swapped skin matches target lighting."""
    h, w = original_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return swapped_bgr

    orig_roi = original_bgr[y1:y2, x1:x2]
    swap_roi = swapped_bgr[y1:y2, x1:x2]

    orig_lab = cv2.cvtColor(orig_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    swap_lab = cv2.cvtColor(swap_roi, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Align a/b chroma and gently align L luminance
    out_lab = swap_lab.copy()
    for ch, factor in ((0, strength * 0.45), (1, strength), (2, strength)):
        s_mean, s_std = float(swap_lab[..., ch].mean()), float(swap_lab[..., ch].std()) + 1e-5
        o_mean, o_std = float(orig_lab[..., ch].mean()), float(orig_lab[..., ch].std()) + 1e-5
        ratio = np.clip(o_std / s_std, 0.75, 1.35)
        matched = (swap_lab[..., ch] - s_mean) * ratio + o_mean
        out_lab[..., ch] = swap_lab[..., ch] * (1.0 - factor) + matched * factor

    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    matched_roi = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)

    # Smooth mask so color adjustment only affects interior of the face box
    rh, rw = orig_roi.shape[:2]
    mask = cv2.resize(create_feathered_mask(128, feather=0.18), (rw, rh))[..., np.newaxis]
    blended = matched_roi.astype(np.float32) * mask + swap_roi.astype(np.float32) * (1.0 - mask)

    out = swapped_bgr.copy()
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def blend_with_soft_face_mask(
    swapped_bgr: np.ndarray, original_bgr: np.ndarray, bbox: np.ndarray, feather: float = 0.15
) -> np.ndarray:
    """Softly blend swapped face into original frame to remove boundary artifacts."""
    if feather <= 0.0:
        return swapped_bgr
    h, w = original_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(bw * 0.15)
    pad_y = int(bh * 0.15)
    rx1 = max(0, x1 - pad_x)
    ry1 = max(0, y1 - pad_y)
    rx2 = min(w, x2 + pad_x)
    ry2 = min(h, y2 + pad_y)
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return swapped_bgr

    mask = cv2.resize(
        create_feathered_mask(128, feather=max(0.05, feather)),
        (rx2 - rx1, ry2 - ry1),
    )[..., np.newaxis]
    out = original_bgr.copy()
    roi_swap = swapped_bgr[ry1:ry2, rx1:rx2].astype(np.float32)
    roi_orig = original_bgr[ry1:ry2, rx1:rx2].astype(np.float32)
    out[ry1:ry2, rx1:rx2] = np.clip(roi_swap * mask + roi_orig * (1.0 - mask), 0, 255).astype(
        np.uint8
    )
    return out


def average_source_faces(faces: list[Any]) -> Any:
    """Create a synthetic Face whose normed_embedding is the normalized mean of multiple faces."""
    if not faces:
        raise ValueError("Nebyly poskytnuty žádné zdrojové obličeje.")
    if len(faces) == 1:
        return faces[0]

    from insightface.app.common import Face  # type: ignore

    normed = []
    norms = []
    for f in faces:
        emb = getattr(f, "normed_embedding", None)
        raw = getattr(f, "embedding", None)
        if emb is not None:
            normed.append(np.asarray(emb, dtype=np.float32))
            if raw is not None:
                norms.append(float(np.linalg.norm(raw)))
    if not normed:
        return faces[0]

    avg = np.mean(np.stack(normed, axis=0), axis=0)
    avg_norm = float(np.linalg.norm(avg))
    if avg_norm > 1e-6:
        avg = avg / avg_norm
    mean_scale = float(np.mean(norms)) if norms else 1.0

    # Pick face with highest detection score as geometric reference
    best = max(faces, key=lambda f: float(getattr(f, "det_score", 0.0)))
    synth = Face(
        bbox=best.bbox,
        kps=best.kps,
        det_score=best.det_score,
        embedding=avg * mean_scale,
    )
    return synth


class KirkifyEngine:
    """Thread-safe face detection, swapping, and HD enhancement engine."""

    def __init__(
        self,
        config: AppConfig,
        hardware: HardwareManager,
        models: ModelManager,
    ) -> None:
        self.config = config
        self.hardware = hardware
        self.models = models

        self._lock = threading.RLock()
        self._inference_lock = threading.RLock()

        self._face_analysis: Any | None = None
        self._swapper: Any | None = None
        self._enhancer: ONNXFaceEnhancer | None = None

        self._loaded_provider_key: tuple[str, int, float] | None = None
        self._loaded_enhancer_key: tuple[str, str] | None = None
        self._active_ai_mode: str = "unloaded"
        self._active_providers_report: dict[str, Any] = {}

    def unload(self) -> None:
        with self._lock:
            self._face_analysis = None
            self._swapper = None
            self._enhancer = None
            self._loaded_provider_key = None
            self._loaded_enhancer_key = None
            self._active_ai_mode = "unloaded"
            self._active_providers_report = {}

    def get_runtime_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": self._face_analysis is not None and self._swapper is not None,
                "active_ai_mode": self._active_ai_mode,
                "enhancer_loaded": self._loaded_enhancer_key[0]
                if self._loaded_enhancer_key
                else "none",
                "providers": dict(self._active_providers_report),
            }

    def ensure_core_loaded(
        self,
        ai_provider: AIProviderMode | None = None,
        det_size: int | None = None,
        det_thresh: float | None = None,
    ) -> tuple[Any, Any]:
        settings = self.config.get_settings()
        req_provider: AIProviderMode = ai_provider or settings.ai_provider
        req_det_size = int(det_size or settings.det_size)
        req_det_thresh = float(det_thresh if det_thresh is not None else settings.det_thresh)

        providers, ctx_id, resolved_mode = self.hardware.resolve_onnx_providers(req_provider)
        key = (resolved_mode, req_det_size, round(req_det_thresh, 3))

        with self._lock:
            if (
                self._face_analysis is not None
                and self._swapper is not None
                and self._loaded_provider_key == key
            ):
                return self._face_analysis, self._swapper

            if not self.models.is_installed("buffalo_l"):
                raise RuntimeError(
                    "Model 'buffalo_l' není stažený. Stáhni ho v sekci Modely nebo příkazem `kirkify-web download-models`."
                )
            if not self.models.is_installed("inswapper_128"):
                raise RuntimeError(
                    "Model 'inswapper_128' není stažený. Stáhni ho v sekci Modely nebo příkazem `kirkify-web download-models`."
                )

            import insightface  # type: ignore
            from insightface.app import FaceAnalysis  # type: ignore

            try:
                fa, sw, actual_mode = self._init_insightface(
                    FaceAnalysis, insightface, providers, ctx_id, req_det_size, req_det_thresh, resolved_mode
                )
            except Exception:
                # Graceful fallback to CPU if GPU provider initialization fails at runtime
                if resolved_mode != "cpu":
                    fa, sw, actual_mode = self._init_insightface(
                        FaceAnalysis,
                        insightface,
                        ["CPUExecutionProvider"],
                        -1,
                        req_det_size,
                        req_det_thresh,
                        "cpu",
                    )
                else:
                    raise

            self._face_analysis = fa
            self._swapper = sw
            self._loaded_provider_key = (actual_mode, req_det_size, round(req_det_thresh, 3))
            self._active_providers_report = self._collect_providers(fa, sw)
            # Reflect the actual runtime provider if ONNX Runtime fell back to CPU
            sw_provs = self._active_providers_report.get("inswapper", [])
            if sw_provs and sw_provs[0] == "CPUExecutionProvider":
                actual_mode = "cpu"
            self._active_ai_mode = actual_mode
            # Force enhancer reload if AI provider changed
            if self._loaded_enhancer_key and self._loaded_enhancer_key[1] != actual_mode:
                self._enhancer = None
                self._loaded_enhancer_key = None

            return self._face_analysis, self._swapper

    def _init_insightface(
        self,
        FaceAnalysis: Any,
        insightface: Any,
        providers: list[Any],
        ctx_id: int,
        det_size: int,
        det_thresh: float,
        mode_label: str,
    ) -> tuple[Any, Any, str]:
        fa = FaceAnalysis(
            name="buffalo_l",
            root=str(self.config.insightface_dir),
            providers=providers,
        )
        fa.prepare(ctx_id=ctx_id, det_size=(det_size, det_size), det_thresh=det_thresh)

        inswapper_path = self.models.get_model_path("inswapper_128")
        sw = insightface.model_zoo.get_model(
            str(inswapper_path),
            download=False,
            download_zip=False,
            providers=providers,
        )
        sess = getattr(sw, "session", None) or getattr(sw, "model", None)
        if sess is not None and hasattr(sess, "set_providers"):
            try:
                sess.set_providers(providers)
            except Exception:
                pass
        return fa, sw, mode_label

    def ensure_enhancer_loaded(
        self,
        enhancer_mode: EnhancerMode,
        ai_provider: AIProviderMode | None = None,
    ) -> ONNXFaceEnhancer | None:
        if enhancer_mode == "none":
            return None
        if not self.models.is_installed(enhancer_mode):
            return None

        settings = self.config.get_settings()
        req_provider: AIProviderMode = ai_provider or settings.ai_provider
        providers, _ctx_id, resolved_mode = self.hardware.resolve_onnx_providers(req_provider)
        key = (enhancer_mode, resolved_mode)

        with self._lock:
            if self._enhancer is not None and self._loaded_enhancer_key == key:
                return self._enhancer
            model_path = self.models.get_model_path(enhancer_mode)
            try:
                enh = ONNXFaceEnhancer(model_path, providers=providers)
            except Exception:
                if resolved_mode != "cpu":
                    enh = ONNXFaceEnhancer(model_path, providers=["CPUExecutionProvider"])
                    resolved_mode = "cpu"
                else:
                    raise
            self._enhancer = enh
            self._loaded_enhancer_key = (enhancer_mode, resolved_mode)
            self._active_providers_report["enhancer"] = enh.active_providers
            return self._enhancer

    def _collect_providers(self, fa: Any, sw: Any) -> dict[str, Any]:
        report: dict[str, Any] = {}
        try:
            sess = getattr(sw, "session", None) or getattr(sw, "model", None)
            if sess is not None and hasattr(sess, "get_providers"):
                report["inswapper"] = list(sess.get_providers())
        except Exception:
            pass
        try:
            fa_map = {}
            for name, model in getattr(fa, "models", {}).items():
                sess = getattr(model, "session", None) or getattr(model, "model", None)
                if sess is not None and hasattr(sess, "get_providers"):
                    fa_map[name] = list(sess.get_providers())
            report["face_analysis"] = fa_map
        except Exception:
            pass
        return report

    def detect_faces_raw(
        self,
        img_bgr: np.ndarray,
        det_size: int | None = None,
        det_thresh: float | None = None,
        ai_provider: AIProviderMode | None = None,
    ) -> list[Any]:
        fa, _ = self.ensure_core_loaded(
            ai_provider=ai_provider, det_size=det_size, det_thresh=det_thresh
        )
        with self._inference_lock:
            faces = fa.get(img_bgr)
        if not faces and det_size is not None and int(det_size) != 640:
            fa_640, _ = self.ensure_core_loaded(
                ai_provider=ai_provider, det_size=640, det_thresh=det_thresh
            )
            with self._inference_lock:
                faces = fa_640.get(img_bgr)
        # Sort left-to-right by x1 for stable indexing
        faces.sort(key=lambda f: (float(f.bbox[0]), float(f.bbox[1])))
        return faces

    def detect_faces_info(
        self,
        img_bgr: np.ndarray,
        det_size: int | None = None,
        det_thresh: float | None = None,
        ai_provider: AIProviderMode | None = None,
    ) -> list[DetectedFaceInfo]:
        faces = self.detect_faces_raw(
            img_bgr, det_size=det_size, det_thresh=det_thresh, ai_provider=ai_provider
        )
        h, w = img_bgr.shape[:2]
        result: list[DetectedFaceInfo] = []
        for idx, f in enumerate(faces):
            x1, y1, x2, y2 = [float(v) for v in f.bbox]
            norm = [
                max(0.0, min(1.0, x1 / max(w, 1))),
                max(0.0, min(1.0, y1 / max(h, 1))),
                max(0.0, min(1.0, x2 / max(w, 1))),
                max(0.0, min(1.0, y2 / max(h, 1))),
            ]
            emb = getattr(f, "normed_embedding", None)
            result.append(
                DetectedFaceInfo(
                    index=idx,
                    bbox=[x1, y1, x2, y2],
                    bbox_norm=norm,
                    score=float(getattr(f, "det_score", 0.0)),
                    thumbnail_b64=crop_face_thumbnail_b64(img_bgr, f.bbox),
                    embedding=np.asarray(emb, dtype=np.float32) if emb is not None else None,
                )
            )
        return result

    def swap_frame(
        self,
        frame_bgr: np.ndarray,
        source_face: Any,
        *,
        det_size: int | None = None,
        det_thresh: float | None = None,
        ai_provider: AIProviderMode | None = None,
        enhancer_mode: EnhancerMode = "none",
        enhancer_blend: float = 0.8,
        mask_feather: float = 0.15,
        color_match: bool = True,
        selected_face_indices: list[int] | None = None,
        target_embeddings: list[np.ndarray] | None = None,
        similarity_thresh: float = 0.36,
    ) -> tuple[np.ndarray, int]:
        """Swap faces on a single BGR frame. Returns (output_bgr, swapped_count)."""
        fa, swapper = self.ensure_core_loaded(
            ai_provider=ai_provider, det_size=det_size, det_thresh=det_thresh
        )
        enhancer = (
            self.ensure_enhancer_loaded(enhancer_mode, ai_provider=ai_provider)
            if enhancer_mode != "none"
            else None
        )

        with self._inference_lock:
            faces = fa.get(frame_bgr)
        # Fallback to standard 640x640 detection if non-standard det_size missed all faces
        if not faces and det_size is not None and int(det_size) != 640:
            fa_640, _ = self.ensure_core_loaded(
                ai_provider=ai_provider, det_size=640, det_thresh=det_thresh
            )
            with self._inference_lock:
                faces = fa_640.get(frame_bgr)
        faces.sort(key=lambda f: (float(f.bbox[0]), float(f.bbox[1])))
        if not faces:
            return frame_bgr, 0

        # Filter target faces if user toggled specific faces or video identity embeddings
        chosen_faces: list[Any] = []
        if selected_face_indices is not None:
            allowed = set(selected_face_indices)
            chosen_faces = [f for i, f in enumerate(faces) if i in allowed]
        elif target_embeddings:
            for f in faces:
                emb = getattr(f, "normed_embedding", None)
                if emb is None:
                    continue
                emb_vec = np.asarray(emb, dtype=np.float32)
                sims = [float(np.dot(emb_vec, ref)) for ref in target_embeddings]
                if max(sims, default=0.0) >= similarity_thresh:
                    chosen_faces.append(f)
        else:
            chosen_faces = faces

        if not chosen_faces:
            return frame_bgr, 0

        res = frame_bgr.copy()
        for face in chosen_faces:
            before_face = res.copy()
            with self._inference_lock:
                swapped = swapper.get(res, face, source_face, paste_back=True)
            if not isinstance(swapped, np.ndarray):
                swapped = np.asarray(swapped, dtype=np.uint8)
            if color_match:
                swapped = match_face_color_lab(swapped, before_face, face.bbox)
            if enhancer is not None and enhancer_blend > 0.0:
                swapped = enhancer.enhance_face(
                    swapped,
                    face.kps,
                    blend=enhancer_blend,
                    feather=mask_feather,
                )
            elif mask_feather > 0.0:
                swapped = blend_with_soft_face_mask(
                    swapped, before_face, face.bbox, feather=mask_feather
                )
            res = swapped

        return res, len(chosen_faces)
