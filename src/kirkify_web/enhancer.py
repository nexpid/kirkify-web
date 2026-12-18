"""ONNX-based HD Face Enhancer supporting GFPGAN 1.4 and GPEN-BFR-512."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Standard 5-point FFHQ 512x512 alignment template (matches GFPGAN & GPEN ONNX)
FFHQ_512_TEMPLATE = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def create_feathered_mask(size: int = 512, feather: float = 0.15) -> np.ndarray:
    """Create a smooth [0, 1] blending mask that avoids hard rectangular seams."""
    mask = np.ones((size, size), dtype=np.float32)
    border = max(4, int(size * max(0.02, min(0.4, feather))))
    mask[:border, :] = 0.0
    mask[-border:, :] = 0.0
    mask[:, :border] = 0.0
    mask[:, -border:] = 0.0

    # Slight elliptical softening at corners
    yy, xx = np.ogrid[:size, :size]
    center = size / 2.0
    radius = size * 0.49
    dist = np.sqrt(((xx - center) / radius) ** 2 + ((yy - center) / radius) ** 2)
    ellipse = np.clip((1.0 - dist) * 5.0, 0.0, 1.0).astype(np.float32)
    mask = np.minimum(mask, ellipse)

    ksize = max(3, (border // 2) * 2 + 1)
    mask = cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=0)
    return mask


class ONNXFaceEnhancer:
    """Runs GFPGAN 1.4 or GPEN-BFR-512 directly on ONNX Runtime (CUDA/OpenVINO/ROCm/DirectML/CPU)."""

    def __init__(self, model_path: Path, providers: list[Any]) -> None:
        import onnxruntime as ort  # type: ignore

        self.model_path = model_path
        self.providers = providers
        self._lock = threading.Lock()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = list(self.session.get_providers())
        self.size = 512

    def enhance_face(
        self,
        frame_bgr: np.ndarray,
        kps: np.ndarray,
        blend: float = 0.8,
        feather: float = 0.15,
    ) -> np.ndarray:
        """Align, restore via ONNX, and smoothly paste back a single face."""
        if blend <= 0.0:
            return frame_bgr

        pts = np.asarray(kps, dtype=np.float32).reshape(5, 2)
        affine, _ = cv2.estimateAffinePartial2D(
            pts, FFHQ_512_TEMPLATE, method=cv2.LMEDS
        )
        if affine is None:
            return frame_bgr

        crop_bgr = cv2.warpAffine(
            frame_bgr,
            affine,
            (self.size, self.size),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Preprocess BGR uint8 -> RGB float32 in [-1, 1], NCHW
        inp = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = (inp - 0.5) / 0.5
        inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...]

        with self._lock:
            out = self.session.run([self.output_name], {self.input_name: inp})[0][0]

        out = np.clip(out, -1.0, 1.0)
        out = ((out + 1.0) * 0.5 * 255.0).astype(np.uint8)
        restored_bgr = cv2.cvtColor(np.transpose(out, (1, 2, 0)), cv2.COLOR_RGB2BGR)

        # Blend in aligned 512x512 space first according to user's blend slider
        blended_crop = cv2.addWeighted(
            restored_bgr, float(blend), crop_bgr, float(1.0 - blend), 0.0
        )

        # Ultra-HD subtle unsharp-mask crispness when blend is near maximum
        if blend >= 0.92:
            blur = cv2.GaussianBlur(blended_crop, (0, 0), sigmaX=1.2)
            blended_crop = cv2.addWeighted(blended_crop, 1.22, blur, -0.22, 0.0)

        # Inverse warp back to full frame using a smooth feathered mask
        inv_affine = cv2.invertAffineTransform(affine)
        h, w = frame_bgr.shape[:2]
        warped_face = cv2.warpAffine(
            blended_crop,
            inv_affine,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
        )
        base_mask = create_feathered_mask(self.size, feather=feather)
        warped_mask = cv2.warpAffine(
            base_mask,
            inv_affine,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        alpha = np.clip(warped_mask, 0.0, 1.0)[..., np.newaxis]

        result = (
            warped_face.astype(np.float32) * alpha
            + frame_bgr.astype(np.float32) * (1.0 - alpha)
        )
        return np.clip(result, 0, 255).astype(np.uint8)
