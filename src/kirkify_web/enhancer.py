"""ONNX-based HD Face Enhancer supporting GFPGAN 1.4 and GPEN-BFR-512."""

from __future__ import annotations

import threading
from functools import lru_cache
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


@lru_cache(maxsize=64)
def _feathered_mask_cached(size: int, feather_milli: int) -> np.ndarray:
    feather = feather_milli / 1000.0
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
    mask.setflags(write=False)
    return mask


def create_feathered_mask(size: int = 512, feather: float = 0.15) -> np.ndarray:
    """Create (cached) smooth [0, 1] blending mask that avoids hard rectangular seams."""
    return _feathered_mask_cached(int(size), int(round(float(feather) * 1000.0)))


def paste_back_roi(
    target_bgr: np.ndarray,
    crop_bgr: np.ndarray,
    forward_affine: np.ndarray,
    feather: float = 0.15,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Warp aligned square crop back into target_bgr in-place, touching ONLY the face ROI."""
    h, w = target_bgr.shape[:2]
    size = crop_bgr.shape[0]
    inv_affine = cv2.invertAffineTransform(forward_affine)

    # Project crop corners into target frame to find tight ROI
    corners = np.array(
        [[0.0, 0.0, 1.0], [size, 0.0, 1.0], [size, size, 1.0], [0.0, size, 1.0]],
        dtype=np.float32,
    )
    pts = corners @ inv_affine.T
    x1 = max(0, int(np.floor(pts[:, 0].min())) - 2)
    y1 = max(0, int(np.floor(pts[:, 1].min())) - 2)
    x2 = min(w, int(np.ceil(pts[:, 0].max())) + 2)
    y2 = min(h, int(np.ceil(pts[:, 1].max())) + 2)
    roi_w = x2 - x1
    roi_h = y2 - y1
    if roi_w < 2 or roi_h < 2:
        return target_bgr

    # Translate inverse affine into ROI-local coordinates
    roi_inv = inv_affine.copy()
    roi_inv[0, 2] -= x1
    roi_inv[1, 2] -= y1

    warped_face = cv2.warpAffine(
        crop_bgr,
        roi_inv,
        (roi_w, roi_h),
        flags=interpolation,
        borderMode=cv2.BORDER_REPLICATE,
    )
    base_mask = create_feathered_mask(size, feather=max(0.03, feather))
    warped_mask = cv2.warpAffine(
        base_mask,
        roi_inv,
        (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    alpha = np.clip(warped_mask, 0.0, 1.0)
    roi_target = target_bgr[y1:y2, x1:x2]
    target_bgr[y1:y2, x1:x2] = cv2.blendLinear(
        warped_face, roi_target, alpha, 1.0 - alpha
    )
    return target_bgr


def match_crop_color_lab(
    swapped_crop: np.ndarray,
    orig_crop: np.ndarray,
    strength: float = 0.55,
) -> np.ndarray:
    """Fast Lab color-space matching directly on the aligned 128x128 face crop."""
    if strength <= 0.0:
        return swapped_crop

    orig_lab = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    swap_lab = cv2.cvtColor(swapped_crop, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Sample inner face region (avoid background corners of aligned crop)
    s = swapped_crop.shape[0]
    m0 = s // 6
    m1 = s - m0
    orig_inner = orig_lab[m0:m1, m0:m1]
    swap_inner = swap_lab[m0:m1, m0:m1]

    out_lab = swap_lab.copy()
    for ch, factor in ((0, strength * 0.45), (1, strength), (2, strength)):
        s_mean = float(swap_inner[..., ch].mean())
        s_std = float(swap_inner[..., ch].std()) + 1e-5
        o_mean = float(orig_inner[..., ch].mean())
        o_std = float(orig_inner[..., ch].std()) + 1e-5
        ratio = float(np.clip(o_std / s_std, 0.75, 1.35))
        matched = (swap_lab[..., ch] - s_mean) * ratio + o_mean
        out_lab[..., ch] = swap_lab[..., ch] * (1.0 - factor) + matched * factor

    np.clip(out_lab, 0.0, 255.0, out=out_lab)
    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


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
        """Align, restore via ONNX, and smoothly paste back a single face (ROI-only)."""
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
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Single SIMD C++ pass: BGR uint8 -> RGB float32 in [-1, 1], NCHW
        inp = cv2.dnn.blobFromImage(
            crop_bgr,
            scalefactor=1.0 / 127.5,
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )

        with self._lock:
            out = self.session.run([self.output_name], {self.input_name: inp})[0][0]

        np.clip(out, -1.0, 1.0, out=out)
        np.add(out, 1.0, out=out)
        np.multiply(out, 127.5, out=out)
        restored_bgr = np.ascontiguousarray(out.astype(np.uint8)[::-1].transpose(1, 2, 0))

        # Blend in aligned 512x512 space first according to user's blend slider
        if blend >= 0.995:
            blended_crop = restored_bgr
        else:
            blended_crop = cv2.addWeighted(
                restored_bgr, float(blend), crop_bgr, float(1.0 - blend), 0.0
            )

        # Ultra-HD subtle unsharp-mask crispness when blend is near maximum
        if blend >= 0.92:
            blur = cv2.GaussianBlur(blended_crop, (0, 0), sigmaX=1.2)
            blended_crop = cv2.addWeighted(blended_crop, 1.22, blur, -0.22, 0.0)

        return paste_back_roi(
            frame_bgr,
            blended_crop,
            affine,
            feather=feather,
            interpolation=cv2.INTER_LINEAR,
        )
