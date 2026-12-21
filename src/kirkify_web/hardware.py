"""Hardware acceleration detection & probing for ONNX Runtime and FFmpeg."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import AIProviderMode, FFmpegAccelMode, OutputCodec


@dataclass
class FFmpegCapabilities:
    available: bool = False
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    version: str = ""
    hwaccels: list[str] = field(default_factory=list)
    working_encoders: dict[str, list[str]] = field(default_factory=dict)
    working_decoders: list[str] = field(default_factory=list)
    vaapi_device: str | None = None
    recommended_accel: FFmpegAccelMode = "cpu"


@dataclass
class ONNXCapabilities:
    available: bool = False
    version: str = ""
    available_providers: list[str] = field(default_factory=list)
    supported_modes: dict[str, bool] = field(default_factory=dict)
    recommended_mode: AIProviderMode = "cpu"
    cuda_dlls_preloaded: bool = False
    notes: list[str] = field(default_factory=list)


class HardwareManager:
    """Detects and self-tests AI (ONNX Runtime) and Video (FFmpeg) accelerators."""

    def __init__(self, vaapi_device: str = "/dev/dri/renderD128") -> None:
        self._lock = threading.RLock()
        self._vaapi_device = vaapi_device
        self._onnx: ONNXCapabilities | None = None
        self._ffmpeg: FFmpegCapabilities | None = None

    def detect_all(self, force: bool = False, vaapi_device: str | None = None) -> dict[str, Any]:
        with self._lock:
            if vaapi_device:
                self._vaapi_device = vaapi_device
            if force or self._onnx is None:
                self._onnx = self._probe_onnx()
            if force or self._ffmpeg is None:
                self._ffmpeg = self._probe_ffmpeg(self._vaapi_device)
            return self.to_dict()

    def get_onnx(self) -> ONNXCapabilities:
        with self._lock:
            if self._onnx is None:
                self._onnx = self._probe_onnx()
            return self._onnx

    def get_ffmpeg(self, vaapi_device: str | None = None) -> FFmpegCapabilities:
        with self._lock:
            if vaapi_device and vaapi_device != self._vaapi_device:
                self._vaapi_device = vaapi_device
                self._ffmpeg = None
            if self._ffmpeg is None:
                self._ffmpeg = self._probe_ffmpeg(self._vaapi_device)
            return self._ffmpeg

    def _probe_onnx(self) -> ONNXCapabilities:
        caps = ONNXCapabilities()
        try:
            import onnxruntime as ort  # type: ignore

            caps.available = True
            caps.version = getattr(ort, "__version__", "unknown")
            providers = list(ort.get_available_providers())
            caps.available_providers = providers

            if "CUDAExecutionProvider" in providers:
                try:
                    preload = getattr(ort, "preload_dlls", None)
                    if callable(preload):
                        preload()
                        caps.cuda_dlls_preloaded = True
                except Exception as exc:
                    caps.notes.append(f"CUDA DLL preload warning: {exc}")

            has_cuda = "CUDAExecutionProvider" in providers
            has_ov = "OpenVINOExecutionProvider" in providers
            has_rocm = "ROCMExecutionProvider" in providers
            has_dml = "DmlExecutionProvider" in providers

            ov_gpu_ok = False
            if has_ov:
                ov_gpu_ok = self._probe_openvino_gpu(caps)

            caps.supported_modes = {
                "cuda": has_cuda,
                "openvino_gpu": ov_gpu_ok,
                "openvino_cpu": has_ov,
                "rocm": has_rocm,
                "directml": has_dml,
                "cpu": True,
            }

            if has_cuda:
                caps.recommended_mode = "cuda"
            elif ov_gpu_ok:
                caps.recommended_mode = "openvino_gpu"
            elif has_rocm:
                caps.recommended_mode = "rocm"
            elif has_dml:
                caps.recommended_mode = "directml"
            elif has_ov:
                caps.recommended_mode = "openvino_cpu"
            else:
                caps.recommended_mode = "cpu"
        except Exception as exc:
            caps.available = False
            caps.supported_modes = {
                "cuda": False,
                "openvino_gpu": False,
                "openvino_cpu": False,
                "rocm": False,
                "directml": False,
                "cpu": False,
            }
            caps.notes.append(
                f"ONNX Runtime není nainstalován ({exc}). Spusť `uv sync --extra cpu|cuda|openvino|rocm|directml`."
            )
        return caps

    def _probe_openvino_gpu(self, caps: ONNXCapabilities) -> bool:
        try:
            import openvino as ov  # type: ignore

            core = ov.Core()
            devices = list(core.available_devices)
            has_gpu = any(d.startswith("GPU") for d in devices)
            if not has_gpu:
                caps.notes.append(
                    f"OpenVINO je nainstalováno, ale nevidí GPU zařízení (dostupná: {devices}). "
                    "Na Linuxu ověř intel-compute-runtime / Level Zero a oprávnění /dev/dri."
                )
            return has_gpu
        except Exception:
            # OpenVINO Python API may not be exposed separately; allow trying GPU
            return True

    def resolve_onnx_providers(self, requested: AIProviderMode) -> tuple[list[Any], int, str]:
        """Resolve requested AI mode to (providers_list, ctx_id, resolved_mode_label)."""
        caps = self.get_onnx()
        mode: AIProviderMode = caps.recommended_mode if requested == "auto" else requested

        if mode == "cuda" and caps.supported_modes.get("cuda"):
            return (
                [
                    (
                        "CUDAExecutionProvider",
                        {"arena_extend_strategy": "kSameAsRequested"},
                    ),
                    "CPUExecutionProvider",
                ],
                0,
                "cuda",
            )
        if mode == "openvino_gpu" and caps.supported_modes.get("openvino_gpu"):
            return (
                [("OpenVINOExecutionProvider", {"device_type": "GPU"}), "CPUExecutionProvider"],
                0,
                "openvino_gpu",
            )
        if mode == "openvino_cpu" and caps.supported_modes.get("openvino_cpu"):
            return (
                [("OpenVINOExecutionProvider", {"device_type": "CPU"}), "CPUExecutionProvider"],
                -1,
                "openvino_cpu",
            )
        if mode == "rocm" and caps.supported_modes.get("rocm"):
            return (["ROCMExecutionProvider", "CPUExecutionProvider"], 0, "rocm")
        if mode == "directml" and caps.supported_modes.get("directml"):
            return (["DmlExecutionProvider", "CPUExecutionProvider"], 0, "directml")
        return (["CPUExecutionProvider"], -1, "cpu")

    def _find_vaapi_device(self, preferred: str) -> str | None:
        if platform.system() != "Linux":
            return None
        if preferred and Path(preferred).exists():
            return preferred
        dri = Path("/dev/dri")
        if dri.is_dir():
            renders = sorted(dri.glob("renderD*"))
            if renders:
                return str(renders[0])
        return None

    def _run_quick(self, cmd: list[str], timeout: float = 5.0) -> tuple[int, str]:
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return res.returncode, (res.stdout + "\n" + res.stderr).strip()
        except Exception as exc:
            return -1, str(exc)

    def _probe_ffmpeg(self, preferred_vaapi: str) -> FFmpegCapabilities:
        caps = FFmpegCapabilities()
        caps.ffmpeg_path = shutil.which("ffmpeg")
        caps.ffprobe_path = shutil.which("ffprobe")
        if not caps.ffmpeg_path:
            return caps
        caps.available = True

        rc, out = self._run_quick([caps.ffmpeg_path, "-version"])
        if rc == 0 and out:
            caps.version = out.splitlines()[0].strip()

        rc, out = self._run_quick([caps.ffmpeg_path, "-hide_banner", "-hwaccels"])
        if rc == 0:
            lines = [line.strip() for line in out.splitlines() if line.strip()]
            caps.hwaccels = [
                line for line in lines if not line.lower().startswith("hardware acceleration")
            ]

        rc, enc_out = self._run_quick([caps.ffmpeg_path, "-hide_banner", "-encoders"])
        compiled_encoders = enc_out if rc == 0 else ""

        vaapi_dev = self._find_vaapi_device(preferred_vaapi)
        caps.vaapi_device = vaapi_dev

        # Self-test hardware encoders with a tiny 2-frame black video
        candidates: list[tuple[FFmpegAccelMode, OutputCodec, str]] = [
            ("nvenc", "h264", "h264_nvenc"),
            ("nvenc", "h265", "hevc_nvenc"),
            ("qsv", "h264", "h264_qsv"),
            ("qsv", "h265", "hevc_qsv"),
            ("vaapi", "h264", "h264_vaapi"),
            ("vaapi", "h265", "hevc_vaapi"),
            ("amf", "h264", "h264_amf"),
            ("amf", "h265", "hevc_amf"),
            ("cpu", "h264", "libx264"),
            ("cpu", "h265", "libx265"),
        ]

        working: dict[str, list[str]] = {
            "nvenc": [],
            "qsv": [],
            "vaapi": [],
            "amf": [],
            "cpu": [],
        }

        for accel, _codec, enc_name in candidates:
            if enc_name not in compiled_encoders:
                continue
            if accel == "cpu":
                working["cpu"].append(enc_name)
                continue
            if accel == "vaapi" and not vaapi_dev:
                continue
            if self._test_encoder(caps.ffmpeg_path, accel, enc_name, vaapi_dev):
                working[accel].append(enc_name)

        caps.working_encoders = working

        # Working decode hwaccels ordered by platform
        sys_name = platform.system()
        decode_candidates = (
            ["cuda", "qsv", "d3d11va", "dxva2"]
            if sys_name == "Windows"
            else ["cuda", "qsv", "vaapi", "vulkan"]
        )
        caps.working_decoders = [h for h in decode_candidates if h in caps.hwaccels]

        for preferred_accel in ("nvenc", "qsv", "vaapi", "amf", "cpu"):
            if working.get(preferred_accel):
                caps.recommended_accel = preferred_accel  # type: ignore[assignment]
                break

        return caps

    def _test_encoder(
        self, ffmpeg_path: str, accel: FFmpegAccelMode, encoder: str, vaapi_dev: str | None
    ) -> bool:
        cmd = [ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y"]
        if accel == "vaapi" and vaapi_dev:
            cmd.extend(["-vaapi_device", vaapi_dev])
        cmd.extend(["-f", "lavfi", "-i", "color=c=black:s=256x256:r=25:d=0.08"])
        if accel == "vaapi":
            cmd.extend(["-vf", "format=nv12,hwupload"])
        else:
            cmd.extend(["-pix_fmt", "yuv420p"])
        cmd.extend(["-c:v", encoder, "-f", "null", "-"])
        rc, _ = self._run_quick(cmd, timeout=6.0)
        return rc == 0

    def resolve_ffmpeg_encoder(
        self,
        requested: FFmpegAccelMode,
        codec: OutputCodec,
        crf: int,
        vaapi_device: str | None = None,
    ) -> tuple[list[str], list[str], str]:
        """Return (pre_input_args, output_codec_args, resolved_encoder_name)."""
        caps = self.get_ffmpeg(vaapi_device)
        accel: FFmpegAccelMode = caps.recommended_accel if requested == "auto" else requested

        encoder_map: dict[tuple[FFmpegAccelMode, OutputCodec], str] = {
            ("nvenc", "h264"): "h264_nvenc",
            ("nvenc", "h265"): "hevc_nvenc",
            ("qsv", "h264"): "h264_qsv",
            ("qsv", "h265"): "hevc_qsv",
            ("vaapi", "h264"): "h264_vaapi",
            ("vaapi", "h265"): "hevc_vaapi",
            ("amf", "h264"): "h264_amf",
            ("amf", "h265"): "hevc_amf",
            ("cpu", "h264"): "libx264",
            ("cpu", "h265"): "libx265",
        }

        chosen = encoder_map.get((accel, codec), "libx264")
        if chosen not in caps.working_encoders.get(accel, []):
            # Fallback to h264 on same accel, then CPU libx264
            alt = encoder_map.get((accel, "h264"), "")
            if alt and alt in caps.working_encoders.get(accel, []):
                chosen = alt
            else:
                accel = "cpu"
                chosen = "libx265" if (codec == "h265" and "libx265" in caps.working_encoders.get("cpu", [])) else "libx264"

        pre_args: list[str] = []
        out_args: list[str] = []

        if accel == "nvenc":
            out_args = [
                "-c:v", chosen,
                "-preset", "p4",
                "-rc", "vbr",
                "-cq", str(crf),
                "-pix_fmt", "yuv420p",
            ]
        elif accel == "qsv":
            out_args = [
                "-c:v", chosen,
                "-global_quality", str(crf),
                "-pix_fmt", "nv12",
            ]
        elif accel == "vaapi" and caps.vaapi_device:
            pre_args = ["-vaapi_device", caps.vaapi_device]
            out_args = [
                "-vf", "format=nv12,hwupload",
                "-c:v", chosen,
                "-qp", str(crf),
            ]
        elif accel == "amf":
            out_args = [
                "-c:v", chosen,
                "-rc", "cqp",
                "-qp_i", str(crf),
                "-qp_p", str(crf),
                "-pix_fmt", "yuv420p",
            ]
        else:
            out_args = [
                "-c:v", chosen,
                "-preset", "fast",
                "-crf", str(crf),
                "-pix_fmt", "yuv420p",
            ]

        return pre_args, out_args, chosen

    def resolve_ffmpeg_decode_args(
        self,
        requested: FFmpegAccelMode,
        hw_decode_enabled: bool,
        vaapi_device: str | None = None,
    ) -> list[str]:
        """Return input HW decode flags for FFmpeg."""
        if not hw_decode_enabled:
            return []
        caps = self.get_ffmpeg(vaapi_device)
        accel: FFmpegAccelMode = caps.recommended_accel if requested == "auto" else requested
        sys_name = platform.system()

        if accel == "nvenc" and "cuda" in caps.hwaccels:
            return ["-hwaccel", "cuda"]
        if accel == "qsv" and "qsv" in caps.hwaccels:
            return ["-hwaccel", "qsv"]
        if accel == "vaapi" and "vaapi" in caps.hwaccels and caps.vaapi_device:
            return ["-hwaccel", "vaapi", "-hwaccel_device", caps.vaapi_device]
        if accel == "amf":
            if sys_name == "Windows" and "d3d11va" in caps.hwaccels:
                return ["-hwaccel", "d3d11va"]
            if "vaapi" in caps.hwaccels and caps.vaapi_device:
                return ["-hwaccel", "vaapi", "-hwaccel_device", caps.vaapi_device]
        if sys_name == "Windows" and "d3d11va" in caps.hwaccels:
            return ["-hwaccel", "d3d11va"]
        return []

    def to_dict(self) -> dict[str, Any]:
        onnx = self.get_onnx()
        ff = self.get_ffmpeg()
        return {
            "platform": {
                "os": platform.system(),
                "release": platform.release(),
                "arch": platform.machine(),
                "cpu_count": os.cpu_count() or 1,
                "python": platform.python_version(),
            },
            "onnx": {
                "available": onnx.available,
                "version": onnx.version,
                "available_providers": onnx.available_providers,
                "supported_modes": onnx.supported_modes,
                "recommended_mode": onnx.recommended_mode,
                "cuda_dlls_preloaded": onnx.cuda_dlls_preloaded,
                "notes": onnx.notes,
            },
            "ffmpeg": {
                "available": ff.available,
                "path": ff.ffmpeg_path,
                "ffprobe_path": ff.ffprobe_path,
                "version": ff.version,
                "hwaccels": ff.hwaccels,
                "working_encoders": ff.working_encoders,
                "working_decoders": ff.working_decoders,
                "vaapi_device": ff.vaapi_device,
                "recommended_accel": ff.recommended_accel,
            },
        }
