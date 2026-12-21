"""In-memory FFmpeg hardware-accelerated video streaming pipeline & frame extraction."""

from __future__ import annotations

import base64
import json
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import cv2
import numpy as np

from .config import FFmpegAccelMode, OutputCodec
from .hardware import HardwareManager

VideoOutputFormat = Literal["mp4", "gif", "webp"]


@dataclass
class VideoMetadata:
    width: int
    height: int
    fps: float
    duration: float
    nb_frames: int
    has_audio: bool
    codec: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "duration": round(self.duration, 3),
            "nb_frames": self.nb_frames,
            "has_audio": self.has_audio,
            "codec": self.codec,
        }


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate_str)
    except ValueError:
        return 30.0


def probe_video(video_path: Path, hardware: HardwareManager) -> VideoMetadata:
    ff = hardware.get_ffmpeg()
    if not ff.ffprobe_path:
        raise RuntimeError("ffprobe není nainstalován v PATH.")

    cmd = [
        ff.ffprobe_path,
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    video_stream = None
    has_audio = False
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and video_stream is None:
            video_stream = s
        elif s.get("codec_type") == "audio":
            has_audio = True

    if not video_stream:
        raise ValueError("Soubor neobsahuje žádnou video stopu.")

    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    fps = _parse_fps(
        video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
    )
    if fps <= 0.1 or fps > 240:
        fps = 30.0

    duration = float(
        video_stream.get("duration") or data.get("format", {}).get("duration") or 0.0
    )
    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    elif duration > 0:
        nb_frames = max(1, int(round(duration * fps)))
    else:
        nb_frames = 0

    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        nb_frames=nb_frames,
        has_audio=has_audio,
        codec=str(video_stream.get("codec_name", "unknown")),
    )


def extract_video_frame(
    video_path: Path,
    timestamp_sec: float,
    hardware: HardwareManager,
) -> np.ndarray:
    """Fast-seek and extract a single BGR frame from a video for live preview."""
    ff = hardware.get_ffmpeg()
    if not ff.ffmpeg_path:
        raise RuntimeError("ffmpeg není nainstalován v PATH.")

    ts = max(0.0, float(timestamp_sec))
    cmd = [
        ff.ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{ts:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "image2pipe",
        "-vcodec", "png",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        # Fallback: retry at timestamp 0 if seek overshot end of video
        cmd[5] = "0.000"
        res = subprocess.run(cmd, capture_output=True, check=True)

    arr = np.frombuffer(res.stdout, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Nepodařilo se dekódovat náhledový snímek z videa.")
    return img


def _read_exact_frame(stream: Any, size: int) -> bytearray | None:
    """Read exactly `size` bytes directly into a writable bytearray (zero extra copy)."""
    buf = bytearray(size)
    view = memoryview(buf)
    offset = 0
    while offset < size:
        n = stream.readinto(view[offset:])
        if not n:
            return None
        offset += n
    return buf


def _encode_preview_jpg_b64(frame_bgr: np.ndarray, max_width: int = 480) -> str:
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame_bgr = cv2.resize(
            frame_bgr, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _build_encoder_command(
    ffmpeg_path: str,
    input_video_path: Path,
    output_path: Path,
    width: int,
    height: int,
    out_fps: float,
    has_audio: bool,
    output_format: VideoOutputFormat,
    hardware: HardwareManager,
    ffmpeg_accel: FFmpegAccelMode,
    codec: OutputCodec,
    crf: int,
    vaapi_device: str | None,
) -> tuple[list[str], str]:
    if output_format == "gif":
        # Smooth high-quality palette GIF, capped to <= 640px width and <= 20fps
        vf_parts = []
        if width > 640:
            vf_parts.append("scale=640:-1:flags=lanczos")
        vf_parts.append("split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer")
        cmd = [
            ffmpeg_path,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", f"{min(out_fps, 24.0):.4f}",
            "-i", "pipe:0",
            "-vf", ",".join(vf_parts),
            "-loop", "0",
            str(output_path),
        ]
        return cmd, "gif_palette"

    if output_format == "webp":
        cmd = [
            ffmpeg_path,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", f"{min(out_fps, 30.0):.4f}",
            "-i", "pipe:0",
            "-c:v", "libwebp_anim",
            "-quality", "80",
            "-loop", "0",
            str(output_path),
        ]
        return cmd, "libwebp_anim"

    # Standard MP4 with HW or CPU H.264 / H.265 + direct audio copy
    pre_args, enc_args, enc_name = hardware.resolve_ffmpeg_encoder(
        requested=ffmpeg_accel,
        codec=codec,
        crf=crf,
        vaapi_device=vaapi_device,
    )
    cmd = [ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y"]
    cmd.extend(pre_args)
    cmd.extend(
        [
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", f"{out_fps:.6f}",
            "-i", "pipe:0",
        ]
    )
    if has_audio:
        cmd.extend(["-i", str(input_video_path), "-map", "0:v:0", "-map", "1:a:0?"])
    cmd.extend(enc_args)
    if has_audio:
        cmd.extend(["-c:a", "copy", "-shortest"])
    cmd.extend(["-movflags", "+faststart", str(output_path)])
    return cmd, enc_name


def process_video_streaming(
    input_path: Path,
    output_path: Path,
    hardware: HardwareManager,
    frame_processor: Callable[[np.ndarray], tuple[np.ndarray, int]],
    *,
    frame_step: int = 1,
    workers: int = 4,
    ffmpeg_accel: FFmpegAccelMode = "auto",
    ffmpeg_hw_decode: bool = True,
    vaapi_device: str | None = None,
    output_format: VideoOutputFormat = "mp4",
    video_codec: OutputCodec = "h264",
    video_crf: int = 20,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stream video frames through FFmpeg -> ThreadPoolExecutor -> HW FFmpeg encoder with zero disk PNGs."""
    ff = hardware.get_ffmpeg(vaapi_device)
    if not ff.ffmpeg_path:
        raise RuntimeError("FFmpeg není nainstalován v PATH.")

    meta = probe_video(input_path, hardware)
    step = max(1, int(frame_step))
    out_fps = max(1.0, meta.fps / step)

    # Ensure even width/height for H.264/H.265 hardware encoders
    even_w = meta.width - (meta.width % 2)
    even_h = meta.height - (meta.height % 2)
    if even_w < 2 or even_h < 2:
        raise ValueError(f"Neplatné rozlišení videa: {meta.width}x{meta.height}")

    expected_frames = max(1, (meta.nb_frames + step - 1) // step) if meta.nb_frames > 0 else 0

    # Try HW decode first if requested; transparently fallback to CPU decode on error
    hw_decode_args = hardware.resolve_ffmpeg_decode_args(
        ffmpeg_accel, ffmpeg_hw_decode, vaapi_device
    )

    last_error: Exception | None = None
    attempts = [hw_decode_args, []] if hw_decode_args else [[]]

    for attempt_idx, dec_hw_args in enumerate(attempts):
        used_hw_decode = " ".join(dec_hw_args) if dec_hw_args else "cpu"
        try:
            return _run_streaming_attempt(
                ffmpeg_path=ff.ffmpeg_path,
                input_path=input_path,
                output_path=output_path,
                meta=meta,
                even_w=even_w,
                even_h=even_h,
                step=step,
                out_fps=out_fps,
                expected_frames=expected_frames,
                dec_hw_args=dec_hw_args,
                used_hw_decode=used_hw_decode,
                frame_processor=frame_processor,
                workers=max(1, int(workers)),
                hardware=hardware,
                ffmpeg_accel=ffmpeg_accel,
                output_format=output_format,
                video_codec=video_codec,
                video_crf=video_crf,
                vaapi_device=vaapi_device,
                cancel_event=cancel_event,
                on_progress=on_progress,
            )
        except InterruptedError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt_idx == 0 and len(attempts) > 1:
                continue
            raise

    assert last_error is not None
    raise last_error


def _run_streaming_attempt(
    *,
    ffmpeg_path: str,
    input_path: Path,
    output_path: Path,
    meta: VideoMetadata,
    even_w: int,
    even_h: int,
    step: int,
    out_fps: float,
    expected_frames: int,
    dec_hw_args: list[str],
    used_hw_decode: str,
    frame_processor: Callable[[np.ndarray], tuple[np.ndarray, int]],
    workers: int,
    hardware: HardwareManager,
    ffmpeg_accel: FFmpegAccelMode,
    output_format: VideoOutputFormat,
    video_codec: OutputCodec,
    video_crf: int,
    vaapi_device: str | None,
    cancel_event: threading.Event | None,
    on_progress: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    vf_filters: list[str] = []
    if step > 1:
        vf_filters.append(f"select='not(mod(n\\,{step}))'")
    if even_w != meta.width or even_h != meta.height:
        vf_filters.append(f"crop={even_w}:{even_h}:0:0")

    dec_cmd = [ffmpeg_path, "-hide_banner", "-loglevel", "error"]
    dec_cmd.extend(dec_hw_args)
    dec_cmd.extend(["-i", str(input_path)])
    if vf_filters:
        dec_cmd.extend(["-vf", ",".join(vf_filters), "-fps_mode", "vfr"])
    dec_cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])

    enc_cmd, enc_name = _build_encoder_command(
        ffmpeg_path=ffmpeg_path,
        input_video_path=input_path,
        output_path=output_path,
        width=even_w,
        height=even_h,
        out_fps=out_fps,
        has_audio=meta.has_audio,
        output_format=output_format,
        hardware=hardware,
        ffmpeg_accel=ffmpeg_accel,
        codec=video_codec,
        crf=video_crf,
        vaapi_device=vaapi_device,
    )

    frame_bytes = even_w * even_h * 3
    dec_proc = subprocess.Popen(
        dec_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_bytes * 2,
    )
    enc_proc = subprocess.Popen(
        enc_cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_bytes * 2,
    )

    assert dec_proc.stdout is not None
    assert enc_proc.stdin is not None

    start_time = time.monotonic()
    last_emit = 0.0
    last_preview = 0.0
    processed_count = 0
    faces_total = 0
    frames_with_faces = 0
    max_inflight = max(2, workers * 2)
    inflight: deque[Future[tuple[np.ndarray, int]]] = deque()

    def _drain_one() -> None:
        nonlocal processed_count, faces_total, frames_with_faces, last_emit, last_preview
        fut = inflight.popleft()
        out_frame, swapped_n = fut.result()
        enc_proc.stdin.write(memoryview(np.ascontiguousarray(out_frame)))  # type: ignore[union-attr]
        processed_count += 1
        if swapped_n > 0:
            frames_with_faces += 1
            faces_total += swapped_n

        now = time.monotonic()
        if on_progress and (now - last_emit >= 0.25 or processed_count == 1):
            last_emit = now
            elapsed = max(0.001, now - start_time)
            fps_speed = processed_count / elapsed
            pct = (
                min(99.0, processed_count / expected_frames * 100.0)
                if expected_frames > 0
                else 0.0
            )
            eta = (
                max(0.0, (expected_frames - processed_count) / fps_speed)
                if expected_frames > 0 and fps_speed > 0.01
                else 0.0
            )
            payload: dict[str, Any] = {
                "stage": "processing",
                "progress": round(pct, 1),
                "processed_frames": processed_count,
                "total_frames": expected_frames,
                "frames_with_faces": frames_with_faces,
                "faces_swapped": faces_total,
                "fps_speed": round(fps_speed, 2),
                "eta_seconds": round(eta, 1),
                "decoder": used_hw_decode,
                "encoder": enc_name,
            }
            if now - last_preview >= 0.9 or processed_count == 1:
                last_preview = now
                payload["preview_frame"] = f"data:image/jpeg;base64,{_encode_preview_jpg_b64(out_frame)}"
            on_progress(payload)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Úloha byla zrušena uživatelem.")

                raw_buf = _read_exact_frame(dec_proc.stdout, frame_bytes)
                if raw_buf is None:
                    break

                frame = np.frombuffer(raw_buf, dtype=np.uint8).reshape((even_h, even_w, 3))
                inflight.append(pool.submit(frame_processor, frame))
                if len(inflight) >= max_inflight:
                    _drain_one()

            while inflight:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Úloha byla zrušena uživatelem.")
                _drain_one()

        enc_proc.stdin.close()
        dec_stderr = dec_proc.stderr.read().decode("utf-8", errors="ignore") if dec_proc.stderr else ""
        enc_stderr = enc_proc.stderr.read().decode("utf-8", errors="ignore") if enc_proc.stderr else ""
        dec_rc = dec_proc.wait()
        enc_rc = enc_proc.wait()

        if processed_count == 0:
            raise RuntimeError(f"FFmpeg dekodér nevrátil žádné snímky ({used_hw_decode}): {dec_stderr.strip()}")
        if enc_rc != 0:
            raise RuntimeError(f"FFmpeg enkodér ({enc_name}) selhal: {enc_stderr.strip()}")
        if dec_rc != 0 and processed_count < max(1, expected_frames // 2):
            raise RuntimeError(f"FFmpeg dekodér ({used_hw_decode}) skončil chybou: {dec_stderr.strip()}")

        elapsed = max(0.001, time.monotonic() - start_time)
        return {
            "processed_frames": processed_count,
            "total_frames": expected_frames or processed_count,
            "frames_with_faces": frames_with_faces,
            "faces_swapped": faces_total,
            "elapsed_seconds": round(elapsed, 2),
            "fps_speed": round(processed_count / elapsed, 2),
            "decoder": used_hw_decode,
            "encoder": enc_name,
            "width": even_w,
            "height": even_h,
            "fps": round(out_fps, 3),
        }

    except Exception:
        for proc in (dec_proc, enc_proc):
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3)
            except Exception:
                pass
        output_path.unlink(missing_ok=True)
        raise
