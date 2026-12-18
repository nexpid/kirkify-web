"""Integration tests for Kirkify Web API, auth, source library, and FFmpeg streaming pipeline."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from kirkify_web.api import AppContainer, create_app
from kirkify_web.config import AppConfig
from kirkify_web.video import extract_video_frame, probe_video, process_video_streaming


@pytest.fixture()
def temp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KIRKIFY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KIRKIFY_API_KEY", "")
    return tmp_path


@pytest.fixture()
def client(temp_env: Path):
    cfg = AppConfig()
    container = AppContainer(cfg)
    app = create_app(container)
    with TestClient(app) as c:
        yield c


def _make_sample_png() -> bytes:
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :] = (40, 120, 200)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_and_ui(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    assert "Kirkify Web" in r.text

    h = client.get("/api/v1/health")
    assert h.status_code == 200
    data = h.json()
    assert data["status"] == "ok"
    assert data["auth_required"] is False


def test_optional_api_key_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KIRKIFY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KIRKIFY_API_KEY", "super-secret-token")
    app = create_app(AppContainer(AppConfig()))
    with TestClient(app) as c:
        # Health and auth status stay reachable
        assert c.get("/api/v1/health").status_code == 200
        st = c.get("/api/v1/auth/status").json()
        assert st == {"auth_required": True, "authenticated": False}

        # Protected endpoints reject missing/wrong key
        assert c.get("/api/v1/settings").status_code == 401
        assert c.get("/api/v1/settings", headers={"X-API-Key": "wrong"}).status_code == 401

        # Header, Bearer, and query param all work
        assert c.get("/api/v1/settings", headers={"X-API-Key": "super-secret-token"}).status_code == 200
        assert (
            c.get("/api/v1/settings", headers={"Authorization": "Bearer super-secret-token"}).status_code
            == 200
        )
        assert c.get("/api/v1/settings?api_key=super-secret-token").status_code == 200


def test_settings_persistence(client: TestClient):
    r = client.patch(
        "/api/v1/settings",
        json={"enhancer": "gpen_bfr_512", "enhancer_blend": 0.65, "video_crf": 18},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["enhancer"] == "gpen_bfr_512"
    assert body["enhancer_blend"] == pytest.approx(0.65)
    assert body["video_crf"] == 18

    r2 = client.get("/api/v1/settings")
    assert r2.status_code == 200
    assert r2.json()["enhancer"] == "gpen_bfr_512"


def test_models_and_hardware_endpoints(client: TestClient):
    m = client.get("/api/v1/models")
    assert m.status_code == 200
    ids = {item["id"] for item in m.json()["models"]}
    assert {"buffalo_l", "inswapper_128", "gfpgan_1.4", "gpen_bfr_512"} <= ids

    hw = client.get("/api/v1/hardware")
    assert hw.status_code == 200
    hw_data = hw.json()
    assert "onnx" in hw_data and "ffmpeg" in hw_data


def test_source_faces_library_crud(client: TestClient):
    initial = client.get("/api/v1/faces").json()
    assert len(initial["builtins"]) == 8
    assert len(initial["presets"]) == 2

    # Upload a custom source photo
    png_bytes = _make_sample_png()
    up = client.post(
        "/api/v1/faces",
        files={"file": ("my_face.png", png_bytes, "image/png")},
        data={"name": "Moje Fotka"},
    )
    assert up.status_code == 200
    created = up.json()
    assert created["name"] == "Moje Fotka"
    src_id = created["id"]

    # Fetch image back
    img_resp = client.get(f"/api/v1/faces/{src_id}/image")
    assert img_resp.status_code == 200

    # Delete custom source
    dl = client.delete(f"/api/v1/faces/{src_id}")
    assert dl.status_code == 200
    assert client.get(f"/api/v1/faces/{src_id}/image").status_code == 404


def test_ephemeral_media_upload_and_delete(client: TestClient):
    png_bytes = _make_sample_png()
    up = client.post(
        "/api/v1/media",
        files={"file": ("target.png", png_bytes, "image/png")},
    )
    assert up.status_code == 200
    media = up.json()
    assert media["kind"] == "image"
    assert media["width"] == 128 and media["height"] == 128

    assert client.get(f"/api/v1/media/{media['id']}").status_code == 200
    assert client.delete(f"/api/v1/media/{media['id']}").status_code == 200
    assert client.get(f"/api/v1/media/{media['id']}").status_code == 404


def test_ffmpeg_in_memory_streaming_pipeline(temp_env: Path):
    cfg = AppConfig()
    container = AppContainer(cfg)
    ff = container.hardware.get_ffmpeg()
    if not ff.available or not ff.ffmpeg_path:
        pytest.skip("FFmpeg není nainstalován")

    in_video = temp_env / "sample.mp4"
    out_mp4 = temp_env / "out.mp4"
    out_gif = temp_env / "out.gif"

    # Generate a tiny 1-second synthetic test video with audio
    subprocess.run(
        [
            ff.ffmpeg_path,
            "-y",
            "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=15",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(in_video),
        ],
        check=True,
    )

    meta = probe_video(in_video, container.hardware)
    assert meta.width == 320 and meta.height == 240
    assert meta.has_audio is True

    frame = extract_video_frame(in_video, 0.3, container.hardware)
    assert frame.shape == (240, 320, 3)

    # Stream through in-memory pipeline with simple tint processor (no AI model needed)
    def tint(img: np.ndarray) -> tuple[np.ndarray, int]:
        out = img.copy()
        out[:, :, 2] = np.clip(out[:, :, 2].astype(np.int16) + 20, 0, 255).astype(np.uint8)
        return out, 1

    stats = process_video_streaming(
        input_path=in_video,
        output_path=out_mp4,
        hardware=container.hardware,
        frame_processor=tint,
        frame_step=1,
        workers=2,
        ffmpeg_accel="cpu",
        ffmpeg_hw_decode=False,
        output_format="mp4",
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000
    assert stats["processed_frames"] >= 10
    assert stats["faces_swapped"] == stats["processed_frames"]

    # Also verify GIF output
    gif_stats = process_video_streaming(
        input_path=in_video,
        output_path=out_gif,
        hardware=container.hardware,
        frame_processor=tint,
        frame_step=2,
        workers=2,
        ffmpeg_accel="cpu",
        ffmpeg_hw_decode=False,
        output_format="gif",
    )
    assert out_gif.exists() and out_gif.stat().st_size > 1000
    assert gif_stats["processed_frames"] >= 5
