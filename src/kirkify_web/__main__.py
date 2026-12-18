"""CLI entry point: `kirkify-web serve | download-models | check-hw`."""

from __future__ import annotations

import argparse
import json
import os
import sys

import uvicorn

from .config import AppConfig
from .hardware import HardwareManager
from .models import MODEL_REGISTRY, ModelManager


def _cmd_serve(args: argparse.Namespace) -> int:
    if args.data_dir:
        os.environ["KIRKIFY_DATA_DIR"] = args.data_dir
    if args.api_key is not None:
        os.environ["KIRKIFY_API_KEY"] = args.api_key
    if args.host:
        os.environ["KIRKIFY_HOST"] = args.host
    if args.port:
        os.environ["KIRKIFY_PORT"] = str(args.port)

    cfg = AppConfig()
    print(f"Kirkify Web server starting on http://{cfg.host}:{cfg.port}")
    print(f"Data dir: {cfg.data_dir}")
    if cfg.api_key:
        print("API Key auth: ENABLED (KIRKIFY_API_KEY)")
    else:
        print("API Key auth: disabled (open LAN mode)")

    uvicorn.run(
        "kirkify_web.api:create_app",
        factory=True,
        host=cfg.host,
        port=cfg.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def _cmd_download_models(args: argparse.Namespace) -> int:
    if args.data_dir:
        os.environ["KIRKIFY_DATA_DIR"] = args.data_dir
    cfg = AppConfig()
    mgr = ModelManager(cfg)

    targets: list[str]
    if args.all:
        targets = list(MODEL_REGISTRY.keys())
    elif args.models:
        targets = args.models
    else:
        # Required + recommended HD enhancer (GFPGAN 1.4)
        targets = ["buffalo_l", "inswapper_128", "gfpgan_1.4"]

    for mid in targets:
        if mid not in MODEL_REGISTRY:
            print(f"[ERROR] Neznámý model: {mid}. Dostupné: {', '.join(MODEL_REGISTRY)}", file=sys.stderr)
            return 1
        if mgr.is_installed(mid):
            print(f"[OK] {mid} už je stažený ({mgr.get_model_path(mid)})")
            continue
        spec = MODEL_REGISTRY[mid]
        print(f"[DOWNLOAD] {spec.name} (~{spec.size_mb} MB)...")

        def _prog(pct: float, speed: float) -> None:
            print(f"\r  {pct:5.1f}%  ({speed:5.1f} MB/s)", end="", flush=True)

        mgr.download_sync(mid, progress_cb=_prog)
        print(f"\r  100.0%  Hotovo -> {mgr.get_model_path(mid)}")

    return 0


def _cmd_check_hw(args: argparse.Namespace) -> int:
    if args.data_dir:
        os.environ["KIRKIFY_DATA_DIR"] = args.data_dir
    cfg = AppConfig()
    hw = HardwareManager(vaapi_device=cfg.get_settings().vaapi_device)
    report = hw.detect_all(force=True)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    onnx = report["onnx"]
    ff = report["ffmpeg"]
    plat = report["platform"]
    print(f"Platform: {plat['os']} {plat['arch']} | Python {plat['python']} | CPUs: {plat['cpu_count']}")
    print(f"ONNX Runtime: {'v' + onnx['version'] if onnx['available'] else 'NOT INSTALLED'}")
    print(f"  Providers: {onnx['available_providers']}")
    print(f"  Recommended AI mode: {onnx['recommended_mode']}")
    for note in onnx.get("notes", []):
        print(f"  Note: {note}")
    print(f"FFmpeg: {ff['version'] if ff['available'] else 'NOT FOUND'}")
    print(f"  HW accels: {ff['hwaccels']}")
    print(f"  Working encoders: {ff['working_encoders']}")
    print(f"  VAAPI device: {ff['vaapi_device']}")
    print(f"  Recommended FFmpeg accel: {ff['recommended_accel']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kirkify-web",
        description="HD Kirkify Web Server & API (NVIDIA / Intel / AMD accelerated)",
    )
    sub = parser.add_subparsers(dest="command")

    # serve (default when no subcommand given)
    p_serve = sub.add_parser("serve", help="Spustit web server (výchozí na 0.0.0.0:5475)")
    p_serve.add_argument("--host", default=None, help="Bind adresa (výchozí 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=None, help="Port (výchozí 5475)")
    p_serve.add_argument("--data-dir", default=None, help="Složka pro modely, knihovnu obličejů a config")
    p_serve.add_argument("--api-key", default=None, help="Volitelný API klíč pro zabezpečení")
    p_serve.add_argument("--reload", action="store_true", help="Auto-reload pro vývoj")
    p_serve.set_defaults(func=_cmd_serve)

    # download-models
    p_dl = sub.add_parser("download-models", help="Stáhnout AI modely z příkazové řádky")
    p_dl.add_argument("models", nargs="*", help=f"Konkrétní modely: {', '.join(MODEL_REGISTRY)}")
    p_dl.add_argument("--all", action="store_true", help="Stáhnout všechny modely včetně obou HD enhancerů")
    p_dl.add_argument("--data-dir", default=None)
    p_dl.set_defaults(func=_cmd_download_models)

    # check-hw
    p_hw = sub.add_parser("check-hw", help="Otestovat dostupnou AI (ONNX) a FFmpeg HW akceleraci")
    p_hw.add_argument("--json", action="store_true", help="Vypsat výstup jako JSON")
    p_hw.add_argument("--data-dir", default=None)
    p_hw.set_defaults(func=_cmd_check_hw)

    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        # Default to `serve` when user runs just `kirkify-web`
        return _cmd_serve(p_serve.parse_args([]))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
