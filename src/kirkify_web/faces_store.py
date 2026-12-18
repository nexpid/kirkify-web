"""Persistent source faces library (bundled Kirks + custom uploaded images)."""

from __future__ import annotations

import json
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import AppConfig
from .engine import KirkifyEngine, average_source_faces

# High-res Kirk images from nexpid/intel-kirkify.py (>200KB) for HD average preset
HD_KIRK_IDS = ["kirk_0", "kirk_3", "kirk_5", "kirk_7"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class SourceFaceStore:
    """Manages default Kirk images and user-uploaded persistent source face images."""

    def __init__(self, config: AppConfig, engine: KirkifyEngine) -> None:
        self.config = config
        self.engine = engine
        self._lock = threading.RLock()
        self._meta_path = config.faces_dir / "library.json"
        self._custom_items: dict[str, dict[str, Any]] = self._load_meta()
        # In-memory cache of InsightFace raw Face objects per (source_id, face_index)
        self._face_cache: dict[str, list[Any]] = {}
        self._info_cache: dict[str, list[dict[str, Any]]] = {}

    def _load_meta(self) -> dict[str, dict[str, Any]]:
        if self._meta_path.exists():
            try:
                data = json.loads(self._meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    # Prune entries whose image file disappeared
                    return {
                        k: v
                        for k, v in data.items()
                        if (self.config.faces_dir / v.get("filename", "")).exists()
                    }
            except Exception:
                pass
        return {}

    def _save_meta(self) -> None:
        self._meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._custom_items, indent=2), encoding="utf-8")
        tmp.replace(self._meta_path)

    def invalidate_cache(self) -> None:
        with self._lock:
            self._face_cache.clear()
            self._info_cache.clear()

    def _builtin_kirks(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.config.kirks_dir.is_dir():
            return items
        for p in sorted(self.config.kirks_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            item_id = p.stem  # e.g., kirk_0
            size_kb = round(p.stat().st_size / 1024, 1)
            items.append(
                {
                    "id": item_id,
                    "name": item_id.replace("_", " ").title(),
                    "builtin": True,
                    "hd": item_id in HD_KIRK_IDS,
                    "size_kb": size_kb,
                    "image_url": f"/api/v1/faces/{item_id}/image",
                    "faces": self._info_cache.get(item_id),
                }
            )
        return items

    def list_sources(self) -> dict[str, Any]:
        with self._lock:
            builtins = self._builtin_kirks()
            customs = []
            for item_id, meta in self._custom_items.items():
                p = self.config.faces_dir / meta["filename"]
                if not p.exists():
                    continue
                customs.append(
                    {
                        "id": item_id,
                        "name": meta.get("name", item_id),
                        "builtin": False,
                        "hd": True,
                        "size_kb": round(p.stat().st_size / 1024, 1),
                        "created_at": meta.get("created_at", 0),
                        "image_url": f"/api/v1/faces/{item_id}/image",
                        "faces": self._info_cache.get(item_id) or meta.get("faces"),
                    }
                )
            customs.sort(key=lambda x: x.get("created_at", 0), reverse=True)
            return {
                "presets": [
                    {
                        "id": "kirk_hd_avg",
                        "name": "HD Kirk (Průměr nejlepších fotek)",
                        "description": "Zprůměruje embedding ze 4 ostrých HD fotek Kirka pro nejlepší věrnost.",
                        "source_ids": [b["id"] for b in builtins if b["hd"]] or [b["id"] for b in builtins],
                    },
                    {
                        "id": "kirk_random",
                        "name": "Náhodný Kirk (klasický režim)",
                        "description": "Vybere náhodnou fotku ze složky kirks/ jako v původním skriptu.",
                        "source_ids": [b["id"] for b in builtins],
                    },
                ],
                "builtins": builtins,
                "customs": customs,
            }

    def get_image_path(self, source_id: str) -> Path:
        # Check built-in kirks first
        for ext in IMAGE_EXTS:
            p = self.config.kirks_dir / f"{source_id}{ext}"
            if p.exists():
                return p
        with self._lock:
            meta = self._custom_items.get(source_id)
            if meta:
                p = self.config.faces_dir / meta["filename"]
                if p.exists():
                    return p
        raise FileNotFoundError(f"Zdrojový obrázek '{source_id}' neexistuje.")

    def add_custom_source(self, filename: str, content: bytes, name: str | None = None) -> dict[str, Any]:
        ext = Path(filename).suffix.lower()
        if ext not in IMAGE_EXTS:
            raise ValueError(f"Nepodporovaný formát obrázku: {ext}. Použij JPG, PNG nebo WebP.")

        # Validate image decodes cleanly
        arr = np.frombuffer(content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Nahraný soubor není validní obrázek.")

        item_id = f"custom_{uuid.uuid4().hex[:10]}"
        stored_name = f"{item_id}{ext}"
        dest = self.config.faces_dir / stored_name
        dest.write_bytes(content)

        display_name = (name or Path(filename).stem).strip() or item_id

        detected_public: list[dict[str, Any]] | None = None
        if self.engine.models.required_models_ready():
            try:
                infos = self.engine.detect_faces_info(img)
                detected_public = [info.to_public_dict() for info in infos]
                with self._lock:
                    self._info_cache[item_id] = detected_public
            except Exception:
                detected_public = None

        with self._lock:
            self._custom_items[item_id] = {
                "id": item_id,
                "name": display_name,
                "filename": stored_name,
                "created_at": time.time(),
                "faces": detected_public,
            }
            self._save_meta()

        return {
            "id": item_id,
            "name": display_name,
            "builtin": False,
            "hd": True,
            "size_kb": round(len(content) / 1024, 1),
            "image_url": f"/api/v1/faces/{item_id}/image",
            "faces": detected_public,
        }

    def delete_custom_source(self, source_id: str) -> None:
        with self._lock:
            meta = self._custom_items.pop(source_id, None)
            if not meta:
                raise FileNotFoundError(f"Vlastní zdroj '{source_id}' neexistuje.")
            self._face_cache.pop(source_id, None)
            self._info_cache.pop(source_id, None)
            p = self.config.faces_dir / meta["filename"]
            p.unlink(missing_ok=True)
            self._save_meta()

    def detect_source_faces(self, source_id: str) -> dict[str, Any]:
        path = self.get_image_path(source_id)
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Nelze načíst obrázek: {path}")
        h, w = img.shape[:2]
        infos = self.engine.detect_faces_info(img)
        public = [i.to_public_dict() for i in infos]
        with self._lock:
            self._info_cache[source_id] = public
            if source_id in self._custom_items:
                self._custom_items[source_id]["faces"] = public
                self._save_meta()
        return {
            "source_id": source_id,
            "width": w,
            "height": h,
            "faces": public,
        }

    def _get_raw_faces(self, source_id: str) -> list[Any]:
        with self._lock:
            cached = self._face_cache.get(source_id)
            if cached is not None:
                return cached
        path = self.get_image_path(source_id)
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Nelze načíst zdrojový obrázek: {source_id}")
        raw_faces = self.engine.detect_faces_raw(img)
        with self._lock:
            self._face_cache[source_id] = raw_faces
        return raw_faces

    def resolve_source_face(
        self,
        source_mode: str,
        source_selections: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, str]:
        """Resolve a user source selection into a ready InsightFace Face object + human label.

        source_mode:
          - "kirk_hd_avg": average embeddings across high-res Kirks
          - "kirk_random": pick random Kirk face
          - "selected": use one or more selected (source_id, face_index) entries (averages if >1)
        """
        if source_mode == "kirk_random":
            builtins = [b["id"] for b in self._builtin_kirks()]
            if not builtins:
                raise RuntimeError("Nenalezeny žádné výchozí Kirk obrázky v assets/kirks/.")
            random.shuffle(builtins)
            for sid in builtins:
                faces = self._get_raw_faces(sid)
                if faces:
                    return faces[0], f"Random ({sid})"
            raise RuntimeError("V žádném výchozím Kirk obrázku nebyl detekován obličej.")

        if source_mode == "kirk_hd_avg":
            builtins = [b["id"] for b in self._builtin_kirks()]
            hd_ids = [sid for sid in HD_KIRK_IDS if sid in builtins] or builtins
            collected = []
            for sid in hd_ids:
                faces = self._get_raw_faces(sid)
                if faces:
                    collected.append(faces[0])
            if not collected:
                raise RuntimeError("V žádném HD Kirk obrázku nebyl detekován obličej.")
            return average_source_faces(collected), f"HD Kirk Avg ({len(collected)} fotek)"

        # Custom / explicit selections
        if not source_selections:
            # Fallback to kirk_hd_avg
            return self.resolve_source_face("kirk_hd_avg")

        collected = []
        labels = []
        for sel in source_selections:
            sid = sel["source_id"]
            fidx = int(sel.get("face_index", 0))
            faces = self._get_raw_faces(sid)
            if not faces:
                continue
            fidx = max(0, min(len(faces) - 1, fidx))
            collected.append(faces[fidx])
            labels.append(f"{sid}#{fidx}")

        if not collected:
            raise RuntimeError("Ve vybraných zdrojových obrázcích nebyl detekován žádný obličej.")

        if len(collected) == 1:
            return collected[0], labels[0]
        return average_source_faces(collected), f"Avg ({len(collected)} obličejů)"
