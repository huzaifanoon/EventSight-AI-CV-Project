"""Load prebaked SAM and BLIP-2 results for EventSight samples."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "output" / "vqa_cache"
MANIFEST_PATH = CACHE_DIR / "manifest.json"


def get_cache_key(image_np: np.ndarray) -> str:
    """Return the md5 key for the JPEG-encoded BGR image content."""
    if not isinstance(image_np, np.ndarray):
        raise TypeError("image_np must be a numpy array.")
    success, encoded = cv2.imencode(".jpg", image_np)
    if not success:
        raise RuntimeError("Could not encode image for cache key.")
    return hashlib.md5(encoded.tobytes()).hexdigest()


def is_cached(cache_key: str) -> bool:
    """Return True when both SAM and BLIP-2 cache files exist."""
    return _vqa_path(cache_key).exists() and _sam_path(cache_key).exists()


def load_vqa_cache(cache_key: str) -> dict[str, str]:
    """Load cached BLIP-2 answers."""
    return json.loads(_vqa_path(cache_key).read_text(encoding="utf-8"))


def load_sam_cache(cache_key: str) -> dict[str, Any]:
    """Load cached SAM summary and overlay image."""
    data = json.loads(_sam_path(cache_key).read_text(encoding="utf-8"))
    overlay_image = cv2.imread(str(_sam_overlay_path(cache_key)))
    if overlay_image is None:
        raise RuntimeError(f"Could not load cached SAM overlay for key {cache_key}.")

    return {
        "num_segments": int(data.get("num_segments", 0)),
        "raw_num_segments": int(data.get("raw_num_segments", data.get("num_segments", 0))),
        "space_utilization": float(data.get("space_utilization", 0.0) or 0.0),
        "largest_zone_area": float(data.get("largest_zone_area", 0.0) or 0.0),
        "overlay_image": overlay_image,
        "masks": [],
    }


def load_manifest() -> dict[str, Any]:
    """Load the prebake manifest, or return an empty dict if it is missing."""
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def get_cached_filename_map() -> dict[str, str]:
    """Return {filename: cache_key} from the prebake manifest."""
    manifest = load_manifest()
    return {
        filename: str(info.get("cache_key", ""))
        for filename, info in manifest.items()
        if isinstance(info, dict) and info.get("cache_key")
    }


def _vqa_path(cache_key: str) -> Path:
    return CACHE_DIR / f"{cache_key}_vqa.json"


def _sam_path(cache_key: str) -> Path:
    return CACHE_DIR / f"{cache_key}_sam.json"


def _sam_overlay_path(cache_key: str) -> Path:
    return CACHE_DIR / f"{cache_key}_sam_overlay.jpg"
