"""Shared EventSight helper functions."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "output" / "reports"
VQA_CACHE_DIR = PROJECT_ROOT / "output" / "vqa_cache"


def numpy_bgr_to_pil(image_np: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR numpy image to a RGB PIL image."""
    _validate_image_array(image_np)
    image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image_rgb)


def pil_to_numpy_bgr(image_pil: Image.Image) -> np.ndarray:
    """Convert a PIL image to an OpenCV BGR numpy array."""
    if not isinstance(image_pil, Image.Image):
        raise TypeError("image_pil must be a PIL.Image.Image instance.")
    image_rgb = np.array(image_pil.convert("RGB"))
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def resize_for_display(image_np: np.ndarray, max_width: int = 800) -> np.ndarray:
    """Resize an image to a maximum display width while preserving aspect ratio."""
    _validate_image_array(image_np)
    if max_width <= 0:
        raise ValueError("max_width must be greater than 0.")

    height, width = image_np.shape[:2]
    if width <= max_width:
        return image_np.copy()

    scale = max_width / width
    new_size = (max_width, int(height * scale))
    return cv2.resize(image_np, new_size, interpolation=cv2.INTER_AREA)


def save_temp_image(image_np: np.ndarray, suffix: str = ".jpg") -> str:
    """Save a numpy image to a temporary file and return the file path."""
    _validate_image_array(image_np)
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    handle.close()

    success = cv2.imwrite(handle.name, image_np)
    if not success:
        raise RuntimeError(f"Could not save temporary image to {handle.name}.")
    return handle.name


def format_number(n: int | float) -> str:
    """Format a number with comma separators."""
    return f"{n:,.0f}" if isinstance(n, float) and n.is_integer() else f"{n:,}"


def get_density_color(density_label: str) -> str:
    """Return the EventSight color for a density label."""
    return {
        "Low": "#00B4A6",
        "Medium": "#F5A623",
        "High": "#E8572A",
    }.get(str(density_label), "#8B92A5")


def ensure_output_dirs() -> None:
    """Create EventSight output directories if they are missing."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    VQA_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _validate_image_array(image_np: np.ndarray) -> None:
    if not isinstance(image_np, np.ndarray):
        raise TypeError("image_np must be a numpy array.")
    if image_np.ndim != 3 or image_np.shape[2] != 3:
        raise ValueError("image_np must have shape (H, W, 3).")
