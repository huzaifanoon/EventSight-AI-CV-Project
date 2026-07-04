"""Crowd density, heatmap, and space utilization analytics for EventSight."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

TEAL = np.array([0, 180, 166], dtype=np.float32)
CORAL = np.array([232, 87, 42], dtype=np.float32)
SAFE_COLOR = "#00B4A6"
MODERATE_COLOR = "#F5A623"
OVER_CROWDED_COLOR = "#E8572A"


def calculate_crowd_density(
    person_count: int,
    image_area_pixels: int,
    avg_person_area: int = 3000,
) -> dict[str, float | int | str]:
    """Calculate crowd density metrics from people count and image area."""
    if image_area_pixels <= 0:
        raise ValueError("image_area_pixels must be greater than 0.")
    if avg_person_area <= 0:
        raise ValueError("avg_person_area must be greater than 0.")

    density_per_sqm = person_count / (image_area_pixels / 1000.0)
    if density_per_sqm < 0.05:
        density_label = "Low"
    elif density_per_sqm <= 0.15:
        density_label = "Medium"
    else:
        density_label = "High"

    density_score = min(100.0, density_per_sqm / 0.2 * 100.0)
    capacity_estimate = max(1, int(image_area_pixels / avg_person_area))
    occupancy_pct = person_count / capacity_estimate * 100.0

    return {
        "density_per_sqm": float(density_per_sqm),
        "density_label": density_label,
        "density_score": float(density_score),
        "capacity_estimate": capacity_estimate,
        "occupancy_pct": float(occupancy_pct),
    }


def generate_heatmap(
    person_boxes: list[list[int]],
    image_shape: tuple[int, ...],
) -> np.ndarray:
    """Generate a teal-to-coral RGBA heatmap from person bounding boxes."""
    if len(image_shape) < 2:
        raise ValueError("image_shape must include height and width.")

    height, width = image_shape[:2]
    heatmap_rgba = np.zeros((height, width, 4), dtype=np.uint8)

    if not person_boxes or height <= 0 or width <= 0:
        return heatmap_rgba

    heat = np.zeros((height, width), dtype=np.float32)
    for box in person_boxes:
        x1, y1, x2, y2 = _clip_box(box, width, height)
        if x2 <= x1 or y2 <= y1:
            continue

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        box_area = max(1, (x2 - x1) * (y2 - y1))
        heat[center_y, center_x] += np.sqrt(box_area)

    if not np.any(heat):
        return heatmap_rgba

    heat = gaussian_filter(heat, sigma=40)
    max_heat = float(heat.max())
    if max_heat <= 0:
        return heatmap_rgba

    normalized = np.clip(heat / max_heat, 0.0, 1.0)
    colors = TEAL * (1.0 - normalized[..., None]) + CORAL * normalized[..., None]
    alpha = (normalized * 200).astype(np.uint8)

    heatmap_rgba[..., :3] = colors.astype(np.uint8)
    heatmap_rgba[..., 3] = alpha
    return heatmap_rgba


def calculate_safety_level(
    person_count: int,
    space_utilization: float,
    density_score: float,
    raw_person_count: int | None = None,
    count_method: str = "yolo_boxes",
    crowd_estimation: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Estimate operational safety from visible people, density, and crowd-zone usage.

    The label is intentionally conservative. A high pixel-density proxy alone should
    not mark a normal crowded photo as an emergency-level overcrowded scene.
    """
    raw_count = int(raw_person_count if raw_person_count is not None else person_count)
    method = str(count_method or "yolo_boxes")
    estimation = crowd_estimation or {}
    coverage_pct = float(estimation.get("coverage_pct", 0.0) or 0.0)
    small_person_area_ratio = float(estimation.get("small_person_area_ratio", 1.0) or 1.0)
    dense_estimate = method == "dense_crowd_estimate"

    overcrowded = (
        (
            dense_estimate
            and person_count >= 1200
            and coverage_pct >= 55.0
            and small_person_area_ratio <= 0.0018
        )
        or (raw_count >= 650 and coverage_pct >= 70.0)
        or (space_utilization >= 70.0 and density_score >= 75.0 and raw_count >= 250)
    )
    if overcrowded:
        return {
            "level": "Overcrowded",
            "level_color": OVER_CROWDED_COLOR,
            "criteria": "Dense estimate above 1200 people, very high crowd coverage, or high utilized crowd-zone pressure.",
            "recommendation": (
                "Open overflow areas or redirect attendee flow to reduce congestion."
            ),
        }

    crowded = (
        person_count >= 250
        or raw_count >= 180
        or space_utilization >= 35.0
        or (density_score >= 70.0 and raw_count >= 80)
    )
    if crowded:
        return {
            "level": "Crowded",
            "level_color": MODERATE_COLOR,
            "criteria": "Busy scene with many detected people, but not enough dense/occluded pressure for Overcrowded.",
            "recommendation": (
                "Monitor crowd movement, keep walkways open, and watch for local bottlenecks."
            ),
        }

    if density_score >= 35.0 or raw_count >= 40 or space_utilization >= 15.0:
        return {
            "level": "Moderate",
            "level_color": MODERATE_COLOR,
            "criteria": "Some crowd pressure is present, but circulation risk appears manageable.",
            "recommendation": (
                "Maintain active monitoring and keep entrance, exit, and aisle areas clear."
            ),
        }

    return {
        "level": "Safe",
        "level_color": SAFE_COLOR,
        "criteria": "Low crowd pressure across people count and utilization signals.",
        "recommendation": (
            "Maintain current crowd flow and continue routine venue monitoring."
        ),
    }


def overlay_heatmap(base_image_np: np.ndarray, heatmap_rgba: np.ndarray) -> np.ndarray:
    """Blend an RGBA heatmap onto a BGR base image."""
    if not isinstance(base_image_np, np.ndarray):
        raise TypeError("base_image_np must be a numpy array.")
    if base_image_np.ndim != 3 or base_image_np.shape[2] != 3:
        raise ValueError("base_image_np must be a BGR image with shape (H, W, 3).")
    if heatmap_rgba.shape[:2] != base_image_np.shape[:2] or heatmap_rgba.shape[2] != 4:
        raise ValueError("heatmap_rgba must have shape (H, W, 4) matching base image.")

    heatmap_bgr = cv2.cvtColor(heatmap_rgba[..., :3], cv2.COLOR_RGB2BGR)
    alpha = heatmap_rgba[..., 3:4].astype(np.float32) / 255.0
    blended = (
        base_image_np.astype(np.float32) * (1.0 - alpha)
        + heatmap_bgr.astype(np.float32) * alpha
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def generate_summary_stats(
    detection_results: dict[str, Any],
    segmentation_results: dict[str, Any],
    analytics_results: dict[str, Any],
) -> dict[str, Any]:
    """Combine pipeline results into display stats and SceneChat context."""
    safety = analytics_results.get("safety", {})
    density = analytics_results.get("density", analytics_results)

    return {
        "person_count": int(detection_results.get("person_count", 0)),
        "raw_person_count": int(
            detection_results.get(
                "raw_person_count",
                detection_results.get("person_count", 0),
            )
        ),
        "count_method": detection_results.get("count_method", "yolo_boxes"),
        "crowd_estimation": detection_results.get("crowd_estimation", {}),
        "object_counts": detection_results.get("object_counts", {}),
        "space_utilization": float(
            segmentation_results.get("space_utilization", 0.0) or 0.0
        ),
        "num_segments": int(segmentation_results.get("num_segments", 0)),
        "raw_num_segments": int(segmentation_results.get("raw_num_segments", 0)),
        "vqa_answers": analytics_results.get("vqa_answers", {}),
        "crowd_density_label": density.get("density_label", "Unknown"),
        "safety_level": safety.get("level", "Unknown"),
        "density_per_sqm": float(density.get("density_per_sqm", 0.0) or 0.0),
        "density_score": float(density.get("density_score", 0.0) or 0.0),
        "capacity_estimate": int(density.get("capacity_estimate", 0) or 0),
        "occupancy_pct": float(density.get("occupancy_pct", 0.0) or 0.0),
        "safety_color": safety.get("level_color", ""),
        "safety_criteria": safety.get("criteria", ""),
        "safety_recommendation": safety.get("recommendation", ""),
        "largest_zone_area": float(
            segmentation_results.get("largest_zone_area", 0.0) or 0.0
        ),
        "fps_estimate": float(detection_results.get("fps_estimate", 0.0) or 0.0),
    }


def _clip_box(box: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(value) for value in box]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    return x1, y1, x2, y2
