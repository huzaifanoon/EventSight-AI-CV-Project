"""Meta SAM zone segmentation helpers for EventSight."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SAM_CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
SAM_CHECKPOINT_PATH = MODELS_DIR / "sam_vit_b.pth"


class SceneSegmenter:
    """Segment event venue zones with Meta's Segment Anything Model."""

    PALETTE = [
        (166, 180, 0),
        (42, 87, 232),
        (151, 166, 32),
        (76, 111, 215),
        (119, 152, 64),
        (94, 127, 197),
    ]
    ALPHA = 0.4

    def __init__(self) -> None:
        try:
            from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        except ImportError as exc:
            raise ImportError(
                "segment_anything is required for scene segmentation. Install it with "
                "`pip install git+https://github.com/facebookresearch/segment-anything.git` "
                "or run `pip install -r requirements.txt` from the EventSight project."
            ) from exc

        self.checkpoint_path = self._ensure_checkpoint()

        try:
            sam = sam_model_registry["vit_b"](checkpoint=str(self.checkpoint_path))
            self.mask_generator = SamAutomaticMaskGenerator(
                model=sam,
                points_per_side=16,
                pred_iou_thresh=0.86,
                stability_score_thresh=0.92,
                min_mask_region_area=500,
            )
        except Exception as exc:
            logger.exception("Failed to load SAM model from %s", self.checkpoint_path)
            raise RuntimeError(
                "Could not load SAM vit_b model. Verify the checkpoint downloaded "
                f"correctly at {self.checkpoint_path}."
            ) from exc

    def segment_zones(
        self,
        image_np: np.ndarray,
        person_boxes: list[list[int]] | None = None,
    ) -> dict[str, Any]:
        """Segment crowd-related zones in a BGR image and return analytics.

        SAM segments everything it sees: roads, walls, trees, buildings, and people.
        For EventSight's crowd analysis we keep only masks that substantially overlap
        expanded person detections, so empty roads are not reported as utilized zones.
        """
        self._validate_image(image_np)

        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        raw_masks = self.mask_generator.generate(image_rgb)
        crowd_mask = self._build_crowd_mask(person_boxes or [], image_np.shape)
        masks = self._filter_crowd_masks(raw_masks, crowd_mask)
        overlay_image = self.create_zone_overlay(image_np, masks)
        space_utilization = self.calculate_space_utilization(masks, image_np.shape)
        total_pixels = float(image_np.shape[0] * image_np.shape[1])
        largest_zone_area = (
            max((float(mask.get("area", 0)) for mask in masks), default=0.0)
            / total_pixels
            * 100.0
        )

        return {
            "masks": masks,
            "num_segments": len(masks),
            "raw_num_segments": len(raw_masks),
            "overlay_image": overlay_image,
            "space_utilization": space_utilization,
            "largest_zone_area": largest_zone_area,
        }

    def create_zone_overlay(
        self,
        image_np: np.ndarray,
        masks: list[dict[str, Any]],
    ) -> np.ndarray:
        """Create a transparent colored overlay with 1px zone borders."""
        self._validate_image(image_np)

        overlay = image_np.copy()
        color_layer = image_np.copy()

        zone_contours: list[tuple[list[np.ndarray], tuple[int, int, int]]] = []

        for index, mask_data in enumerate(masks):
            segmentation = mask_data.get("segmentation")
            if segmentation is None:
                continue

            mask = np.asarray(segmentation, dtype=bool)
            color = self.PALETTE[index % len(self.PALETTE)]
            color_layer[mask] = color

            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            zone_contours.append((contours, color))

        blended = cv2.addWeighted(color_layer, self.ALPHA, overlay, 1 - self.ALPHA, 0)
        for contours, color in zone_contours:
            cv2.drawContours(blended, contours, contourIdx=-1, color=color, thickness=1)
        return blended

    def calculate_space_utilization(
        self,
        masks: list[dict[str, Any]],
        image_shape: tuple[int, ...],
    ) -> float:
        """Calculate percent of image pixels covered by one or more SAM masks."""
        if len(image_shape) < 2:
            raise ValueError("image_shape must include height and width.")

        height, width = image_shape[:2]
        total_pixels = height * width
        if total_pixels == 0:
            return 0.0

        combined_mask = np.zeros((height, width), dtype=bool)
        for mask_data in masks:
            segmentation = mask_data.get("segmentation")
            if segmentation is None:
                continue
            mask = np.asarray(segmentation, dtype=bool)
            if mask.shape != combined_mask.shape:
                logger.warning(
                    "Skipping mask with shape %s for image shape %s",
                    mask.shape,
                    combined_mask.shape,
                )
                continue
            combined_mask |= mask

        return float(combined_mask.sum() / total_pixels * 100.0)

    @staticmethod
    def _build_crowd_mask(
        person_boxes: list[list[int]],
        image_shape: tuple[int, ...],
    ) -> np.ndarray:
        height, width = image_shape[:2]
        mask = np.zeros((height, width), dtype=bool)
        for box in person_boxes:
            x1, y1, x2, y2 = [int(value) for value in box]
            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            box_width = x2 - x1
            box_height = y2 - y1
            pad_x = int(box_width * 0.35)
            pad_y = int(box_height * 0.45)
            ex1 = max(0, x1 - pad_x)
            ey1 = max(0, y1 - pad_y)
            ex2 = min(width, x2 + pad_x)
            ey2 = min(height, y2 + pad_y)
            mask[ey1:ey2, ex1:ex2] = True
        return mask

    @staticmethod
    def _filter_crowd_masks(
        masks: list[dict[str, Any]],
        crowd_mask: np.ndarray,
    ) -> list[dict[str, Any]]:
        if crowd_mask.size == 0 or not np.any(crowd_mask):
            return []

        filtered: list[dict[str, Any]] = []
        for mask_data in masks:
            segmentation = mask_data.get("segmentation")
            if segmentation is None:
                continue
            mask = np.asarray(segmentation, dtype=bool)
            if mask.shape != crowd_mask.shape:
                continue

            mask_area = int(mask.sum())
            if mask_area <= 0:
                continue
            overlap = int(np.logical_and(mask, crowd_mask).sum())
            overlap_ratio = overlap / mask_area

            if overlap_ratio >= 0.12:
                filtered.append(mask_data)
        return filtered

    def _ensure_checkpoint(self) -> Path:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if SAM_CHECKPOINT_PATH.exists():
            return SAM_CHECKPOINT_PATH

        logger.info("Downloading SAM checkpoint to %s", SAM_CHECKPOINT_PATH)
        print(f"Downloading SAM checkpoint to {SAM_CHECKPOINT_PATH}...")
        urllib.request.urlretrieve(
            SAM_CHECKPOINT_URL,
            SAM_CHECKPOINT_PATH,
            reporthook=self._download_progress,
        )
        print()
        return SAM_CHECKPOINT_PATH

    @staticmethod
    def _download_progress(block_count: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = block_count * block_size
        percent = min(100.0, downloaded / total_size * 100.0)
        print(f"\rSAM checkpoint download: {percent:5.1f}%", end="")

    @staticmethod
    def _validate_image(image_np: np.ndarray) -> None:
        if not isinstance(image_np, np.ndarray):
            raise TypeError("image_np must be a numpy array in BGR format.")
        if image_np.ndim != 3 or image_np.shape[2] != 3:
            raise ValueError("image_np must be a BGR image with shape (H, W, 3).")
