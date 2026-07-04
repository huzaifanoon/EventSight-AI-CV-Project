"""YOLOv8 person and object detection helpers for EventSight."""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class EventDetector:
    """YOLOv8 detector for people and COCO objects in event images.

    The class is intentionally lightweight and cache-friendly:

    @st.cache_resource
    def get_detector():
        return EventDetector()
    """

    PERSON_COLOR = (166, 180, 0)
    OBJECT_COLOR = (42, 87, 232)
    ESTIMATE_COLOR = (42, 87, 232)
    BOX_THICKNESS = 2
    FONT_SCALE = 0.6

    def __init__(
        self,
        model_size: str = "n",
        confidence: float = 0.4,
        image_size: int = 1280,
        count_mode: str = "auto",
    ) -> None:
        self.model_size = model_size
        self.confidence = confidence
        self.image_size = image_size
        self.count_mode = count_mode
        self.model_name = f"yolov8{model_size}.pt"

        try:
            self.model = YOLO(self.model_name)
        except Exception as exc:
            logger.exception("Failed to load YOLOv8 model: %s", self.model_name)
            raise RuntimeError(
                "Could not load YOLOv8 model "
                f"'{self.model_name}'. Check your internet connection for the "
                "initial auto-download and verify ultralytics is installed."
            ) from exc

        self.class_names = self.model.names

    def detect(self, image_np: np.ndarray) -> dict[str, Any]:
        """Detect people and objects in a BGR image.

        Args:
            image_np: OpenCV-style BGR image as a numpy array.

        Returns:
            Detection summary with counts, boxes, annotated image, and FPS.
        """
        self._validate_image(image_np)

        start_time = time.time()
        inference_results = self.model.predict(
            source=image_np,
            conf=self.confidence,
            imgsz=self.image_size,
            verbose=False,
        )
        object_detections: list[dict[str, Any]] = []
        full_image_person_detections: list[dict[str, Any]] = []
        object_counter: Counter[str] = Counter()

        result = inference_results[0] if inference_results else None
        if result is not None and result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                class_name = self._get_class_name(class_id)
                confidence = float(box.conf[0].item())
                bbox = [int(round(value)) for value in box.xyxy[0].tolist()]

                detection = {
                    "class": class_name,
                    "confidence": confidence,
                    "bbox": bbox,
                }
                if class_name == "person":
                    full_image_person_detections.append(detection)
                else:
                    object_counter[class_name] += 1
                    object_detections.append(detection)

        tiled_person_detections = self._detect_person_tiles(image_np)
        merged_person_detections = self._merge_person_detections(
            full_image_person_detections + tiled_person_detections
        )
        merged_person_boxes = [
            [int(coord) for coord in detection["bbox"]]
            for detection in merged_person_detections
        ]
        raw_person_count = len(merged_person_detections)
        crowd_estimation = self._estimate_dense_crowd_count(
            image_np,
            merged_person_boxes,
            self.count_mode,
        )
        person_count = int(crowd_estimation["estimated_count"])
        object_counter["person"] = person_count
        detections = merged_person_detections + object_detections
        elapsed = time.time() - start_time
        fps_estimate = 1.0 / elapsed if elapsed > 0 else 0.0

        results = {
            "person_count": person_count,
            "raw_person_count": raw_person_count,
            "count_method": crowd_estimation["method"],
            "crowd_estimation": crowd_estimation,
            "object_counts": dict(object_counter),
            "detections": detections,
            "annotated_image": None,
            "fps_estimate": fps_estimate,
            "crowd_zone_boxes": merged_person_boxes,
        }
        results["annotated_image"] = self.draw_detections(image_np, results)

        logger.info(
            "Estimated %s people from %s raw person boxes and %s total objects in %.3fs",
            results["person_count"],
            results["raw_person_count"],
            len(detections),
            elapsed,
        )
        return results

    def draw_detections(self, image_np: np.ndarray, results: dict[str, Any]) -> np.ndarray:
        """Draw detection boxes and labels on a BGR image."""
        self._validate_image(image_np)
        annotated = image_np.copy()

        person_detections = [
            detection
            for detection in results.get("detections", [])
            if str(detection.get("class")) == "person"
        ]
        show_person_labels = len(person_detections) <= 80

        for detection in results.get("detections", []):
            class_name = str(detection["class"])
            confidence = float(detection["confidence"])
            x1, y1, x2, y2 = [int(coord) for coord in detection["bbox"]]
            color = self.PERSON_COLOR if class_name == "person" else self.OBJECT_COLOR
            label = f"{class_name.title()} {confidence * 100:.0f}%"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, self.BOX_THICKNESS)
            if class_name != "person" or show_person_labels:
                self._draw_label(annotated, label, (x1, y1), color)

        raw_count = int(results.get("raw_person_count", results.get("person_count", 0)) or 0)
        estimated_count = int(results.get("person_count", raw_count) or raw_count)
        if estimated_count > raw_count:
            label = f"Estimated crowd: {estimated_count} people (YOLO boxes: {raw_count})"
            cv2.rectangle(annotated, (16, 16), (570, 62), self.ESTIMATE_COLOR, thickness=-1)
            cv2.putText(
                annotated,
                label,
                (28, 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated

    def _detect_person_tiles(self, image_np: np.ndarray) -> list[dict[str, Any]]:
        height, width = image_np.shape[:2]
        if width < 900 or height < 600:
            return []

        tile_specs = self._tile_specs(width, height)
        detections: list[dict[str, Any]] = []
        tile_confidence = max(0.06, min(self.confidence, 0.12))

        for x1, y1, x2, y2 in tile_specs:
            tile = image_np[y1:y2, x1:x2]
            if tile.size == 0:
                continue

            tile_results = self.model.predict(
                source=tile,
                conf=tile_confidence,
                imgsz=self.image_size,
                classes=[0],
                verbose=False,
            )
            result = tile_results[0] if tile_results else None
            if result is None or result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                if self._get_class_name(class_id) != "person":
                    continue
                confidence = float(box.conf[0].item())
                bx1, by1, bx2, by2 = [int(round(value)) for value in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "class": "person",
                        "confidence": confidence,
                        "bbox": [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1],
                    }
                )

        return detections

    @staticmethod
    def _tile_specs(width: int, height: int) -> list[tuple[int, int, int, int]]:
        columns = 3 if width >= 1200 else 2
        rows = 2 if height < 900 else 3
        overlap = 0.22
        tile_width = int(round(width / (columns - (columns - 1) * overlap)))
        tile_height = int(round(height / (rows - (rows - 1) * overlap)))
        step_x = max(1, int(round(tile_width * (1.0 - overlap))))
        step_y = max(1, int(round(tile_height * (1.0 - overlap))))

        specs: list[tuple[int, int, int, int]] = []
        for row in range(rows):
            for column in range(columns):
                x1 = min(column * step_x, max(0, width - tile_width))
                y1 = min(row * step_y, max(0, height - tile_height))
                x2 = min(width, x1 + tile_width)
                y2 = min(height, y1 + tile_height)
                spec = (x1, y1, x2, y2)
                if spec not in specs:
                    specs.append(spec)
        return specs

    @staticmethod
    def _merge_person_detections(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not detections:
            return []

        boxes_xywh: list[list[int]] = []
        confidences: list[float] = []
        for detection in detections:
            x1, y1, x2, y2 = [int(coord) for coord in detection["bbox"]]
            if x2 <= x1 or y2 <= y1:
                continue
            boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(float(detection.get("confidence", 0.0)))

        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(boxes_xywh, confidences, 0.0, 0.45)
        flat_indices = np.array(indices).reshape(-1).tolist() if len(indices) else []
        merged: list[dict[str, Any]] = []
        for index in flat_indices:
            x, y, w, h = boxes_xywh[index]
            merged.append(
                {
                    "class": "person",
                    "confidence": confidences[index],
                    "bbox": [x, y, x + w, y + h],
                }
            )
        return sorted(merged, key=lambda item: item["confidence"], reverse=True)

    @staticmethod
    def _estimate_dense_crowd_count(
        image_np: np.ndarray,
        person_boxes: list[list[int]],
        count_mode: str = "auto",
    ) -> dict[str, Any]:
        raw_count = len(person_boxes)
        normalized_mode = str(count_mode or "auto").lower()
        if raw_count == 0 or normalized_mode in {"raw", "strict", "yolo"}:
            return {
                "estimated_count": raw_count,
                "raw_box_count": raw_count,
                "method": "yolo_boxes",
                "coverage_pct": 0.0,
                "multiplier": 1.0,
                "count_mode": normalized_mode,
            }

        height, width = image_np.shape[:2]
        image_area = max(1, height * width)
        centers = []
        areas = []
        coverage_mask = np.zeros((height, width), dtype=np.uint8)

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
            centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
            areas.append(box_width * box_height)

            pad_x = int(box_width * 0.65)
            pad_y = int(box_height * 0.85)
            ex1 = max(0, x1 - pad_x)
            ey1 = max(0, y1 - pad_y)
            ex2 = min(width, x2 + pad_x)
            ey2 = min(height, y2 + pad_y)
            coverage_mask[ey1:ey2, ex1:ex2] = 1

        if not centers:
            return {
                "estimated_count": raw_count,
                "raw_box_count": raw_count,
                "method": "yolo_boxes",
                "coverage_pct": 0.0,
                "multiplier": 1.0,
            }

        coverage = float(coverage_mask.mean())
        center_array = np.array(centers, dtype=np.float32)
        spread_x = (float(center_array[:, 0].max() - center_array[:, 0].min()) / max(1, width))
        spread_y = (float(center_array[:, 1].max() - center_array[:, 1].min()) / max(1, height))
        valid_areas = np.array([area for area in areas if area > 0], dtype=np.float32)
        small_person_area = float(np.percentile(valid_areas, 30)) if len(valid_areas) else 1800.0
        median_person_area = float(np.median(valid_areas)) if len(valid_areas) else small_person_area
        small_person_area_ratio = small_person_area / image_area

        dense_scene = (
            raw_count >= 50
            and coverage >= 0.35
            and spread_x >= 0.45
            and small_person_area_ratio <= 0.0018
        )

        if not dense_scene:
            return {
                "estimated_count": raw_count,
                "raw_box_count": raw_count,
                "method": "yolo_boxes",
                "coverage_pct": round(coverage * 100.0, 1),
                "multiplier": 1.0,
                "small_person_area_ratio": round(small_person_area_ratio, 5),
            }

        representative_area = max(420.0, min(small_person_area, median_person_area))
        estimated_from_area = int((coverage * image_area) / (representative_area * 0.42))

        occlusion_multiplier = np.clip(0.018 / small_person_area_ratio, 1.25, 18.0)
        coverage_adjustment = 0.85 + min(0.25, coverage * 0.25)
        estimated_from_boxes = int(raw_count * occlusion_multiplier * coverage_adjustment)
        max_reasonable_count = int(raw_count * 20.0)
        estimated_count = max(raw_count, min(max(estimated_from_area, estimated_from_boxes), max_reasonable_count))

        return {
            "estimated_count": int(estimated_count),
            "raw_box_count": raw_count,
            "method": "dense_crowd_estimate",
            "coverage_pct": round(coverage * 100.0, 1),
            "multiplier": round(estimated_count / max(1, raw_count), 2),
            "small_person_area_ratio": round(small_person_area_ratio, 5),
            "count_mode": normalized_mode,
        }

    def _draw_label(
        self,
        image_np: np.ndarray,
        label: str,
        origin: tuple[int, int],
        color: tuple[int, int, int],
    ) -> None:
        x, y = origin
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_thickness = 2
        text_size, baseline = cv2.getTextSize(
            label,
            font,
            self.FONT_SCALE,
            font_thickness,
        )
        text_width, text_height = text_size
        label_y = max(y, text_height + baseline + 4)

        cv2.rectangle(
            image_np,
            (x, label_y - text_height - baseline - 6),
            (x + text_width + 8, label_y + baseline - 2),
            color,
            thickness=-1,
        )
        cv2.putText(
            image_np,
            label,
            (x + 4, label_y - 5),
            font,
            self.FONT_SCALE,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _validate_image(image_np: np.ndarray) -> None:
        if not isinstance(image_np, np.ndarray):
            raise TypeError("image_np must be a numpy array in BGR format.")
        if image_np.ndim != 3 or image_np.shape[2] != 3:
            raise ValueError("image_np must be a BGR image with shape (H, W, 3).")

    def _get_class_name(self, class_id: int) -> str:
        if isinstance(self.class_names, dict):
            return str(self.class_names.get(class_id, class_id))
        if 0 <= class_id < len(self.class_names):
            return str(self.class_names[class_id])
        return str(class_id)
