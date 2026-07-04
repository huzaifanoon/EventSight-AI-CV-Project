"""Evaluate EventSight on a small COCO val2017 subset.

This script downloads COCO val2017 metadata, downloads the first N validation
images referenced by that metadata, runs EventSight's YOLO detector, and writes
counting/detection metrics for the person class.

SAM and BLIP-2 are included as optional side evaluations because they are much
slower than YOLO and do not directly produce COCO person bounding boxes.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    import requests
except ImportError as exc:
    raise SystemExit(
        "The `requests` package is required. Install it with `pip install requests` "
        "or `pip install -r requirements.txt`."
    ) from exc

from src.detection import EventDetector

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "coco"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
IMAGES_DIR = DATA_DIR / "images"
OUTPUT_DIR = PROJECT_ROOT / "output"
ANNOTATIONS_ZIP_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
ANNOTATIONS_JSON = ANNOTATIONS_DIR / "instances_val2017.json"
PERSON_CATEGORY_ID = 1
REQUEST_TIMEOUT_SECONDS = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate EventSight YOLO person detection on COCO val2017."
    )
    parser.add_argument("--limit", type=int, default=100, help="Number of COCO images to evaluate.")
    parser.add_argument("--confidence", type=float, default=0.12, help="YOLO confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference image size.")
    parser.add_argument("--model-size", default="n", choices=["n", "s", "m", "l", "x"], help="YOLOv8 model size.")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="IoU threshold for TP/FP matching.")
    parser.add_argument("--include-crowd", action="store_true", help="Include COCO iscrowd person annotations.")
    parser.add_argument("--run-sam", action=argparse.BooleanOptionalAction, default=True, help="Run SAM side evaluation.")
    parser.add_argument("--sam-limit", type=int, default=5, help="Maximum images to run through SAM.")
    parser.add_argument("--sam-max-width", type=int, default=768, help="Resize SAM inputs to this max width for speed.")
    parser.add_argument("--run-blip2", action="store_true", help="Run BLIP-2 side evaluation when CUDA is available.")
    parser.add_argument("--blip2-limit", type=int, default=3, help="Maximum images to run through BLIP-2.")
    parser.add_argument("--force-cpu-blip2", action="store_true", help="Allow BLIP-2 on CPU. This can be very slow.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time.time()

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ensure_annotations()
    coco = load_json(ANNOTATIONS_JSON)
    image_records = coco.get("images", [])[: args.limit]
    annotations_by_image = group_person_annotations(
        coco.get("annotations", []),
        include_crowd=args.include_crowd,
    )

    download_images(image_records)

    detector = EventDetector(
        model_size=args.model_size,
        confidence=args.confidence,
        image_size=args.imgsz,
    )

    image_results: list[dict[str, Any]] = []
    all_scored_detections: list[dict[str, Any]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    count_errors: list[float] = []
    raw_count_errors: list[float] = []
    fps_values: list[float] = []
    total_gt_persons = 0

    print(f"Evaluating YOLOv8{args.model_size} on {len(image_records)} COCO val2017 images...")
    for index, image_record in enumerate(image_records, start=1):
        image_path = image_path_for_record(image_record)
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[{index}/{len(image_records)}] Skipping unreadable image: {image_path}")
            continue

        gt_boxes = [
            coco_xywh_to_xyxy(annotation["bbox"])
            for annotation in annotations_by_image.get(int(image_record["id"]), [])
        ]
        total_gt_persons += len(gt_boxes)

        detection_results = detector.detect(image)
        person_detections = [
            detection
            for detection in detection_results.get("detections", [])
            if detection.get("class") == "person"
        ]
        predicted_boxes = [detection["bbox"] for detection in person_detections]

        match_result = match_image_detections(
            predicted_boxes,
            gt_boxes,
            args.iou_threshold,
        )
        total_tp += match_result["tp"]
        total_fp += match_result["fp"]
        total_fn += match_result["fn"]

        image_id = int(image_record["id"])
        for detection in person_detections:
            all_scored_detections.append(
                {
                    "image_id": image_id,
                    "bbox": detection["bbox"],
                    "confidence": float(detection.get("confidence", 0.0)),
                }
            )

        estimated_count = int(detection_results.get("person_count", 0))
        raw_count = int(detection_results.get("raw_person_count", len(person_detections)))
        count_errors.append(abs(estimated_count - len(gt_boxes)))
        raw_count_errors.append(abs(raw_count - len(gt_boxes)))
        fps_values.append(float(detection_results.get("fps_estimate", 0.0) or 0.0))

        image_results.append(
            {
                "image_id": image_id,
                "file_name": image_record.get("file_name"),
                "gt_person_count": len(gt_boxes),
                "estimated_person_count": estimated_count,
                "raw_yolo_person_count": raw_count,
                "absolute_error": abs(estimated_count - len(gt_boxes)),
                "raw_absolute_error": abs(raw_count - len(gt_boxes)),
                "tp": match_result["tp"],
                "fp": match_result["fp"],
                "fn": match_result["fn"],
                "fps": float(detection_results.get("fps_estimate", 0.0) or 0.0),
                "count_method": detection_results.get("count_method", "yolo_boxes"),
                "crowd_estimation": detection_results.get("crowd_estimation", {}),
            }
        )
        print(
            f"[{index:03d}/{len(image_records)}] "
            f"gt={len(gt_boxes):2d} raw={raw_count:2d} est={estimated_count:2d} "
            f"tp={match_result['tp']:2d} fp={match_result['fp']:2d} "
            f"fn={match_result['fn']:2d} fps={fps_values[-1]:.2f}"
        )

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    map50 = average_precision_at_iou(
        all_scored_detections,
        annotations_by_image,
        args.iou_threshold,
        total_gt_persons,
    )
    mae = float(np.mean(count_errors)) if count_errors else 0.0
    raw_mae = float(np.mean(raw_count_errors)) if raw_count_errors else 0.0
    average_fps = float(np.mean(fps_values)) if fps_values else 0.0

    sam_results = run_sam_side_evaluation(image_records, args) if args.run_sam else {"enabled": False}
    blip2_results = run_blip2_side_evaluation(image_records, args) if args.run_blip2 else {"enabled": False}

    metrics = {
        "dataset": "COCO val2017 subset",
        "evaluated_images": len(image_results),
        "requested_limit": args.limit,
        "person_category_id": PERSON_CATEGORY_ID,
        "include_crowd_annotations": bool(args.include_crowd),
        "model": f"YOLOv8{args.model_size}",
        "confidence": args.confidence,
        "image_size": args.imgsz,
        "iou_threshold": args.iou_threshold,
        "mean_absolute_error": mae,
        "raw_yolo_mean_absolute_error": raw_mae,
        "precision_person": precision,
        "recall_person": recall,
        "map50_person": map50,
        "average_fps": average_fps,
        "total_gt_persons": total_gt_persons,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "sam": sam_results,
        "blip2": blip2_results,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "images": image_results,
    }

    results_path = OUTPUT_DIR / "coco_evaluation_results.json"
    summary_path = OUTPUT_DIR / "coco_evaluation_summary.txt"
    results_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    summary_path.write_text(format_summary(metrics), encoding="utf-8")

    print()
    print(format_summary(metrics))
    print(f"\nSaved JSON results to: {results_path}")
    print(f"Saved text summary to: {summary_path}")


def ensure_annotations() -> None:
    if ANNOTATIONS_JSON.exists():
        print(f"Using existing annotations: {ANNOTATIONS_JSON}")
        return

    zip_path = DATA_DIR / "annotations_trainval2017.zip"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading COCO annotations from {ANNOTATIONS_ZIP_URL}...")
    download_file(ANNOTATIONS_ZIP_URL, zip_path)

    member_name = "annotations/instances_val2017.json"
    print(f"Extracting {member_name}...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        with archive.open(member_name) as source:
            ANNOTATIONS_JSON.write_bytes(source.read())


def download_images(image_records: list[dict[str, Any]]) -> None:
    print(f"Ensuring {len(image_records)} COCO images are available...")
    for index, image_record in enumerate(image_records, start=1):
        destination = image_path_for_record(image_record)
        if destination.exists() and destination.stat().st_size > 0:
            continue

        url = image_record.get("coco_url") or image_record.get("flickr_url")
        if not url:
            raise RuntimeError(f"No download URL for image record {image_record.get('id')}")
        print(f"Downloading image {index}/{len(image_records)}: {destination.name}")
        download_file(str(url), destination)


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        response.raise_for_status()
        with temporary_path.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    temporary_path.replace(destination)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def image_path_for_record(image_record: dict[str, Any]) -> Path:
    return IMAGES_DIR / str(image_record["file_name"])


def group_person_annotations(
    annotations: list[dict[str, Any]],
    include_crowd: bool,
) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        if int(annotation.get("category_id", -1)) != PERSON_CATEGORY_ID:
            continue
        if not include_crowd and int(annotation.get("iscrowd", 0)) == 1:
            continue
        bbox = annotation.get("bbox", [])
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            continue
        grouped[int(annotation["image_id"])].append(annotation)
    return grouped


def coco_xywh_to_xyxy(bbox: list[float]) -> list[float]:
    x, y, width, height = [float(value) for value in bbox]
    return [x, y, x + width, y + height]


def calculate_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in box_a]
    bx1, by1, bx2, by2 = [float(value) for value in box_b]

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)
    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)
    intersection_width = max(0.0, intersection_x2 - intersection_x1)
    intersection_height = max(0.0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - intersection_area
    if union_area <= 0:
        return 0.0
    return intersection_area / union_area


def match_image_detections(
    predicted_boxes: list[list[float]],
    gt_boxes: list[list[float]],
    iou_threshold: float,
) -> dict[str, int]:
    matched_gt: set[int] = set()
    true_positives = 0
    false_positives = 0

    for predicted_box in predicted_boxes:
        best_gt_index = -1
        best_iou = 0.0
        for gt_index, gt_box in enumerate(gt_boxes):
            if gt_index in matched_gt:
                continue
            iou = calculate_iou(predicted_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gt_index)
            true_positives += 1
        else:
            false_positives += 1

    false_negatives = len(gt_boxes) - len(matched_gt)
    return {"tp": true_positives, "fp": false_positives, "fn": false_negatives}


def average_precision_at_iou(
    detections: list[dict[str, Any]],
    annotations_by_image: dict[int, list[dict[str, Any]]],
    iou_threshold: float,
    total_gt_persons: int,
) -> float:
    if total_gt_persons <= 0:
        return 0.0

    sorted_detections = sorted(
        detections,
        key=lambda detection: float(detection.get("confidence", 0.0)),
        reverse=True,
    )
    gt_boxes_by_image = {
        image_id: [coco_xywh_to_xyxy(annotation["bbox"]) for annotation in annotations]
        for image_id, annotations in annotations_by_image.items()
    }
    matched_by_image: dict[int, set[int]] = defaultdict(set)
    tp_values: list[float] = []
    fp_values: list[float] = []

    for detection in sorted_detections:
        image_id = int(detection["image_id"])
        gt_boxes = gt_boxes_by_image.get(image_id, [])
        matched_gt = matched_by_image[image_id]

        best_gt_index = -1
        best_iou = 0.0
        for gt_index, gt_box in enumerate(gt_boxes):
            if gt_index in matched_gt:
                continue
            iou = calculate_iou(detection["bbox"], gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gt_index)
            tp_values.append(1.0)
            fp_values.append(0.0)
        else:
            tp_values.append(0.0)
            fp_values.append(1.0)

    if not tp_values:
        return 0.0

    cumulative_tp = np.cumsum(tp_values)
    cumulative_fp = np.cumsum(fp_values)
    recalls = cumulative_tp / total_gt_persons
    precisions = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)

    recall_points = np.concatenate(([0.0], recalls, [1.0]))
    precision_points = np.concatenate(([0.0], precisions, [0.0]))
    for index in range(len(precision_points) - 2, -1, -1):
        precision_points[index] = max(precision_points[index], precision_points[index + 1])

    changing_points = np.where(recall_points[1:] != recall_points[:-1])[0]
    return float(
        np.sum(
            (recall_points[changing_points + 1] - recall_points[changing_points])
            * precision_points[changing_points + 1]
        )
    )


def run_sam_side_evaluation(
    image_records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if args.sam_limit <= 0:
        return {"enabled": True, "evaluated_images": 0, "status": "skipped: sam-limit <= 0"}

    try:
        from src.segmentation import SceneSegmenter
    except Exception as exc:
        return {"enabled": True, "evaluated_images": 0, "status": f"unavailable: {exc}"}

    print(f"\nRunning SAM side evaluation on up to {args.sam_limit} images...")
    try:
        segmenter = SceneSegmenter()
    except Exception as exc:
        return {"enabled": True, "evaluated_images": 0, "status": f"failed_to_load: {exc}"}

    results: list[dict[str, Any]] = []
    for image_record in image_records[: args.sam_limit]:
        image_path = image_path_for_record(image_record)
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        image = resize_bgr(image, args.sam_max_width)

        start = time.time()
        try:
            segmentation = segmenter.segment_zones(image)
        except Exception as exc:
            results.append(
                {
                    "image_id": int(image_record["id"]),
                    "file_name": image_record.get("file_name"),
                    "error": str(exc),
                }
            )
            continue
        elapsed = time.time() - start
        results.append(
            {
                "image_id": int(image_record["id"]),
                "file_name": image_record.get("file_name"),
                "num_segments": int(segmentation.get("num_segments", 0)),
                "space_utilization": float(segmentation.get("space_utilization", 0.0) or 0.0),
                "largest_zone_area": float(segmentation.get("largest_zone_area", 0.0) or 0.0),
                "seconds": round(elapsed, 3),
            }
        )
        print(
            f"SAM {len(results)}/{min(args.sam_limit, len(image_records))}: "
            f"segments={results[-1].get('num_segments', 0)} seconds={elapsed:.2f}"
        )

    successful = [result for result in results if "error" not in result]
    return {
        "enabled": True,
        "evaluated_images": len(successful),
        "requested_limit": args.sam_limit,
        "status": "ok" if successful else "no_successful_images",
        "average_segments": float(np.mean([r["num_segments"] for r in successful])) if successful else 0.0,
        "average_space_utilization": float(np.mean([r["space_utilization"] for r in successful])) if successful else 0.0,
        "average_seconds": float(np.mean([r["seconds"] for r in successful])) if successful else 0.0,
        "images": results,
    }


def run_blip2_side_evaluation(
    image_records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if args.blip2_limit <= 0:
        return {"enabled": True, "evaluated_images": 0, "status": "skipped: blip2-limit <= 0"}

    try:
        import torch
    except Exception as exc:
        return {"enabled": True, "evaluated_images": 0, "status": f"unavailable: {exc}"}

    if not torch.cuda.is_available() and not args.force_cpu_blip2:
        return {
            "enabled": True,
            "evaluated_images": 0,
            "status": "skipped: CUDA unavailable; use --force-cpu-blip2 to run slow CPU BLIP-2",
        }

    try:
        from src.vqa import SceneVQA
    except Exception as exc:
        return {"enabled": True, "evaluated_images": 0, "status": f"unavailable: {exc}"}

    print(f"\nRunning BLIP-2 side evaluation on up to {args.blip2_limit} images...")
    try:
        vqa = SceneVQA()
    except Exception as exc:
        return {"enabled": True, "evaluated_images": 0, "status": f"failed_to_init: {exc}"}

    prompt = "How crowded does this event venue appear?"
    results: list[dict[str, Any]] = []
    for image_record in image_records[: args.blip2_limit]:
        image_path = image_path_for_record(image_record)
        start = time.time()
        try:
            answer = vqa.answer_question(Image.open(image_path).convert("RGB"), prompt)
        except Exception as exc:
            results.append(
                {
                    "image_id": int(image_record["id"]),
                    "file_name": image_record.get("file_name"),
                    "error": str(exc),
                }
            )
            break
        elapsed = time.time() - start
        results.append(
            {
                "image_id": int(image_record["id"]),
                "file_name": image_record.get("file_name"),
                "question": prompt,
                "answer": answer,
                "seconds": round(elapsed, 3),
            }
        )
        print(f"BLIP-2 {len(results)}/{min(args.blip2_limit, len(image_records))}: {answer}")

    successful = [result for result in results if "error" not in result]
    return {
        "enabled": True,
        "evaluated_images": len(successful),
        "requested_limit": args.blip2_limit,
        "status": "ok" if successful else "no_successful_images",
        "average_seconds": float(np.mean([r["seconds"] for r in successful])) if successful else 0.0,
        "images": results,
    }


def resize_bgr(image: np.ndarray, max_width: int) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / width
    return cv2.resize(image, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)


def format_summary(metrics: dict[str, Any]) -> str:
    sam = metrics.get("sam", {})
    blip2 = metrics.get("blip2", {})
    lines = [
        "EventSight COCO val2017 Evaluation Summary",
        "=" * 45,
        f"Dataset: {metrics['dataset']}",
        f"Images evaluated: {metrics['evaluated_images']}",
        f"Model: {metrics['model']} (conf={metrics['confidence']}, imgsz={metrics['image_size']})",
        f"IoU threshold: {metrics['iou_threshold']}",
        "",
        "Person Counting / Detection",
        "-" * 35,
        f"Mean Absolute Error (EventSight count): {metrics['mean_absolute_error']:.3f}",
        f"Mean Absolute Error (raw YOLO boxes): {metrics['raw_yolo_mean_absolute_error']:.3f}",
        f"Precision@0.5 IoU: {metrics['precision_person']:.4f}",
        f"Recall@0.5 IoU: {metrics['recall_person']:.4f}",
        f"mAP@0.5 person: {metrics['map50_person']:.4f}",
        f"Average FPS: {metrics['average_fps']:.3f}",
        f"TP / FP / FN: {metrics['total_tp']} / {metrics['total_fp']} / {metrics['total_fn']}",
        f"GT persons: {metrics['total_gt_persons']}",
        "",
        "SAM Side Evaluation",
        "-" * 35,
        f"Enabled: {sam.get('enabled', False)}",
        f"Status: {sam.get('status', 'not_run')}",
        f"Images evaluated: {sam.get('evaluated_images', 0)}",
        f"Average segments: {float(sam.get('average_segments', 0.0) or 0.0):.2f}",
        f"Average space utilization: {float(sam.get('average_space_utilization', 0.0) or 0.0):.2f}%",
        f"Average SAM seconds/image: {float(sam.get('average_seconds', 0.0) or 0.0):.2f}",
        "",
        "BLIP-2 Side Evaluation",
        "-" * 35,
        f"Enabled: {blip2.get('enabled', False)}",
        f"Status: {blip2.get('status', 'not_run')}",
        f"Images evaluated: {blip2.get('evaluated_images', 0)}",
        f"Average BLIP-2 seconds/image: {float(blip2.get('average_seconds', 0.0) or 0.0):.2f}",
        "",
        f"Total elapsed seconds: {metrics['elapsed_seconds']:.2f}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    # Keep BLIP-2 off CPU unless the user explicitly asks for that slow path.
    os.environ.setdefault("EVENTSIGHT_FORCE_CPU_VQA", "0")
    main()
