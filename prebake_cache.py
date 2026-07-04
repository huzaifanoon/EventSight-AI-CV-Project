from __future__ import annotations

import os
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "output", "hf_cache")

import json
from pathlib import Path
from typing import Any

import cv2
from PIL import Image

from src.cache_loader import CACHE_DIR, get_cache_key
from src.detection import EventDetector
from src.segmentation import SceneSegmenter
from src.utils import ensure_output_dirs
from src.vqa import SceneVQA

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "sample"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def main() -> None:
    ensure_output_dirs()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    sample_files = scan_sample_files()
    if not sample_files:
        print(f"No supported sample files found in {SAMPLE_DIR}.")
        return

    print(f"Found {len(sample_files)} sample files.")
    print("Loading models once for prebaking...")
    detector = EventDetector(model_size="n", confidence=0.12, image_size=1280)
    segmenter = SceneSegmenter()
    vqa = SceneVQA()

    manifest: dict[str, dict[str, Any]] = {}
    processed = 0

    for index, path in enumerate(sample_files, start=1):
        print(f"[{index}/{len(sample_files)}] Processing {path.name}...")
        try:
            frame, media_type, frame_index = load_sample_frame(path)
            if frame_index is not None:
                print(f"  -> Extracting middle frame (frame {frame_index})...")

            frame = resize_bgr_for_analysis(frame)
            cache_key = get_cache_key(frame)
            detection_results = detector.detect(frame)
            person_boxes = detection_results.get("crowd_zone_boxes", [])

            segmentation = segmenter.segment_zones(frame, person_boxes)
            sam_payload = {
                "num_segments": int(segmentation.get("num_segments", 0)),
                "raw_num_segments": int(segmentation.get("raw_num_segments", 0)),
                "space_utilization": float(segmentation.get("space_utilization", 0.0) or 0.0),
                "largest_zone_area": float(segmentation.get("largest_zone_area", 0.0) or 0.0),
            }
            write_json(CACHE_DIR / f"{cache_key}_sam.json", sam_payload)
            overlay_path = CACHE_DIR / f"{cache_key}_sam_overlay.jpg"
            if not cv2.imwrite(str(overlay_path), segmentation["overlay_image"]):
                raise RuntimeError(f"Could not write SAM overlay to {overlay_path}.")
            print(
                "  \u2713 SAM segmentation complete "
                f"({sam_payload['num_segments']} zones, "
                f"{sam_payload['space_utilization']:.1f}% utilization)"
            )

            image_pil = bgr_to_pil(frame)
            vqa_answers = vqa.run_predefined_analysis(image_pil)
            write_json(CACHE_DIR / f"{cache_key}_vqa.json", vqa_answers)
            print(f"  \u2713 BLIP-2 VQA complete ({len(vqa_answers)} questions answered)")

            entry: dict[str, Any] = {"cache_key": cache_key, "type": media_type}
            if frame_index is not None:
                entry["frame"] = frame_index
            manifest[path.name] = entry
            processed += 1
        except Exception as exc:
            print(f"  ! Failed to prebake {path.name}: {exc}")

    write_json(CACHE_DIR / "manifest.json", manifest)
    print()
    print(f"\u2705 Cache ready! {processed}/{len(sample_files)} files prebaked. VQA + SAM will now load instantly.")
    print("Cached files:")
    for filename, info in manifest.items():
        media_type = info.get("type", "unknown")
        frame_text = f", frame {info['frame']}" if "frame" in info else ""
        print(f"  - {filename}: {info['cache_key']} ({media_type}{frame_text})")


def scan_sample_files() -> list[Path]:
    if not SAMPLE_DIR.exists():
        return []
    return sorted(
        path
        for path in SAMPLE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def load_sample_frame(path: Path) -> tuple[Any, str, int | None]:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Could not read image {path}.")
        return image, "image", None

    if suffix in VIDEO_EXTENSIONS:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video {path}.")
        try:
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            middle_frame = max(0, frame_count // 2)
            capture.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
            success, frame = capture.read()
            if not success or frame is None:
                raise RuntimeError(f"Could not extract middle frame from {path}.")
            return frame, "video", middle_frame
        finally:
            capture.release()

    raise RuntimeError(f"Unsupported sample file type: {path.suffix}")


def resize_bgr_for_analysis(image_np: Any, max_width: int = 1280) -> Any:
    height, width = image_np.shape[:2]
    if width <= max_width:
        return image_np
    scale = max_width / width
    return cv2.resize(image_np, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)


def bgr_to_pil(image_np: Any) -> Image.Image:
    image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image_rgb)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
