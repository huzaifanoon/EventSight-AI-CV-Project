"""Generate synthetic EventSight sample images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "sample_events"
WIDTH = 800
HEIGHT = 600


def draw_people(image: np.ndarray, centers: list[tuple[int, int]], color: tuple[int, int, int]) -> None:
    for x, y in centers:
        cv2.circle(image, (x, y), 7, color, thickness=-1)
        cv2.rectangle(image, (x - 3, y + 7), (x + 3, y + 22), color, thickness=-1)


def grid_people(
    x_start: int,
    y_start: int,
    cols: int,
    rows: int,
    x_gap: int,
    y_gap: int,
    jitter: int = 5,
) -> list[tuple[int, int]]:
    centers = []
    for row in range(rows):
        for col in range(cols):
            offset = ((row * 11 + col * 7) % (jitter * 2 + 1)) - jitter
            centers.append((x_start + col * x_gap + offset, y_start + row * y_gap - offset))
    return centers


def concert_sample() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), (22, 24, 34), dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (WIDTH, 155), (40, 35, 60), thickness=-1)
    cv2.rectangle(image, (70, 45), (730, 140), (20, 20, 28), thickness=-1)
    for x in range(120, 720, 120):
        cv2.circle(image, (x, 85), 24, (42, 87, 232), thickness=-1)
        cv2.line(image, (x, 105), (x - 80, 210), (0, 180, 166), 2)
        cv2.line(image, (x, 105), (x + 80, 210), (232, 87, 42), 2)
    draw_people(image, grid_people(80, 250, 14, 8, 48, 34), (0, 180, 166))
    draw_people(image, grid_people(115, 272, 12, 7, 52, 35), (232, 87, 42))
    cv2.putText(image, "Concert Crowd", (34, 560), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 238, 245), 2)
    return image


def conference_sample() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), (238, 241, 246), dtype=np.uint8)
    cv2.rectangle(image, (40, 40), (760, 150), (25, 35, 55), thickness=-1)
    cv2.rectangle(image, (95, 72), (705, 118), (0, 180, 166), thickness=-1)
    for row in range(4):
        y = 230 + row * 72
        for col in range(6):
            x = 100 + col * 110
            cv2.rectangle(image, (x, y), (x + 78, y + 38), (180, 188, 200), thickness=-1)
            cv2.rectangle(image, (x, y), (x + 78, y + 38), (120, 130, 145), thickness=2)
    draw_people(image, grid_people(120, 205, 6, 4, 110, 72), (42, 87, 232))
    draw_people(image, grid_people(158, 205, 6, 4, 110, 72), (0, 180, 166))
    cv2.putText(image, "Conference Hall", (34, 560), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (26, 26, 46), 2)
    return image


def wedding_sample() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), (236, 232, 222), dtype=np.uint8)
    cv2.circle(image, (400, 285), 112, (245, 245, 240), thickness=-1)
    cv2.circle(image, (400, 285), 112, (232, 87, 42), thickness=4)
    for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        x = int(400 + np.cos(angle) * 190)
        y = int(285 + np.sin(angle) * 140)
        cv2.circle(image, (x, y), 35, (255, 255, 250), thickness=-1)
        cv2.circle(image, (x, y), 35, (0, 180, 166), thickness=2)
    draw_people(image, grid_people(95, 125, 8, 4, 86, 90), (90, 105, 130))
    draw_people(image, grid_people(140, 155, 7, 4, 88, 88), (232, 87, 42))
    cv2.putText(image, "Wedding Venue", (34, 560), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (26, 26, 46), 2)
    return image


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = {
        "concert_sample.jpg": concert_sample(),
        "conference_sample.jpg": conference_sample(),
        "wedding_sample.jpg": wedding_sample(),
    }
    for filename, image in samples.items():
        cv2.imwrite(str(OUTPUT_DIR / filename), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


if __name__ == "__main__":
    main()
