"""Draw detections and parking-space occupancy on a copy of an image."""
from __future__ import annotations

import cv2
import numpy as np


def render_detections(
    image: np.ndarray,
    vehicles: list[tuple[int, int, int, int]],
    color: tuple[int, int, int] = (255, 180, 0),
    thickness: int = 2,
) -> np.ndarray:
    result = image.copy()
    for i, (x1, y1, x2, y2) in enumerate(vehicles, start=1):
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
        label = f"#{i}"
        cv2.putText(
            result,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )
    return result


def render_parking_result(
    image: np.ndarray,
    spaces: list[dict],
    statuses: dict[str, bool],
    vehicles: list[tuple[int, int, int, int]],
) -> np.ndarray:
    result = image.copy()
    for x1, y1, x2, y2 in vehicles:
        cv2.rectangle(result, (x1, y1), (x2, y2), (255, 180, 0), 2)
    for space in spaces:
        polygon = np.asarray(space["polygon"], dtype=np.int32)
        occupied = statuses[str(space["id"])]
        color = (0, 0, 255) if occupied else (0, 180, 0)  # BGR
        cv2.polylines(result, [polygon], isClosed=True, color=color, thickness=2)
        x, y = polygon[0]
        label = f"{space['id']}: {'OCCUPIED' if occupied else 'FREE'}"
        cv2.putText(result, label, (int(x), max(15, int(y) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return result


def render_occupancy_overlay(
    image: np.ndarray,
    spaces: list[dict],
    statuses: dict[str, bool],
    vehicles: list[tuple[int, int, int, int]],
    show_boxes: bool = False,
) -> np.ndarray:
    """Draw translucent occupancy regions and compact IDs for interactive review."""
    overlay = image.copy()
    for space in spaces:
        points = np.asarray(space["polygon"], dtype=np.int32)
        color = (0, 0, 255) if statuses[str(space["id"])] else (0, 180, 0)
        cv2.fillPoly(overlay, [points], color)
    result = cv2.addWeighted(image, 0.80, overlay, 0.20, 0)
    if show_boxes:
        for x1, y1, x2, y2 in vehicles:
            cv2.rectangle(result, (x1, y1), (x2, y2), (255, 180, 0), 1)
    for space in spaces:
        points = np.asarray(space["polygon"], dtype=np.int32)
        color = (0, 0, 255) if statuses[str(space["id"])] else (0, 180, 0)
        cv2.polylines(result, [points], True, color, 3)
        center_x, center_y = points.mean(axis=0).astype(int)
        label = str(space["id"])
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        origin = (int(center_x - width / 2), int(center_y + height / 2))
        cv2.putText(result, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(result, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return result
