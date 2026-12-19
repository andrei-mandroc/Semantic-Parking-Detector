"""Shared parking prediction using annotation geometry and a supplied detector."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from src.data.pklot_parser import parse_annotation
from src.parking.occupancy import classify_spaces, classify_spaces_by_center


class Detector(Protocol):
    def predict(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return vehicle boxes in the original image's pixel coordinates."""
        ...


def load_parking_spaces(
    image_shape: tuple[int, int],
    *,
    xml_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> list[dict]:
    """Load geometry from exactly one source, discarding XML occupancy labels."""
    if (xml_path is None) == (config_path is None):
        raise ValueError("Provide exactly one XML annotation or JSON configuration")

    if xml_path is not None:
        annotation_path = Path(xml_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Annotation not found: {annotation_path}")
        spaces, _ = parse_annotation(annotation_path)
        if not spaces:
            raise ValueError(f"Annotation contains no parking spaces: {annotation_path}")
        return spaces

    configuration_path = Path(config_path)
    if not configuration_path.is_file():
        raise FileNotFoundError(f"Config not found: {configuration_path}")
    config = json.loads(configuration_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Parking configuration must be a JSON object")
    spaces = config.get("spaces", [])
    if not isinstance(spaces, list) or any(
        not isinstance(space, dict) or not {"id", "polygon"} <= space.keys()
        for space in spaces
    ):
        raise ValueError("Config spaces must be a list of objects with id and polygon")

    if spaces:
        height, width = image_shape
        if (width, height) != (config.get("image_width"), config.get("image_height")):
            raise ValueError(
                "Image dimensions differ from slot configuration; adjust the polygons first"
            )
    return spaces


def _validate_image(image: np.ndarray) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise ValueError("Image must be a nonempty array with three BGR channels")


def detect_vehicles(image: np.ndarray, detector: Detector) -> list[tuple[int, int, int, int]]:
    """Run the shared vehicle detection step once for an image."""
    _validate_image(image)
    return detector.predict(image)


def predict_occupancy(
    image: np.ndarray,
    spaces: list[dict],
    detector: Detector,
    threshold: float | None = 0.15,
    method: str = "overlap",
) -> tuple[list[tuple[int, int, int, int]], dict[str, bool]]:
    """Return (vehicle boxes, predicted occupancy) without reference labels."""
    if method not in {"overlap", "center"}:
        raise ValueError("method must be overlap or center")
    if method == "overlap" and (threshold is None or not 0 < threshold <= 1):
        raise ValueError("threshold must be in (0, 1]")
    if method == "center" and threshold is not None:
        raise ValueError("center method does not use a threshold")

    vehicles = detect_vehicles(image, detector)
    if method == "center":
        statuses = classify_spaces_by_center(image.shape[:2], spaces, vehicles)
    else:
        statuses = classify_spaces(image.shape[:2], spaces, vehicles, threshold=threshold)
    return vehicles, statuses
