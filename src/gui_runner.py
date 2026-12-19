"""Tk-independent execution and export for the desktop test bench."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Callable
import warnings

import cv2
import numpy as np

from src.data.pklot_parser import parse_annotation
from src.pipeline import Detector, predict_occupancy
from src.visualization.annotations import render_annotations
from src.visualization.render import render_occupancy_overlay


@dataclass(frozen=True)
class RunSettings:
    image_path: Path
    xml_path: Path
    model_path: Path
    conf: float = 0.25
    threshold: float | None = 0.15
    imgsz: int = 640
    device: str = "cpu"
    method: str = "overlap"

    def validate(self) -> None:
        for label, path in (
            ("Image", self.image_path), ("Annotation", self.xml_path), ("Model", self.model_path),
        ):
            if not path.is_file():
                raise ValueError(f"{label} file not found: {path}")
        if self.image_path.stem != self.xml_path.stem:
            raise ValueError("Image and annotation filenames do not match")
        if not 0 < self.conf <= 1:
            raise ValueError("YOLO confidence must be in (0, 1]")
        if self.method not in {"overlap", "center"}:
            raise ValueError("Choose overlap or center for the occupancy rule")
        if self.method == "overlap" and (self.threshold is None or not 0 < self.threshold <= 1):
            raise ValueError("Occupancy threshold must be in (0, 1]")
        if self.method == "center" and self.threshold is not None:
            raise ValueError("Center rule does not use a coverage threshold")
        if isinstance(self.imgsz, bool) or not isinstance(self.imgsz, int) or self.imgsz <= 0:
            raise ValueError("Inference size must be a positive integer")
        if not self.device.strip():
            raise ValueError("Choose a device: cpu, auto, or a GPU index")


@dataclass
class RunResult:
    settings: RunSettings
    spaces: list[dict]
    vehicles: list[tuple[int, int, int, int]]
    statuses: dict[str, bool]
    ground_truth: dict[str, bool]
    views: dict[str, np.ndarray]
    warnings: list[str]
    elapsed_ms: float


def _create_detector(**kwargs: object) -> Detector:
    # Importing PyTorch and loading weights must not block initial window creation.
    from src.detection.yolo_detector import VehicleDetector

    return VehicleDetector(**kwargs)


class ParkingRunner:
    """Own one detector, reused while its weights and inference settings match.

    Call from a single worker thread. This class never calls Tkinter.
    """

    def __init__(self, detector_factory: Callable[..., Detector] = _create_detector) -> None:
        self._factory = detector_factory
        self._detector: Detector | None = None
        self._detector_key: tuple | None = None

    def run(self, settings: RunSettings) -> RunResult:
        started = time.perf_counter()
        settings.validate()
        image = cv2.imread(str(settings.image_path))
        if image is None:
            raise ValueError(f"Image cannot be read: {settings.image_path}")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            spaces, ground_truth = parse_annotation(settings.xml_path)
        if not spaces:
            raise ValueError("Annotation contains no parking spaces")
        geometry = render_annotations(image, spaces, {}, "geometry")

        model_stat = settings.model_path.stat()
        detector_key = (
            settings.model_path.resolve(), model_stat.st_mtime_ns, model_stat.st_size,
            settings.conf, settings.imgsz, settings.device,
        )
        if self._detector is None or detector_key != self._detector_key:
            detector = self._factory(
                model_path=settings.model_path, conf=settings.conf, imgsz=settings.imgsz,
                device=None if settings.device == "auto" else settings.device,
            )
            self._detector = detector
            self._detector_key = detector_key
        vehicles, statuses = predict_occupancy(
            image, spaces, self._detector, settings.threshold, settings.method,
        )
        views = {
            "Prediction": render_occupancy_overlay(image, spaces, statuses, vehicles),
            "Original": image,
            "Geometry": geometry,
            "Ground truth": render_annotations(image, spaces, ground_truth, "ground-truth"),
        }
        return RunResult(
            settings, spaces, vehicles, statuses, ground_truth, views,
            [str(item.message) for item in caught],
            round((time.perf_counter() - started) * 1000, 2),
        )


def save_prediction(result: RunResult, output_path: str | Path) -> tuple[Path, Path]:
    """Save the full-resolution prediction and a JSON snapshot of the run."""
    output = Path(output_path).resolve()
    if output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Save the prediction as PNG or JPEG")
    sources = {
        result.settings.image_path.resolve(), result.settings.xml_path.resolve(),
        result.settings.model_path.resolve(),
    }
    if output in sources:
        raise ValueError("Output path must differ from the input files")
    metadata_path = output.with_suffix(output.suffix + ".json")
    if metadata_path in sources:
        raise ValueError("Metadata path must differ from the input files")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), result.views["Prediction"]):
        raise OSError(f"Could not save output image: {output}")
    metadata = {
        "settings": asdict(result.settings), "elapsed_ms": result.elapsed_ms,
        "width": result.views["Original"].shape[1],
        "height": result.views["Original"].shape[0],
        "boxes": result.vehicles, "predicted": result.statuses,
        "ground_truth": result.ground_truth, "warnings": result.warnings,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    return output, metadata_path
