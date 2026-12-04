"""Reproducible INT-02 checks and visual artifacts for real PKLot pairs."""
from __future__ import annotations

import csv
from pathlib import Path
import time
import warnings

import cv2

from src.data.pklot_parser import parse_annotation
from src.pipeline import Detector, predict_occupancy
from src.visualization.annotations import render_annotations
from src.visualization.render import render_parking_result


def select_validation_rows(
    manifest_path: str | Path, split: str = "train", limit: int = 20,
) -> list[dict[str, str]]:
    """Select evenly spaced pairs; limit=0 selects the whole non-test split."""
    if split not in {"train", "validation"}:
        raise ValueError("INT-02 uses train or validation; keep test for final evaluation")
    if limit < 0:
        raise ValueError("limit must be nonnegative (0 selects the whole split)")
    with Path(manifest_path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not {"image_path", "xml_path", "split"} <= set(reader.fieldnames or []):
            raise ValueError("Manifest requires image_path, xml_path, and split columns")
        rows = [row for row in reader if row["split"] == split]
    if not rows:
        raise ValueError(f"Manifest has no pairs in split: {split}")
    if any(not row["image_path"] or not row["xml_path"] for row in rows):
        raise ValueError("Manifest image and XML paths must be nonempty")
    if len({row["image_path"] for row in rows}) != len(rows):
        raise ValueError("Manifest contains duplicate images in the selected split")
    rows.sort(key=lambda row: row["image_path"])
    if limit and limit < len(rows):
        indices = [index * (len(rows) - 1) // (limit - 1) for index in range(limit)] if limit > 1 else [0]
        rows = [rows[index] for index in indices]
    return rows


def _dataset_path(root: Path, relative_path: str) -> Path:
    path = (root / relative_path).resolve()
    if Path(relative_path).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Manifest paths must be relative to dataset root: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return path


def run_validation(
    rows: list[dict[str, str]],
    dataset_root: str | Path,
    detector: Detector,
    output_dir: str | Path,
    threshold: float = 0.15,
) -> dict:
    """Run the shared predictor once per pair and keep failures visible.

    Ground truth is used only after prediction for diagnostic mismatch IDs and
    its explicitly labeled reference view. This is not the final test benchmark.
    """
    if not rows or any(row.get("split") not in {"train", "validation"} for row in rows):
        raise ValueError("Select at least one train/validation pair for INT-02")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    destination = Path(output_dir).resolve()
    if destination.is_relative_to(root):
        raise ValueError("Validation output must be outside the raw dataset")
    destination.mkdir(parents=True, exist_ok=True)
    image_dir = destination / "images"
    image_dir.mkdir(exist_ok=True)

    records: list[dict] = []
    for index, row in enumerate(rows, start=1):
        started = time.perf_counter()
        record = {
            **row, "status": "error", "error": "", "warnings": [],
            "views": {}, "false_positive_ids": [], "false_negative_ids": [],
            "unknown_label_ids": [],
        }
        try:
            image_path = _dataset_path(root, row["image_path"])
            xml_path = _dataset_path(root, row["xml_path"])
            if image_path.stem != xml_path.stem:
                raise ValueError("Image and annotation filenames do not match")
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Image cannot be read: {image_path}")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                spaces, ground_truth = parse_annotation(xml_path)
            record["warnings"] = [str(item.message) for item in caught]
            if not spaces:
                raise ValueError("Annotation contains no parking spaces")
            geometry = render_annotations(image, spaces, {}, "geometry")
            prediction_started = time.perf_counter()
            vehicles, statuses = predict_occupancy(image, spaces, detector, threshold)
            record["prediction_ms"] = round((time.perf_counter() - prediction_started) * 1000, 2)

            record.update({
                "width": image.shape[1], "height": image.shape[0],
                "vehicle_count": len(vehicles), "space_count": len(spaces),
                "occupied_count": sum(statuses.values()), "boxes": vehicles,
                "predicted": statuses, "ground_truth": ground_truth,
                "false_positive_ids": sorted(
                    key for key, label in ground_truth.items() if statuses[key] and not label
                ),
                "false_negative_ids": sorted(
                    key for key, label in ground_truth.items() if not statuses[key] and label
                ),
                "unknown_label_ids": sorted(statuses.keys() - ground_truth.keys()),
            })
            views = {
                "original": image,
                "geometry": geometry,
                "prediction": render_parking_result(image, spaces, statuses, vehicles),
                "ground_truth": render_annotations(image, spaces, ground_truth, "ground-truth"),
            }
            for name, view in views.items():
                relative_output = Path("images") / f"{index:04d}_{name}.jpg"
                if not cv2.imwrite(str(destination / relative_output), view):
                    raise OSError(f"Could not save output image: {relative_output}")
                record["views"][name] = relative_output.as_posix()
            record["status"] = "ok"
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        record["total_ms"] = round((time.perf_counter() - started) * 1000, 2)
        records.append(record)
        print(f"[{index}/{len(rows)}] {row['image_path']}: {record['status']}")

    successful = [record for record in records if record["status"] == "ok"]
    return {
        "summary": {
            "total_images": len(records), "successful_images": len(successful),
            "failed_images": len(records) - len(successful),
            "images_with_disagreements": sum(
                bool(record["false_positive_ids"] or record["false_negative_ids"])
                for record in successful
            ),
            "unknown_labels": sum(len(record["unknown_label_ids"]) for record in successful),
            "resolutions": sorted({f"{record['width']}x{record['height']}" for record in successful}),
        },
        "records": records,
    }
