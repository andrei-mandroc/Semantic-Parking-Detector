"""Batch evaluation of parking-space occupancy from PKLot image/XML pairs."""
from __future__ import annotations

import csv
import json
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from xml.etree.ElementTree import ParseError

import cv2

from src.data.manifest import dataset_path
from src.data.pklot_parser import parse_annotation
from src.evaluation.metrics import COUNT_NAMES, RATE_NAMES, evaluate_occupancy, summarize_evaluations
from src.parking.occupancy import classify_spaces_by_center, coverage_scores
from src.pipeline import Detector, detect_vehicles


@dataclass(frozen=True)
class Rule:
    method: str = "overlap"
    threshold: float | None = 0.15

    def __post_init__(self) -> None:
        if self.method == "center" and self.threshold is None:
            return
        if self.method != "overlap" or self.threshold is None or not 0 < self.threshold <= 1:
            raise ValueError("Use center without a threshold or overlap with a threshold in (0, 1]")


BASELINE = Rule()
BENCHMARK_RULES = (BASELINE, Rule("overlap", 0.10), Rule("overlap", 0.20),
                   Rule("overlap", 0.30), Rule("center", None))
METRICS = (*COUNT_NAMES, "evaluated_spots", *RATE_NAMES)
IMAGE_FIELDS = (
    "image_path", "xml_path", "session", "status", "error", "vehicle_count",
    "excluded_spots", *METRICS, "detection_ms", "geometry_ms", "prediction_ms",
    "false_positive_ids", "false_negative_ids", "excluded_ids",
)
SUMMARY_FIELDS = (
    "group", "image_count", "evaluated_image_count", "failed_images", "session_count",
    "excluded_spots", *METRICS, "mean_detection_ms", "mean_geometry_ms", "mean_prediction_ms",
)
CONFIG_FIELDS = ("model", "conf", "imgsz", "device", "method", "threshold", "split", "camera", "weather")


def evaluate_dataset(
    rows: list[dict[str, str]], root: Path, detector: Detector, rules: tuple[Rule, ...],
) -> list[dict]:
    """Reuse the boxes and coverage scores across all candidate rules per image."""
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    if not rows or not rules:
        raise ValueError("Evaluation requires at least one pair and one rule")

    records = []
    for row in rows:
        try:
            image_path = dataset_path(root, row["image_path"])
            xml_path = dataset_path(root, row["xml_path"])
            if image_path.stem != xml_path.stem:
                raise ValueError("Image and annotation filenames do not match")
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Image cannot be read: {image_path}")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                spaces, ground_truth = parse_annotation(xml_path)
            if not spaces:
                raise ValueError("Annotation contains no parking spaces")

            started = perf_counter()
            boxes = detect_vehicles(image, detector)
            detection_ms = (perf_counter() - started) * 1000
            predictions = _predict_rules(image.shape[:2], spaces, boxes, rules)
        except (OSError, ValueError, RuntimeError, ParseError, cv2.error) as error:
            records.extend({**row, "method": rule.method, "threshold": rule.threshold,
                            "status": "error", "error": str(error)} for rule in rules)
            continue

        for rule, predicted, geometry_ms in predictions:
            metrics = evaluate_occupancy(predicted, ground_truth)
            records.append({
                **row, "method": rule.method, "threshold": rule.threshold,
                "status": "ok", "vehicle_count": len(boxes), **metrics,
                "excluded_spots": len(metrics["prediction_only_ids"]),
                "excluded_ids": metrics["prediction_only_ids"],
                "false_positive_ids": sorted(key for key, label in ground_truth.items() if not label and predicted[key]),
                "false_negative_ids": sorted(key for key, label in ground_truth.items() if label and not predicted[key]),
                "detection_ms": round(detection_ms, 3), "geometry_ms": round(geometry_ms, 3),
                "prediction_ms": round(detection_ms + geometry_ms, 3),
            })
    return records


def _predict_rules(image_shape, spaces, boxes, rules):
    coverage = None
    coverage_ms = 0.0
    predictions = []
    for rule in rules:
        if rule.method == "center":
            started = perf_counter()
            predicted = classify_spaces_by_center(image_shape, spaces, boxes)
            geometry_ms = (perf_counter() - started) * 1000
        else:
            if coverage is None:
                started = perf_counter()
                coverage = coverage_scores(image_shape, spaces, boxes)
                coverage_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            predicted = {key: value >= rule.threshold for key, value in coverage.items()}
            geometry_ms = coverage_ms + (perf_counter() - started) * 1000
        predictions.append((rule, predicted, geometry_ms))
    return predictions


def summarize_dataset(records: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in records:
        config = (row["method"], row["threshold"], row["split"])
        grouped[(*config, "all", "", "")].append(row)
        grouped[(*config, "camera", row["camera"], "")].append(row)
        grouped[(*config, "weather", "", row["weather"])].append(row)

    summaries = []
    for (method, threshold, split, group, camera, weather), rows in grouped.items():
        successful = [row for row in rows if row["status"] == "ok"]
        metrics = summarize_evaluations(successful)
        summaries.append({
            "method": method, "threshold": threshold, "split": split,
            "group": group, "camera": camera, "weather": weather,
            "image_count": len(rows), "evaluated_image_count": metrics["evaluated_image_count"],
            "failed_images": len(rows) - len(successful),
            "session_count": len({row["session"] for row in successful if row["session"]}),
            "excluded_spots": metrics["prediction_only_count"], **metrics["micro"],
            **{
                f"mean_{field}": round(sum(row[field] for row in successful) / len(successful), 3)
                if successful else None
                for field in ("detection_ms", "geometry_ms", "prediction_ms")
            },
        })
    return summaries


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                             for key, value in row.items()})


def export_evaluation(output: Path, records: list[dict], summaries: list[dict], detector_settings: dict) -> None:
    write_csv(output / "per_image.csv", [{**detector_settings, **row} for row in records], CONFIG_FIELDS + IMAGE_FIELDS)
    write_csv(output / "summary.csv", [{**detector_settings, **row} for row in summaries], CONFIG_FIELDS + SUMMARY_FIELDS)
