"""Add untouched PKLot capture days to a fixed validation manifest."""
from __future__ import annotations

import argparse
import csv
import random
import warnings
from pathlib import Path
from xml.etree.ElementTree import ParseError

import cv2

from src.data.manifest import MANIFEST_FIELDS, read_manifest
from src.data.pklot_parser import parse_annotation


MIN_LABEL_FRACTION = 0.9


def _valid_pair(image_path: Path, xml_path: Path) -> bool:
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            spaces, labels = parse_annotation(xml_path)
    except (OSError, ValueError, ParseError, cv2.error):
        return False
    height, width = image.shape[:2]
    return bool(spaces) and len(labels) / len(spaces) >= MIN_LABEL_FRACTION and all(
        0 <= x < width and 0 <= y < height
        for space in spaces for x, y in space["polygon"]
    )


def build_holdout_rows(
    root: Path, validation: list[dict[str, str]], exclusions: list[dict[str, str]],
    samples_per_group: int = 8, seed: int = 42,
) -> list[dict[str, str]]:
    """Select one unseen date per group with at least 90% labeled spots per image."""
    if samples_per_group < 1:
        raise ValueError("Samples per group must be positive")
    if not validation or any(row["split"] != "validation" for row in validation):
        raise ValueError("The source manifest must contain only validation rows")

    used_dates = {row["date"] for row in validation + exclusions if row["date"]}
    groups = sorted({(row["camera"], row["weather"]) for row in validation})
    test_rows: list[dict[str, str]] = []
    rng = random.Random(seed)
    for camera, weather in groups:
        weather_dir = root / camera / weather.capitalize()
        if not weather_dir.is_dir():
            raise FileNotFoundError(f"Camera/weather directory not found: {weather_dir}")
        candidates = [day for day in sorted(weather_dir.iterdir())
                      if day.is_dir() and day.name not in used_dates]
        rng.shuffle(candidates)
        selected = None
        for day in candidates:
            pairs = [(image, image.with_suffix(".xml")) for image in sorted(day.glob("*.jpg"))
                     if image.with_suffix(".xml").is_file()]
            if len(pairs) < samples_per_group:
                continue
            indices = ([0] if samples_per_group == 1 else
                       [i * (len(pairs) - 1) // (samples_per_group - 1)
                        for i in range(samples_per_group)])
            chosen = [pairs[index] for index in indices]
            if all(_valid_pair(image, xml) for image, xml in chosen):
                selected = (day, chosen)
                break
        if selected is None:
            raise ValueError(f"No usable untouched date for {camera}/{weather}")
        day, chosen = selected
        used_dates.add(day.name)
        for image, xml in chosen:
            test_rows.append({
                "manifest_version": "1", "image_path": image.relative_to(root).as_posix(),
                "xml_path": xml.relative_to(root).as_posix(), "file_name": image.name,
                "camera": camera, "weather": weather, "date": day.name,
                "session": day.name, "split": "test",
            })
    return [*validation, *test_rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--validation-manifest", type=Path,
        default=Path("configs/eval_expanded_validation.csv"),
    )
    parser.add_argument("--exclude-manifest", type=Path, default=Path("configs/pklot_manifest.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-group", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    validation = read_manifest(args.validation_manifest, MANIFEST_FIELDS)
    exclusions = read_manifest(args.exclude_manifest, ("date",))
    rows = build_holdout_rows(root, validation, exclusions, args.samples_per_group, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(validation)} validation and {len(rows) - len(validation)} test pairs to {args.output}")


if __name__ == "__main__":
    main()
