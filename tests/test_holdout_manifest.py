"""Check that holdout dates stay separate from validation and prior experiments."""
from pathlib import Path

import cv2
import numpy as np

from scripts.build_holdout_manifest import _valid_pair, build_holdout_rows


def test_build_holdout_uses_unseen_dates_and_equal_group_sizes(tmp_path):
    root = tmp_path / "dataset"
    fixture = (Path(__file__).parent / "fixtures" / "pklot_two_spaces.xml").read_bytes()
    for camera in ("PUCPR", "UFPR04"):
        for date in ("day-old", "day-new-a", "day-new-b"):
            day = root / camera / "Cloudy" / date
            day.mkdir(parents=True)
            for index in range(3):
                image = day / f"image-{index}.jpg"
                assert cv2.imwrite(str(image), np.zeros((80, 120, 3), np.uint8))
                image.with_suffix(".xml").write_bytes(fixture)

    validation = [
        {"camera": camera, "weather": "cloudy", "date": "day-validation",
         "session": "day-validation", "split": "validation"}
        for camera in ("PUCPR", "UFPR04")
    ]
    exclusions = [{"date": "day-old"}]

    rows = build_holdout_rows(root, validation, exclusions, samples_per_group=2)
    test = [row for row in rows if row["split"] == "test"]

    assert len(test) == 4
    assert {row["camera"] for row in test} == {"PUCPR", "UFPR04"}
    assert len({row["date"] for row in test}) == 2
    assert {row["date"] for row in test}.isdisjoint({"day-old", "day-validation"})
    assert build_holdout_rows(root, validation, exclusions, samples_per_group=2) == rows


def test_unlabeled_pair_is_not_eligible_for_holdout(tmp_path):
    image = tmp_path / "sample.jpg"
    assert cv2.imwrite(str(image), np.zeros((80, 120, 3), np.uint8))
    annotation = image.with_suffix(".xml")
    fixture = (Path(__file__).parent / "fixtures" / "pklot_two_spaces.xml").read_text(encoding="utf-8")
    annotation.write_text(fixture.replace(' occupied="0"', ''), encoding="utf-8")

    assert not _valid_pair(image, annotation)
