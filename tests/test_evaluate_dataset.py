"""Verify that calibration and final test use separate pairs and fixed settings."""
import csv
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from scripts import evaluate_dataset


def test_calibrate_then_test_uses_one_detection_per_image(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    model = tmp_path / "model.pt"
    model.write_bytes(b"fixture weights")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "image_path,xml_path,split,camera,weather,session\n"
        "val.png,val.xml,validation,A,cloudy,day1\n"
        "test.png,test.xml,test,B,rainy,day2\n",
        encoding="utf-8",
    )
    fixture = Path(__file__).parent / "fixtures" / "pklot_two_spaces.xml"
    annotation = fixture.read_text(encoding="utf-8").replace(
        "</parking>",
        '<space id="3"><contour><point x="10" y="40"/><point x="30" y="40"/>'
        '<point x="10" y="60"/></contour></space></parking>',
    )
    detector = Mock(spec=["predict"])
    detector.predict.return_value = [(20, 10, 65, 31)]
    factory = Mock(return_value=detector)
    monkeypatch.setattr(evaluate_dataset, "VehicleDetector", factory)

    def run(output, *flags):
        monkeypatch.setattr(sys, "argv", [
            "evaluate_dataset", "--manifest", str(manifest), "--dataset-root", str(root),
            "--output-dir", str(output), *flags,
        ])
        with pytest.raises(SystemExit) as result:
            evaluate_dataset.main()
        return result.value.code

    def write_pair(stem):
        assert cv2.imwrite(str(root / f"{stem}.png"), np.zeros((80, 120, 3), np.uint8))
        (root / f"{stem}.xml").write_text(annotation, encoding="utf-8")

    def read_rows(path):
        with path.open(newline="", encoding="utf-8") as source:
            return list(csv.DictReader(source))

    write_pair("val")
    calibration = tmp_path / "calibration"
    assert run(calibration, "--calibrate", "--model", str(model), "--imgsz", "1280") == 0
    assert detector.predict.call_count == 1
    image_rows = read_rows(calibration / "per_image.csv")
    assert len(image_rows) == 5
    assert {row["image_path"] for row in image_rows} == {"val.png"}
    assert {row["excluded_ids"] for row in image_rows} == {'["3"]'}
    selection_file = calibration / "selection.json"
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    assert selection["rule"] == {"method": "overlap", "threshold": 0.10}
    assert selection["validation_metrics"]["f1"] == pytest.approx(2 / 3)
    assert any(row["false_negative_ids"] == '["2"]' for row in read_rows(calibration / "error_cases.csv"))

    write_pair("test")
    final = tmp_path / "final"
    assert run(final, "--final-test", str(selection_file)) == 0
    assert detector.predict.call_count == 2
    assert factory.call_args.kwargs["imgsz"] == 1280
    overview = read_rows(final / "summary.csv")
    assert {row["group"] for row in overview} == {"all", "camera", "weather"}
    assert {row["split"] for row in overview} == {"test"}
    assert all(row["tp"] == row["fp"] == "1" for row in overview)

    model.write_bytes(b"changed weights")
    assert "weights differ" in run(tmp_path / "changed", "--final-test", str(selection_file))
    assert detector.predict.call_count == 2
