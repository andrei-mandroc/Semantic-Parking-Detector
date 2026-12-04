"""Offline coverage of INT-02 selection, real file I/O, and review exports."""
import csv
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.validation import run_validation, select_validation_rows
from src.visualization.review import export_validation_report


ANNOTATION = Path(__file__).parent / "fixtures" / "pklot_two_spaces.xml"


def _pair(root: Path, folder: str, name: str) -> dict[str, str]:
    directory = root / folder
    directory.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(directory / f"{name}.jpg"), np.zeros((80, 120, 3), np.uint8))
    (directory / f"{name}.xml").write_bytes(ANNOTATION.read_bytes())
    return {"image_path": f"{folder}/{name}.jpg", "xml_path": f"{folder}/{name}.xml", "split": "train"}


def _manifest(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=["image_path", "xml_path", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def _detector() -> Mock:
    detector = Mock(spec=["predict"])
    detector.predict.return_value = [(10, 10, 51, 31)]
    return detector


def test_subset_spans_the_day_and_excludes_other_splits(tmp_path):
    rows = [
        {"image_path": f"day/{index:02}.jpg", "xml_path": f"day/{index:02}.xml", "split": "train"}
        for index in range(9)
    ]
    rows += [{"image_path": "test/00.jpg", "xml_path": "test/00.xml", "split": "test"}]
    path = _manifest(tmp_path / "manifest.csv", list(reversed(rows)))

    selected = select_validation_rows(path, limit=3)

    assert [row["image_path"] for row in selected] == ["day/00.jpg", "day/04.jpg", "day/08.jpg"]
    assert select_validation_rows(path, limit=3) == selected
    assert len(select_validation_rows(path, limit=0)) == 9
    assert len(select_validation_rows(path, limit=1)) == 1
    with pytest.raises(ValueError, match="keep test"):
        select_validation_rows(path, split="test")


def test_manifest_rejects_missing_columns_empty_split_and_duplicate_images(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text("image_path\none.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        select_validation_rows(path)
    row = {"image_path": "one.jpg", "xml_path": "one.xml", "split": "train"}
    _manifest(path, [row])
    with pytest.raises(ValueError, match="no pairs"):
        select_validation_rows(path, split="validation")
    _manifest(path, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        select_validation_rows(path)


def test_validation_resolves_dataset_root_and_preserves_unique_outputs(tmp_path, monkeypatch):
    root = tmp_path / "data"
    rows = [_pair(root, "camera_a", "sample"), _pair(root, "camera_b", "sample")]
    destination = tmp_path / "report"
    detector = _detector()
    monkeypatch.chdir(tmp_path)

    report = run_validation(rows, root, detector, destination)
    html = export_validation_report(report, rows, destination)

    assert detector.predict.call_count == 2
    assert report["summary"]["successful_images"] == 2
    assert report["summary"]["failed_images"] == 0
    assert report["summary"]["resolutions"] == ["120x80"]
    first, second = report["records"]
    assert first["predicted"] == {"1": True, "2": False}
    assert first["false_positive_ids"] == ["1"]
    assert first["false_negative_ids"] == ["2"]
    assert first["views"]["prediction"] != second["views"]["prediction"]
    for record in report["records"]:
        for view in record["views"].values():
            assert cv2.imread(str(destination / view)) is not None
    assert html.is_file()
    assert "__REPORT_JSON__" not in html.read_text(encoding="utf-8")
    exported = json.loads((destination / "report.json").read_text(encoding="utf-8"))
    assert exported["records"][0]["predicted"] == first["predicted"]
    assert list(csv.DictReader((destination / "checks.csv").open(encoding="utf-8")))[0]["status"] == "ok"


def test_validation_records_errors_and_continues(tmp_path):
    root = tmp_path / "data"
    first = _pair(root, "day", "first")
    missing = {"image_path": "day/missing.jpg", "xml_path": "day/missing.xml", "split": "train"}
    last = _pair(root, "day", "last")
    detector = _detector()

    report = run_validation([first, missing, last], root, detector, tmp_path / "report")

    assert report["summary"]["failed_images"] == 1
    assert [record["status"] for record in report["records"]] == ["ok", "error", "ok"]
    assert "Dataset file not found" in report["records"][1]["error"]
    assert detector.predict.call_count == 2


def test_validation_excludes_unknown_labels_without_affecting_prediction(tmp_path):
    root = tmp_path / "data"
    row = _pair(root, "day", "sample")
    xml = root / row["xml_path"]
    xml.write_text(xml.read_text(encoding="utf-8").replace(' occupied="0"', ''), encoding="utf-8")

    report = run_validation([row], root, _detector(), tmp_path / "report")

    record = report["records"][0]
    assert record["predicted"] == {"1": True, "2": False}
    assert record["unknown_label_ids"] == ["1"]
    assert record["false_positive_ids"] == []
    assert record["false_negative_ids"] == ["2"]
    assert record["warnings"]
    assert report["summary"]["unknown_labels"] == 1


def test_validation_rejects_bad_geometry_before_inference(tmp_path):
    root = tmp_path / "data"
    row = _pair(root, "day", "sample")
    xml = root / row["xml_path"]
    xml.write_text(xml.read_text(encoding="utf-8").replace('x="100"', 'x="200"'), encoding="utf-8")
    detector = _detector()

    report = run_validation([row], root, detector, tmp_path / "report")

    assert report["summary"]["failed_images"] == 1
    assert "outside image bounds" in report["records"][0]["error"]
    detector.predict.assert_not_called()


def test_validation_reports_image_save_failures(tmp_path, monkeypatch):
    root = tmp_path / "data"
    row = _pair(root, "day", "sample")
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)

    report = run_validation([row], root, _detector(), tmp_path / "report")

    assert report["summary"]["failed_images"] == 1
    assert "Could not save output image" in report["records"][0]["error"]


def test_validation_protects_raw_dataset_and_test_split(tmp_path):
    root = tmp_path / "data"
    row = _pair(root, "day", "sample")
    with pytest.raises(ValueError, match="outside the raw dataset"):
        run_validation([row], root, _detector(), root / "report")
    with pytest.raises(ValueError, match="train/validation"):
        run_validation([{**row, "split": "test"}], root, _detector(), tmp_path / "report")


def test_validation_rejects_manifest_paths_outside_dataset_root(tmp_path):
    root = tmp_path / "data"
    row = _pair(root, "day", "sample")
    row["image_path"] = "../../outside.jpg"

    report = run_validation([row], root, _detector(), tmp_path / "report")

    assert "must be relative to dataset root" in report["records"][0]["error"]


def test_export_embeds_filenames_as_json_without_html_injection(tmp_path):
    rows = [{"image_path": '</script><script>alert("test")</script>', "xml_path": "sample.xml", "split": "train"}]
    report = {"summary": {}, "records": rows}

    html = export_validation_report(report, rows, tmp_path)

    source = html.read_text(encoding="utf-8")
    assert '<script>alert("test")</script>' not in source
    payload = source.split('<script id="report-data" type="application/json">')[1].split('</script>')[0]
    assert json.loads(payload) == report


def test_validation_cli_loads_model_once_and_returns_failure_exit_code(tmp_path, monkeypatch):
    from scripts import validate_subset

    root = tmp_path / "data"
    row = _pair(root, "day", "sample")
    missing = {"image_path": "day/missing.jpg", "xml_path": "day/missing.xml", "split": "train"}
    manifest = _manifest(tmp_path / "manifest.csv", [row, missing])
    factory = Mock(return_value=_detector())
    monkeypatch.setattr(validate_subset, "VehicleDetector", factory)
    monkeypatch.setattr(sys, "argv", [
        "validate_subset", "--manifest", str(manifest), "--dataset-root", str(root),
        "--output-dir", str(tmp_path / "report"), "--limit", "0",
    ])

    with pytest.raises(SystemExit) as error:
        validate_subset.main()

    assert error.value.code == 1
    factory.assert_called_once()
    assert (tmp_path / "report" / "review.html").is_file()
