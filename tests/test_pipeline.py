"""Offline integration tests for the PKLot/JSON prediction pipeline and CLI."""
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import main as application
from src.data.pklot_parser import parse_annotation
from src.pipeline import load_parking_spaces, predict_occupancy


ANNOTATION = Path(__file__).parent / "fixtures" / "pklot_two_spaces.xml"
VEHICLES = [(10, 10, 51, 31)]


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), np.zeros((80, 120, 3), dtype=np.uint8))
    return path


@pytest.fixture
def xml_path(tmp_path):
    path = tmp_path / "sample.xml"
    path.write_text(ANNOTATION.read_text(encoding="utf-8"), encoding="utf-8")
    return path


@pytest.fixture
def config_path(tmp_path):
    spaces, _ = parse_annotation(ANNOTATION)
    path = tmp_path / "parking.json"
    path.write_text(json.dumps({
        "image_width": 120, "image_height": 80, "spaces": spaces,
    }), encoding="utf-8")
    return path


@pytest.fixture
def detector_factory(monkeypatch):
    detector = Mock(spec=["predict"])
    detector.predict.return_value = VEHICLES
    factory = Mock(return_value=detector)
    monkeypatch.setattr(application, "VehicleDetector", factory)
    return factory


@pytest.fixture
def invoke_cli(tmp_path, image_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def invoke(*arguments):
        monkeypatch.setattr(sys, "argv", ["main.py", "--image", str(image_path), *arguments])
        application.main()

    return invoke


@pytest.mark.parametrize("source", ["xml", "config"])
def test_cli_predicts_and_saves_from_either_geometry_source(
    source, image_path, xml_path, config_path, tmp_path,
    detector_factory, invoke_cli, capsys,
):
    output = tmp_path / "nested" / "prediction.png"
    geometry_path = xml_path if source == "xml" else config_path

    invoke_cli(
        f"--{source}", str(geometry_path), "--output", str(output),
        "--model", "custom.pt", "--conf", "0.4", "--threshold", "0.2",
    )

    detector_factory.assert_called_once_with("custom.pt", conf=0.4)
    detector_factory.return_value.predict.assert_called_once()
    detected_image = detector_factory.return_value.predict.call_args.args[0]
    assert np.array_equal(detected_image, cv2.imread(str(image_path)))
    annotated = cv2.imread(str(output))
    assert annotated is not None
    assert annotated[30, 30].tolist() == [0, 0, 255]
    assert annotated[30, 80].tolist() == [0, 180, 0]
    output_text = capsys.readouterr().out
    assert "Vehicles detected: 1" in output_text
    assert "Parking spaces: 2 | occupied: 1 | free: 1" in output_text


def test_xml_labels_do_not_change_predictions_or_rendered_output(
    xml_path, tmp_path, detector_factory, invoke_cli,
):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    invoke_cli("--xml", str(xml_path), "--output", str(first))
    original = xml_path.read_text(encoding="utf-8")
    xml_path.write_text(
        original.replace('occupied="0"', 'occupied="swap"')
        .replace('occupied="1"', 'occupied="0"')
        .replace('occupied="swap"', 'occupied="1"'),
        encoding="utf-8",
    )

    invoke_cli("--xml", str(xml_path), "--output", str(second))

    assert np.array_equal(cv2.imread(str(first)), cv2.imread(str(second)))


def test_prediction_without_valid_xml_labels(xml_path):
    xml_path.write_text(
        xml_path.read_text(encoding="utf-8")
        .replace(' occupied="0"', '').replace(' occupied="1"', ''),
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="no valid occupied label"):
        spaces = load_parking_spaces((80, 120), xml_path=xml_path)
    detector = Mock(spec=["predict"])
    detector.predict.return_value = VEHICLES

    _, statuses = predict_occupancy(np.zeros((80, 120, 3), np.uint8), spaces, detector)

    assert statuses == {"1": True, "2": False}


def test_pipeline_reuses_detector_and_handles_no_vehicles(xml_path):
    spaces = load_parking_spaces((80, 120), xml_path=xml_path)
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    detector = Mock(spec=["predict"])
    detector.predict.side_effect = [VEHICLES, []]

    vehicles, first = predict_occupancy(image, spaces, detector)
    empty, second = predict_occupancy(image, spaces, detector)

    assert vehicles == VEHICLES
    assert first == {"1": True, "2": False}
    assert empty == []
    assert second == {"1": False, "2": False}
    assert detector.predict.call_count == 2
    assert not image.any()


def test_pipeline_uses_configurable_coverage_threshold(xml_path):
    spaces = load_parking_spaces((80, 120), xml_path=xml_path)
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    detector = Mock(spec=["predict"])
    detector.predict.return_value = [(10, 10, 20, 31)]

    _, baseline = predict_occupancy(image, spaces, detector, threshold=0.15)
    _, stricter = predict_occupancy(image, spaces, detector, threshold=0.5)

    assert baseline == {"1": True, "2": False}
    assert stricter == {"1": False, "2": False}


def test_pipeline_center_rule_uses_box_center_instead_of_coverage(xml_path):
    spaces = load_parking_spaces((80, 120), xml_path=xml_path)
    detector = Mock(spec=["predict"])
    detector.predict.return_value = [(20, 10, 65, 31)]
    image = np.zeros((80, 120, 3), np.uint8)

    _, overlap = predict_occupancy(image, spaces, detector, threshold=0.1)
    _, center = predict_occupancy(image, spaces, detector, threshold=None, method="center")

    assert overlap == {"1": True, "2": True}
    assert center == {"1": True, "2": False}


def test_pipeline_rejects_threshold_for_center(xml_path):
    spaces = load_parking_spaces((80, 120), xml_path=xml_path)
    detector = Mock(spec=["predict"])

    with pytest.raises(ValueError, match="does not use a threshold"):
        predict_occupancy(np.zeros((80, 120, 3), np.uint8), spaces, detector,
                          threshold=0.15, method="center")

    detector.predict.assert_not_called()


def test_cli_exposes_center_rule(xml_path, detector_factory, invoke_cli, capsys):
    detector_factory.return_value.predict.return_value = [(20, 10, 65, 31)]

    invoke_cli("--xml", str(xml_path), "--method", "center")

    assert "occupied: 1 | free: 1" in capsys.readouterr().out


def test_cli_rejects_coverage_threshold_with_center(xml_path, invoke_cli, detector_factory, capsys):
    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(xml_path), "--method", "center", "--threshold", "0.1")

    assert error.value.code == 2
    assert "applies only" in capsys.readouterr().err
    detector_factory.assert_not_called()


def test_cli_passes_inference_size_and_device(xml_path, invoke_cli, detector_factory):
    invoke_cli("--xml", str(xml_path), "--method", "center", "--conf", "0.15",
               "--imgsz", "1920", "--device", "cpu")

    detector_factory.assert_called_once_with("yolo11n.pt", conf=0.15, imgsz=1920, device="cpu")


def test_cli_preserves_default_empty_json_detection_mode(
    tmp_path, image_path, detector_factory, invoke_cli, capsys,
):
    config = tmp_path / "configs" / "parking_spaces.json"
    config.parent.mkdir()
    config.write_text('{"spaces": []}', encoding="utf-8")

    invoke_cli()

    output = tmp_path / "outputs" / f"{image_path.stem}_annotated.jpg"
    assert cv2.imread(str(output)) is not None
    assert "vehicle detection only" in capsys.readouterr().out


def test_cli_rejects_both_geometry_sources(
    xml_path, config_path, detector_factory, invoke_cli, capsys,
):
    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(xml_path), "--config", str(config_path))

    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    detector_factory.assert_not_called()


@pytest.mark.parametrize("source", ["xml", "config"])
def test_cli_reports_missing_geometry_source(source, tmp_path, invoke_cli, capsys, detector_factory):
    with pytest.raises(SystemExit) as error:
        invoke_cli(f"--{source}", str(tmp_path / f"sample.{source}"))

    assert error.value.code == 2
    assert "not found" in capsys.readouterr().err
    detector_factory.assert_not_called()


@pytest.mark.parametrize("content", ["<parking>", "<parking />"])
def test_cli_reports_invalid_or_empty_xml(content, xml_path, invoke_cli, detector_factory, capsys):
    xml_path.write_text(content, encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(xml_path))

    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    detector_factory.assert_not_called()


def test_cli_rejects_mismatched_filenames(xml_path, tmp_path, invoke_cli, detector_factory, capsys):
    other_xml = tmp_path / "other.xml"
    other_xml.write_bytes(xml_path.read_bytes())

    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(other_xml))

    assert error.value.code == 2
    assert "filenames do not match" in capsys.readouterr().err
    detector_factory.assert_not_called()


def test_cli_rejects_xml_geometry_outside_image(xml_path, invoke_cli, detector_factory, capsys):
    xml_path.write_text(
        xml_path.read_text(encoding="utf-8").replace('x="100"', 'x="200"'),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(xml_path))

    assert error.value.code == 2
    assert "outside image bounds" in capsys.readouterr().err


@pytest.mark.parametrize("configuration, message", [
    ("{", "Expecting"),
    ("[]", "JSON object"),
    ('{"spaces": null}', "list of objects"),
    ('{"spaces": [{}]}', "id and polygon"),
    ('{"spaces": [{"id": "1", "polygon": []}]}', "dimensions differ"),
])
def test_cli_reports_invalid_config(
    configuration, message, config_path, invoke_cli, detector_factory, capsys,
):
    config_path.write_text(configuration, encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        invoke_cli("--config", str(config_path))

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    detector_factory.assert_not_called()


def test_cli_rejects_config_dimension_mismatch(config_path, invoke_cli, detector_factory, capsys):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["image_width"] = 240
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        invoke_cli("--config", str(config_path))

    assert error.value.code == 2
    assert "dimensions differ" in capsys.readouterr().err
    detector_factory.assert_not_called()


@pytest.mark.parametrize("missing", [True, False])
def test_cli_reports_missing_or_unreadable_image(
    missing, image_path, xml_path, invoke_cli, detector_factory, capsys,
):
    if missing:
        image_path.unlink()
    else:
        image_path.write_bytes(b"not an image")

    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(xml_path))

    assert error.value.code == 2
    message = "Image not found" if missing else "Image cannot be read"
    assert message in capsys.readouterr().err
    detector_factory.assert_not_called()


@pytest.mark.parametrize("option, value", [
    ("--conf", "0"), ("--conf", "nan"),
    ("--threshold", "1.1"), ("--threshold", "nan"),
])
def test_cli_rejects_invalid_thresholds(option, value, xml_path, invoke_cli, detector_factory, capsys):
    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(xml_path), option, value)

    assert error.value.code == 2
    assert "must be in (0, 1]" in capsys.readouterr().err
    detector_factory.assert_not_called()


def test_cli_does_not_overwrite_input(image_path, xml_path, invoke_cli, detector_factory, capsys):
    original = image_path.read_bytes()

    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(xml_path), "--output", str(image_path))

    assert error.value.code == 2
    assert "must differ from the input image" in capsys.readouterr().err
    assert image_path.read_bytes() == original
    detector_factory.assert_not_called()


def test_cli_reports_output_write_failure(xml_path, invoke_cli, detector_factory, monkeypatch, capsys):
    monkeypatch.setattr(application.cv2, "imwrite", lambda *args: False)

    with pytest.raises(SystemExit) as error:
        invoke_cli("--xml", str(xml_path))

    assert error.value.code == 2
    assert "Could not save output image" in capsys.readouterr().err


@pytest.mark.parametrize("image", [None, np.zeros((80, 120), np.uint8), np.zeros((0, 0, 3), np.uint8)])
def test_pipeline_rejects_invalid_image_before_detection(image):
    detector = Mock(spec=["predict"])

    with pytest.raises(ValueError, match="three BGR channels"):
        predict_occupancy(image, [], detector)

    detector.predict.assert_not_called()
