"""Offline tests of the desktop runner, model reuse, and saved results."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.gui_runner import ParkingRunner, RunSettings, save_prediction


@pytest.fixture
def settings(tmp_path):
    image = tmp_path / "sample.png"
    assert cv2.imwrite(str(image), np.zeros((80, 120, 3), np.uint8))
    xml = tmp_path / "sample.xml"
    xml.write_bytes((Path(__file__).parent / "fixtures" / "pklot_two_spaces.xml").read_bytes())
    model = tmp_path / "model.pt"
    model.write_bytes(b"mock weights")
    return RunSettings(image, xml, model)


@pytest.fixture
def factory():
    detector = Mock(spec=["predict"])
    detector.predict.return_value = [(10, 10, 51, 31)]
    return Mock(return_value=detector)


def test_runner_uses_shared_prediction_and_separate_reference_views(settings, factory):
    result = ParkingRunner(factory).run(settings)

    factory.assert_called_once_with(model_path=settings.model_path, conf=0.25, imgsz=640, device="cpu")
    assert result.statuses == {"1": True, "2": False}
    assert result.ground_truth == {"1": False, "2": True}
    assert result.views["Prediction"][30, 30].tolist() == [0, 0, 255]
    assert result.views["Ground truth"][30, 30].tolist() == [0, 180, 0]
    assert not result.views["Original"].any()
    assert all(view.shape == (80, 120, 3) for view in result.views.values())


def test_runner_reuses_detector_when_only_coverage_changes(settings, factory):
    runner = ParkingRunner(factory)
    factory.return_value.predict.return_value = [(10, 10, 20, 31)]

    first = runner.run(settings)
    second = runner.run(replace(settings, threshold=0.5))

    factory.assert_called_once()
    assert first.statuses["1"] is True
    assert second.statuses["1"] is False


def test_runner_reuses_detector_when_switching_to_center(settings, factory, tmp_path):
    runner = ParkingRunner(factory)
    factory.return_value.predict.return_value = [(20, 10, 65, 31)]
    overlap = runner.run(replace(settings, threshold=0.1))
    center = runner.run(replace(settings, method="center", threshold=None))

    assert overlap.statuses == {"1": True, "2": True}
    assert center.statuses == {"1": True, "2": False}
    factory.assert_called_once()
    _, metadata = save_prediction(center, tmp_path / "center.png")
    exported = json.loads(metadata.read_text(encoding="utf-8"))
    assert exported["settings"]["method"] == "center"
    assert exported["settings"]["threshold"] is None


@pytest.mark.parametrize("changes", [{"conf": 0.4}, {"imgsz": 1280}, {"device": "auto"}])
def test_runner_reloads_for_changed_inference_settings(settings, factory, changes):
    runner = ParkingRunner(factory)
    runner.run(settings)

    runner.run(replace(settings, **changes))

    assert factory.call_count == 2
    if changes.get("device") == "auto":
        assert factory.call_args.kwargs["device"] is None


def test_runner_reloads_weights_replaced_at_same_path(settings, factory):
    runner = ParkingRunner(factory)
    runner.run(settings)
    settings.model_path.write_bytes(b"replacement mock weights")

    runner.run(settings)

    assert factory.call_count == 2


def test_reference_label_changes_do_not_change_prediction(settings, factory):
    runner = ParkingRunner(factory)
    first = runner.run(settings)
    settings.xml_path.write_text(
        settings.xml_path.read_text(encoding="utf-8").replace(' occupied="0"', '').replace(' occupied="1"', ''),
        encoding="utf-8",
    )

    second = runner.run(settings)

    assert second.statuses == first.statuses
    assert np.array_equal(second.views["Prediction"], first.views["Prediction"])
    assert second.ground_truth == {}
    assert len(second.warnings) == 2


@pytest.mark.parametrize("changes, message", [
    ({"conf": float("nan")}, "confidence"),
    ({"conf": 0}, "confidence"),
    ({"threshold": 1.1}, "Occupancy"),
    ({"threshold": float("nan")}, "Occupancy"),
    ({"method": "invalid"}, "occupancy rule"),
    ({"method": "center"}, "does not use a coverage threshold"),
    ({"imgsz": 0}, "positive integer"),
    ({"imgsz": 640.5}, "positive integer"),
    ({"device": ""}, "Choose a device"),
])
def test_bad_settings_fail_before_model_loading(settings, factory, changes, message):
    with pytest.raises(ValueError, match=message):
        ParkingRunner(factory).run(replace(settings, **changes))
    factory.assert_not_called()


@pytest.mark.parametrize("field", ["image_path", "xml_path", "model_path"])
def test_missing_input_files_fail_before_model_loading(settings, factory, field):
    getattr(settings, field).unlink()

    with pytest.raises(ValueError, match="file not found"):
        ParkingRunner(factory).run(settings)
    factory.assert_not_called()


def test_bad_geometry_fails_before_model_loading(settings, factory):
    settings.xml_path.write_text(
        settings.xml_path.read_text(encoding="utf-8").replace('x="100"', 'x="200"'), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside image bounds"):
        ParkingRunner(factory).run(settings)
    factory.assert_not_called()


def test_runner_reports_unreadable_image(settings, factory):
    settings.image_path.write_bytes(b"invalid image")
    with pytest.raises(ValueError, match="cannot be read"):
        ParkingRunner(factory).run(settings)
    factory.assert_not_called()


def test_save_preserves_full_resolution_and_records_run_settings(settings, factory, tmp_path):
    result = ParkingRunner(factory).run(settings)

    output, metadata = save_prediction(result, tmp_path / "export" / "prediction.png")

    assert np.array_equal(cv2.imread(str(output)), result.views["Prediction"])
    saved = json.loads(metadata.read_text(encoding="utf-8"))
    assert saved["settings"]["threshold"] == 0.15
    assert saved["settings"]["model_path"] == str(settings.model_path)
    assert saved["predicted"] == result.statuses
    assert (saved["width"], saved["height"]) == (120, 80)


def test_save_protects_input_image(settings, factory):
    result = ParkingRunner(factory).run(settings)
    original = settings.image_path.read_bytes()
    with pytest.raises(ValueError, match="must differ"):
        save_prediction(result, settings.image_path)
    assert settings.image_path.read_bytes() == original


def test_save_reports_write_failure(settings, factory, tmp_path, monkeypatch):
    result = ParkingRunner(factory).run(settings)
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    with pytest.raises(OSError, match="Could not save"):
        save_prediction(result, tmp_path / "result.png")


def test_runner_recovers_after_inference_failure(settings, factory):
    runner = ParkingRunner(factory)
    factory.return_value.predict.side_effect = [RuntimeError("Inference failed"), []]
    with pytest.raises(RuntimeError, match="Inference failed"):
        runner.run(settings)

    result = runner.run(settings)

    assert result.statuses == {"1": False, "2": False}
    factory.assert_called_once()
