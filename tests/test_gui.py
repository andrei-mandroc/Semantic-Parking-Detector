"""Widget/worker integration with a simulated detector; no weights or GPU."""
from pathlib import Path
from threading import Event
import tkinter as tk
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src import gui
from src.gui_runner import ParkingRunner


@pytest.fixture(scope="module")
def desktop_root():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk display is unavailable: {error}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def app(desktop_root, tmp_path, monkeypatch):
    root = tk.Toplevel(desktop_root)
    root.withdraw()
    detector = Mock(spec=["predict"])
    detector.predict.return_value = [(10, 10, 51, 31)]
    application = gui.ParkingApp(root, ParkingRunner(Mock(return_value=detector)))
    image = tmp_path / "sample.png"
    assert cv2.imwrite(str(image), np.zeros((80, 120, 3), np.uint8))
    xml = tmp_path / "sample.xml"
    xml.write_bytes((Path(__file__).parent / "fixtures" / "pklot_two_spaces.xml").read_bytes())
    model = tmp_path / "model.pt"
    model.write_bytes(b"mock weights")
    application.image_path.set(str(image))
    application.xml_path.set(str(xml))
    application.model_path.set(str(model))
    monkeypatch.setattr(gui.messagebox, "showerror", Mock())
    yield application
    application.close()


def _finish_worker(app):
    event = app._events.get(timeout=3)
    app._events.put(event)
    app.root.after_cancel(app._poll_id)
    app._poll()


def test_run_uses_worker_and_disables_duplicate_submissions(app):
    started, release = Event(), Event()
    original_run = app.runner.run

    def wait_then_run(settings):
        started.set()
        assert release.wait(timeout=3)
        return original_run(settings)

    app.runner.run = Mock(side_effect=wait_then_run)
    app._run()
    try:
        assert started.wait(timeout=1)
        assert app._busy
        assert app.run_button.cget("state") == "disabled"
        assert all(control.cget("state") == "disabled" for control in app._controls)
        app._run()
        assert app.runner.run.call_count == 1
        app.root.update()
    finally:
        release.set()
    _finish_worker(app)

    assert not app._busy
    assert app.save_button.cget("state") == "normal"
    assert len(app.table.get_children()) == 2
    assert "1 occupied / 1 free" in app.summary.get()
    assert app.metrics["occupied"].get() == "1"
    assert app.metrics["free"].get() == "1"


def test_input_changes_invalidate_result_and_export(app):
    app._run()
    _finish_worker(app)
    assert app.result is not None

    app.threshold.set("0.3")

    assert app.result is None
    assert app.save_button.cget("state") == "disabled"
    assert not app.table.get_children()
    assert all(preview.image is None for preview in app.previews.values())


def test_gui_rule_choice_changes_prediction_and_disables_unused_threshold(app):
    app.runner._factory.return_value.predict.return_value = [(20, 10, 65, 31)]
    app.method.set("overlap")
    app.threshold.set("0.1")
    app._run()
    _finish_worker(app)
    assert app.result.statuses == {"1": True, "2": True}

    app.method.set("center")
    assert app.result is None
    assert all(control.cget("state") == "disabled" for control in app.coverage_controls)
    app._run()
    _finish_worker(app)
    assert app.result.statuses == {"1": True, "2": False}
    assert app.result.settings.threshold is None
    assert app.result.settings.method == "center"


def test_worker_failure_restores_controls_and_allows_retry(app):
    original_run = app.runner.run
    app.runner.run = Mock(side_effect=RuntimeError("Model failed"))
    app._run()
    _finish_worker(app)

    assert not app._busy
    assert app.run_button.cget("state") == "normal"
    assert app.result is None
    assert "Model failed" in app.status.get()
    gui.messagebox.showerror.assert_called_once()
    app.runner.run = original_run
    app._run()
    _finish_worker(app)
    assert app.result is not None


def test_invalid_numeric_input_never_starts_worker(app):
    app.runner.run = Mock()
    app.conf.set("not a number")

    app._run()

    assert not app._busy
    app.runner.run.assert_not_called()
    gui.messagebox.showerror.assert_called_once()


def test_browsing_image_selects_matching_xml_and_clears_previous_annotation(app, tmp_path, monkeypatch):
    monkeypatch.setattr(gui.filedialog, "askopenfilename", Mock(return_value=app.image_path.get()))
    app.xml_path.set("previous.xml")
    app._browse_image()
    assert app.xml_path.get() == str(Path(app.image_path.get()).with_suffix(".xml"))
    other = tmp_path / "no_annotation.png"
    other.write_bytes(Path(app.image_path.get()).read_bytes())
    gui.filedialog.askopenfilename.return_value = str(other)

    app._browse_image()

    assert app.xml_path.get() == ""


def test_preview_reuses_rendered_image_until_display_size_changes(app, monkeypatch):
    preview = app.previews["Prediction"]
    image = np.zeros((720, 1280, 3), np.uint8)
    preview.set_image(image)
    monkeypatch.setattr(preview, "winfo_ismapped", lambda: True)
    monkeypatch.setattr(preview.canvas, "winfo_width", lambda: 640)
    monkeypatch.setattr(preview.canvas, "winfo_height", lambda: 360)
    encode = Mock(wraps=cv2.imencode)
    monkeypatch.setattr(cv2, "imencode", encode)

    preview.redraw()
    preview.redraw()

    assert encode.call_count == 1
    monkeypatch.setattr(preview.canvas, "winfo_width", lambda: 320)
    preview.redraw()
    assert encode.call_count == 2
    assert image.shape == (720, 1280, 3)


def test_focus_view_hides_panels_and_restores_workspace(app):
    assert app.table_panel.winfo_manager() == ""
    app._toggle_details()
    assert app.table_panel.winfo_manager() == "pack"

    app._toggle_focus()

    assert app._focus_mode
    assert app.setup_panel.winfo_manager() == ""
    assert app.metrics_panel.winfo_manager() == ""
    assert app.details_panel.winfo_manager() == ""
    assert app.content_panel.grid_info()["columnspan"] == 2
    app._toggle_focus()
    assert app.setup_panel.winfo_manager() == "grid"
    assert app.details_panel.winfo_manager() == "grid"
    assert app.table_panel.winfo_manager() == "pack"
    assert app.content_panel.grid_info()["columnspan"] == 1


def test_preview_zoom_magnifies_without_resizing_source_image(app, monkeypatch):
    preview = app.previews["Prediction"]
    image = np.zeros((80, 120, 3), np.uint8)
    preview.set_image(image)
    monkeypatch.setattr(preview, "winfo_ismapped", lambda: True)
    monkeypatch.setattr(preview.canvas, "winfo_width", lambda: 160)
    monkeypatch.setattr(preview.canvas, "winfo_height", lambda: 100)

    preview.set_zoom(2.0)

    assert preview._photo.width() == 240
    assert preview._photo.height() == 160
    assert preview.vertical.winfo_manager() == "grid"
    assert image.shape == (80, 120, 3)
    preview.set_zoom(None)
    assert preview.horizontal.winfo_manager() == ""


def test_box_toggle_changes_overlay_without_rerunning_inference(app):
    app.runner._factory.return_value.predict.return_value = [(105, 50, 115, 60)]
    app._run()
    _finish_worker(app)
    predicted = app.result.statuses.copy()
    before = app.result.views["Prediction"].copy()

    app.show_boxes.set(True)
    app._refresh_overlay()

    assert app.result.statuses == predicted
    assert not np.array_equal(before, app.result.views["Prediction"])
    app.runner._factory.return_value.predict.assert_called_once()
