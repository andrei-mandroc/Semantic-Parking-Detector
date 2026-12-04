import cv2
import numpy as np

from src.visualization.render import render_occupancy_overlay


def test_overlay_colors_occupancy_preserves_source_and_omits_boxes_by_default():
    image = np.zeros((100, 160, 3), np.uint8)
    spaces = [
        {"id": "1", "polygon": [[10, 10], [60, 10], [60, 70], [10, 70]]},
        {"id": "2", "polygon": [[80, 10], [130, 10], [130, 70], [80, 70]]},
    ]
    result = render_occupancy_overlay(image, spaces, {"1": True, "2": False}, [(140, 80, 155, 95)])

    assert result[15, 15].tolist() == [0, 0, 51]
    assert result[15, 85].tolist() == [0, 36, 0]
    assert result[80, 140].tolist() == [0, 0, 0]
    assert not image.any()
    assert result.shape == image.shape


def test_optional_boxes_are_independent_of_occupancy():
    image = np.zeros((80, 120, 3), np.uint8)
    result = render_occupancy_overlay(image, [], {}, [(10, 10, 50, 50)], show_boxes=True)

    assert result[10, 20].tolist() == [255, 180, 0]
    assert cv2.countNonZero(cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)) > 0
