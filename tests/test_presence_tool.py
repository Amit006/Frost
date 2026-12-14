"""Tests for tools.presence_tool — camera-grounded presence check."""
from unittest.mock import patch
import numpy as np

from tools.presence_tool import PresenceTool


def test_check_presence_alone():
    pt = PresenceTool()
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    with patch.object(PresenceTool, "_capture_frame", return_value=frame), \
         patch.object(PresenceTool, "_count_people", return_value=1):
        result = pt.check_presence()
    assert "alone" in result.lower()


def test_check_presence_not_alone():
    pt = PresenceTool()
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    with patch.object(PresenceTool, "_capture_frame", return_value=frame), \
         patch.object(PresenceTool, "_count_people", return_value=3):
        result = pt.check_presence()
    assert "3 people" in result
    assert "not alone" in result.lower()


def test_check_presence_no_one_visible():
    pt = PresenceTool()
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    with patch.object(PresenceTool, "_capture_frame", return_value=frame), \
         patch.object(PresenceTool, "_count_people", return_value=0):
        result = pt.check_presence()
    assert "No one" in result


def test_check_presence_camera_unavailable():
    pt = PresenceTool()
    with patch.object(PresenceTool, "_capture_frame", return_value=None):
        result = pt.check_presence()
    assert "Camera unavailable" in result
