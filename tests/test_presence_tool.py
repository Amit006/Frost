"""Tests for tools.presence_tool — camera-grounded presence check."""
from unittest.mock import patch, MagicMock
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


def test_describe_scene_encodes_frame_for_vision():
    pt = PresenceTool()
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    with patch.object(PresenceTool, "_capture_frame", return_value=frame), \
         patch.object(PresenceTool, "_vision_response", return_value="Amit is typing at a desk.") as vision:
        result = pt.describe_scene("What am I doing?")

    assert "typing" in result.lower()
    vision.assert_called_once()


def test_describe_scene_camera_unavailable():
    pt = PresenceTool()
    with patch.object(PresenceTool, "_capture_frame", return_value=None):
        result = pt.describe_scene("What am I doing?")
    assert "Camera unavailable" in result


def test_vision_response_sends_base64_image_and_question():
    pt = PresenceTool()
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    model = MagicMock()
    model.invoke.return_value = MagicMock(content="Amit is sitting at his desk.")

    with patch("core.llm_router.get_chat_model", return_value=model), \
         patch("config.settings.settings") as settings:
        settings.smart_model = "test-vision-model"
        result = pt._vision_response(frame, "What am I doing?")

    assert "sitting" in result.lower()
    message = model.invoke.call_args.args[0][0]
    assert message.content[0]["type"] == "text"
    assert "What am I doing?" in message.content[0]["text"]
    assert message.content[1]["type"] == "image"
    assert message.content[1]["source"]["media_type"] == "image/jpeg"
    assert len(message.content[1]["source"]["data"]) > 100
