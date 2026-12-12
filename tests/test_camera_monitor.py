import numpy as np
from unittest.mock import patch, MagicMock


_BLACK = np.zeros((480, 640, 3), dtype=np.uint8)
_WHITE = np.full((480, 640, 3), 255, dtype=np.uint8)


def test_motion_detected_on_diff():
    from vision.camera_monitor import CameraMonitor
    cm = CameraMonitor(feeds={})
    # black vs white frame = huge diff → motion
    assert cm.detect_motion(_BLACK, _WHITE) is True


def test_no_motion_on_identical_frames():
    from vision.camera_monitor import CameraMonitor
    cm = CameraMonitor(feeds={})
    # identical frames → zero diff → no motion
    assert cm.detect_motion(_BLACK, _BLACK) is False


def test_pet_detection_returns_list():
    with patch("vision.camera_monitor.YOLO") as mock_yolo_cls:
        mock_model = MagicMock()
        mock_result = MagicMock()
        mock_box = MagicMock()
        mock_box.cls = MagicMock()
        mock_box.cls.tolist.return_value = [15]  # COCO class 15 = cat
        mock_result.boxes = [mock_box]
        mock_model.return_value = [mock_result]
        mock_yolo_cls.return_value = mock_model

        from vision.camera_monitor import CameraMonitor
        cm = CameraMonitor(feeds={})
        detections = cm.detect_pets(_BLACK)
    assert isinstance(detections, list)
