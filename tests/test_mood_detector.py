import numpy as np
from unittest.mock import patch, MagicMock


def test_detect_returns_dominant_emotion():
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    deepface_result = [{"dominant_emotion": "happy", "emotion": {"happy": 0.9, "neutral": 0.1}}]
    with patch("vision.mood_detector.DeepFace.analyze", return_value=deepface_result):
        from vision.mood_detector import MoodDetector
        md = MoodDetector(camera_index=-1)  # -1 = no real camera in test
        emotion = md.analyze_frame(fake_frame)
    assert emotion == "happy"


def test_detect_returns_neutral_on_error():
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with patch("vision.mood_detector.DeepFace.analyze", side_effect=Exception("no face")):
        from vision.mood_detector import MoodDetector
        md = MoodDetector(camera_index=-1)
        emotion = md.analyze_frame(fake_frame)
    assert emotion == "neutral"


def test_map_to_frost_mood():
    with patch("vision.mood_detector.DeepFace"):
        from vision.mood_detector import MoodDetector
        md = MoodDetector(camera_index=-1)
        assert md.map_emotion("angry") == "stressed"
        assert md.map_emotion("fear") == "stressed"
        assert md.map_emotion("sad") == "stressed"
        assert md.map_emotion("happy") == "happy"
        assert md.map_emotion("surprise") == "happy"
        assert md.map_emotion("neutral") == "neutral"
        assert md.map_emotion("disgust") == "neutral"
