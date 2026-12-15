import time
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


def test_analyze_frame_scales_percentage_score_and_sets_last_score():
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    deepface_result = [{"dominant_emotion": "happy", "emotion": {"happy": 87.0}, "face_confidence": 0.9}]
    with patch("vision.mood_detector.DeepFace.analyze", return_value=deepface_result):
        from vision.mood_detector import MoodDetector
        md = MoodDetector(camera_index=-1)
        emotion = md.analyze_frame(fake_frame)
    assert emotion == "happy"
    assert md._last_score == 0.87


def test_analyze_frame_zeroes_score_on_low_face_confidence():
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    deepface_result = [{"dominant_emotion": "happy", "emotion": {"happy": 0.9}, "face_confidence": 0.2}]
    with patch("vision.mood_detector.DeepFace.analyze", return_value=deepface_result):
        from vision.mood_detector import MoodDetector
        md = MoodDetector(camera_index=-1)
        md.analyze_frame(fake_frame)
    assert md._last_score == 0.0


def test_analyze_frame_error_zeroes_last_score():
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with patch("vision.mood_detector.DeepFace.analyze", side_effect=Exception("no face")):
        from vision.mood_detector import MoodDetector
        md = MoodDetector(camera_index=-1)
        md._last_score = 0.5
        md.analyze_frame(fake_frame)
    assert md._last_score == 0.0


def test_face_signal_none_when_camera_disabled():
    from vision.mood_detector import MoodDetector
    md = MoodDetector(camera_index=-1)
    md._last_score = 0.9
    md._last_read_at = time.time()
    assert md.face_signal() is None


def test_face_signal_none_when_no_read_yet():
    from vision.mood_detector import MoodDetector
    md = MoodDetector(camera_index=0)
    assert md.face_signal() is None


def test_face_signal_none_when_score_is_zero():
    from vision.mood_detector import MoodDetector
    md = MoodDetector(camera_index=0)
    md._last_score = 0.0
    md._last_read_at = time.time()
    assert md.face_signal() is None


def test_face_signal_none_when_read_too_old():
    from vision.mood_detector import MoodDetector
    md = MoodDetector(camera_index=0)
    md._last_score = 0.8
    md._last_read_at = time.time() - 120
    assert md.face_signal(max_age=60.0) is None


def test_face_signal_returns_mood_signal_for_fresh_confident_read():
    from vision.mood_detector import MoodDetector
    from core.mood_fusion import MoodSignal
    md = MoodDetector(camera_index=0)
    md._current_mood = "happy"
    md._last_score = 0.8
    md._last_read_at = time.time()
    signal = md.face_signal()
    assert signal == MoodSignal("face", "happy", 0.8)
