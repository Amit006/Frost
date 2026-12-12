"""Webcam-based mood detection using DeepFace.

Reads frames from the webcam at an interval and returns a Frost mood string:
  neutral | happy | stressed

Usage:
    md = MoodDetector()
    mood = md.get_current_mood()   # single snap
    md.start_background()          # continuous background updates
    md.stop()
"""
import threading
import time
from typing import Optional

import cv2
import numpy as np
from deepface import DeepFace

from core.logging_setup import get_logger

logger = get_logger(__name__)

_EMOTION_MAP = {
    "angry":   "stressed",
    "fear":    "stressed",
    "sad":     "stressed",
    "happy":   "happy",
    "surprise": "happy",
    "neutral": "neutral",
    "disgust": "neutral",
}

_SAMPLE_INTERVAL = 15  # seconds between mood checks


class MoodDetector:
    _MAX_CAMERA_FAILURES = 3

    def __init__(self, camera_index: int = 0):
        self._camera_index = camera_index
        self._current_mood: str = "neutral"
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cam_failures = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def current_mood(self) -> str:
        return self._current_mood

    def get_current_mood(self) -> str:
        frame = self._capture_frame()
        if frame is not None:
            emotion = self.analyze_frame(frame)
            self._current_mood = self.map_emotion(emotion)
        return self._current_mood

    def start_background(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("MoodDetector started (camera %d)", self._camera_index)

    def stop(self) -> None:
        self._running = False
        logger.info("MoodDetector stopped")

    # ------------------------------------------------------------------
    # Frame-level helpers (patch these in tests)
    # ------------------------------------------------------------------

    def analyze_frame(self, frame: np.ndarray) -> str:
        try:
            result = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False)
            dominant = result[0].get("dominant_emotion", "neutral") if result else "neutral"
            return dominant
        except Exception as exc:
            logger.debug("DeepFace analyze error: %s", exc)
            return "neutral"

    def map_emotion(self, deepface_emotion: str) -> str:
        return _EMOTION_MAP.get(deepface_emotion.lower(), "neutral")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _capture_frame(self) -> Optional[np.ndarray]:
        if self._camera_index < 0:
            return None
        cap = cv2.VideoCapture(self._camera_index)
        try:
            if not cap.isOpened():
                self._cam_failures += 1
                if self._cam_failures >= self._MAX_CAMERA_FAILURES:
                    logger.warning("Camera %d failed %d times — disabling mood detection",
                                   self._camera_index, self._cam_failures)
                    self._camera_index = -1
                return None
            ret, frame = cap.read()
            if ret:
                self._cam_failures = 0
            return frame if ret else None
        finally:
            cap.release()

    def _loop(self) -> None:
        while self._running:
            try:
                self.get_current_mood()
            except Exception as exc:
                logger.error("MoodDetector loop error: %s", exc)
            time.sleep(_SAMPLE_INTERVAL)
