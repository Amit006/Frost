"""Camera-grounded presence check — lets Frost look instead of ask.

Counts people in a single webcam frame (reusing the same YOLO model
camera_monitor.py uses) so Frost can answer "is Amit alone" itself
rather than asking an intrusive question when it's unsure.
"""
import cv2
import numpy as np
from ultralytics import YOLO

from core.logging_setup import get_logger

logger = get_logger(__name__)

_PERSON_CLASS = 0
_MODEL_NAME = "yolo11n.pt"


class PresenceTool:
    def __init__(self, camera_index: int = 0):
        self._camera_index = camera_index
        self._yolo = None

    # ------------------------------------------------------------------
    # Frame-level helpers (patch these in tests)
    # ------------------------------------------------------------------

    def _capture_frame(self):
        cap = cv2.VideoCapture(self._camera_index)
        try:
            if not cap.isOpened():
                return None
            ret, frame = cap.read()
            return frame if ret else None
        finally:
            cap.release()

    def _count_people(self, frame: np.ndarray) -> int:
        if self._yolo is None:
            self._yolo = YOLO(_MODEL_NAME)
        results = self._yolo(frame, verbose=False)
        count = 0
        for result in results:
            for box in result.boxes:
                if int(box.cls.tolist()[0]) == _PERSON_CLASS:
                    count += 1
        return count

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_presence(self) -> str:
        try:
            frame = self._capture_frame()
            if frame is None:
                return "Camera unavailable — can't check who's around."

            count = self._count_people(frame)
            if count == 0:
                return "No one is visible in the camera right now."
            if count == 1:
                return "Only Amit is visible — he's alone."
            return f"{count} people are visible in the camera, including Amit — not alone."
        except Exception as exc:
            logger.error("PresenceTool error: %s", exc)
            return "Couldn't check the camera right now."
