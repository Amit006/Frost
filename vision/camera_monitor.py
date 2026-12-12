"""Multi-camera monitor for Frost.

Supports:
- Motion / security detection  (outside camera)
- Pet tracking: Panda, Zoe, Anupam (animal detection via YOLO)
- Kitchen safety: basic motion + timer alerting

Feed configuration example in .env / settings:
  CAMERA_FEEDS=outside:rtsp://192.168.1.10/stream,kitchen:0,bedroom:1

COCO class ids used for pet detection:
  15 = cat, 16 = dog
"""
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from core.logging_setup import get_logger

logger = get_logger(__name__)

_PET_CLASSES = {15: "cat", 16: "dog"}
_MOTION_THRESHOLD = 5000   # pixel count above which motion is flagged
_YOLO_MODEL = "yolo11n.pt"  # nano model — fast, downloads once on first use


class CameraMonitor:
    def __init__(
        self,
        feeds: Dict[str, str],
        on_alert: Optional[Callable[[str, str], None]] = None,
    ):
        """
        feeds: {"outside": "rtsp://...", "kitchen": "0", "bedroom": "1"}
        on_alert: callback(camera_name, alert_message)
        """
        self._feeds = {name: int(src) if src.isdigit() else src
                       for name, src in feeds.items()}
        self._on_alert = on_alert or (lambda name, msg: logger.warning("[%s] %s", name, msg))
        self._running = False
        self._threads: List[threading.Thread] = []
        self._prev_frames: Dict[str, Optional[np.ndarray]] = {}
        self._yolo: Optional[YOLO] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._running = True
        self._yolo = YOLO(_YOLO_MODEL)
        for name, src in self._feeds.items():
            t = threading.Thread(target=self._watch, args=(name, src), daemon=True)
            self._threads.append(t)
            t.start()
        logger.info("CameraMonitor started: %s", list(self._feeds.keys()))

    def stop(self) -> None:
        self._running = False
        logger.info("CameraMonitor stopped")

    # ------------------------------------------------------------------
    # Detection helpers (patchable in tests)
    # ------------------------------------------------------------------

    def detect_motion(self, prev: np.ndarray, curr: np.ndarray) -> bool:
        diff = cv2.absdiff(prev, curr)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        return cv2.countNonZero(thresh) > _MOTION_THRESHOLD

    def detect_pets(self, frame: np.ndarray) -> List[str]:
        if self._yolo is None:
            self._yolo = YOLO(_YOLO_MODEL)
        results = self._yolo(frame)
        found: List[str] = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls.tolist()[0])
                if cls_id in _PET_CLASSES:
                    found.append(_PET_CLASSES[cls_id])
        return found

    # ------------------------------------------------------------------
    # Internal watch loop
    # ------------------------------------------------------------------

    def _watch(self, name: str, src) -> None:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            logger.error("Camera '%s' could not be opened: %s", name, src)
            return

        self._prev_frames[name] = None
        logger.info("Watching camera: %s", name)

        while self._running:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Camera '%s' lost frame", name)
                time.sleep(1)
                continue

            prev = self._prev_frames.get(name)
            if prev is not None:
                # Security / motion check
                if name in ("outside",) and self.detect_motion(prev, frame):
                    self._on_alert(name, "Motion detected outside")

                # Pet tracking on indoor cameras
                if name in ("kitchen", "drawing_room", "bedroom"):
                    pets = self.detect_pets(frame)
                    if pets:
                        self._on_alert(name, f"Pets visible: {', '.join(set(pets))}")

                # Kitchen safety: motion check with periodic alert
                if name == "kitchen":
                    if self.detect_motion(prev, frame):
                        self._on_alert(name, "Activity in kitchen")

            self._prev_frames[name] = frame.copy()
            time.sleep(0.5)

        cap.release()
