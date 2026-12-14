"""Frost — entry point. Run with: python frost.py"""
import os
import signal
import sys
import threading

from config.settings import settings
from core.brain_v2 import BrainV2 as Brain
from core.logging_setup import setup_logging, get_logger
from voice.listener import VoiceListener
from voice.speaker import speak
from vision.mood_detector import MoodDetector
from vision.camera_monitor import CameraMonitor
from ui.overlay_state import set_state

_GREETING = "Good morning, Amit. Frost is online and watching over everything."


def _parse_camera_feeds() -> dict:
    """Parse CAMERA_FEEDS env var: 'outside:rtsp://...,kitchen:0,bedroom:1'"""
    raw = os.environ.get("CAMERA_FEEDS", "")
    if not raw:
        return {}
    feeds = {}
    for item in raw.split(","):
        if ":" in item:
            parts = item.split(":", 1)
            feeds[parts[0].strip()] = parts[1].strip()
    return feeds


class Frost:
    def __init__(self):
        setup_logging(settings.log_path)
        self._logger = get_logger(__name__)
        self._brain = Brain()
        self._mood = "neutral"

        # Mood detector (webcam 0 by default; -1 to disable)
        cam_index = int(os.environ.get("MOOD_CAMERA", "0"))
        self._mood_detector = MoodDetector(camera_index=cam_index)

        # Multi-camera monitor (kitchen, outside, bedroom, etc.)
        feeds = _parse_camera_feeds()
        self._camera_monitor = CameraMonitor(
            feeds=feeds,
            on_alert=self._on_camera_alert,
        )

        self._listener = VoiceListener(on_utterance=self._handle_utterance)

    def _on_camera_alert(self, camera: str, message: str) -> None:
        self._logger.info("Camera alert [%s]: %s", camera, message)
        # Speak brief alert for security camera only (not every pet detection)
        if camera == "outside" and "Motion" in message:
            speak(f"Amit, heads up — {message.lower()} on the outdoor camera.")

    def _handle_utterance(self, text: str) -> None:
        if text == "__empty__":
            return
        self._logger.info("User said: %s", text)
        set_state("thinking")
        # Refresh mood before each reply
        self._mood = self._mood_detector.get_current_mood()
        reply = self._brain.chat(text, mood=self._mood)
        self._logger.info("Frost replied [mood=%s]: %s", self._mood, reply)
        self._listener.mute(len(reply.split()) * 0.4 + 4)  # ~150wpm + TTS overhead
        set_state("speaking")
        speak(reply)
        set_state("listening")

    def run(self) -> None:
        self._listener.mute(len(_GREETING.split()) * 0.4 + 4)
        set_state("speaking")
        speak(_GREETING)
        set_state("idle")
        self._logger.info("Frost started")
        self._mood_detector.start_background()
        if self._camera_monitor._feeds:
            self._camera_monitor.start()
        self._listener.start()

    def shutdown(self) -> None:
        self._listener.stop()
        self._mood_detector.stop()
        self._camera_monitor.stop()
        self._logger.info("Frost stopped")


def _handle_signal(sig, frame):
    print("\nShutting down Frost...")
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Voice pipeline runs in the background; the main thread is reserved for
    # the Qt overlay's event loop (Qt requires it on most platforms).
    frost = Frost()
    threading.Thread(target=frost.run, daemon=True).start()

    from ui.overlay import run_overlay
    run_overlay()
