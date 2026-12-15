"""Frost — entry point. Run with: python frost.py"""
import os
import queue
import signal
import sys
import threading
from typing import Optional

from config.settings import settings
from core.brain_v2 import BrainV2 as Brain, _FALLBACK as BRAIN_FALLBACK
from core.logging_setup import setup_logging, get_logger
from core.mood_fusion import MoodOverride, MoodReading, fuse
from core.text_emotion import TextEmotion
from memory.neo4j_client import Neo4jClient
from voice.listener import VoiceListener
from voice.speaker import speak, stop_speaking
from voice.voice_emotion import VoiceEmotion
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
        self._voice_emotion = VoiceEmotion()   # MOOD_VOICE=0 turns it off
        self._text_emotion = TextEmotion()     # MOOD_TEXT=0 turns it off
        self._mood_override = MoodOverride(minutes=30)
        self._memory = Neo4jClient()

        # Multi-camera monitor (kitchen, outside, bedroom, etc.)
        feeds = _parse_camera_feeds()
        self._camera_monitor = CameraMonitor(
            feeds=feeds,
            on_alert=self._on_camera_alert,
        )

        self._request_queue: queue.Queue[str] = queue.Queue()
        self._request_lock = threading.Lock()
        self._worker_wake = threading.Event()
        self._worker_running = False
        self._active_cancel_event: Optional[threading.Event] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._listener = VoiceListener(on_utterance=self._receive_utterance)

    def _receive_utterance(self, text: str) -> None:
        if text == "__empty__":
            return
        with self._request_lock:
            if self._active_cancel_event:
                self._active_cancel_event.set()
                stop_speaking()
            self._request_queue.put(text)
            self._listener.set_response_busy(True)
            self._worker_wake.set()

    def _response_loop(self) -> None:
        while self._worker_running:
            self._worker_wake.wait(timeout=0.5)
            with self._request_lock:
                if not self._worker_running:
                    return
                try:
                    text = self._request_queue.get_nowait()
                except queue.Empty:
                    self._worker_wake.clear()
                    continue
                cancel_event = threading.Event()
                self._active_cancel_event = cancel_event
                if self._request_queue.empty():
                    self._worker_wake.clear()
            try:
                self._handle_utterance(text, cancel_event)
            except Exception:
                self._logger.exception("Response worker failed while handling a request")
                if not cancel_event.is_set():
                    try:
                        set_state("speaking")
                        speak("Something went wrong on my end. Please try again.")
                    except Exception:
                        self._logger.exception("Could not speak the response worker error")
                    finally:
                        set_state("listening")
            finally:
                with self._request_lock:
                    if self._active_cancel_event is cancel_event:
                        self._active_cancel_event = None
                    has_pending = not self._request_queue.empty()
                    self._listener.set_response_busy(has_pending)
                    if has_pending:
                        self._worker_wake.set()
                    else:
                        self._worker_wake.clear()
                        set_state("listening")
                    self._request_queue.task_done()

    def _on_camera_alert(self, camera: str, message: str) -> None:
        self._logger.info("Camera alert [%s]: %s", camera, message)
        # Speak brief alert for security camera only (not every pet detection)
        if camera == "outside" and "Motion" in message:
            speak(f"Amit, heads up — {message.lower()} on the outdoor camera.")

    def _handle_utterance(
        self,
        text: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        if text == "__empty__":
            return
        if cancel_event and cancel_event.is_set():
            return
        self._logger.info("User said: %s", text)
        set_state("thinking")
        # Refresh mood before each reply
        reading = self._read_mood(text)
        self._mood = reading.mood
        if cancel_event and cancel_event.is_set():
            return
        if cancel_event is None:
            reply = self._brain.chat(text, mood=self._mood)
        else:
            reply = self._brain.chat(text, mood=self._mood, cancel_event=cancel_event)
        self._logger.info("Frost replied [mood=%s via %s]: %s", self._mood, reading.summary(), reply)
        self._save_turn(text, reply, reading)
        if cancel_event and cancel_event.is_set():
            self._logger.info("Discarding reply after interruption")
            return
        self._listener.set_response_busy(True)
        set_state("speaking")
        if cancel_event is None:
            speak(reply)
        else:
            speak(reply, cancel_event=cancel_event)
        set_state("listening")

    def _read_mood(self, text: str) -> MoodReading:
        self._mood_override.update(text)
        stated = self._mood_override.current()
        if stated:
            return MoodReading(stated, 1.0, "override", {})
        self._mood_detector.get_current_mood()  # fresh webcam read
        return fuse([
            self._mood_detector.face_signal(),
            self._voice_emotion.analyze(getattr(self._listener, "last_audio", None)),
            self._text_emotion.analyze(text),
        ])

    def _save_turn(self, text: str, reply: str, reading: MoodReading) -> None:
        """Save the exchange to Neo4j in the background so speech isn't delayed."""
        if not reply or reply == BRAIN_FALLBACK:
            return
        threading.Thread(
            target=self._memory.save_conversation,
            kwargs={"user_msg": text, "frost_reply": reply, "mood": reading.mood,
                    "mood_detail": reading.as_properties()},
            daemon=True,
        ).start()

    def run(self) -> None:
        set_state("speaking")
        speak(_GREETING)
        set_state("idle")
        self._logger.info("Frost started")
        self._mood_detector.start_background()
        if self._camera_monitor._feeds:
            self._camera_monitor.start()
        self._worker_running = True
        self._worker_thread = threading.Thread(target=self._response_loop, daemon=True)
        self._worker_thread.start()
        self._listener.start()

    def shutdown(self) -> None:
        self._worker_running = False
        self._worker_wake.set()
        if self._active_cancel_event:
            self._active_cancel_event.set()
        stop_speaking()
        self._listener.stop()
        self._mood_detector.stop()
        self._camera_monitor.stop()
        self._memory.close()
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
