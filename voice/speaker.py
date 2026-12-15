import asyncio
import os
import subprocess
import tempfile
import threading
from typing import Optional

import edge_tts
import pyttsx3

from core.logging_setup import get_logger

logger = get_logger(__name__)

_active_playback_lock = threading.Lock()
_active_playback = None
_speak_lock = threading.Lock()


class _Playback:
    def __init__(self, cancel_event=None):
        self.cancel_event = cancel_event
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.process = None
        self.engine = None

    def is_cancelled(self):
        return self.cancelled.is_set() or (
            self.cancel_event is not None and self.cancel_event.is_set()
        )

    def stop(self):
        self.cancelled.set()
        with self.lock:
            process = self.process
            engine = self.engine
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass


async def _speak_edge(text: str, voice: str, playback: _Playback) -> None:
    communicate = edge_tts.Communicate(text, voice)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp = f.name
    try:
        await communicate.save(tmp)
        with playback.lock:
            if playback.is_cancelled():
                return
            process = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", tmp],
            )
            playback.process = process
        return_code = process.wait()
        if return_code and not playback.is_cancelled():
            raise subprocess.CalledProcessError(return_code, process.args)
    finally:
        os.unlink(tmp)


def speak(text: str, cancel_event: Optional[threading.Event] = None) -> None:
    global _active_playback
    if not text or not text.strip():
        return
    with _speak_lock:
        if cancel_event and cancel_event.is_set():
            return
        from config.settings import settings
        logger.info({"event": "tts", "preview": text[:60]})
        playback = _Playback(cancel_event)
        with _active_playback_lock:
            _active_playback = playback
        try:
            asyncio.run(_speak_edge(text, settings.tts_voice, playback))
        except Exception as e:
            if playback.is_cancelled():
                return
            logger.warning({"event": "edge_tts_failed", "error": str(e), "fallback": "pyttsx3"})
            try:
                engine = pyttsx3.init()
                with playback.lock:
                    if playback.is_cancelled():
                        return
                    playback.engine = engine
                engine.say(text)
                engine.runAndWait()
            except Exception as e2:
                logger.error({"event": "pyttsx3_failed", "error": str(e2)})
        finally:
            with _active_playback_lock:
                if _active_playback is playback:
                    _active_playback = None


def stop_speaking() -> None:
    with _active_playback_lock:
        playback = _active_playback
    if playback is not None:
        playback.stop()
