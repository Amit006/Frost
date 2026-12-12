"""Wake-word listener — continuous recording with no gaps.

Architecture:
  - Recording thread: captures audio non-stop, feeds chunks to a queue
  - Processing thread (main): transcribes chunks from the queue
  - No audio is ever lost between chunks

Wake words: "frost" and common Whisper mishearings of it
"""
import re
import queue
import time
import threading
import numpy as np
import sounddevice as sd
from core.cuda_setup import patch_cuda_path
patch_cuda_path()
from faster_whisper import WhisperModel
from typing import Callable, Optional

from core.logging_setup import get_logger

logger = get_logger(__name__)

_WAKE_WORDS       = {"frost", "frosty", "frost's"}
_FUZZY_WAKE       = {"first", "fast", "force", "forced", "faust", "forst",
                      "froze", "trust", "frosts", "frosted", "frossed",
                      "fost", "forrest", "forest"}
_CHUNK_SECONDS    = 3
_SAMPLE_RATE      = 16000
_ENERGY_THRESHOLD = 0.005
_MODEL_SIZE       = "small"
_CONVO_TIMEOUT    = 30
_WHISPER_PROMPT   = "Frost. Hey Frost. Hi Frost. Frost, can you help me?"

_model: Optional[WhisperModel] = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        logger.info("Loading Whisper '%s' on GPU (float16)…", _MODEL_SIZE)
        _model = WhisperModel(_MODEL_SIZE, device="cuda", compute_type="float16")
        logger.info("Whisper model ready (GPU)")
    return _model


def _contains_wake_word(text: str) -> bool:
    words = set(re.findall(r"[a-z']+", text.lower()))
    if words & _WAKE_WORDS:
        return True
    if words & _FUZZY_WAKE:
        logger.info("Fuzzy wake match: %s", words & _FUZZY_WAKE)
        return True
    return False


def _clean_wake_words(text: str) -> str:
    """Strip leading wake-word phrases so conversation mode sends clean text."""
    lower = text.lower()
    for prefix in ("hey frost.", "hey frost,", "hey frost ",
                   "hi frost.", "hi frost,", "hi frost ",
                   "frost.", "frost,", "frost "):
        if lower.startswith(prefix):
            rest = text[len(prefix):].strip()
            if rest:
                return rest
    return text


def _extract_command_after_wake(text: str) -> str:
    lower = text.lower()
    for prefix in ("hey frost", "hi frost", "hey first", "hi first", "frost", "first"):
        idx = lower.find(prefix)
        if idx >= 0:
            before = text[:idx].strip(" ,.?!")
            after = text[idx + len(prefix):].strip(" ,.")
            return after if len(after) > 2 else before
    for word in sorted(_FUZZY_WAKE, key=len, reverse=True):
        idx = lower.find(word)
        if idx >= 0:
            before = text[:idx].strip(" ,.?!")
            after = text[idx + len(word):].strip(" ,.")
            return after if len(after) > 2 else before
    return ""


def _beep():
    try:
        import winsound
        winsound.Beep(800, 200)
    except Exception:
        pass


def _show_processing(active: bool):
    if active:
        print("\r⏳ Processing…", end="", flush=True)
    else:
        print("\r              \r", end="", flush=True)


class VoiceListener:
    def __init__(self, on_utterance: Callable[[str], None]):
        self._on_utterance = on_utterance
        self._running = False
        self._fallback_mode = False
        self._convo_until = 0.0
        self._muted_until = 0.0
        self._audio_queue: queue.Queue = queue.Queue(maxsize=5)
        logger.info("VoiceListener ready | wake: %s", _WAKE_WORDS)

    def start(self):
        self._running = True
        logger.info("Listening… say 'Frost' or 'Hey Frost'")
        self._start_recording_thread()
        self._process_loop()

    def stop(self):
        self._running = False

    def mute(self, seconds: float = 10):
        """Suppress mic input for a duration (used while TTS is playing)."""
        self._muted_until = time.time() + seconds

    @property
    def _in_conversation(self) -> bool:
        return time.time() < self._convo_until

    def _enter_conversation(self):
        self._convo_until = time.time() + _CONVO_TIMEOUT
        logger.info("Conversation mode — listening for %ds without wake word", _CONVO_TIMEOUT)

    def _start_recording_thread(self):
        def _record():
            chunk_samples = int(_CHUNK_SECONDS * _SAMPLE_RATE)
            while self._running:
                try:
                    chunk = sd.rec(chunk_samples, samplerate=_SAMPLE_RATE,
                                   channels=1, dtype="int16")
                    sd.wait()
                    if time.time() < self._muted_until:
                        continue  # mic muted while Frost speaks
                    audio_float = chunk.flatten().astype(np.float32) / 32768.0
                    rms = float(np.sqrt(np.mean(audio_float ** 2)))
                    if rms >= _ENERGY_THRESHOLD:
                        try:
                            self._audio_queue.put((audio_float, rms), timeout=1)
                        except queue.Full:
                            pass  # drop oldest if processing is backed up
                except Exception as exc:
                    logger.error("Recording error: %s", exc)

        t = threading.Thread(target=_record, daemon=True)
        t.start()
        logger.info("Recording thread started (continuous)")

    def _transcribe_chunk(self, audio_float: np.ndarray, beam: int = 1) -> str:
        model = _get_model()
        segments, _ = model.transcribe(
            audio_float,
            language="en",
            beam_size=beam,
            initial_prompt=_WHISPER_PROMPT,
            condition_on_previous_text=False,
        )
        return " ".join(s.text for s in segments).strip()

    def _handle_command(self, text: str):
        if not text:
            self._on_utterance("__empty__")
            return
        logger.info("Command → brain: '%s'", text)
        _beep()
        _show_processing(True)
        self._enter_conversation()
        self._on_utterance(text)
        _show_processing(False)

    def _process_loop(self):
        _get_model()  # pre-load
        while self._running:
            try:
                audio_float, rms = self._audio_queue.get(timeout=1)
            except queue.Empty:
                continue

            try:
                heard = self._transcribe_chunk(audio_float)

                if not heard:
                    continue

                logger.info("Heard: '%s' (rms=%.4f)", heard, rms)

                if self._in_conversation:
                    self._handle_command(_clean_wake_words(heard))
                elif _contains_wake_word(heard):
                    logger.info("Wake word detected!")
                    cmd = _extract_command_after_wake(heard)
                    if cmd:
                        self._handle_command(cmd)
                    else:
                        _beep()
                        self._enter_conversation()

            except Exception as exc:
                logger.error("Processing error: %s", exc)
