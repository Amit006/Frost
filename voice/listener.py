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
from ui.overlay_state import set_state

logger = get_logger(__name__)

_WAKE_WORDS       = {"frost", "frosty", "frost's"}
_FUZZY_WAKE       = {"first", "fast", "force", "forced", "faust", "forst",
                      "froze", "trust", "frosts", "frosted", "frossed",
                      "fost", "forrest", "forest"}
_FRAME_SECONDS    = 0.25
_SAMPLE_RATE      = 16000
_ENERGY_THRESHOLD = 0.005
_MODEL_SIZE       = "small"
_CONVO_TIMEOUT    = 30
_COMMAND_DEBOUNCE_SECONDS = 1.2
_END_OF_UTTERANCE_SECONDS = 0.75
_MAX_UTTERANCE_SECONDS = 15
_WHISPER_PROMPT   = "Frost. Hey Frost. Hi Frost. Frost, can you help me?"

# Confidence gate: rejects low-confidence transcriptions (e.g. TV/video audio
# bleeding into the mic) so they can't falsely trigger a wake word or be
# treated as a command during conversation mode. Calibrated against real
# Whisper output: ambient noise/silence measured avg_logprob -0.69 to -0.84
# and no_speech_prob 0.76-0.83, vs. real speech at -0.17 and 0.002.
_MIN_LOGPROB         = -0.7
_MAX_NO_SPEECH_PROB  = 0.6

_model: Optional[WhisperModel] = None


class _UtteranceSegmenter:
    def __init__(self):
        self._frames = []
        self._started_at = None
        self._silence_started_at = None
        self._peak_rms = 0.0
        self._captured_busy = False

    def reset(self):
        self._frames = []
        self._started_at = None
        self._silence_started_at = None
        self._peak_rms = 0.0
        self._captured_busy = False

    def push(self, audio: np.ndarray, rms: float, busy: bool, now: float):
        if rms >= _ENERGY_THRESHOLD:
            if not self._frames:
                self._started_at = now
                self._captured_busy = busy
            self._frames.append(audio)
            self._peak_rms = max(self._peak_rms, rms)
            self._silence_started_at = None
        elif self._frames:
            self._frames.append(audio)
            if self._silence_started_at is None:
                self._silence_started_at = now

        if not self._frames:
            return None

        silence_elapsed = (
            now - self._silence_started_at
            if self._silence_started_at is not None
            else 0
        )
        utterance_elapsed = now - self._started_at
        if (
            silence_elapsed < _END_OF_UTTERANCE_SECONDS
            and utterance_elapsed < _MAX_UTTERANCE_SECONDS
        ):
            return None

        result = (
            np.concatenate(self._frames),
            self._peak_rms,
            self._captured_busy,
        )
        self.reset()
        return result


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


def _extract_explicit_wake_command(text: str) -> str:
    match = re.search(r"\b(?:(?:hey|hi)\s+)?frost(?:'s)?\b", text, re.IGNORECASE)
    if not match:
        return ""
    before = text[:match.start()].strip(" ,.?!")
    after = text[match.end():].strip(" ,.!?")
    return after or before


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
        self._response_busy = False
        self._capture_state_lock = threading.Lock()
        self._capture_epoch = 0
        self._last_command = ""
        self._last_command_at = 0.0
        self.last_audio: Optional[np.ndarray] = None  # audio of the latest command, for voice emotion
        self._audio_queue: queue.Queue = queue.Queue(maxsize=5)
        self._recording_thread: Optional[threading.Thread] = None
        logger.info("VoiceListener ready | wake: %s", _WAKE_WORDS)

    def start(self):
        self._running = True
        logger.info("Listening… say 'Frost' or 'Hey Frost'")
        self._start_recording_thread()
        self._process_loop()

    def stop(self):
        self._running = False
        thread = self._recording_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2)
            if thread.is_alive():
                raise RuntimeError("Audio recording thread did not stop")

    def set_response_busy(self, busy: bool):
        with self._capture_state_lock:
            if self._response_busy != busy:
                self._response_busy = busy
                self._capture_epoch += 1
        if busy:
            self._convo_until = 0.0
        else:
            self._convo_until = time.time() + _CONVO_TIMEOUT

    @property
    def _in_conversation(self) -> bool:
        return time.time() < self._convo_until

    def _enter_conversation(self):
        self._convo_until = time.time() + _CONVO_TIMEOUT
        set_state("listening")
        logger.info("Conversation mode — listening for %ds without wake word", _CONVO_TIMEOUT)

    def _start_recording_thread(self):
        def _record():
            chunk_samples = int(_FRAME_SECONDS * _SAMPLE_RATE)
            segmenter = _UtteranceSegmenter()
            with self._capture_state_lock:
                last_capture_epoch = self._capture_epoch
            while self._running:
                try:
                    with sd.InputStream(
                        samplerate=_SAMPLE_RATE,
                        channels=1,
                        dtype="int16",
                        blocksize=chunk_samples,
                    ) as stream:
                        logger.info("Microphone stream opened")
                        while self._running:
                            chunk, overflowed = stream.read(chunk_samples)
                            if overflowed:
                                logger.warning("Microphone input overflowed")
                            audio_float = chunk.flatten().astype(np.float32) / 32768.0
                            rms = float(np.sqrt(np.mean(audio_float ** 2)))
                            with self._capture_state_lock:
                                captured_busy = self._response_busy
                                capture_epoch = self._capture_epoch
                            if capture_epoch != last_capture_epoch:
                                segmenter.reset()
                                last_capture_epoch = capture_epoch
                                continue
                            utterance = segmenter.push(
                                audio_float,
                                rms,
                                captured_busy,
                                time.monotonic(),
                            )
                            if utterance is not None:
                                audio, peak_rms, captured_busy = utterance
                                duration = audio.size / _SAMPLE_RATE
                                logger.info(
                                    "Captured utterance (duration=%.2fs, peak_rms=%.4f)",
                                    duration,
                                    peak_rms,
                                )
                                try:
                                    self._audio_queue.put(
                                        (audio, peak_rms, captured_busy),
                                        timeout=1,
                                    )
                                except queue.Full:
                                    logger.warning(
                                        "Voice queue full; dropping completed utterance"
                                    )
                except Exception as exc:
                    logger.error("Recording error: %s", exc)
                    if self._running:
                        time.sleep(1)

        self._recording_thread = threading.Thread(target=_record, daemon=True)
        self._recording_thread.start()
        logger.info("Recording thread started (continuous)")

    def _transcribe_chunk(self, audio_float: np.ndarray, beam: int = 1):
        """Returns (text, avg_logprob, no_speech_prob).

        Both confidence figures take the worst segment in the chunk, not an
        average — a single bad (ambient/TV) segment must not be diluted by a
        good one riding alongside it in the same 3-second window.
        """
        model = _get_model()
        segments, _ = model.transcribe(
            audio_float,
            language="en",
            beam_size=beam,
            initial_prompt=_WHISPER_PROMPT,
            condition_on_previous_text=False,
        )
        segments = list(segments)
        text = " ".join(s.text for s in segments).strip()
        if not segments:
            return text, -999.0, 1.0
        avg_logprob = min(s.avg_logprob for s in segments)
        no_speech_prob = max(s.no_speech_prob for s in segments)
        return text, avg_logprob, no_speech_prob

    def _handle_command(self, text: str):
        if not text:
            self._on_utterance("__empty__")
            return
        normalized = " ".join(text.lower().split()).strip(" ,.!?")
        now = time.time()
        if normalized and normalized == self._last_command:
            if now - self._last_command_at < _COMMAND_DEBOUNCE_SECONDS:
                logger.info("Debounced duplicate command: '%s'", text)
                return
        self._last_command = normalized
        self._last_command_at = now
        logger.info("Command → brain: '%s'", text)
        _beep()
        _show_processing(True)
        if self._response_busy:
            logger.info("Interrupting active response with: '%s'", text)
            self._on_utterance(text)
            _show_processing(False)
            return
        self._enter_conversation()
        self._on_utterance(text)
        _show_processing(False)

    def _process_loop(self):
        _get_model()  # pre-load
        while self._running:
            try:
                item = self._audio_queue.get(timeout=1)
            except queue.Empty:
                if not self._in_conversation:
                    set_state("idle")
                continue

            try:
                audio_float, rms = item[:2]
                captured_busy = item[2] if len(item) > 2 else self._response_busy
                heard, avg_logprob, no_speech_prob = self._transcribe_chunk(audio_float)

                if not heard:
                    continue

                is_confident = avg_logprob >= _MIN_LOGPROB and no_speech_prob <= _MAX_NO_SPEECH_PROB
                logger.info("Heard: '%s' (rms=%.4f, logprob=%.2f, no_speech=%.2f, confident=%s)",
                            heard, rms, avg_logprob, no_speech_prob, is_confident)

                if captured_busy:
                    if is_confident:
                        interrupt_text = _extract_explicit_wake_command(heard)
                        if interrupt_text:
                            self._handle_command(interrupt_text)
                    continue

                if self._in_conversation:
                    if is_confident:
                        self.last_audio = audio_float
                        self._handle_command(_clean_wake_words(heard))
                    else:
                        logger.info("Low-confidence utterance ignored during conversation mode: '%s'", heard)
                elif _contains_wake_word(heard):
                    if not is_confident:
                        logger.info("Low-confidence wake-word match ignored: '%s'", heard)
                        continue
                    logger.info("Wake word detected!")
                    cmd = _extract_command_after_wake(heard)
                    if cmd:
                        self.last_audio = audio_float
                        self._handle_command(cmd)
                    else:
                        _beep()
                        self._enter_conversation()

            except Exception as exc:
                logger.error("Processing error: %s", exc)
