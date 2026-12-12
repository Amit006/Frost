"""Standalone transcriber — reuses the shared GPU model from listener."""
import numpy as np
from core.logging_setup import get_logger

logger = get_logger(__name__)


def transcribe(audio_bytes: bytes, sample_rate: int = 16000) -> str:
    try:
        from voice.listener import _get_model
        model = _get_model()
        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = model.transcribe(audio, language="en", beam_size=3)
        text = " ".join(s.text.strip() for s in segments).strip()
        logger.info({"event": "stt_done", "preview": text[:60]})
        return text
    except Exception as e:
        logger.error({"event": "stt_failed", "error": str(e)})
        return ""
