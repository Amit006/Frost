"""Reads the emotion in Amit's tone of voice from the audio Frost already hears.

Runs a small local model, superb/wav2vec2-base-superb-er (labels neu, hap,
ang, sad). It downloads once from Hugging Face, then runs on this PC.
The audio is only analysed in memory; nothing is saved.
Set MOOD_VOICE=0 to turn it off.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from core.logging_setup import get_logger
from core.mood_fusion import MoodSignal

logger = get_logger(__name__)

DEFAULT_MODEL = "superb/wav2vec2-base-superb-er"
_LABEL_MAP = {"neu": "neutral", "hap": "happy", "ang": "stressed", "sad": "stressed"}
_MIN_SECONDS = 1.0
_MAX_FAILURES = 3


class VoiceEmotion:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: int = -1, enabled: Optional[bool] = None):
        self._model_name = model_name
        self._device = device  # -1 = CPU, 0 = first GPU
        self._enabled = (os.environ.get("MOOD_VOICE", "1") != "0") if enabled is None else enabled
        self._pipe = None
        self._failures = 0

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline
            logger.info("Loading voice emotion model %s", self._model_name)
            self._pipe = pipeline("audio-classification", model=self._model_name, device=self._device)
        return self._pipe

    def analyze(self, audio, sample_rate: int = 16000) -> Optional[MoodSignal]:
        if not self._enabled or audio is None:
            return None
        try:
            audio = np.asarray(audio, dtype=np.float32).flatten()
        except Exception:
            return None
        if audio.size < sample_rate * _MIN_SECONDS:
            return None
        try:
            preds = self._load()({"raw": audio, "sampling_rate": sample_rate}, top_k=4)
        except Exception as exc:
            self._failures += 1
            logger.warning("Voice emotion failed (%d): %s", self._failures, exc)
            if self._failures >= _MAX_FAILURES:
                logger.warning("Turning voice emotion off for this run")
                self._enabled = False
            return None
        scores = {"neutral": 0.0, "happy": 0.0, "stressed": 0.0}
        for p in preds or []:
            mood = _LABEL_MAP.get(str(p.get("label", "")).lower())
            if mood:
                scores[mood] += float(p.get("score", 0.0))
        mood = max(scores, key=scores.get)
        return MoodSignal("voice", mood, scores[mood]) if scores[mood] > 0 else None
