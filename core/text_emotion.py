"""Reads the emotion in what Amit says (the transcribed words).

Runs a small local model, j-hartmann/emotion-english-distilroberta-base.
It downloads once from Hugging Face, then runs on this PC.
Set MOOD_TEXT=0 to turn it off.
"""
from __future__ import annotations

import os
from typing import Optional

from core.logging_setup import get_logger
from core.mood_fusion import MoodSignal

logger = get_logger(__name__)

DEFAULT_MODEL = "j-hartmann/emotion-english-distilroberta-base"
_LABEL_MAP = {
    "anger": "stressed", "disgust": "stressed", "fear": "stressed", "sadness": "stressed",
    "joy": "happy", "surprise": "happy",
    "neutral": "neutral",
}
_MAX_FAILURES = 3


class TextEmotion:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: int = -1, enabled: Optional[bool] = None):
        self._model_name = model_name
        self._device = device
        self._enabled = (os.environ.get("MOOD_TEXT", "1") != "0") if enabled is None else enabled
        self._pipe = None
        self._failures = 0

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline
            logger.info("Loading text emotion model %s", self._model_name)
            self._pipe = pipeline("text-classification", model=self._model_name,
                                  top_k=None, device=self._device)
        return self._pipe

    def analyze(self, text: str) -> Optional[MoodSignal]:
        if not self._enabled or not text or len(text.split()) < 2:
            return None
        try:
            preds = self._load()(text, truncation=True)
        except Exception as exc:
            self._failures += 1
            logger.warning("Text emotion failed (%d): %s", self._failures, exc)
            if self._failures >= _MAX_FAILURES:
                logger.warning("Turning text emotion off for this run")
                self._enabled = False
            return None
        if preds and isinstance(preds[0], list):  # some versions nest one level
            preds = preds[0]
        scores = {"neutral": 0.0, "happy": 0.0, "stressed": 0.0}
        for p in preds or []:
            mood = _LABEL_MAP.get(str(p.get("label", "")).lower())
            if mood:
                scores[mood] += float(p.get("score", 0.0))
        mood = max(scores, key=scores.get)
        return MoodSignal("text", mood, scores[mood]) if scores[mood] > 0 else None
