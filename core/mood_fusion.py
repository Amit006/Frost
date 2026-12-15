"""Combine face, voice and word signals into one Frost mood.

Every signal is a MoodSignal(source, mood, score) where mood is one of
neutral | happy | stressed and score is the model's confidence (0 to 1).
Weak or missing signals are skipped, so Frost still works with the
camera off or when a model is not installed.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

MOODS = ("neutral", "happy", "stressed")

# How much each source counts. Voice and words are weighted a little above
# the face, because a webcam read is often off (lighting, angle, not looking).
WEIGHTS = {"face": 0.3, "voice": 0.35, "text": 0.35}
MIN_SCORE = 0.4  # ignore reads the model itself is unsure about


@dataclass(frozen=True)
class MoodSignal:
    source: str  # "face" | "voice" | "text"
    mood: str    # one of MOODS
    score: float


@dataclass
class MoodReading:
    mood: str
    confidence: float
    source: str  # "fused" | "override" | "default"
    signals: dict = field(default_factory=dict)  # source -> mood

    def summary(self) -> str:
        if self.source != "fused":
            return self.source
        return " ".join(f"{k}={v}" for k, v in sorted(self.signals.items()))

    def as_properties(self) -> dict:
        """Flat properties to store on the FrostConversation node."""
        props = {"mood_source": self.source, "mood_confidence": round(self.confidence, 2)}
        for src in ("face", "voice", "text"):
            if src in self.signals:
                props[f"mood_{src}"] = self.signals[src]
        return props


def fuse(signals: Iterable[Optional[MoodSignal]]) -> MoodReading:
    votes = {m: 0.0 for m in MOODS}
    used: dict = {}
    total = 0.0
    for s in signals:
        if s is None or s.mood not in MOODS or s.score < MIN_SCORE:
            continue
        weight = WEIGHTS.get(s.source, 0.3) * s.score
        votes[s.mood] += weight
        total += weight
        used[s.source] = s.mood
    if total == 0:
        return MoodReading("neutral", 0.0, "default", {})
    # Highest vote wins; on a tie, neutral wins (never assume stress on a tie).
    best = max(MOODS, key=lambda m: (votes[m], m == "neutral"))
    return MoodReading(best, votes[best] / total, "fused", used)


# ── "I'm fine" override ─────────────────────────────────────────────────────
_I_AM = r"\b(?:i'?m|i am|im)\s+"
_NEUTRAL = re.compile(
    _I_AM + r"(?:not stressed|fine|okay|ok|good|alright|all right|calm)"
    r"(?=\s*(?:now|really|actually|honestly)?\s*(?:[.,!?]|$))"
)
_HAPPY = re.compile(_I_AM + r"(?:really\s+)?(?:happy|great|excited|in a good mood)\b")
_STRESSED = re.compile(
    _I_AM + r"(?:really\s+|so\s+|very\s+)?(?:stressed|tired|exhausted|frustrated|anxious|upset|done with)\b"
)
_RESET = re.compile(r"\b(?:read my mood again|reset (?:my )?mood|forget my mood)\b")


def detect_override(text: str) -> Optional[str]:
    """Return 'neutral' | 'happy' | 'stressed' if Amit states his mood,
    'reset' if he asks Frost to read it again, else None."""
    t = (text or "").lower().replace("’", "'")
    if _RESET.search(t):
        return "reset"
    for pattern, mood in ((_NEUTRAL, "neutral"), (_HAPPY, "happy"), (_STRESSED, "stressed")):
        if pattern.search(t):
            return mood
    return None


class MoodOverride:
    """Holds a mood Amit stated himself, for a while, over what the models read."""

    def __init__(self, minutes: float = 30, clock: Callable[[], float] = time.time):
        self._seconds = minutes * 60
        self._clock = clock
        self._mood: Optional[str] = None
        self._until = 0.0

    def update(self, text: str) -> Optional[str]:
        found = detect_override(text)
        if found == "reset":
            self._mood, self._until = None, 0.0
        elif found:
            self._mood, self._until = found, self._clock() + self._seconds
        return found

    def current(self) -> Optional[str]:
        if self._mood and self._clock() < self._until:
            return self._mood
        self._mood = None
        return None
