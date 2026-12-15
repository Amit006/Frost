import numpy as np
import pytest

from voice.voice_emotion import VoiceEmotion
from core.text_emotion import TextEmotion


# ── VoiceEmotion ─────────────────────────────────────────────────────────

def test_voice_emotion_disabled_returns_none():
    ve = VoiceEmotion(enabled=False)
    audio = np.ones(16000, dtype=np.float32)
    assert ve.analyze(audio) is None


def test_voice_emotion_none_audio_returns_none():
    ve = VoiceEmotion(enabled=True)
    assert ve.analyze(None) is None


def test_voice_emotion_too_short_returns_none():
    ve = VoiceEmotion(enabled=True)
    audio = np.ones(100, dtype=np.float32)  # well under 1 second at 16kHz
    assert ve.analyze(audio) is None


def test_voice_emotion_maps_labels_and_picks_top_mood(monkeypatch):
    ve = VoiceEmotion(enabled=True)
    fake_preds = [
        {"label": "ang", "score": 0.7},
        {"label": "neu", "score": 0.2},
        {"label": "hap", "score": 0.1},
    ]
    monkeypatch.setattr(ve, "_load", lambda: (lambda *a, **k: fake_preds))
    audio = np.ones(16000, dtype=np.float32)
    signal = ve.analyze(audio)
    assert signal is not None
    assert signal.source == "voice"
    assert signal.mood == "stressed"  # ang -> stressed, highest score
    assert signal.score == pytest.approx(0.7)


def test_voice_emotion_disables_after_max_failures(monkeypatch):
    ve = VoiceEmotion(enabled=True)

    def boom():
        raise RuntimeError("model broke")

    monkeypatch.setattr(ve, "_load", boom)
    audio = np.ones(16000, dtype=np.float32)
    for _ in range(3):
        assert ve.analyze(audio) is None
    assert ve._enabled is False
    # further calls short-circuit on the disabled flag, not the exception
    assert ve.analyze(audio) is None


# ── TextEmotion ──────────────────────────────────────────────────────────

def test_text_emotion_disabled_returns_none():
    te = TextEmotion(enabled=False)
    assert te.analyze("I am having a wonderful day today") is None


def test_text_emotion_empty_text_returns_none():
    te = TextEmotion(enabled=True)
    assert te.analyze("") is None
    assert te.analyze(None) is None


def test_text_emotion_too_short_returns_none():
    te = TextEmotion(enabled=True)
    assert te.analyze("hi") is None


def test_text_emotion_maps_labels_and_picks_top_mood(monkeypatch):
    te = TextEmotion(enabled=True)
    fake_preds = [
        {"label": "joy", "score": 0.6},
        {"label": "neutral", "score": 0.3},
        {"label": "anger", "score": 0.1},
    ]
    monkeypatch.setattr(te, "_load", lambda: (lambda *a, **k: fake_preds))
    signal = te.analyze("I had a great day at work today")
    assert signal is not None
    assert signal.source == "text"
    assert signal.mood == "happy"
    assert signal.score == pytest.approx(0.6)


def test_text_emotion_handles_nested_prediction_list(monkeypatch):
    te = TextEmotion(enabled=True)
    fake_preds = [[{"label": "sadness", "score": 0.9}, {"label": "neutral", "score": 0.1}]]
    monkeypatch.setattr(te, "_load", lambda: (lambda *a, **k: fake_preds))
    signal = te.analyze("This has been a rough week honestly")
    assert signal is not None
    assert signal.mood == "stressed"


def test_text_emotion_disables_after_max_failures(monkeypatch):
    te = TextEmotion(enabled=True)

    def boom():
        raise RuntimeError("model broke")

    monkeypatch.setattr(te, "_load", boom)
    for _ in range(3):
        assert te.analyze("this is a long enough sentence") is None
    assert te._enabled is False
