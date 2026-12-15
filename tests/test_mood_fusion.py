from core.mood_fusion import MoodSignal, MoodReading, fuse, detect_override, MoodOverride


# ── fuse() ───────────────────────────────────────────────────────────────

def test_fuse_with_no_signals_returns_default_neutral():
    reading = fuse([])
    assert reading.mood == "neutral"
    assert reading.confidence == 0.0
    assert reading.source == "default"
    assert reading.signals == {}


def test_fuse_ignores_none_entries():
    reading = fuse([None, None])
    assert reading.mood == "neutral"
    assert reading.source == "default"


def test_fuse_skips_signals_below_min_score():
    reading = fuse([MoodSignal("face", "stressed", 0.1)])
    assert reading.mood == "neutral"
    assert reading.source == "default"


def test_fuse_single_strong_signal_wins():
    reading = fuse([MoodSignal("face", "happy", 0.9)])
    assert reading.mood == "happy"
    assert reading.source == "fused"
    assert reading.signals == {"face": "happy"}


def test_fuse_voice_and_text_outweigh_face():
    reading = fuse([
        MoodSignal("face", "neutral", 0.9),
        MoodSignal("voice", "stressed", 0.9),
        MoodSignal("text", "stressed", 0.9),
    ])
    assert reading.mood == "stressed"
    assert reading.signals == {"face": "neutral", "voice": "stressed", "text": "stressed"}


def test_fuse_tie_goes_to_neutral():
    # face(neutral, 0.9)*0.3=0.27 vs voice(happy, 0.9*0.3... craft an exact tie
    reading = fuse([
        MoodSignal("face", "happy", 1.0),   # 0.3
        MoodSignal("voice", "neutral", 1.0 * 0.3 / 0.35),  # 0.3
    ])
    assert reading.mood == "neutral"


def test_mood_reading_summary_for_fused():
    reading = fuse([MoodSignal("face", "happy", 0.9), MoodSignal("text", "happy", 0.9)])
    assert reading.summary() == "face=happy text=happy"


def test_mood_reading_summary_for_non_fused():
    reading = MoodReading("neutral", 1.0, "override", {})
    assert reading.summary() == "override"


def test_mood_reading_as_properties():
    reading = fuse([MoodSignal("voice", "stressed", 0.8)])
    props = reading.as_properties()
    assert props["mood_source"] == "fused"
    assert props["mood_voice"] == "stressed"
    assert "mood_face" not in props
    assert "mood_confidence" in props


# ── detect_override() ───────────────────────────────────────────────────

def test_detect_override_neutral_phrases():
    for phrase in ("I'm fine", "I'm okay", "im good", "I am not stressed"):
        assert detect_override(phrase) == "neutral"


def test_detect_override_happy_phrases():
    for phrase in ("I'm happy", "I'm great", "I'm excited", "I'm in a good mood"):
        assert detect_override(phrase) == "happy"


def test_detect_override_stressed_phrases():
    for phrase in ("I'm stressed", "I'm tired", "I'm so frustrated", "I'm done with this"):
        assert detect_override(phrase) == "stressed"


def test_detect_override_reset_phrases():
    assert detect_override("reset my mood") == "reset"
    assert detect_override("read my mood again") == "reset"
    assert detect_override("forget my mood") == "reset"


def test_detect_override_does_not_fire_on_unrelated_text():
    assert detect_override("I'm good at Python") is None
    assert detect_override("what's the weather") is None
    assert detect_override("") is None


# ── MoodOverride ─────────────────────────────────────────────────────────

def test_mood_override_holds_stated_mood_until_it_expires():
    now = [1000.0]
    override = MoodOverride(minutes=30, clock=lambda: now[0])

    override.update("I'm stressed")
    assert override.current() == "stressed"

    now[0] += 29 * 60
    assert override.current() == "stressed"

    now[0] += 2 * 60
    assert override.current() is None


def test_mood_override_reset_clears_it():
    now = [0.0]
    override = MoodOverride(minutes=30, clock=lambda: now[0])
    override.update("I'm happy")
    assert override.current() == "happy"

    override.update("reset my mood")
    assert override.current() is None


def test_mood_override_update_returns_detected_value():
    override = MoodOverride()
    assert override.update("I'm fine") == "neutral"
    assert override.update("what time is it") is None
