import threading
import numpy as np
import pytest
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def test_inline_command_sent_directly():
    """When wake word + command arrive together, command goes to brain."""
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl._handle_command("open chrome")
    assert received == ["open chrome"]


def test_empty_sends_sentinel():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl._handle_command("")
    assert received == ["__empty__"]


def test_conversation_mode_activates_after_command():
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=lambda x: None)
        assert not vl._in_conversation
        vl._handle_command("hello")
        assert vl._in_conversation


def test_conversation_mode_expires():
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=lambda x: None)
        vl._convo_until = time.time() - 1  # expired
        assert not vl._in_conversation


def test_fallback_mode_always_false():
    from voice.listener import VoiceListener
    vl = VoiceListener(on_utterance=lambda x: None)
    assert vl._fallback_mode is False


def test_contains_wake_word():
    from voice.listener import _contains_wake_word
    assert _contains_wake_word("Hey Frost, what's up?")
    assert _contains_wake_word("frost")
    assert _contains_wake_word("I said Frost's name")
    assert _contains_wake_word("Hey First, how are you?")  # fuzzy match
    assert _contains_wake_word("Fast, tell me")             # fuzzy match
    assert not _contains_wake_word("hey there")
    assert not _contains_wake_word("defrost the chicken")


def test_extract_command_after_wake():
    from voice.listener import _extract_command_after_wake
    assert _extract_command_after_wake("Hey Frost, open Chrome") == "open Chrome"
    assert _extract_command_after_wake("Frost shut down") == "shut down"
    assert _extract_command_after_wake("Hi Frost") == ""
    assert _extract_command_after_wake("Frost, how are you?") == "how are you?"
    # Wake word at end: use text before it
    assert _extract_command_after_wake("How are you, Frost?") == "How are you"
    assert _extract_command_after_wake("How are you, Frost") == "How are you"


def test_clean_wake_words():
    from voice.listener import _clean_wake_words
    assert _clean_wake_words("Hey Frost. How are you?") == "How are you?"
    assert _clean_wake_words("Frost, open Chrome") == "open Chrome"
    assert _clean_wake_words("Hi Frost. What time is it?") == "What time is it?"
    assert _clean_wake_words("What is the weather?") == "What is the weather?"
    assert _clean_wake_words("Frost.") == "Frost."  # nothing after → keep original


def test_transcribe_chunk_takes_worst_segment_not_average():
    with patch("voice.listener._get_model") as mock_get_model:
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=lambda x: None)
        mock_model = MagicMock()
        seg1 = SimpleNamespace(text="hello", avg_logprob=-0.2, no_speech_prob=0.1)
        seg2 = SimpleNamespace(text="world", avg_logprob=-0.4, no_speech_prob=0.3)
        mock_model.transcribe.return_value = ([seg1, seg2], None)
        mock_get_model.return_value = mock_model
        text, avg_logprob, no_speech_prob = vl._transcribe_chunk(np.zeros(10, dtype=np.float32))
    assert "hello" in text and "world" in text
    assert avg_logprob == pytest.approx(-0.4)  # worst segment, not the mean (-0.3)
    assert no_speech_prob == pytest.approx(0.3)


def test_transcribe_chunk_bad_segment_not_diluted_by_good_one():
    """A real-speech segment riding alongside a low-confidence (TV/ambient)
    segment in the same chunk must not average out to 'confident'."""
    from voice.listener import _MIN_LOGPROB
    with patch("voice.listener._get_model") as mock_get_model:
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=lambda x: None)
        mock_model = MagicMock()
        good = SimpleNamespace(text="hey frost", avg_logprob=-0.1, no_speech_prob=0.05)
        bad = SimpleNamespace(text="some tv dialogue", avg_logprob=-1.8, no_speech_prob=0.2)
        mock_model.transcribe.return_value = ([good, bad], None)
        mock_get_model.return_value = mock_model
        text, avg_logprob, no_speech_prob = vl._transcribe_chunk(np.zeros(10, dtype=np.float32))
    assert avg_logprob == pytest.approx(-1.8)
    assert avg_logprob < _MIN_LOGPROB  # correctly rejected, not masked by the good segment


def test_transcribe_chunk_no_segments_returns_low_confidence_sentinel():
    from voice.listener import _MIN_LOGPROB, _MAX_NO_SPEECH_PROB
    with patch("voice.listener._get_model") as mock_get_model:
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=lambda x: None)
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([], None)
        mock_get_model.return_value = mock_model
        text, avg_logprob, no_speech_prob = vl._transcribe_chunk(np.zeros(10, dtype=np.float32))
    assert text == ""
    assert avg_logprob < _MIN_LOGPROB
    assert no_speech_prob > _MAX_NO_SPEECH_PROB


def _drain_loop(vl, settle: float = 0.3):
    """Run _process_loop briefly in a background thread, then stop it."""
    vl._running = True
    t = threading.Thread(target=vl._process_loop, daemon=True)
    t.start()
    time.sleep(settle)
    vl._running = False
    t.join(timeout=2)


def test_process_loop_ignores_low_confidence_wake_word():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        with patch.object(vl, "_transcribe_chunk", return_value=("hey frost open chrome", -3.0, 0.9)):
            vl._audio_queue.put((np.zeros(100, dtype=np.float32), 0.01))
            _drain_loop(vl)
    assert received == []
    assert not vl._in_conversation


def test_process_loop_accepts_high_confidence_wake_word():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        with patch.object(vl, "_transcribe_chunk", return_value=("hey frost open chrome", -0.2, 0.05)):
            vl._audio_queue.put((np.zeros(100, dtype=np.float32), 0.01))
            _drain_loop(vl)
    assert received == ["open chrome"]


def test_process_loop_ignores_low_confidence_in_conversation_mode():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl._convo_until = time.time() + 30
        with patch.object(vl, "_transcribe_chunk", return_value=("some garbled reel dialogue", -3.0, 0.95)):
            vl._audio_queue.put((np.zeros(100, dtype=np.float32), 0.01))
            _drain_loop(vl)
    assert received == []


def test_process_loop_accepts_high_confidence_in_conversation_mode():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl._convo_until = time.time() + 30
        with patch.object(vl, "_transcribe_chunk", return_value=("what time is it", -0.1, 0.02)):
            vl._audio_queue.put((np.zeros(100, dtype=np.float32), 0.01))
            _drain_loop(vl)
    assert received == ["what time is it"]
