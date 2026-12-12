import numpy as np
import time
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
