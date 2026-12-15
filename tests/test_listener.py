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
    assert not _contains_wake_word("Fast, tell me")
    assert not _contains_wake_word("first")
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


def test_transcribe_chunk_uses_unbiased_prompt_vad_and_beam_search():
    with patch("voice.listener._get_model") as mock_get_model:
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=lambda x: None)
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([], None)
        mock_get_model.return_value = mock_model

        vl._transcribe_chunk(np.zeros(10, dtype=np.float32))

    kwargs = mock_model.transcribe.call_args.kwargs
    assert kwargs["beam_size"] == 2
    assert kwargs["vad_filter"] is True
    assert kwargs["vad_parameters"] == {
        "threshold": 0.5,
        "min_speech_duration_ms": 200,
        "min_silence_duration_ms": 400,
    }
    assert not kwargs.get("initial_prompt")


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


def test_process_loop_wake_word_keeps_last_audio():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        audio = np.ones(100, dtype=np.float32) * 0.5
        with patch.object(vl, "_transcribe_chunk", return_value=("hey frost open chrome", -0.2, 0.05)):
            vl._audio_queue.put((audio, 0.01))
            _drain_loop(vl)
    assert received == ["open chrome"]
    assert vl.last_audio is not None
    assert np.array_equal(vl.last_audio, audio)


def test_process_loop_conversation_mode_keeps_last_audio():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl._convo_until = time.time() + 30
        audio = np.ones(100, dtype=np.float32) * 0.3
        with patch.object(vl, "_transcribe_chunk", return_value=("what time is it", -0.1, 0.02)):
            vl._audio_queue.put((audio, 0.01))
            _drain_loop(vl)
    assert received == ["what time is it"]
    assert np.array_equal(vl.last_audio, audio)


def test_process_loop_rejects_fuzzy_word_without_wake_phrase():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        with patch.object(
            vl,
            "_transcribe_chunk",
            return_value=("Fast, tell me", -0.1, 0.02),
        ):
            vl._audio_queue.put((np.zeros(100, dtype=np.float32), 0.01))
            _drain_loop(vl)

    assert received == []
    assert not vl._in_conversation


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


def test_duplicate_command_is_debounced():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl._handle_command("what time is it")
        vl._handle_command("what time is it")
    assert received == ["what time is it"]


def test_busy_listener_delivers_interrupt_command():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl.set_response_busy(True)
        vl._handle_command("stop")
    assert received == ["stop"]


def test_busy_listener_ignores_reply_echo_without_wake_word():
    received = []
    with patch("voice.listener._get_model"), \
         patch("voice.listener._show_processing"), \
         patch("voice.listener._beep"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl.set_response_busy(True)
        with patch.object(
            vl,
            "_transcribe_chunk",
            return_value=("I am well thank you for asking", -0.2, 0.02),
        ):
            vl._audio_queue.put((np.zeros(100, dtype=np.float32), 0.01))
            _drain_loop(vl)
    assert received == []


def test_queued_tts_echo_stays_ignored_after_reply_finishes():
    received = []
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl._audio_queue.put((np.zeros(100, dtype=np.float32), 0.01, True))
        with patch.object(
            vl,
            "_transcribe_chunk",
            return_value=("I am well thank you for asking", -0.2, 0.02),
        ):
            _drain_loop(vl)
    assert received == []


def test_busy_listener_accepts_explicit_wake_word_interrupt():
    received = []
    with patch("voice.listener._get_model"), \
         patch("voice.listener._show_processing"), \
         patch("voice.listener._beep"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        vl.set_response_busy(True)
        with patch.object(
            vl,
            "_transcribe_chunk",
            return_value=("Hey Frost, stop", -0.2, 0.02),
        ):
            vl._audio_queue.put((np.zeros(100, dtype=np.float32), 0.01))
            _drain_loop(vl)
    assert received == ["stop"]


def test_speech_segmenter_waits_for_sentence_pause_and_joins_frames():
    from voice.listener import _UtteranceSegmenter

    segmenter = _UtteranceSegmenter()
    assert segmenter.push(np.array([1.0]), 0.02, False, 0.0) is None
    assert segmenter.push(np.array([2.0]), 0.02, False, 0.25) is None
    assert segmenter.push(np.zeros(1), 0.0, False, 0.5) is None
    assert segmenter.push(np.zeros(1), 0.0, False, 1.0) is None

    result = segmenter.push(np.zeros(1), 0.0, False, 1.25)

    assert result is not None
    audio, peak_rms, captured_busy = result
    assert audio[:2].tolist() == [1.0, 2.0]
    assert peak_rms == 0.02
    assert not captured_busy


def test_speech_segmenter_keeps_two_quiet_preroll_frames():
    from voice.listener import _UtteranceSegmenter

    segmenter = _UtteranceSegmenter()
    segmenter.push(np.array([0.001]), 0.0, False, 0.0)
    segmenter.push(np.array([0.002]), 0.0, False, 0.25)
    segmenter.push(np.array([0.03]), 0.02, False, 0.5)
    segmenter.push(np.zeros(1), 0.0, False, 0.75)
    segmenter.push(np.zeros(1), 0.0, False, 1.0)
    segmenter.push(np.zeros(1), 0.0, False, 1.25)
    result = segmenter.push(np.zeros(1), 0.0, False, 1.5)

    assert result is not None
    assert result[0][:3].tolist() == [0.001, 0.002, 0.03]


def test_speech_segmenter_reset_discards_preroll_from_previous_capture_state():
    from voice.listener import _UtteranceSegmenter

    segmenter = _UtteranceSegmenter()
    segmenter.push(np.array([0.001]), 0.0, False, 0.0)
    segmenter.reset()
    segmenter.push(np.array([0.03]), 0.02, True, 0.25)
    segmenter.push(np.zeros(1), 0.0, True, 0.5)
    segmenter.push(np.zeros(1), 0.0, True, 0.75)
    segmenter.push(np.zeros(1), 0.0, True, 1.0)
    result = segmenter.push(np.zeros(1), 0.0, True, 1.25)

    assert result is not None
    assert result[0][0] == pytest.approx(0.03)


def test_speech_segmenter_remembers_if_speech_started_during_reply():
    from voice.listener import _UtteranceSegmenter

    segmenter = _UtteranceSegmenter()
    segmenter.push(np.array([1.0]), 0.02, True, 0.0)
    segmenter.push(np.zeros(1), 0.0, False, 0.25)
    segmenter.push(np.zeros(1), 0.0, False, 0.5)
    result = segmenter.push(np.zeros(1), 0.0, False, 0.75)
    if result is None:
        result = segmenter.push(np.zeros(1), 0.0, False, 1.0)

    assert result is not None
    assert result[2] is True


def test_explicit_interrupt_requires_frost_wake_word():
    from voice.listener import _extract_explicit_wake_command

    assert _extract_explicit_wake_command("Hey Frost, stop speaking") == "stop speaking"
    assert _extract_explicit_wake_command("I am well, thank you") == ""
    assert _extract_explicit_wake_command("First, stop") == ""


def test_idle_response_worker_does_not_extend_conversation_window():
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=lambda _: None)
        vl.set_response_busy(False)

    assert not vl._in_conversation


def test_busy_to_idle_transition_opens_conversation_window():
    with patch("voice.listener._get_model"):
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=lambda _: None)
        vl.set_response_busy(True)
        vl.set_response_busy(False)

    assert vl._in_conversation


def test_recording_uses_one_persistent_input_stream():
    from voice.listener import VoiceListener

    listener = VoiceListener(on_utterance=lambda _: None)
    listener._running = True

    class FakeStream:
        def __init__(self):
            self.read_count = 0
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def read(self, frames):
            self.read_count += 1
            if self.read_count == 3:
                listener._running = False
            return np.zeros((frames, 1), dtype=np.int16), False

    stream = FakeStream()
    with patch("voice.listener.sd.InputStream", return_value=stream) as input_stream:
        listener._start_recording_thread()
        listener._recording_thread.join(timeout=2)

    assert not listener._recording_thread.is_alive()
    input_stream.assert_called_once()
    assert stream.read_count == 3
    assert stream.closed


def test_recording_drops_partial_utterance_when_response_state_changes():
    from voice.listener import VoiceListener

    listener = VoiceListener(on_utterance=lambda _: None)
    listener._running = True

    class FakeStream:
        def __init__(self):
            self.read_count = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, frames):
            time.sleep(0.02)
            self.read_count += 1
            if self.read_count == 1:
                value = 10000
            elif self.read_count == 2:
                listener.set_response_busy(True)
                value = 20000
            elif self.read_count in (3, 4):
                value = 20000
            else:
                value = 0
            if self.read_count == 6:
                listener._running = False
            return np.full((frames, 1), value, dtype=np.int16), False

    stream = FakeStream()
    with patch("voice.listener._END_OF_UTTERANCE_SECONDS", 0.01), \
         patch("voice.listener.sd.InputStream", return_value=stream):
        listener._start_recording_thread()
        listener._recording_thread.join(timeout=2)

    audio, _, captured_busy = listener._audio_queue.get_nowait()

    assert captured_busy
    assert audio[0] == pytest.approx(20000 / 32768.0)
