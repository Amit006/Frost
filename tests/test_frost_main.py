from unittest.mock import patch, MagicMock


def _make_frost():
    mock_brain = MagicMock()
    mock_brain.chat.return_value = "Hello, Amit."
    mock_listener = MagicMock()
    mock_listener.last_audio = None
    mock_mood = MagicMock()
    mock_mood.get_current_mood.return_value = "neutral"
    mock_mood.start_background = MagicMock()
    mock_mood.face_signal.return_value = None
    mock_camera = MagicMock()
    mock_camera._feeds = {}
    mock_memory = MagicMock()
    mock_voice_emotion = MagicMock()
    mock_voice_emotion.analyze.return_value = None
    mock_text_emotion = MagicMock()
    mock_text_emotion.analyze.return_value = None

    with patch("frost.Brain", return_value=mock_brain), \
         patch("frost.VoiceListener", return_value=mock_listener), \
         patch("frost.MoodDetector", return_value=mock_mood), \
         patch("frost.CameraMonitor", return_value=mock_camera), \
         patch("frost.Neo4jClient", return_value=mock_memory), \
         patch("frost.VoiceEmotion", return_value=mock_voice_emotion), \
         patch("frost.TextEmotion", return_value=mock_text_emotion), \
         patch("frost.speak"), \
         patch("frost.setup_logging"):
        import frost
        app = frost.Frost()
        app._brain = mock_brain
        app._mood_detector = mock_mood
        app._camera_monitor = mock_camera
    return app, mock_brain, mock_mood


def test_frost_starts_and_stops():
    app, mock_brain, mock_mood = _make_frost()
    with patch("frost.speak") as mock_speak:
        app._handle_utterance("good morning")
    mock_brain.chat.assert_called_once_with("good morning", mood="neutral")
    mock_speak.assert_called_once_with("Hello, Amit.")


def test_frost_ignores_empty_sentinel():
    app, mock_brain, mock_mood = _make_frost()
    with patch("frost.speak") as mock_speak:
        app._handle_utterance("__empty__")
    mock_brain.chat.assert_not_called()
    mock_speak.assert_not_called()


def test_frost_mood_refreshed_on_utterance():
    from core.mood_fusion import MoodSignal
    app, mock_brain, mock_mood = _make_frost()
    mock_mood.face_signal.return_value = MoodSignal("face", "happy", 0.9)
    with patch("frost.speak"):
        app._handle_utterance("hello frost")
    mock_mood.get_current_mood.assert_called_once()
    mock_brain.chat.assert_called_once_with("hello frost", mood="happy")


def test_frost_mood_override_from_speech_wins_over_signals():
    app, mock_brain, mock_mood = _make_frost()
    with patch("frost.speak"):
        app._handle_utterance("I'm stressed")
    mock_brain.chat.assert_called_once_with("I'm stressed", mood="stressed")


def test_frost_saves_turn_to_memory_in_background_thread(monkeypatch):
    app, mock_brain, mock_mood = _make_frost()

    class ImmediateThread:
        def __init__(self, target=None, kwargs=None, daemon=None):
            self._target = target
            self._kwargs = kwargs or {}

        def start(self):
            self._target(**self._kwargs)

    monkeypatch.setattr("frost.threading.Thread", ImmediateThread)
    with patch("frost.speak"):
        app._handle_utterance("good morning")

    app._memory.save_conversation.assert_called_once()
    kwargs = app._memory.save_conversation.call_args.kwargs
    assert kwargs["user_msg"] == "good morning"
    assert kwargs["frost_reply"] == "Hello, Amit."
    assert kwargs["mood"] == "neutral"
    assert kwargs["mood_detail"]["mood_source"] == "default"


def test_frost_does_not_save_fallback_reply(monkeypatch):
    from core.brain_v2 import _FALLBACK
    app, mock_brain, mock_mood = _make_frost()
    mock_brain.chat.return_value = _FALLBACK

    class ImmediateThread:
        def __init__(self, target=None, kwargs=None, daemon=None):
            self._target = target
            self._kwargs = kwargs or {}

        def start(self):
            self._target(**self._kwargs)

    monkeypatch.setattr("frost.threading.Thread", ImmediateThread)
    with patch("frost.speak"):
        app._handle_utterance("hello")

    app._memory.save_conversation.assert_not_called()


def test_frost_shutdown_closes_memory():
    app, mock_brain, mock_mood = _make_frost()
    app.shutdown()
    app._memory.close.assert_called_once()


def test_second_utterance_is_queued_and_interrupts_active_turn():
    app, mock_brain, _ = _make_frost()
    import threading
    app._active_cancel_event = threading.Event()

    app._receive_utterance("what is the weather")

    assert app._active_cancel_event.is_set()
    assert app._request_queue.get_nowait() == "what is the weather"
    app._listener.set_response_busy.assert_called_once_with(True)


def test_response_worker_survives_handler_exception():
    app, _, _ = _make_frost()
    app._worker_running = True
    app._request_queue.put("broken command")
    app._request_queue.put("next command")
    app._worker_wake.set()
    seen = []

    def handle(text, cancel_event):
        if text == "broken command":
            raise RuntimeError("handler failed")
        seen.append(text)
        app._worker_running = False

    with patch.object(app, "_handle_utterance", side_effect=handle), \
         patch.object(app._logger, "exception"), \
         patch("frost.speak"):
        app._response_loop()

    assert seen == ["next command"]
