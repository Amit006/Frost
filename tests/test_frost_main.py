from unittest.mock import patch, MagicMock


def _make_frost():
    mock_brain = MagicMock()
    mock_brain.chat.return_value = "Hello, Amit."
    mock_listener = MagicMock()
    mock_mood = MagicMock()
    mock_mood.get_current_mood.return_value = "neutral"
    mock_mood.start_background = MagicMock()
    mock_camera = MagicMock()
    mock_camera._feeds = {}

    with patch("frost.Brain", return_value=mock_brain), \
         patch("frost.VoiceListener", return_value=mock_listener), \
         patch("frost.MoodDetector", return_value=mock_mood), \
         patch("frost.CameraMonitor", return_value=mock_camera), \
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
    app, mock_brain, mock_mood = _make_frost()
    mock_mood.get_current_mood.return_value = "happy"
    with patch("frost.speak"):
        app._handle_utterance("hello frost")
    mock_mood.get_current_mood.assert_called_once()
    mock_brain.chat.assert_called_once_with("hello frost", mood="happy")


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
