from unittest.mock import MagicMock, patch
import voice.speaker  # ensure module imported before patching


def _close_coroutine(coroutine):
    coroutine.close()


def _fail_coroutine(coroutine, message):
    coroutine.close()
    raise Exception(message)


def test_speak_uses_edge_tts():
    with patch("voice.speaker.asyncio") as mock_asyncio:
        mock_asyncio.run.side_effect = _close_coroutine
        voice.speaker.speak("Hello, Amit.")
        mock_asyncio.run.assert_called_once()


def test_speak_falls_back_to_pyttsx3():
    with patch("voice.speaker.asyncio") as mock_asyncio, \
         patch("voice.speaker.pyttsx3") as mock_pyttsx:
        mock_asyncio.run.side_effect = lambda coroutine: _fail_coroutine(
            coroutine, "network error"
        )
        engine = MagicMock()
        mock_pyttsx.init.return_value = engine
        voice.speaker.speak("Fallback test.")
    engine.say.assert_called_once_with("Fallback test.")
    engine.runAndWait.assert_called_once()


def test_speak_ignores_empty_string():
    with patch("voice.speaker.asyncio") as mock_asyncio:
        voice.speaker.speak("")
        voice.speaker.speak("   ")
        mock_asyncio.run.assert_not_called()


def test_stop_speaking_terminates_active_ffplay():
    player = MagicMock()
    player.poll.return_value = None
    player.wait.return_value = 0
    playback = voice.speaker._Playback()
    playback.process = player

    with patch("voice.speaker._active_playback_lock"), \
         patch("voice.speaker._active_playback", playback):
        voice.speaker.stop_speaking()

    assert playback.cancelled.is_set()
    player.terminate.assert_called_once()
