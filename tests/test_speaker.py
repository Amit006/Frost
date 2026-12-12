from unittest.mock import MagicMock, patch
import voice.speaker  # ensure module imported before patching


def test_speak_uses_edge_tts():
    with patch("voice.speaker.asyncio") as mock_asyncio:
        mock_asyncio.run.return_value = None
        voice.speaker.speak("Hello, Amit.")
        mock_asyncio.run.assert_called_once()


def test_speak_falls_back_to_pyttsx3():
    with patch("voice.speaker.asyncio") as mock_asyncio, \
         patch("voice.speaker.pyttsx3") as mock_pyttsx:
        mock_asyncio.run.side_effect = Exception("network error")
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
