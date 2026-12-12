import numpy as np
from unittest.mock import MagicMock, patch
import voice.transcriber


def _silent_bytes(secs: float = 0.5, sr: int = 16000) -> bytes:
    return np.zeros(int(secs * sr), dtype=np.int16).tobytes()


def test_transcribe_returns_text():
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (iter([MagicMock(text=" hello world ")]), MagicMock())
    with patch("voice.listener._get_model", return_value=mock_model):
        result = voice.transcriber.transcribe(_silent_bytes())
    assert result == "hello world"


def test_transcribe_returns_empty_for_whitespace():
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (iter([MagicMock(text="   ")]), MagicMock())
    with patch("voice.listener._get_model", return_value=mock_model):
        result = voice.transcriber.transcribe(_silent_bytes())
    assert result == ""


def test_transcribe_returns_empty_on_error():
    mock_model = MagicMock()
    mock_model.transcribe.side_effect = RuntimeError("crash")
    with patch("voice.listener._get_model", return_value=mock_model):
        result = voice.transcriber.transcribe(_silent_bytes())
    assert result == ""
