from unittest.mock import patch, MagicMock
from langchain_core.messages import AIMessage


def _mock_model(response_text: str):
    mock = MagicMock()
    mock.bind_tools.return_value = mock
    msg = AIMessage(content=response_text)
    mock.invoke.return_value = msg
    return mock


def test_brain_returns_text_response():
    mock_model = _mock_model("Good morning, Amit.")
    with patch("core.brain.get_chat_model", return_value=mock_model), \
         patch("core.brain.TaskTool"), \
         patch("core.brain.MemoryTool"):
        from core.brain import Brain
        brain = Brain()
        reply = brain.chat("Good morning Frost")
    assert "Good morning" in reply


def test_brain_accepts_mood():
    mock_model = _mock_model("I'm here for you.")
    with patch("core.brain.get_chat_model", return_value=mock_model), \
         patch("core.brain.TaskTool"), \
         patch("core.brain.MemoryTool"):
        from core.brain import Brain
        brain = Brain()
        reply = brain.chat("I'm feeling low", mood="stressed")
    assert isinstance(reply, str) and len(reply) > 0


def test_brain_returns_string_on_error():
    mock_model = MagicMock()
    mock_model.bind_tools.return_value = mock_model
    mock_model.invoke.side_effect = Exception("API down")
    with patch("core.brain.get_chat_model", return_value=mock_model), \
         patch("core.brain.TaskTool"), \
         patch("core.brain.MemoryTool"):
        from core.brain import Brain
        brain = Brain()
        reply = brain.chat("hello")
    assert isinstance(reply, str)
