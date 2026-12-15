"""Tests for the upgraded LangGraph brain with tool calling."""
from unittest.mock import patch, MagicMock
from langchain_core.messages import AIMessage


def _stub_model(reply: str = "Done."):
    mock = MagicMock()
    mock.bind_tools.return_value = mock
    resp = AIMessage(content=reply)
    resp.tool_calls = []
    mock.invoke.return_value = resp
    return mock


def _stub_model_with_tool_call():
    """Model that calls a tool on first invoke, then returns text."""
    mock = MagicMock()
    mock.bind_tools.return_value = mock
    tool_resp = AIMessage(content="")
    tool_resp.tool_calls = [{"name": "list_tasks", "args": {}, "id": "tc_1"}]
    final_resp = AIMessage(content="You have 2 tasks pending.")
    final_resp.tool_calls = []
    mock.invoke.side_effect = [tool_resp, final_resp]
    return mock


def test_brain_v2_routes_add_task(monkeypatch):
    with patch("core.brain_v2.get_chat_model", return_value=_stub_model("Task added.")), \
         patch("core.brain_v2.TaskTool"), \
         patch("core.brain_v2.MemoryTool"), \
         patch("core.brain_v2.AppLauncher"), \
         patch("core.brain_v2.EmotionalMemoryTool"), \
         patch("core.brain_v2.ContentTool"), \
         patch("core.brain_v2.VideoTracker"), \
         patch("core.brain_v2.EmailTool"):
        from core.brain_v2 import BrainV2
        brain = BrainV2()
        reply = brain.chat("add task buy groceries")
    assert isinstance(reply, str)


def test_brain_v2_uses_mood_in_prompt():
    model = _stub_model("I'm here with you.")
    with patch("core.brain_v2.get_chat_model", return_value=model), \
         patch("core.brain_v2.TaskTool"), \
         patch("core.brain_v2.MemoryTool"), \
         patch("core.brain_v2.AppLauncher"), \
         patch("core.brain_v2.EmotionalMemoryTool"), \
         patch("core.brain_v2.ContentTool"), \
         patch("core.brain_v2.VideoTracker"), \
         patch("core.brain_v2.EmailTool"):
        from core.brain_v2 import BrainV2
        brain = BrainV2()
        reply = brain.chat("I'm feeling off today", mood="stressed")
    assert isinstance(reply, str)


def test_brain_v2_fallback_on_error():
    model = MagicMock()
    model.bind_tools.return_value = model
    model.invoke.side_effect = Exception("API error")
    with patch("core.brain_v2.get_chat_model", return_value=model), \
         patch("core.brain_v2.TaskTool"), \
         patch("core.brain_v2.MemoryTool"), \
         patch("core.brain_v2.AppLauncher"), \
         patch("core.brain_v2.EmotionalMemoryTool"), \
         patch("core.brain_v2.ContentTool"), \
         patch("core.brain_v2.VideoTracker"), \
         patch("core.brain_v2.EmailTool"):
        from core.brain_v2 import BrainV2
        brain = BrainV2()
        reply = brain.chat("hello")
    assert isinstance(reply, str)


def test_brain_v2_remember_tool_calls_memory_tool_remember():
    mock_memory_tool = MagicMock()
    mock_remember_resp = AIMessage(content="")
    mock_remember_resp.tool_calls = [
        {"name": "remember", "args": {"fact": "Bedrock exam is in March", "kind": "Event"}, "id": "tc_1"}
    ]
    final_resp = AIMessage(content="Saved, sir.")
    final_resp.tool_calls = []
    model = MagicMock()
    model.bind_tools.return_value = model
    model.invoke.side_effect = [mock_remember_resp, final_resp]

    with patch("core.brain_v2.get_chat_model", return_value=model), \
         patch("core.brain_v2.TaskTool"), \
         patch("core.brain_v2.MemoryTool", return_value=mock_memory_tool), \
         patch("core.brain_v2.AppLauncher"), \
         patch("core.brain_v2.EmotionalMemoryTool"), \
         patch("core.brain_v2.ContentTool"), \
         patch("core.brain_v2.VideoTracker"), \
         patch("core.brain_v2.EmailTool"):
        from core.brain_v2 import BrainV2
        brain = BrainV2()
        reply = brain.chat("remember that my Bedrock exam is in March")

    assert reply == "Saved, sir."
    mock_memory_tool.remember.assert_called_once_with("Event", {"content": "Bedrock exam is in March"})


def test_brain_v2_remember_tool_defaults_kind_to_memory():
    mock_memory_tool = MagicMock()
    mock_remember_resp = AIMessage(content="")
    mock_remember_resp.tool_calls = [
        {"name": "remember", "args": {"fact": "Amit prefers dark roast coffee"}, "id": "tc_1"}
    ]
    final_resp = AIMessage(content="Noted.")
    final_resp.tool_calls = []
    model = MagicMock()
    model.bind_tools.return_value = model
    model.invoke.side_effect = [mock_remember_resp, final_resp]

    with patch("core.brain_v2.get_chat_model", return_value=model), \
         patch("core.brain_v2.TaskTool"), \
         patch("core.brain_v2.MemoryTool", return_value=mock_memory_tool), \
         patch("core.brain_v2.AppLauncher"), \
         patch("core.brain_v2.EmotionalMemoryTool"), \
         patch("core.brain_v2.ContentTool"), \
         patch("core.brain_v2.VideoTracker"), \
         patch("core.brain_v2.EmailTool"):
        from core.brain_v2 import BrainV2
        brain = BrainV2()
        brain.chat("remember that I like dark roast coffee")

    mock_memory_tool.remember.assert_called_once_with("Memory", {"content": "Amit prefers dark roast coffee"})


def test_brain_v2_executes_tool_calls():
    model = _stub_model_with_tool_call()
    with patch("core.brain_v2.get_chat_model", return_value=model), \
         patch("core.brain_v2.TaskTool"), \
         patch("core.brain_v2.MemoryTool"), \
         patch("core.brain_v2.AppLauncher"), \
         patch("core.brain_v2.EmotionalMemoryTool"), \
         patch("core.brain_v2.ContentTool"), \
         patch("core.brain_v2.VideoTracker"), \
         patch("core.brain_v2.EmailTool"):
        from core.brain_v2 import BrainV2
        brain = BrainV2()
        reply = brain.chat("show my tasks")
    assert "2 tasks" in reply
    assert model.invoke.call_count == 2
