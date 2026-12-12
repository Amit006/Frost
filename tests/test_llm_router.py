from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage


def test_returns_ai_message():
    with patch("core.llm_router.get_chat_model") as mock_get:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Hello.")
        mock_get.return_value = mock_llm
        from core.llm_router import invoke_with_fallback
        result = invoke_with_fallback([HumanMessage(content="Hi")])
    assert result.content == "Hello."


def test_falls_back_on_primary_error():
    primary = MagicMock()
    primary.invoke.side_effect = Exception("rate limit")
    fallback = MagicMock()
    fallback.invoke.return_value = AIMessage(content="Fallback.")

    def side_effect(model):
        return primary if "sonnet" in model else fallback

    import importlib
    import core.llm_router as r
    importlib.reload(r)
    with patch("core.llm_router.get_chat_model", side_effect=side_effect):
        result = r.invoke_with_fallback([HumanMessage(content="Hi")])
    assert result.content == "Fallback."


def test_smart_routing_for_email():
    from core.llm_router import needs_smart_model
    assert needs_smart_model("send an email to John")
    assert needs_smart_model("draft a message to the team")
    assert needs_smart_model("compose an email about the meeting")
    assert not needs_smart_model("how are you?")
    assert not needs_smart_model("add a task")
    assert not needs_smart_model("open chrome")


def test_raises_when_all_fail():
    import pytest
    import importlib
    import core.llm_router as r
    importlib.reload(r)
    with patch("core.llm_router.get_chat_model") as mock_get:
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("down")
        mock_get.return_value = mock_llm
        with pytest.raises(RuntimeError, match="All LLM models failed"):
            r.invoke_with_fallback([HumanMessage(content="Hi")])
