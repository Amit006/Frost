from unittest.mock import patch, MagicMock


def _make_tool():
    mock_client = MagicMock()
    mock_client.search_memory.return_value = [
        {"node": "Person", "properties": {"name": "Rima"}}
    ]
    mock_client.save_fact.return_value = None
    with patch("tools.memory_tool.Neo4jClient", return_value=mock_client):
        from tools.memory_tool import MemoryTool
        tool = MemoryTool()
        tool._client = mock_client
        return tool, mock_client


def test_search_returns_results():
    tool, client = _make_tool()
    results = tool.search("Rima")
    assert results == [{"node": "Person", "properties": {"name": "Rima"}}]
    client.search_memory.assert_called_once_with("Rima")


def test_remember_calls_save_fact():
    tool, client = _make_tool()
    tool.remember("Conversation", {"summary": "talked about goals"})
    client.save_fact.assert_called_once_with("Conversation", {"summary": "talked about goals"})


def test_search_returns_empty_on_error():
    tool, client = _make_tool()
    client.search_memory.side_effect = Exception("connection lost")
    results = tool.search("anything")
    assert results == []
