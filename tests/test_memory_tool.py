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


def test_remember_passes_content_first_then_label():
    tool, client = _make_tool()
    tool.remember("Decision", {"summary": "talked about goals", "topic": "career"})
    client.save_fact.assert_called_once_with(
        "talked about goals", label="Decision", tags=None, properties={"topic": "career"}
    )


def test_remember_joins_strings_when_no_content_key():
    tool, client = _make_tool()
    tool.remember("Memory", {"company": "IBM", "status": "waiting"}, tags=["interview"])
    client.save_fact.assert_called_once_with(
        "company: IBM; status: waiting", label="Memory", tags=["interview"],
        properties={"company": "IBM", "status": "waiting"},
    )


def test_remember_skips_empty():
    tool, client = _make_tool()
    tool.remember("Memory", {})
    client.save_fact.assert_not_called()


def test_search_by_tag_delegates_and_survives_errors():
    tool, client = _make_tool()
    client.search_by_tag.return_value = [{"content": "x"}]
    assert tool.search_by_tag("dsa") == [{"content": "x"}]
    client.search_by_tag.side_effect = Exception("down")
    assert tool.search_by_tag("dsa") == []


def test_search_returns_empty_on_error():
    tool, client = _make_tool()
    client.search_memory.side_effect = Exception("connection lost")
    results = tool.search("anything")
    assert results == []
