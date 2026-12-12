from unittest.mock import patch, MagicMock
from pathlib import Path


def _make_tool(neo4j_results=None):
    mock_client = MagicMock()
    mock_client.search_memory.return_value = neo4j_results or []
    with patch("tools.emotional_memory_tool.Neo4jClient", return_value=mock_client):
        from tools.emotional_memory_tool import EmotionalMemoryTool
        tool = EmotionalMemoryTool()
        tool._client = mock_client
    return tool, mock_client


def test_search_person_queries_neo4j():
    tool, client = _make_tool([{"node": "Person", "properties": {"name": "Rima"}}])
    result = tool.recall_person("Rima")
    client.search_memory.assert_called_once_with("Rima")
    assert result["neo4j"] == [{"node": "Person", "properties": {"name": "Rima"}}]


def test_find_media_files_returns_list(tmp_path):
    # Create fake media files
    (tmp_path / "Rima_birthday.jpg").write_bytes(b"fake")
    (tmp_path / "rima_voice.mp3").write_bytes(b"fake")
    (tmp_path / "other.txt").write_bytes(b"fake")

    tool, _ = _make_tool()
    files = tool.find_media_for("Rima", search_root=tmp_path)
    names = [Path(f).name for f in files]
    assert "Rima_birthday.jpg" in names
    assert "rima_voice.mp3" in names
    assert "other.txt" not in names


def test_recall_person_returns_empty_on_error():
    tool, client = _make_tool()
    client.search_memory.side_effect = Exception("DB offline")
    result = tool.recall_person("Rima")
    assert result == {"neo4j": [], "media": []}
