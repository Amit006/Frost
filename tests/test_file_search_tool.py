from unittest.mock import MagicMock, patch

from memory.file_index import FileIndex
from tests.test_file_index import FakeEmbedder
from tools.active_window import ActiveFileResolver, WindowInfo
from tools.file_search_tool import CURRENT_FILE_CHARS, FileSearchTool


def make_tool(tmp_path, files=None, window=None, resolved=None):
    root = tmp_path / "docs"
    root.mkdir(exist_ok=True)
    for name, text in (files or {}).items():
        (root / name).write_text(text, encoding="utf-8")
    index = FileIndex(index_dir=tmp_path / "index", roots=[root], embedder=FakeEmbedder())
    resolver = MagicMock(spec=ActiveFileResolver)
    resolver.resolve.return_value = (resolved, window)
    return FileSearchTool(index=index, resolver=resolver), root


def test_search_without_roots_explains_setup():
    with patch("tools.file_search_tool.settings") as fake:
        fake.file_search_root_paths = []
        fake.file_search_max_mb = 10
        assert "FILE_SEARCH_ROOTS" in FileSearchTool().search("anything")


def test_search_before_indexing_asks_for_reindex(tmp_path):
    tool, _ = make_tool(tmp_path, {"a.md": "alpha"})
    assert "reindex" in tool.search("alpha")


def test_reindex_then_search_returns_path_and_lines(tmp_path):
    tool, root = make_tool(tmp_path, {"net.md": "line one\nuse exponential backoff on failure\n"})
    assert "Indexing finished" in tool.reindex(wait=True)
    result = tool.search("exponential backoff")
    assert str(root / "net.md") in result
    assert "(lines 1-2)" in result


def test_read_current_file_returns_text(tmp_path):
    tool, root = make_tool(tmp_path, {"todo.md": "ship the RAG eval\n"})
    tool._resolver.resolve.return_value = (root / "todo.md", WindowInfo(1, "todo.md", "code.exe"))
    result = tool.read_current_file()
    assert result.startswith(f"Current file: {root / 'todo.md'}")
    assert "ship the RAG eval" in result


def test_read_current_file_refuses_secrets(tmp_path):
    tool, root = make_tool(tmp_path)
    secret = root / ".env"
    secret.write_text("ANTHROPIC_API_KEY=sk-live", encoding="utf-8")
    tool._resolver.resolve.return_value = (secret, WindowInfo(1, ".env", "code.exe"))
    result = tool.read_current_file()
    assert "won't read" in result
    assert "sk-live" not in result


def test_read_current_file_truncates_large_text(tmp_path):
    tool, root = make_tool(tmp_path, {"big.txt": "x" * (CURRENT_FILE_CHARS + 500)})
    tool._resolver.resolve.return_value = (root / "big.txt", WindowInfo(1, "big.txt", "notepad.exe"))
    result = tool.read_current_file()
    assert "[Truncated" in result


def test_read_current_file_unknown_window(tmp_path):
    tool, _ = make_tool(tmp_path, window=WindowInfo(1, "Spotify", "Spotify.exe"), resolved=None)
    assert "couldn't work out which file" in tool.read_current_file()


def test_brain_registers_file_tools():
    model = MagicMock()
    model.bind_tools.return_value = model
    patches = [
        "TaskTool", "MemoryTool", "AppLauncher", "EmotionalMemoryTool", "ContentTool",
        "VideoTracker", "EmailTool", "PowerTool", "TimeTool", "WeatherTool", "NewsTool",
        "PresenceTool", "FileSearchTool",
    ]
    with patch("core.brain_v2.get_chat_model", return_value=model):
        ctx = [patch(f"core.brain_v2.{name}") for name in patches]
        for c in ctx:
            c.start()
        try:
            from core.brain_v2 import BrainV2
            names = set(BrainV2()._tool_map)
        finally:
            for c in ctx:
                c.stop()
    assert {"search_my_files", "reindex_my_files", "read_current_file"} <= names
