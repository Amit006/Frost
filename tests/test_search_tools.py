from unittest.mock import MagicMock, patch

import requests

from tools.huggingface_tool import HuggingFaceTool
from tools.web_search_tool import WebSearchTool


def test_brain_registers_search_tools(monkeypatch):
    from unittest.mock import MagicMock, patch
    model = MagicMock()
    model.bind_tools.return_value = model

    with patch("core.brain_v2.get_chat_model", return_value=model), \
         patch("core.brain_v2.TaskTool"), \
         patch("core.brain_v2.MemoryTool"), \
         patch("core.brain_v2.AppLauncher"), \
         patch("core.brain_v2.EmotionalMemoryTool"), \
         patch("core.brain_v2.ContentTool"), \
         patch("core.brain_v2.VideoTracker"), \
         patch("core.brain_v2.EmailTool"), \
         patch("core.brain_v2.PowerTool"), \
         patch("core.brain_v2.TimeTool"), \
         patch("core.brain_v2.WeatherTool"), \
         patch("core.brain_v2.NewsTool"), \
         patch("core.brain_v2.PresenceTool"):
        from core.brain_v2 import BrainV2
        brain = BrainV2()

    names = set(brain._tool_map)
    assert "search_web" in names
    assert "search_huggingface_models" in names
    assert "search_huggingface_datasets" in names
    assert "describe_camera_view" in names


def test_huggingface_search_models_formats_results():
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = [{
        "id": "sentence-transformers/all-MiniLM-L6-v2",
        "downloads": 123456,
        "likes": 42,
    }]

    with patch("tools.huggingface_tool.requests.get", return_value=response) as get:
        result = HuggingFaceTool().search_models("sentence embeddings", 5)

    assert "sentence-transformers/all-MiniLM-L6-v2" in result
    assert "123,456 downloads" in result
    assert get.call_args.kwargs["params"]["search"] == "sentence embeddings"


def test_huggingface_search_handles_network_failure():
    with patch(
        "tools.huggingface_tool.requests.get",
        side_effect=requests.RequestException("offline"),
    ):
        result = HuggingFaceTool().search_datasets("voice")

    assert "Couldn't reach Hugging Face" in result


def test_web_search_tavily_format():
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"results": [{
        "title": "Example",
        "url": "https://example.com",
        "content": "Example summary",
    }]}

    with patch("tools.web_search_tool.settings") as settings, \
         patch("tools.web_search_tool.requests.post", return_value=response):
        settings.tavily_api_key = "test-key"
        result = WebSearchTool().search("example", 3)

    assert "Example: https://example.com" in result
    assert "Example summary" in result


def test_web_search_duckduckgo_format():
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "Heading": "Python",
        "AbstractText": "A programming language.",
        "AbstractURL": "https://www.python.org",
        "RelatedTopics": [],
    }

    with patch("tools.web_search_tool.settings") as settings, \
         patch("tools.web_search_tool.requests.get", return_value=response):
        settings.tavily_api_key = ""
        result = WebSearchTool().search("Python", 5)

    assert "Python: https://www.python.org" in result
    assert "A programming language." in result


def test_web_search_handles_empty_query():
    assert "Please provide" in WebSearchTool().search("  ")
