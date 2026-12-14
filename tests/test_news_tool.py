"""Tests for tools.news_tool — Tavily-backed news lookup."""
from unittest.mock import patch, MagicMock
import requests

from tools.news_tool import NewsTool


def _mock_response(json_data):
    resp = MagicMock()
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


def test_get_news_returns_formatted_digest():
    nt = NewsTool()
    resp = _mock_response({"results": [
        {"title": "Big Thing Happened", "content": "Something notable occurred today in the world."},
        {"title": "Another Headline", "content": "More details about another event."},
    ]})
    with patch("tools.news_tool.settings") as mock_settings, \
         patch("tools.news_tool.requests.post", return_value=resp) as mock_post:
        mock_settings.tavily_api_key = "fake-key"
        result = nt.get_news("AI")
    assert "Big Thing Happened" in result
    assert "Another Headline" in result
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["json"]["topic"] == "news"
    assert "AI" in call_kwargs["json"]["query"]


def test_get_news_no_topic_uses_top_headlines_query():
    nt = NewsTool()
    resp = _mock_response({"results": [{"title": "Headline", "content": "Body"}]})
    with patch("tools.news_tool.settings") as mock_settings, \
         patch("tools.news_tool.requests.post", return_value=resp) as mock_post:
        mock_settings.tavily_api_key = "fake-key"
        nt.get_news("")
    assert "top news headlines" in mock_post.call_args.kwargs["json"]["query"]


def test_get_news_no_api_key_returns_friendly_message():
    nt = NewsTool()
    with patch("tools.news_tool.settings") as mock_settings:
        mock_settings.tavily_api_key = ""
        result = nt.get_news("AI")
    assert "isn't configured" in result


def test_get_news_request_failure_returns_friendly_message():
    nt = NewsTool()
    with patch("tools.news_tool.settings") as mock_settings, \
         patch("tools.news_tool.requests.post", side_effect=requests.RequestException("down")):
        mock_settings.tavily_api_key = "fake-key"
        result = nt.get_news("AI")
    assert "Couldn't reach" in result
