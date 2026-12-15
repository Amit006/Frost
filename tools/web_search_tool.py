"""Read-only web search with no-key fallbacks and optional Tavily support."""
import re
import xml.etree.ElementTree as ET

import requests

from config.settings import settings
from core.logging_setup import get_logger

logger = get_logger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
DDG_URL = "https://api.duckduckgo.com/"
BING_RSS_URL = "https://www.bing.com/search"
TIMEOUT = 8


class WebSearchTool:
    def search(self, query: str, max_results: int = 5) -> str:
        query = query.strip()
        if not query:
            return "Please provide a search query."

        max_results = max(1, min(max_results, 10))
        if settings.tavily_api_key:
            try:
                return self._search_tavily(query, max_results)
            except requests.RequestException as exc:
                logger.warning("Tavily web search failed; trying free fallback: %s", exc)

        try:
            return self._search_duckduckgo(query, max_results)
        except requests.RequestException:
            try:
                return self._search_bing_rss(query, max_results)
            except requests.RequestException as exc:
                logger.error("Web search request failed: %s", exc)
                return "Couldn't reach a web search service right now."
        except Exception as exc:
            logger.error("WebSearchTool error: %s", exc)
            return "Something went wrong while searching the web."

    def _search_tavily(self, query: str, max_results: int) -> str:
        response = requests.post(
            TAVILY_URL,
            json={
                "api_key": settings.tavily_api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": max_results,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        results = response.json().get("results") or []
        if not results:
            return f"No web results found for '{query}'."
        return "\n".join(
            f"- {item.get('title', 'Untitled')}: "
            f"{item.get('url', '')}\n  {item.get('content', '')[:220]}"
            for item in results
        )

    def _search_duckduckgo(self, query: str, max_results: int) -> str:
        response = requests.get(
            DDG_URL,
            params={
                "q": query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
            },
            timeout=TIMEOUT,
            headers={"User-Agent": "FrostAssistant/1.0"},
        )
        response.raise_for_status()
        data = response.json()

        lines = []
        abstract = data.get("AbstractText", "").strip()
        if abstract:
            lines.append(
                f"- {data.get('Heading') or query}: "
                f"{data.get('AbstractURL') or ''}\n  {abstract}"
            )

        for topic in data.get("RelatedTopics", []):
            if len(lines) >= max_results:
                break
            if "Topics" in topic:
                continue
            text = topic.get("Text", "").strip()
            url = topic.get("FirstURL", "").strip()
            if text:
                lines.append(f"- {text[:180]}{': ' + url if url else ''}")

        if not lines:
            raise requests.RequestException("DuckDuckGo returned no answer")
        return "\n".join(lines[:max_results])

    def _search_bing_rss(self, query: str, max_results: int) -> str:
        response = requests.get(
            BING_RSS_URL,
            params={"q": query, "format": "rss"},
            timeout=TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0 FrostAssistant/1.0"},
        )
        response.raise_for_status()
        root = ET.fromstring(response.text)
        lines = []
        for item in root.findall(".//item"):
            if len(lines) >= max_results:
                break
            title = item.findtext("title", "").strip()
            link = item.findtext("link", "").strip()
            description = re.sub(r"<[^>]+>", "", item.findtext("description", "")).strip()
            if title or link:
                lines.append(f"- {title}: {link}\n  {description[:220]}")
        if not lines:
            return f"No web results found for '{query}'."
        return "\n".join(lines)
