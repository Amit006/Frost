"""News lookup via Tavily's search API (topic="news")."""
import requests

from config.settings import settings
from core.logging_setup import get_logger

logger = get_logger(__name__)

_TAVILY_URL = "https://api.tavily.com/search"
_TIMEOUT = 8


class NewsTool:
    def get_news(self, topic: str = "") -> str:
        if not settings.tavily_api_key:
            return "News lookup isn't configured (no Tavily API key)."

        query = f"latest news on {topic}" if topic.strip() else "today's top news headlines"
        try:
            resp = requests.post(
                _TAVILY_URL,
                json={
                    "api_key": settings.tavily_api_key,
                    "query": query,
                    "topic": "news",
                    "search_depth": "basic",
                    "max_results": 5,
                },
                timeout=_TIMEOUT,
            )
            resp.raise_for_status()
            results = resp.json().get("results") or []
            if not results:
                return f"No news found for '{topic or 'today'}'."
            lines = [f"- {r['title']}: {r.get('content', '')[:150]}" for r in results]
            return "\n".join(lines)
        except requests.RequestException as exc:
            logger.error("NewsTool request failed: %s", exc)
            return "Couldn't reach the news service right now."
        except Exception as exc:
            logger.error("NewsTool error: %s", exc)
            return "Something went wrong looking up the news."
