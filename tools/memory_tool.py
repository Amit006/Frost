from typing import Any, Dict, List, Optional

from memory.neo4j_client import Neo4jClient
from core.logging_setup import get_logger

logger = get_logger(__name__)

_CONTENT_KEYS = ("content", "summary", "text", "fact", "note")


class MemoryTool:
    def __init__(self):
        self._client = Neo4jClient()

    def search(self, query: str) -> List[Dict]:
        try:
            return self._client.search_memory(query)
        except Exception as exc:
            logger.error("MemoryTool.search failed: %s", exc)
            return []

    def search_by_tag(self, tag: str) -> List[Dict]:
        try:
            return self._client.search_by_tag(tag)
        except Exception as exc:
            logger.error("MemoryTool.search_by_tag failed: %s", exc)
            return []

    def remember(
        self,
        label: str,
        properties: Dict[str, Any],
        tags: Optional[List[str]] = None,
    ) -> None:
        """Save a fact. The text comes from the first of content/summary/text/fact/note,
        or from all string values if none of those is set."""
        props = dict(properties or {})
        content = next((props.pop(k) for k in _CONTENT_KEYS if isinstance(props.get(k), str)), None)
        if content is None:
            content = "; ".join(f"{k}: {v}" for k, v in props.items() if isinstance(v, str))
        if not content:
            logger.warning("MemoryTool.remember called with no text to save")
            return
        try:
            self._client.save_fact(content, label=label, tags=tags, properties=props)
        except Exception as exc:
            logger.error("MemoryTool.remember failed: %s", exc)
