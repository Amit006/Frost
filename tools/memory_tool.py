from typing import Any, Dict, List

from memory.neo4j_client import Neo4jClient
from core.logging_setup import get_logger

logger = get_logger(__name__)


class MemoryTool:
    def __init__(self):
        self._client = Neo4jClient()

    def search(self, query: str) -> List[Dict]:
        try:
            return self._client.search_memory(query)
        except Exception as exc:
            logger.error("MemoryTool.search failed: %s", exc)
            return []

    def remember(self, label: str, properties: Dict[str, Any]) -> None:
        self._client.save_fact(label, properties)
