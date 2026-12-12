from neo4j import GraphDatabase
from core.logging_setup import get_logger

logger = get_logger(__name__)


class Neo4jClient:
    def __init__(self):
        from config.settings import settings
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        )

    def close(self) -> None:
        self._driver.close()

    def save_conversation(self, user_msg: str, frost_reply: str, mood: str = "neutral") -> None:
        try:
            with self._driver.session() as s:
                s.run(
                    "CREATE (c:FrostConversation {user_message:$u, frost_reply:$r, mood:$m, timestamp:datetime()})",
                    u=user_msg, r=frost_reply, m=mood,
                )
        except Exception as e:
            logger.error({"event": "neo4j_write_failed", "op": "save_conversation", "error": str(e)})

    def get_recent_conversations(self, limit: int = 5) -> list[dict]:
        try:
            with self._driver.session() as s:
                return s.run(
                    "MATCH (c:FrostConversation) RETURN c.user_message AS user_msg, "
                    "c.frost_reply AS frost_reply ORDER BY c.timestamp DESC LIMIT $l",
                    l=limit,
                ).data()
        except Exception as e:
            logger.error({"event": "neo4j_read_failed", "error": str(e)})
            return []

    def search_memory(self, query: str, limit: int = 5) -> list[dict]:
        try:
            with self._driver.session() as s:
                return s.run(
                    """MATCH (m)
                       WHERE (m:Memory OR m:FrostConversation OR m:concept OR m:Decision)
                         AND toLower(coalesce(m.content, m.user_message, m.title, "")) CONTAINS toLower($q)
                       RETURN coalesce(m.content, m.user_message, m.title) AS content, labels(m) AS labels
                       LIMIT $l""",
                    q=query, l=limit,
                ).data()
        except Exception as e:
            logger.error({"event": "neo4j_search_failed", "error": str(e)})
            return []

    def save_fact(self, content: str, label: str = "Memory") -> None:
        try:
            with self._driver.session() as s:
                s.run(
                    f"CREATE (m:{label} {{content:$c, source:'frost', timestamp:datetime()}})",
                    c=content,
                )
        except Exception as e:
            logger.error({"event": "neo4j_write_failed", "op": "save_fact", "error": str(e)})
