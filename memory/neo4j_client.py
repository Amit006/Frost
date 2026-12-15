import re
from typing import Any, Iterable, Mapping, Optional

from neo4j import GraphDatabase
from core.logging_setup import get_logger
from memory.tags import (
    SEARCH_INDEX_NAME,
    SEARCHABLE_LABELS,
    WRITABLE_LABELS,
    build_search_text,
    lucene_query,
    merge_tags,
    node_text,
    normalize_tags,
    query_terms,
)

logger = get_logger(__name__)

_PROP_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
# Properties Frost sets itself; callers can't override them.
_RESERVED_PROPS = frozenset({"content", "source", "timestamp", "tags", "search_text", "kind"})
_MAX_OBSERVATIONS_SHOWN = 5


def create_search_index_query() -> str:
    """Cypher that creates the full-text index if it doesn't exist (idempotent).

    Labels and property names come from memory.tags constants, never from input.
    `observations` and `tags` are lists; `search_text` is a joined string that
    covers them too, in case the Neo4j version doesn't index list values.
    """
    labels = "|".join(SEARCHABLE_LABELS)
    props = ", ".join(
        f"n.{p}" for p in ("name", "title", "content", "user_message",
                           "observations", "tags", "search_text")
    )
    return (
        f"CREATE FULLTEXT INDEX {SEARCH_INDEX_NAME} IF NOT EXISTS "
        f"FOR (n:{labels}) ON EACH [{props}]"
    )


def _clean_props(properties: Optional[Mapping[str, Any]]) -> dict:
    """Keep simple, safely named properties; drop reserved keys and odd values."""
    clean: dict = {}
    for key, value in (properties or {}).items():
        if not isinstance(key, str) or not _PROP_KEY.match(key) or key in _RESERVED_PROPS:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, (str, int, float, bool)) for v in value):
            clean[key] = list(value)
    return clean


def _shape_result(row: Mapping[str, Any]) -> dict:
    out = {k: v for k, v in dict(row).items() if v not in (None, [], "")}
    obs = out.get("observations")
    if isinstance(obs, list) and len(obs) > _MAX_OBSERVATIONS_SHOWN:
        out["observations"] = obs[:_MAX_OBSERVATIONS_SHOWN]
    return out


_RETURN_FIELDS = (
    "coalesce(m.content, m.user_message, m.title, m.name) AS content, "
    "m.name AS name, m.type AS type, m.observations AS observations, "
    "m.frost_reply AS frost_reply, m.tags AS tags, labels(m) AS labels"
)


class Neo4jClient:
    def __init__(self):
        from config.settings import settings
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        )
        self._index_attempted = False

    def close(self) -> None:
        self._driver.close()

    # ── setup ────────────────────────────────────────────────────────────────
    def ensure_search_index(self) -> bool:
        """Create the full-text index if it's missing. Safe to call repeatedly."""
        try:
            with self._driver.session() as s:
                s.run(create_search_index_query())
            return True
        except Exception as e:
            logger.error({"event": "neo4j_index_failed", "error": str(e)})
            return False

    # ── writes ───────────────────────────────────────────────────────────────
    def save_conversation(
        self,
        user_msg: str,
        frost_reply: str,
        mood: str = "neutral",
        tags: Optional[Iterable[str]] = None,
        mood_detail: Optional[Mapping[str, Any]] = None,
    ) -> None:
        props = {"user_message": user_msg, "frost_reply": frost_reply}
        tag_list = merge_tags(tags, node_text(props))
        # mood_face / mood_voice / mood_text / mood_source / mood_confidence
        extra = {k: v for k, v in _clean_props(mood_detail).items() if k.startswith("mood_")}
        try:
            with self._driver.session() as s:
                s.run(
                    "CREATE (c:FrostConversation {user_message:$u, frost_reply:$r, mood:$m, "
                    "tags:$tags, search_text:$st, timestamp:datetime()}) SET c += $extra",
                    u=user_msg, r=frost_reply, m=mood,
                    tags=tag_list, st=build_search_text(props, tag_list), extra=extra,
                )
        except Exception as e:
            logger.error({"event": "neo4j_write_failed", "op": "save_conversation", "error": str(e)})

    def save_fact(
        self,
        content: str,
        label: str = "Memory",
        tags: Optional[Iterable[str]] = None,
        properties: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Save a fact node. `label` must be in WRITABLE_LABELS; anything else is
        stored as :Memory with the requested label kept in a `kind` property."""
        extra = _clean_props(properties)
        safe_label = label if label in WRITABLE_LABELS else "Memory"
        if safe_label != label:
            logger.warning({"event": "neo4j_label_rejected", "label": str(label)[:64]})
            extra["kind"] = str(label)[:64]
        text_props = {**extra, "content": content}
        tag_list = merge_tags(tags, node_text(text_props))
        try:
            with self._driver.session() as s:
                # safe_label is one of WRITABLE_LABELS, so interpolating it is safe.
                s.run(
                    f"CREATE (m:{safe_label}) SET m += $props, m.content = $c, "
                    "m.source = 'frost', m.tags = $tags, m.search_text = $st, "
                    "m.timestamp = datetime()",
                    props=extra, c=content, tags=tag_list,
                    st=build_search_text(text_props, tag_list),
                )
        except Exception as e:
            logger.error({"event": "neo4j_write_failed", "op": "save_fact", "error": str(e)})

    # ── reads ────────────────────────────────────────────────────────────────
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
        """Ranked full-text search across Frost's and Claude's memory nodes.

        Falls back to a keyword CONTAINS scan if the index is missing or finds nothing.
        """
        lucene = lucene_query(query)
        if not lucene:
            return []
        results = self._fulltext_search(lucene, limit)
        if results is None and not self._index_attempted:
            # Index probably missing: create it once for next time, fall back now.
            self._index_attempted = True
            self.ensure_search_index()
        if results:
            return results
        return self._contains_search(query_terms(query), limit)

    def search_by_tag(self, tag: str, limit: int = 10) -> list[dict]:
        """Most recent nodes carrying `tag` (must be in the tag vocabulary)."""
        tags = normalize_tags([tag])
        if not tags:
            return []
        try:
            with self._driver.session() as s:
                rows = s.run(
                    f"""MATCH (m)
                       WHERE any(l IN labels(m) WHERE l IN $labels) AND $tag IN coalesce(m.tags, [])
                       RETURN {_RETURN_FIELDS}
                       ORDER BY m.timestamp DESC LIMIT $l""",
                    labels=list(SEARCHABLE_LABELS), tag=tags[0], l=limit,
                ).data()
            return [_shape_result(r) for r in rows]
        except Exception as e:
            logger.error({"event": "neo4j_search_failed", "op": "search_by_tag", "error": str(e)})
            return []

    def _fulltext_search(self, lucene: str, limit: int) -> Optional[list[dict]]:
        """None means the full-text query failed (e.g. index missing)."""
        try:
            with self._driver.session() as s:
                rows = s.run(
                    f"""CALL db.index.fulltext.queryNodes($index, $q) YIELD node AS m, score
                       RETURN {_RETURN_FIELDS}, score
                       ORDER BY score DESC LIMIT $l""",
                    index=SEARCH_INDEX_NAME, q=lucene, l=limit,
                ).data()
            return [_shape_result(r) for r in rows]
        except Exception as e:
            logger.warning({"event": "neo4j_fulltext_failed", "error": str(e)})
            return None

    def _contains_search(self, terms: list[str], limit: int) -> list[dict]:
        if not terms:
            return []
        try:
            with self._driver.session() as s:
                rows = s.run(
                    f"""MATCH (m)
                       WHERE any(l IN labels(m) WHERE l IN $labels)
                       WITH m, toLower(
                           coalesce(m.search_text, '') + ' ' + coalesce(m.name, '') + ' ' +
                           coalesce(m.title, '') + ' ' + coalesce(m.content, '') + ' ' +
                           coalesce(m.user_message, '') + ' ' +
                           reduce(acc = '', o IN coalesce(m.observations, []) | acc + ' ' + toString(o)) + ' ' +
                           reduce(acc = '', t IN coalesce(m.tags, []) | acc + ' ' + t)
                       ) AS text
                       WITH m, size([t IN $terms WHERE text CONTAINS t]) AS hits
                       WHERE hits > 0
                       RETURN {_RETURN_FIELDS}, hits
                       ORDER BY hits DESC LIMIT $l""",
                    labels=list(SEARCHABLE_LABELS), terms=terms, l=limit,
                ).data()
            return [_shape_result(r) for r in rows]
        except Exception as e:
            logger.error({"event": "neo4j_search_failed", "error": str(e)})
            return []
