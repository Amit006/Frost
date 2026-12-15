"""Fixed tag vocabulary and keyword tagging for Frost's Neo4j memory.

Every node Frost writes gets a lowercase ``tags`` list (1 to 3 tags from
TAG_VOCABULARY) and a ``search_text`` string that joins all of its
searchable text. The full-text index ``frost_memory_search`` covers both,
so Frost can find its own conversations and the memories Claude saves
through the mcp-neo4j-memory server (``name`` / ``type`` / ``observations``).

Keep the vocabulary small and stable: tags are only useful if the same
word always means the same thing.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

MAX_TAGS = 3

# Full-text index that search_memory queries.
SEARCH_INDEX_NAME = "frost_memory_search"

# Labels the full-text index and the fallback search cover.
SEARCHABLE_LABELS: tuple[str, ...] = (
    "Memory", "FrostConversation", "concept", "Concept", "Decision",
    "Person", "Event", "Preference",
)

# Labels save_fact may create. Anything else is stored as :Memory with a `kind`.
WRITABLE_LABELS: frozenset[str] = frozenset({
    "Memory", "Concept", "Decision", "Person", "Event", "Preference",
})

# Properties whose text goes into search_text (and the index).
TEXT_PROPERTIES: tuple[str, ...] = (
    "name", "type", "title", "content", "user_message", "frost_reply",
)
LIST_TEXT_PROPERTIES: tuple[str, ...] = ("observations",)

# tag -> keywords / phrases (lowercase). Order matters for ties.
TAG_VOCABULARY: dict[str, tuple[str, ...]] = {
    "job-search": (
        "job search", "job", "jobs", "recruiter", "recruiters", "hiring",
        "applied", "application", "applications", "resume", "cv", "naukri",
        "notice period", "offer letter", "job offer", "ctc", "referral",
    ),
    "interview": (
        "interview", "interviews", "interviewer", "coding test", "online assessment",
        "assessment", "hackerrank", "codility", "mock interview", "system design round",
    ),
    "learning": (
        "learn", "learning", "learned", "learnt", "course", "tutorial", "study",
        "studying", "concept", "concepts", "roadmap", "revision", "notes",
    ),
    "genai": (
        "genai", "gen ai", "generative ai", "llm", "llms", "rag", "langchain",
        "langgraph", "mcp", "embedding", "embeddings", "vector", "faiss",
        "agentic", "ai agent", "agents", "prompt", "fine-tuning", "transformer",
    ),
    "cert": (
        "certification", "certifications", "certificate", "certified", "cert",
        "certs", "exam",
    ),
    "dsa": (
        "dsa", "leetcode", "algorithm", "algorithms", "data structure",
        "data structures", "neetcode", "striver", "dynamic programming",
        "binary search", "linked list",
    ),
    "instagram-ai": (
        "amit with ai in simple english", "amit with ai", "instagram", "insta",
        "reel", "reels", "carousel", "content pillar",
    ),
    "undifinedz": ("undifinedz", "vlog", "vlogs", "youtube"),
    "frost": ("frost", "wake word", "voice assistant"),
    "english": (
        "english", "grammar", "pronunciation", "vocabulary", "phrase", "phrases",
        "fluency", "accent", "speaking practice",
    ),
    "decision": (
        "decision", "decisions", "decided", "decide", "chose", "chosen",
        "going with", "settled on",
    ),
    "task": ("task", "tasks", "todo", "to-do", "reminder", "deadline"),
    "email": ("email", "emails", "e-mail", "gmail", "inbox"),
    "linkedin": ("linkedin",),
    "video-editing": (
        "video editing", "editing", "render", "rendering", "premiere",
        "davinci", "footage", "b-roll",
    ),
}

TAGS: tuple[str, ...] = tuple(TAG_VOCABULARY)

# Wake phrases at the start of a transcript should not tag a node "frost".
_WAKE_PREFIX = re.compile(r"^\s*(hey\s+)?frost\b[\s,.!?:-]*", re.IGNORECASE)
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")

# Longest phrases first so "amit with ai in simple english" wins over "english".
_KEYWORDS: list[tuple[str, str, re.Pattern]] = sorted(
    (
        (kw, tag, re.compile(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])"))
        for tag, kws in TAG_VOCABULARY.items()
        for kw in kws
    ),
    key=lambda item: -len(item[0]),
)


def normalize_tags(tags: Iterable[Any] | None) -> list[str]:
    """Keep only known tags, lowercase, de-duplicated, in order, at most MAX_TAGS."""
    out: list[str] = []
    for tag in tags or []:
        if not isinstance(tag, str):
            continue
        t = tag.strip().lower()
        if t in TAG_VOCABULARY and t not in out:
            out.append(t)
    return out[:MAX_TAGS]


def tag_text(text: str | None, max_tags: int = MAX_TAGS) -> list[str]:
    """Return up to ``max_tags`` tags whose keywords appear in ``text``.

    Tags are ranked by how many keyword hits they get; ties keep vocabulary order.
    """
    if not text:
        return []
    lowered = " " + _WAKE_PREFIX.sub("", text).lower().replace("_", " ") + " "
    counts: dict[str, int] = {}
    for kw, tag, pattern in _KEYWORDS:
        hits = len(pattern.findall(lowered))
        if hits:
            counts[tag] = counts.get(tag, 0) + hits
            # consume the span so a shorter keyword can't match inside it
            lowered = pattern.sub(" ", lowered)
    order = {t: i for i, t in enumerate(TAGS)}
    ranked = sorted(counts, key=lambda t: (-counts[t], order[t]))
    return ranked[:max_tags]


def node_text(props: Mapping[str, Any]) -> str:
    """Join a node's searchable text properties (not tags) into one string."""
    parts: list[str] = []
    for key in TEXT_PROPERTIES:
        value = props.get(key)
        if isinstance(value, str) and value.strip():
            value = value.strip()
            if key == "type":
                # Entity types like "EnglishMistake" -> also "English Mistake"
                split = _CAMEL.sub(" ", value)
                value = value if split == value else f"{value} {split}"
            parts.append(value)
    for key in LIST_TEXT_PROPERTIES:
        value = props.get(key)
        if isinstance(value, str):
            value = [value]
        if isinstance(value, (list, tuple)):
            parts.extend(str(v).strip() for v in value if v is not None and str(v).strip())
    return "\n".join(parts)


def merge_tags(existing: Iterable[Any] | None, text: str | None) -> list[str]:
    """Existing valid tags first, then tags found in ``text``, capped at MAX_TAGS."""
    merged = normalize_tags(existing)
    for tag in tag_text(text):
        if tag not in merged:
            merged.append(tag)
    return merged[:MAX_TAGS]


def build_search_text(props: Mapping[str, Any], tags: Iterable[str]) -> str:
    """The joined string stored as ``search_text`` and covered by the index."""
    text = node_text(props)
    tag_list = list(tags)
    return f"{text}\n{' '.join(tag_list)}".strip() if tag_list else text


_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_TERM = re.compile(r"[\w'-]+", re.UNICODE)


def query_terms(query: str) -> list[str]:
    """Lowercase search terms from a spoken query."""
    return [t.lower() for t in _TERM.findall(query or "") if len(t) > 1 or t.isdigit()]


def lucene_query(query: str) -> str:
    """Build a forgiving Lucene query: any term, fuzzy for longer words, phrase boost."""
    terms = query_terms(query)
    if not terms:
        return ""
    clauses: list[str] = []
    for term in terms:
        esc = _LUCENE_SPECIAL.sub(r"\\\1", term)
        clauses.append(esc)
        if len(term) >= 5:
            clauses.append(f"{esc}~1")
    if len(terms) > 1:
        phrase = " ".join(_LUCENE_SPECIAL.sub(r"\\\1", t) for t in terms)
        clauses.append(f'"{phrase}"^2')
    return " OR ".join(clauses)
