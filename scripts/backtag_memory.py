"""Tag existing Neo4j memory nodes and set up Frost's full-text search index.

Dry run by default: it reads your graph and prints what it would change.

    python scripts/backtag_memory.py                 # dry run, changes nothing
    python scripts/backtag_memory.py --create-index  # create the search index only
    python scripts/backtag_memory.py --apply         # write tags + search_text, create index

For each node with a label in memory.tags.SEARCHABLE_LABELS it:
  - keeps any valid tags already on the node, then adds keyword tags (max 3 total)
  - writes `search_text`, the node's text joined with its tags, which the
    full-text index covers (this also makes `observations` lists searchable)

Safe to re-run: unchanged nodes are skipped. Re-run it now and then so new
memories that Claude saves through the MCP memory server get tags too.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.tags import (  # noqa: E402
    SEARCHABLE_LABELS,
    build_search_text,
    merge_tags,
    node_text,
)

_FETCH = """
MATCH (n)
WHERE any(l IN labels(n) WHERE l IN $labels)
RETURN elementId(n) AS id, labels(n) AS labels, n.name AS name, n.type AS type,
       n.title AS title, n.content AS content, n.user_message AS user_message,
       n.frost_reply AS frost_reply, n.observations AS observations,
       n.tags AS tags, n.search_text AS search_text
"""

_WRITE = """
UNWIND $rows AS r
MATCH (n) WHERE elementId(n) = r.id
SET n.tags = r.tags, n.search_text = r.search_text
"""


def plan_updates(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Work out new tags/search_text per node; return only nodes that change."""
    updates: list[dict[str, Any]] = []
    for row in rows:
        text = node_text(row)
        tags = merge_tags(row.get("tags"), text)
        search_text = build_search_text(row, tags)
        if tags == (row.get("tags") or []) and search_text == (row.get("search_text") or ""):
            continue
        updates.append({
            "id": row["id"],
            "tags": tags,
            "search_text": search_text,
            "label": (row.get("labels") or ["?"])[0],
            "name": row.get("name") or row.get("title")
                    or (row.get("content") or row.get("user_message") or "")[:60],
        })
    return updates


def summarize(total: int, updates: list[dict[str, Any]], samples: int = 10) -> str:
    tag_counts = Counter(t for u in updates for t in u["tags"])
    untagged = sum(1 for u in updates if not u["tags"])
    lines = [
        f"Nodes scanned: {total}",
        f"Nodes to update: {len(updates)}",
        f"Updated nodes with no matching tag: {untagged}",
        "Tag counts: " + (", ".join(f"{t}={c}" for t, c in tag_counts.most_common()) or "none"),
    ]
    if updates:
        lines.append(f"First {min(samples, len(updates))} changes:")
        for u in updates[:samples]:
            lines.append(f"  [{u['label']}] {u['name']!s:.60} -> {u['tags']}")
    return "\n".join(lines)


def apply_updates(session, updates: list[dict[str, Any]], batch_size: int = 200) -> int:
    written = 0
    for i in range(0, len(updates), batch_size):
        batch = [
            {"id": u["id"], "tags": u["tags"], "search_text": u["search_text"]}
            for u in updates[i:i + batch_size]
        ]
        session.run(_WRITE, rows=batch)
        written += len(batch)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="write the changes (default is a dry run)")
    parser.add_argument("--create-index", action="store_true", help="create the full-text index (also done by --apply)")
    parser.add_argument("--batch-size", type=int, default=200)
    args = parser.parse_args(argv)

    from memory.neo4j_client import Neo4jClient, create_search_index_query

    client = Neo4jClient()
    try:
        with client._driver.session() as session:
            if args.create_index and not args.apply:
                session.run(create_search_index_query())
                print("Full-text index frost_memory_search is ready (created if it was missing).")
                return 0

            rows = session.run(_FETCH, labels=list(SEARCHABLE_LABELS)).data()
            updates = plan_updates(rows)
            print(summarize(len(rows), updates))

            if not args.apply:
                print("\nDry run: nothing was written. Re-run with --apply to save these changes.")
                return 0

            written = apply_updates(session, updates, args.batch_size)
            session.run(create_search_index_query())
            print(f"\nWrote tags to {written} node(s). Full-text index frost_memory_search is ready.")
            return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
