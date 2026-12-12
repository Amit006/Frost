import sqlite3
import uuid
from typing import List, Dict, Optional

from core.logging_setup import get_logger

logger = get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS content_ideas (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT '',
    idea TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    notes TEXT DEFAULT '',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
"""

# Platforms: instagram | youtube | linkedin
# Statuses:  pending | draft | scheduled | published


class ContentTool:
    def __init__(self, db_path: Optional[str] = None):
        from config.settings import settings
        path = db_path if db_path else str(settings.db_path)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(_DDL)
        self._conn.commit()

    def add_idea(self, platform: str, idea: str, channel: str = "", notes: str = "") -> str:
        item_id = str(uuid.uuid4())
        self._conn.execute(
            "INSERT INTO content_ideas (id, platform, channel, idea, notes) VALUES (?,?,?,?,?)",
            (item_id, platform.lower(), channel, idea, notes),
        )
        self._conn.commit()
        logger.info("Content idea added [%s/%s]: %s", platform, channel, idea)
        return item_id

    def mark_published(self, item_id: str) -> None:
        self._conn.execute(
            "UPDATE content_ideas SET status='published', updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (item_id,),
        )
        self._conn.commit()

    def update_status(self, item_id: str, status: str) -> None:
        self._conn.execute(
            "UPDATE content_ideas SET status=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (status, item_id),
        )
        self._conn.commit()

    def list_ideas(self, platform: Optional[str] = None, status: str = "pending") -> List[Dict]:
        self._conn.row_factory = sqlite3.Row
        if platform:
            rows = self._conn.execute(
                "SELECT * FROM content_ideas WHERE platform=? AND status=? ORDER BY created_at",
                (platform.lower(), status),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM content_ideas WHERE status=? ORDER BY created_at",
                (status,),
            ).fetchall()
        return [dict(r) for r in rows]
