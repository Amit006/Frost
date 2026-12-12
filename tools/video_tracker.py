import sqlite3
import uuid
from typing import List, Dict, Optional

from core.logging_setup import get_logger

logger = get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS video_files (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'wip',
    notes TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
"""

# Valid statuses: wip | needs_rendering | rendering | done
VALID_STATUSES = {"wip", "needs_rendering", "rendering", "done"}


class VideoTracker:
    def __init__(self, db_path: Optional[str] = None):
        from config.settings import settings
        path = db_path if db_path else str(settings.db_path)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(_DDL)
        self._conn.commit()

    def add_video(self, filename: str, status: str = "wip", notes: str = "") -> str:
        vid_id = str(uuid.uuid4())
        self._conn.execute(
            "INSERT INTO video_files (id, filename, status, notes) VALUES (?,?,?,?)",
            (vid_id, filename, status, notes),
        )
        self._conn.commit()
        logger.info("Video added: %s [%s]", filename, status)
        return vid_id

    def update_status(self, vid_id: str, status: str, notes: str = "") -> None:
        self._conn.execute(
            "UPDATE video_files SET status=?, notes=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (status, notes, vid_id),
        )
        self._conn.commit()
        logger.info("Video %s → %s", vid_id, status)

    def list_videos(self, status: Optional[str] = None) -> List[Dict]:
        self._conn.row_factory = sqlite3.Row
        if status:
            rows = self._conn.execute(
                "SELECT * FROM video_files WHERE status=? ORDER BY updated_at DESC", (status,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM video_files ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]
