import sqlite3
import uuid
from typing import List, Dict, Optional

from config.settings import settings
from core.logging_setup import get_logger

logger = get_logger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
"""


class TaskTool:
    def __init__(self, db_path: Optional[str] = None):
        db = str(db_path) if db_path else str(settings.db_path)
        self._conn = sqlite3.connect(db, check_same_thread=False)
        self._conn.execute(_DDL)
        self._conn.commit()

    def add_task(self, title: str) -> str:
        task_id = str(uuid.uuid4())
        self._conn.execute(
            "INSERT INTO tasks (id, title, status) VALUES (?, ?, 'pending')",
            (task_id, title),
        )
        self._conn.commit()
        logger.info("Task added: %s", title)
        return task_id

    def complete_task(self, task_id: str) -> None:
        self._conn.execute("UPDATE tasks SET status='done' WHERE id=?", (task_id,))
        self._conn.commit()
        logger.info("Task completed: %s", task_id)

    def list_tasks(self, status: str = "pending") -> List[Dict]:
        self._conn.row_factory = sqlite3.Row
        rows = self._conn.execute(
            "SELECT id, title, status, created_at FROM tasks WHERE status=? ORDER BY created_at",
            (status,),
        ).fetchall()
        return [dict(r) for r in rows]
