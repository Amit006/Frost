"""When Amit says 'I'm missing Rima' or 'I'm feeling lost', this tool
finds that person in Neo4j and locates related media files on disk."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from memory.neo4j_client import Neo4jClient
from core.logging_setup import get_logger

logger = get_logger(__name__)

_MEDIA_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".mp4", ".mov", ".avi",
                     ".mkv", ".mp3", ".wav", ".m4a", ".ogg", ".webm"}

_DEFAULT_ROOTS = [
    Path.home() / "Pictures",
    Path.home() / "Videos",
    Path.home() / "Music",
    Path.home() / "Documents",
    Path(r"D:\Media") if os.path.exists(r"D:\Media") else None,
]


class EmotionalMemoryTool:
    def __init__(self):
        self._client = Neo4jClient()

    def recall_person(self, name: str, search_root: Optional[Path] = None) -> Dict[str, Any]:
        """Return Neo4j nodes + media files related to `name`."""
        try:
            neo4j_results = self._client.search_memory(name)
        except Exception as exc:
            logger.error("EmotionalMemoryTool.recall_person Neo4j error: %s", exc)
            return {"neo4j": [], "media": []}

        media = self.find_media_for(name, search_root=search_root)
        logger.info("Recalled %s: %d nodes, %d media files", name, len(neo4j_results), len(media))
        return {"neo4j": neo4j_results, "media": media}

    def find_media_for(self, name: str, search_root: Optional[Path] = None) -> List[str]:
        """Walk `search_root` (or default media directories) for files
        whose name contains `name` (case-insensitive) and have a media extension."""
        roots = [search_root] if search_root else [r for r in _DEFAULT_ROOTS if r and r.exists()]
        keyword = name.lower()
        found: List[str] = []

        for root in roots:
            try:
                for file in root.rglob("*"):
                    try:
                        if file.is_file() and file.suffix.lower() in _MEDIA_EXTENSIONS:
                            if keyword in file.name.lower():
                                found.append(str(file))
                    except OSError:
                        continue
            except OSError as exc:
                logger.warning("Cannot scan %s: %s", root, exc)

        return found
