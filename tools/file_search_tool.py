"""Voice-facing file tools: hybrid search over allow-listed folders, and
reading the file in the foreground window."""
from __future__ import annotations

import threading
from pathlib import Path

from config.settings import settings
from core.logging_setup import get_logger
from memory.file_index import FileIndex, SentenceTransformerEmbedder
from memory.file_readers import is_readable_file, read_text
from tools.active_window import ActiveFileResolver

logger = get_logger(__name__)

SNIPPET_CHARS = 600
CURRENT_FILE_CHARS = 15_000
NO_ROOTS_MESSAGE = (
    "No folders are set up for file search yet. Add FILE_SEARCH_ROOTS to .env, "
    "for example FILE_SEARCH_ROOTS=C:\\Users\\you\\Documents;C:\\Users\\you\\Notes"
)


class FileSearchTool:
    def __init__(self, index: FileIndex | None = None, resolver: ActiveFileResolver | None = None):
        self._index = index
        self._index_lock = threading.Lock()
        self._reindex_thread: threading.Thread | None = None
        self._last_summary = ""
        self._resolver = resolver

    @property
    def max_bytes(self) -> int:
        return int(settings.file_search_max_mb * 1024 * 1024)

    def _get_index(self) -> FileIndex | None:
        with self._index_lock:
            if self._index is None:
                roots = settings.file_search_root_paths
                if not roots:
                    return None
                self._index = FileIndex(
                    index_dir=settings.faiss_index_path,
                    roots=roots,
                    embedder=SentenceTransformerEmbedder(settings.file_embed_model),
                    max_file_bytes=self.max_bytes,
                )
            return self._index

    # ── search ─────────────────────────────────────────────────────────────
    def search(self, question: str, max_results: int = 5) -> str:
        question = question.strip()
        if not question:
            return "Please say what to look for in your files."
        index = self._get_index()
        if index is None:
            return NO_ROOTS_MESSAGE
        if index.chunk_count == 0:
            if self.is_indexing:
                return "I'm still indexing your files. Ask again in a minute."
            return "Your files aren't indexed yet. Ask me to reindex your files first."

        hits = index.search(question, k=max(1, min(max_results, 10)))
        if not hits:
            return f"Nothing in your indexed files matched '{question}'."
        lines = []
        for hit in hits:
            chunk = hit.chunk
            snippet = " ".join(chunk.text.split())[:SNIPPET_CHARS]
            lines.append(f"- {chunk.path} (lines {chunk.start_line}-{chunk.end_line}): {snippet}")
        if self.is_indexing:
            lines.append("(Indexing is still running, so recent files may be missing.)")
        return "\n".join(lines)

    # ── indexing ───────────────────────────────────────────────────────────
    @property
    def is_indexing(self) -> bool:
        return self._reindex_thread is not None and self._reindex_thread.is_alive()

    def reindex(self, wait: bool = False) -> str:
        index = self._get_index()
        if index is None:
            return NO_ROOTS_MESSAGE
        if self.is_indexing:
            return "I'm already indexing your files."

        def run():
            try:
                stats = index.update()
                self._last_summary = stats.summary()
            except Exception as exc:
                logger.error("File reindex failed: %s", exc)
                self._last_summary = f"Indexing failed: {exc}"

        self._reindex_thread = threading.Thread(target=run, name="file-reindex", daemon=True)
        self._reindex_thread.start()
        if wait:
            self._reindex_thread.join()
            return f"Indexing finished: {self._last_summary}."
        folders = ", ".join(str(r) for r in index.roots)
        return f"Started indexing {folders}. Search works on what's done so far."

    # ── current file ───────────────────────────────────────────────────────
    def _get_resolver(self) -> ActiveFileResolver:
        if self._resolver is None:
            index = self._get_index()
            self._resolver = ActiveFileResolver(
                name_lookup=index.find_paths_by_name if index else None
            )
        return self._resolver

    def read_current_file(self) -> str:
        path, window = self._get_resolver().resolve()
        if window is None:
            return "I couldn't see which window is in front."
        if path is None:
            return (
                f"I can see '{window.title or window.process_name}' in front, "
                "but I couldn't work out which file it is."
            )
        return self.read_file(path)

    def read_file(self, path: Path) -> str:
        allowed, reason = is_readable_file(path, self.max_bytes)
        if not allowed:
            return f"I won't read {path.name}: {reason}."
        text = read_text(path)
        if not text.strip():
            return f"{path} has no text I can read."
        total_lines = text.count("\n") + 1
        note = ""
        if len(text) > CURRENT_FILE_CHARS:
            text = text[:CURRENT_FILE_CHARS]
            note = f"\n\n[Truncated: showing the first {CURRENT_FILE_CHARS} characters.]"
        return f"Current file: {path} ({total_lines} lines)\n\n{text}{note}"
