"""Hybrid local file index: FAISS vectors + BM25 keywords, merged with RRF.

Layout under ``index_dir``:
    manifest.sqlite   files (path, size, mtime, sha1) and chunks (id, path, lines, text)
    vectors.faiss     IndexIDMap2 over normalised embeddings, ids = chunk ids
    meta.json         embedder name and dimension; a mismatch forces a rebuild

Only folders passed as ``roots`` are walked. Unchanged files (same size and
mtime, or same content hash) are never re-embedded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol

import numpy as np

from core.logging_setup import get_logger
from memory.file_readers import (
    SKIP_DIR_NAMES,
    is_readable_file,
    read_text,
)

logger = get_logger(__name__)

RRF_K = 60
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised vectors."""


class SentenceTransformerEmbedder:
    """Local embedding model, loaded on first use."""

    def __init__(self, model_name: str):
        self.name = model_name
        self._model = None
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model %s", self.name)
                self._model = SentenceTransformer(self.name)
        vectors = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype="float32")


@dataclass
class Chunk:
    id: int
    path: str
    start_line: int
    end_line: int
    text: str


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


@dataclass
class IndexStats:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    skipped: int = 0
    chunks: int = 0
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.added} new, {self.updated} changed, {self.removed} removed, "
            f"{self.unchanged} unchanged, {self.skipped} skipped; "
            f"{self.chunks} chunks in the index"
        )


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(rankings: Iterable[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def chunk_text(text: str, suffix: str) -> list[tuple[int, int, str]]:
    """Split text into (start_line, end_line, chunk) using a code-aware splitter."""
    from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

    language = _LANGUAGE_BY_SUFFIX.get(suffix.lower())
    kwargs = dict(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True)
    if language is not None:
        splitter = RecursiveCharacterTextSplitter.from_language(
            getattr(Language, language), **kwargs
        )
    else:
        splitter = RecursiveCharacterTextSplitter(**kwargs)

    chunks = []
    for doc in splitter.create_documents([text]):
        body = doc.page_content
        if not body.strip():
            continue
        start = doc.metadata.get("start_index", 0)
        if start < 0:  # splitter could not locate the chunk; fall back to a search
            start = max(text.find(body), 0)
        start_line = text.count("\n", 0, start) + 1
        end_line = start_line + body.count("\n")
        chunks.append((start_line, end_line, body))
    return chunks


_LANGUAGE_BY_SUFFIX = {
    ".py": "PYTHON", ".js": "JS", ".jsx": "JS", ".ts": "TS", ".tsx": "TS",
    ".java": "JAVA", ".kt": "KOTLIN", ".go": "GO", ".rs": "RUST",
    ".c": "C", ".h": "C", ".cpp": "CPP", ".hpp": "CPP", ".cs": "CSHARP",
    ".rb": "RUBY", ".php": "PHP", ".swift": "SWIFT", ".scala": "SCALA",
    ".md": "MARKDOWN", ".markdown": "MARKDOWN", ".html": "HTML", ".htm": "HTML",
}


class FileIndex:
    def __init__(
        self,
        index_dir: Path,
        roots: list[Path],
        embedder: Embedder | None,
        max_file_bytes: int = 10 * 1024 * 1024,
    ):
        self.index_dir = Path(index_dir)
        self.roots = [Path(r) for r in roots]
        self.embedder = embedder
        self.max_file_bytes = max_file_bytes
        self._lock = threading.RLock()
        self._faiss = None
        self._chunks: dict[int, Chunk] = {}
        self._bm25 = None
        self._bm25_ids: list[int] = []

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self.index_dir / "manifest.sqlite"
        self._vectors_path = self.index_dir / "vectors.faiss"
        self._meta_path = self.index_dir / "meta.json"
        self._init_db()
        self._load()

    # ── storage ────────────────────────────────────────────────────────────
    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS files (
                    path TEXT PRIMARY KEY, size INTEGER, mtime REAL, sha1 TEXT
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL, start_line INTEGER, end_line INTEGER, text TEXT
                );
                CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
                """
            )

    def _load(self) -> None:
        import faiss

        with self._lock:
            meta = self._read_meta()
            wanted = self.embedder.name if self.embedder else None
            if self._vectors_path.exists() and meta.get("embedder") == wanted:
                self._faiss = faiss.read_index(str(self._vectors_path))
            elif self._vectors_path.exists() or (meta and meta.get("embedder") != wanted):
                # Embedder changed: vectors are useless, so index everything again.
                logger.info("Embedder changed (%s -> %s); clearing file index", meta.get("embedder"), wanted)
                self._clear_storage()
            self._reload_chunks()

    def _read_meta(self) -> dict:
        try:
            return json.loads(self._meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write_meta(self) -> None:
        dim = self._faiss.d if self._faiss is not None else None
        name = self.embedder.name if self.embedder else None
        self._meta_path.write_text(json.dumps({"embedder": name, "dim": dim}), encoding="utf-8")

    def _clear_storage(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM files")
            conn.execute("DELETE FROM chunks")
        self._vectors_path.unlink(missing_ok=True)
        self._meta_path.unlink(missing_ok=True)
        self._faiss = None

    def _reload_chunks(self) -> None:
        from rank_bm25 import BM25Okapi

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, path, start_line, end_line, text FROM chunks ORDER BY id"
            ).fetchall()
        self._chunks = {row[0]: Chunk(*row) for row in rows}
        self._bm25_ids = list(self._chunks)
        corpus = [
            tokenize(Path(c.path).name + " " + c.text) for c in self._chunks.values()
        ]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    # ── indexing ───────────────────────────────────────────────────────────
    def iter_candidate_files(self) -> Iterable[Path]:
        for root in self.roots:
            if not root.is_dir():
                logger.warning("File search root does not exist: %s", root)
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [
                    d for d in dirnames if d not in SKIP_DIR_NAMES and not d.startswith(".")
                ]
                for name in filenames:
                    yield Path(dirpath) / name

    def update(self, progress: Callable[[str], None] | None = None) -> IndexStats:
        """Bring the index in line with the allow-listed folders."""
        stats = IndexStats()
        with self._lock:
            with self._connect() as conn:
                known = {
                    row[0]: row[1:]
                    for row in conn.execute("SELECT path, size, mtime, sha1 FROM files")
                }
                seen: set[str] = set()
                for path in self.iter_candidate_files():
                    allowed, _ = is_readable_file(path, self.max_file_bytes)
                    if not allowed:
                        stats.skipped += 1
                        continue
                    key = str(path)
                    seen.add(key)
                    try:
                        self._index_one(conn, path, known.get(key), stats, progress)
                    except Exception as exc:
                        logger.warning("Indexing failed for %s: %s", path, exc)
                        stats.errors.append(f"{path}: {exc}")

                for key in set(known) - seen:
                    self._remove_file(conn, key)
                    stats.removed += 1

            if self._faiss is not None:
                import faiss

                faiss.write_index(self._faiss, str(self._vectors_path))
            self._write_meta()
            self._reload_chunks()
            stats.chunks = len(self._chunks)
        logger.info("File index updated: %s", stats.summary())
        return stats

    def _index_one(self, conn, path: Path, known_row, stats: IndexStats, progress) -> None:
        stat = path.stat()
        if known_row and known_row[0] == stat.st_size and known_row[1] == stat.st_mtime:
            stats.unchanged += 1
            return
        sha1 = hashlib.sha1(path.read_bytes()).hexdigest()
        key = str(path)
        if known_row and known_row[2] == sha1:
            conn.execute(
                "UPDATE files SET size=?, mtime=? WHERE path=?", (stat.st_size, stat.st_mtime, key)
            )
            stats.unchanged += 1
            return

        if progress:
            progress(key)
        pieces = chunk_text(read_text(path), path.suffix)
        # Embed before touching storage, so a failure leaves the file unindexed
        # (and retried next time) rather than half-indexed.
        vectors = None
        if pieces and self.embedder is not None:
            vectors = self.embedder.encode([f"{path.name}\n{body}" for _, _, body in pieces])
        if known_row:
            self._remove_file(conn, key)
        conn.execute(
            "INSERT OR REPLACE INTO files(path, size, mtime, sha1) VALUES (?,?,?,?)",
            (key, stat.st_size, stat.st_mtime, sha1),
        )
        ids = []
        for start_line, end_line, body in pieces:
            cursor = conn.execute(
                "INSERT INTO chunks(path, start_line, end_line, text) VALUES (?,?,?,?)",
                (key, start_line, end_line, body),
            )
            ids.append(cursor.lastrowid)
        if ids and vectors is not None:
            self._add_vectors(np.asarray(ids, dtype="int64"), vectors)
        if known_row:
            stats.updated += 1
        else:
            stats.added += 1

    def _add_vectors(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        import faiss

        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if self._faiss is None:
            self._faiss = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
        self._faiss.add_with_ids(vectors, ids)

    def _remove_file(self, conn, key: str) -> None:
        ids = [row[0] for row in conn.execute("SELECT id FROM chunks WHERE path=?", (key,))]
        if ids and self._faiss is not None:
            self._faiss.remove_ids(np.asarray(ids, dtype="int64"))
        conn.execute("DELETE FROM chunks WHERE path=?", (key,))
        conn.execute("DELETE FROM files WHERE path=?", (key,))

    # ── search ─────────────────────────────────────────────────────────────
    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def find_paths_by_name(self, filename: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT path FROM files").fetchall()
        target = filename.lower()
        return [row[0] for row in rows if Path(row[0]).name.lower() == target]

    def bm25_ranking(self, query: str, limit: int) -> list[int]:
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(scores)[::-1][:limit]
        return [self._bm25_ids[i] for i in order if scores[i] > 0]

    def vector_ranking(self, query: str, limit: int) -> list[int]:
        if self._faiss is None or self._faiss.ntotal == 0 or self.embedder is None:
            return []
        try:
            vector = self.embedder.encode([query])
        except Exception as exc:
            logger.warning("Embedding the query failed; using keywords only: %s", exc)
            return []
        _, ids = self._faiss.search(np.ascontiguousarray(vector, dtype="float32"), limit)
        return [int(i) for i in ids[0] if i != -1 and int(i) in self._chunks]

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        with self._lock:
            pool = max(k * 4, 20)
            bm25 = self.bm25_ranking(query, pool)
            vectors = self.vector_ranking(query, pool)
            fused = reciprocal_rank_fusion([bm25, vectors])
            best = sorted(fused, key=fused.get, reverse=True)[:k]
            return [
                SearchHit(
                    chunk=self._chunks[cid],
                    score=fused[cid],
                    bm25_rank=bm25.index(cid) + 1 if cid in bm25 else None,
                    vector_rank=vectors.index(cid) + 1 if cid in vectors else None,
                )
                for cid in best
            ]
