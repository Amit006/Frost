import os
import time
import zlib

import numpy as np
import pytest

from memory.file_index import (
    FileIndex,
    chunk_text,
    reciprocal_rank_fusion,
    tokenize,
)

# Words in one group share a vector dimension, so the fake embedder treats
# them as synonyms. That lets tests tell vector hits apart from keyword hits.
_CONCEPTS = [
    {"retry", "retries", "backoff", "resilience"},
    {"resume", "cv", "curriculum"},
    {"langgraph", "checkpoint", "checkpoints", "checkpointer"},
]
_DIM = 64


class FakeEmbedder:
    name = "fake-embedder"

    def __init__(self):
        self.calls = 0
        self.texts_encoded = 0

    def encode(self, texts):
        self.calls += 1
        self.texts_encoded += len(texts)
        out = np.zeros((len(texts), _DIM), dtype="float32")
        for row, text in enumerate(texts):
            for token in tokenize(text):
                for i, group in enumerate(_CONCEPTS):
                    if token in group:
                        out[row, i] += 3.0
                        break
                else:
                    out[row, len(_CONCEPTS) + zlib.crc32(token.encode()) % (_DIM - len(_CONCEPTS))] += 1.0
            norm = np.linalg.norm(out[row]) or 1.0
            out[row] /= norm
        return out


class BrokenEmbedder(FakeEmbedder):
    def encode(self, texts):
        raise RuntimeError("model missing")


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "network.md").write_text(
        "# Network notes\n\nWhen a request fails, use exponential backoff before trying again.\n",
        encoding="utf-8",
    )
    (root / "career.txt").write_text(
        "My CV draft for the AI architect role. Highlights: RAG, agents.\n", encoding="utf-8"
    )
    (root / "graph.py").write_text(
        "def build_graph():\n    # LangGraph checkpointer keeps state between runs\n    return None\n",
        encoding="utf-8",
    )
    return root


def make_index(tmp_path, roots, embedder=None):
    return FileIndex(
        index_dir=tmp_path / "index",
        roots=roots,
        embedder=embedder if embedder is not None else FakeEmbedder(),
    )


def test_rrf_rewards_items_ranked_by_both_lists():
    scores = reciprocal_rank_fusion([[1, 2, 3], [3, 1]])
    assert sorted(scores, key=scores.get, reverse=True)[0] == 1
    assert scores[3] > scores[2]


def test_chunk_text_reports_line_numbers():
    text = "\n".join(f"line {i} " + "word " * 40 for i in range(1, 80))
    chunks = chunk_text(text, ".txt")
    assert len(chunks) > 1
    first_start, first_end, first_body = chunks[0]
    assert first_start == 1
    assert first_body.startswith("line 1 ")
    for start, end, body in chunks:
        assert body.splitlines()[0].startswith(f"line {start} ")
        assert end == start + body.count("\n")


def test_update_indexes_allowed_files_and_skips_secrets(tmp_path, docs):
    (docs / ".env").write_text("ANTHROPIC_API_KEY=sk-secret", encoding="utf-8")
    (docs / "server.pem").write_text("-----BEGIN PRIVATE KEY-----", encoding="utf-8")
    (docs / "photo.png").write_bytes(b"\x89PNG\x00\x00")
    hidden = docs / "node_modules"
    hidden.mkdir()
    (hidden / "lib.js").write_text("module.exports = 1", encoding="utf-8")

    index = make_index(tmp_path, [docs])
    stats = index.update()

    indexed = {c.path for c in index._chunks.values()}
    assert {os.path.basename(p) for p in indexed} == {"network.md", "career.txt", "graph.py"}
    assert stats.added == 3
    assert stats.skipped == 3  # .env, .pem, .png; node_modules is never walked
    assert not any("sk-secret" in c.text for c in index._chunks.values())


def test_keyword_search_finds_exact_terms(tmp_path, docs):
    index = make_index(tmp_path, [docs])
    index.update()
    hits = index.search("exponential backoff", k=3)
    assert os.path.basename(hits[0].chunk.path) == "network.md"
    assert hits[0].bm25_rank == 1


def test_vector_search_finds_synonyms_keywords_miss(tmp_path, docs):
    index = make_index(tmp_path, [docs])
    index.update()
    # "resume" never appears in career.txt; only the embedding links it to "CV".
    assert index.bm25_ranking("resume", 10) == []
    hits = index.search("resume", k=3)
    assert os.path.basename(hits[0].chunk.path) == "career.txt"
    assert hits[0].vector_rank == 1
    assert hits[0].bm25_rank is None


def test_unchanged_files_are_not_reembedded(tmp_path, docs):
    embedder = FakeEmbedder()
    index = make_index(tmp_path, [docs], embedder)
    index.update()
    encoded_after_first = embedder.texts_encoded

    stats = index.update()
    assert stats.unchanged == 3
    assert stats.added == stats.updated == 0
    assert embedder.texts_encoded == encoded_after_first


def test_changed_and_deleted_files_are_refreshed(tmp_path, docs):
    index = make_index(tmp_path, [docs])
    index.update()

    target = docs / "network.md"
    target.write_text("Circuit breakers stop cascading failures.\n", encoding="utf-8")
    later = time.time() + 5
    os.utime(target, (later, later))
    (docs / "career.txt").unlink()

    stats = index.update()
    assert stats.updated == 1
    assert stats.removed == 1
    assert index.search("circuit breakers")[0].chunk.path == str(target)
    assert index.bm25_ranking("exponential", 10) == []
    assert all("career.txt" not in hit.chunk.path for hit in index.search("resume"))
    assert index._faiss.ntotal == index.chunk_count


def test_index_persists_between_instances(tmp_path, docs):
    make_index(tmp_path, [docs]).update()

    reopened = make_index(tmp_path, [docs])
    assert reopened.chunk_count == 3
    assert reopened._faiss is not None and reopened._faiss.ntotal == 3
    assert os.path.basename(reopened.search("resume")[0].chunk.path) == "career.txt"


def test_changing_embedder_rebuilds_index(tmp_path, docs):
    make_index(tmp_path, [docs]).update()

    class OtherEmbedder(FakeEmbedder):
        name = "other-embedder"

    reopened = make_index(tmp_path, [docs], OtherEmbedder())
    assert reopened.chunk_count == 0
    assert reopened.update().added == 3


def test_embedding_failure_leaves_file_for_retry(tmp_path, docs):
    broken = make_index(tmp_path, [docs], BrokenEmbedder())
    stats = broken.update()
    assert len(stats.errors) == 3
    assert broken.chunk_count == 0

    fixed = FileIndex(index_dir=tmp_path / "index", roots=[docs], embedder=FakeEmbedder())
    assert fixed.update().added == 3


def test_find_paths_by_name(tmp_path, docs):
    index = make_index(tmp_path, [docs])
    index.update()
    assert index.find_paths_by_name("CAREER.txt") == [str(docs / "career.txt")]


def test_reads_pdf_with_page_markers(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    from memory.file_readers import read_text

    # Build a one-page PDF with text using pypdf's generic objects.
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 100 Td (Quarterly retry budget) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    pdf_path = tmp_path / "report.pdf"
    with open(pdf_path, "wb") as fh:
        writer.write(fh)

    text = read_text(pdf_path)
    assert text.startswith("[page 1]")
    assert "Quarterly retry budget" in text
