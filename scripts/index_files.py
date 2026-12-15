"""Build or refresh Frost's local file index, or try a search.

    python scripts/index_files.py                 # index FILE_SEARCH_ROOTS (incremental)
    python scripts/index_files.py --search "retry policy"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings  # noqa: E402
from memory.file_index import FileIndex, SentenceTransformerEmbedder  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", help="run a hybrid search instead of indexing")
    parser.add_argument("-k", type=int, default=5, help="number of results")
    args = parser.parse_args()

    roots = settings.file_search_root_paths
    if not roots:
        print("Set FILE_SEARCH_ROOTS in .env first (folders separated by ';').")
        return 1

    index = FileIndex(
        index_dir=settings.faiss_index_path,
        roots=roots,
        embedder=SentenceTransformerEmbedder(settings.file_embed_model),
        max_file_bytes=int(settings.file_search_max_mb * 1024 * 1024),
    )
    if args.search:
        for hit in index.search(args.search, k=args.k):
            c = hit.chunk
            print(f"{hit.score:.4f}  {c.path}:{c.start_line}-{c.end_line}  "
                  f"(bm25 #{hit.bm25_rank}, vector #{hit.vector_rank})")
        return 0

    stats = index.update(progress=lambda p: print("indexing", p))
    print(stats.summary())
    for error in stats.errors:
        print("error:", error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
