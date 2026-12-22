"""CLI smoke-test script to query the local book vector index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.retrieve import BookIndex, OnnxEmbedder, retrieve_books


def main() -> int:
    """Run semantic search against the local index and print top book matches."""
    parser = argparse.ArgumentParser(description="Query the precomputed book vector index.")
    parser.add_argument("query", type=str, help="Natural language book request.")
    parser.add_argument(
        "--genre",
        action="append",
        default=[],
        help="Optional preferred genre (repeatable).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of books to display.")
    args = parser.parse_args()

    settings = get_settings()
    index = BookIndex.load(settings.vectors_path, settings.metadata_path)
    embedder = OnnxEmbedder(
        model_name=settings.embedding_model,
        onnx_file=settings.embedding_onnx_file,
        cache_dir=settings.embedding_cache_dir,
    )

    hits = retrieve_books(
        index,
        embedder,
        args.query,
        preferred_genres=args.genre,
        top_k_candidates=settings.top_k_candidates,
        top_k_results=args.top_k,
        min_similarity=settings.min_similarity_score,
    )

    if not hits:
        print("No matching books found above the similarity threshold.")
        return 0

    for rank, hit in enumerate(hits, start=1):
        genres = ", ".join(hit.book.genres[:4]) if hit.book.genres else "Uncategorized"
        print(f"{rank}. {hit.book.title} — {hit.book.author} (score={hit.score:.4f}) [{genres}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
