"""Clean the Kaggle book CSV and build the precomputed vector index."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieve import SentenceTransformerEmbedder, TextEmbedder, l2_normalize
from app.schemas import BookRecord

_JUNK_DESCRIPTIONS = {"", "none", "nan", "null", "n/a", "na", "no description"}


def _resolve_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lowered = {col.strip().lower(): col for col in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def parse_genres(raw_value: object) -> list[str]:
    """Parse genres from a Python list literal, comma-separated string, or list."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return []

    parsed: list[str] = []
    if isinstance(raw_value, list):
        parsed = [str(item).strip() for item in raw_value]
    else:
        text = str(raw_value).strip()
        if not text or text.lower() in _JUNK_DESCRIPTIONS:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                literal = ast.literal_eval(text)
                if isinstance(literal, list):
                    parsed = [str(item).strip() for item in literal]
            except (ValueError, SyntaxError):
                parsed = [part.strip(" '\"") for part in text[1:-1].split(",")]
        else:
            parsed = [part.strip() for part in text.split(",")]

    seen: set[str] = set()
    unique: list[str] = []
    for genre in parsed:
        clean = " ".join(genre.split())
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            unique.append(clean)
    return unique


def _clean_text(raw_value: object) -> str:
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return ""
    return " ".join(str(raw_value).split())


def clean_books_dataframe(
    df: pd.DataFrame,
    *,
    min_desc_chars: int = 20,
    max_desc_chars: int = 1200,
) -> list[BookRecord]:
    """Clean raw book rows, remove junk/duplicates, and return typed BookRecords."""
    col_names = [str(c) for c in df.columns]
    title_col = _resolve_column(col_names, ("book", "title", "book_title", "name"))
    author_col = _resolve_column(col_names, ("author", "authors", "author_name"))
    desc_col = _resolve_column(col_names, ("description", "desc", "summary", "synopsis"))
    genres_col = _resolve_column(col_names, ("genres", "genre", "categories", "tags"))

    if not title_col or not author_col or not desc_col:
        missing = [
            name
            for name, col in (("title", title_col), ("author", author_col), ("description", desc_col))
            if col is None
        ]
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")

    records: list[BookRecord] = []
    seen_books: set[tuple[str, str]] = set()

    for _, row in df.iterrows():
        title = _clean_text(row[title_col])
        author = _clean_text(row[author_col])
        description = _clean_text(row[desc_col])
        if not title or not author:
            continue
        if description.lower() in _JUNK_DESCRIPTIONS or len(description) < min_desc_chars:
            continue

        dedup_key = (title.lower(), author.lower())
        if dedup_key in seen_books:
            continue
        seen_books.add(dedup_key)

        if len(description) > max_desc_chars:
            description = description[: max_desc_chars - 1].rstrip() + "…"

        genres = parse_genres(row[genres_col]) if genres_col else []
        records.append(
            BookRecord(
                book_id=len(records),
                title=title,
                author=author,
                genres=genres,
                description=description,
            )
        )

    return records


def format_book_for_embedding(book: BookRecord, max_desc_chars: int = 800) -> str:
    """Format a BookRecord into the embedding text described in ARCHITECTURE.md."""
    genre_text = ", ".join(book.genres[:6]) if book.genres else "General"
    desc = book.description
    if len(desc) > max_desc_chars:
        desc = desc[: max_desc_chars - 1].rstrip() + "…"
    return f"{book.title} by {book.author}. Genres: {genre_text}. {desc}"


def build_index_files(
    csv_path: Path,
    output_dir: Path,
    *,
    model_name: str = "all-MiniLM-L6-v2",
    embedder: TextEmbedder | None = None,
    batch_size: int = 16,
) -> tuple[Path, Path, int]:
    """Read raw CSV, clean rows, encode embeddings, and write vectors.npy + books.json."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    books = clean_books_dataframe(df)
    if not books:
        raise ValueError(f"No valid book records remained after cleaning {csv_path}")

    active_embedder = embedder or SentenceTransformerEmbedder(model_name=model_name)
    texts = [format_book_for_embedding(book, max_desc_chars=600) for book in books]

    chunks: list[np.ndarray] = []
    total = len(texts)
    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        chunks.append(active_embedder.encode(batch))
        done = min(start + batch_size, total)
        if done % 500 < batch_size or done == total:
            print(f"Embedded {done}/{total} books...", flush=True)

    vectors = l2_normalize(np.vstack(chunks)).astype(np.float16)

    output_dir.mkdir(parents=True, exist_ok=True)
    vectors_path = output_dir / "vectors.npy"
    metadata_path = output_dir / "books.json"

    np.save(vectors_path, vectors)
    metadata_payload = [book.model_dump() for book in books]
    metadata_path.write_text(json.dumps(metadata_payload, ensure_ascii=False), encoding="utf-8")

    return vectors_path, metadata_path, len(books)


def main() -> int:
    """CLI entrypoint for building the book vector index."""
    parser = argparse.ArgumentParser(description="Build book recommendation vector index.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/goodreads_data.csv"),
        help="Path to the Kaggle book CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory where vectors.npy and books.json will be written.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence-Transformers model name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for embedding generation.",
    )
    args = parser.parse_args()

    vectors_path, metadata_path, count = build_index_files(
        args.input,
        args.output_dir,
        model_name=args.model,
        batch_size=args.batch_size,
    )
    print(f"Indexed {count} books -> {vectors_path} and {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
