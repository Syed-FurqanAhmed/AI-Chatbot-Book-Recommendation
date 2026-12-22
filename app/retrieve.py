"""Semantic retrieval over precomputed book embeddings using NumPy."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from app.schemas import BookRecord, RetrievalHit


class TextEmbedder(Protocol):
    """Protocol for text embedding providers."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of strings into a 2D float array."""
        ...


class SentenceTransformerEmbedder:
    """Lazy wrapper around sentence-transformers for CPU inference."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: object | None = None

    def _get_model(self) -> object:
        if self._model is None:
            import os

            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            os.environ.setdefault("OMP_NUM_THREADS", "2")
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(min(2, os.cpu_count() or 1))
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str], *, batch_size: int = 8) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        model = self._get_model()
        raw = model.encode(  # type: ignore[attr-defined]
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return l2_normalize(np.asarray(raw, dtype=np.float32))


def _resolve_hf_repo_id(model_name: str) -> str:
    clean = model_name.strip()
    if "/" in clean:
        return clean
    return f"sentence-transformers/{clean}"


def _download_hf_file(repo_id: str, repo_path: str, destination: Path) -> Path:
    """Download a model asset from Hugging Face Hub directly via httpx with atomic write."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    import httpx

    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo_id}/resolve/main/{repo_path}"
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")

    try:
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with tmp_path.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        if chunk:
                            handle.write(chunk)
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return destination


def _mean_pool(token_embeddings: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Apply attention-masked mean pooling matching Sentence-Transformers default."""
    mask_expanded = np.expand_dims(attention_mask.astype(np.float32), axis=-1)
    summed = np.sum(token_embeddings * mask_expanded, axis=1)
    counts = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
    return summed / counts


class OnnxEmbedder:
    """Lightweight CPU query embedder using onnxruntime + tokenizers (no PyTorch)."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        onnx_file: str = "onnx/model.onnx",
        cache_dir: Path | None = None,
        max_length: int = 256,
    ) -> None:
        self.repo_id = _resolve_hf_repo_id(model_name)
        self.onnx_file = onnx_file.strip() or "onnx/model.onnx"
        self.cache_dir = cache_dir or Path("models/all-MiniLM-L6-v2")
        self.max_length = max_length
        self._tokenizer: object | None = None
        self._session: object | None = None
        self._input_names: set[str] = set()

    def ensure_files(self) -> tuple[Path, Path]:
        """Ensure tokenizer.json and ONNX model weights exist locally."""
        tokenizer_path = _download_hf_file(
            self.repo_id,
            "tokenizer.json",
            self.cache_dir / "tokenizer.json",
        )
        onnx_path = _download_hf_file(
            self.repo_id,
            self.onnx_file,
            self.cache_dir / Path(self.onnx_file).name,
        )
        return tokenizer_path, onnx_path

    def _load(self) -> tuple[object, object]:
        if self._tokenizer is None or self._session is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            tokenizer_path, onnx_path = self.ensure_files()

            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            tokenizer.enable_truncation(max_length=self.max_length)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.enable_mem_pattern = False

            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._input_names = {inp.name for inp in session.get_inputs()}
            self._tokenizer = tokenizer
            self._session = session
        return self._tokenizer, self._session

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings matching all-MiniLM-L6-v2."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        tokenizer, session = self._load()
        encoded_batch = tokenizer.encode_batch(list(texts))  # type: ignore[attr-defined]
        input_ids = np.array([enc.ids for enc in encoded_batch], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask for enc in encoded_batch], dtype=np.int64)

        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.array([enc.type_ids for enc in encoded_batch], dtype=np.int64)

        outputs = session.run(None, feed)  # type: ignore[attr-defined]
        token_embeddings = np.asarray(outputs[0], dtype=np.float32)
        pooled = _mean_pool(token_embeddings, attention_mask)
        return l2_normalize(pooled)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D vector array safely without producing NaNs."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else arr / norm
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        return arr / safe_norms
    raise ValueError(f"Expected 1D or 2D array for normalization, got shape {arr.shape}")


class BookIndex:
    """In-memory vector index and metadata store for book retrieval."""

    def __init__(self, vectors: np.ndarray, books: Sequence[BookRecord]) -> None:
        normalized = l2_normalize(np.asarray(vectors, dtype=np.float32))
        if normalized.ndim != 2:
            raise ValueError(f"Expected 2D vector matrix, got shape {normalized.shape}")
        if normalized.shape[0] != len(books):
            raise ValueError(
                f"Vector row count ({normalized.shape[0]}) does not match "
                f"book metadata count ({len(books)})"
            )
        if len(books) == 0:
            raise ValueError("BookIndex cannot be initialized with zero books")
        self.vectors: np.ndarray = normalized
        self.books: list[BookRecord] = list(books)

    @classmethod
    def load(cls, vectors_path: Path, metadata_path: Path) -> BookIndex:
        """Load precomputed vectors (.npy) and metadata (.json) from disk."""
        if not vectors_path.exists():
            raise FileNotFoundError(f"Vector index not found: {vectors_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Book metadata not found: {metadata_path}")

        vectors = np.load(vectors_path)
        with metadata_path.open("r", encoding="utf-8") as handle:
            raw_books = json.load(handle)
        books = [BookRecord.model_validate(item) for item in raw_books]
        del raw_books
        return cls(vectors=vectors, books=books)

    def search(
        self,
        query_vector: np.ndarray,
        *,
        preferred_genres: Sequence[str] = (),
        top_k_candidates: int = 20,
        top_k_results: int = 5,
        min_similarity: float = 0.22,
        genre_boost: float = 0.06,
        exclude_titles: Sequence[str] = (),
    ) -> list[RetrievalHit]:
        """Search the index by cosine similarity with optional soft genre boosting."""
        if top_k_results <= 0:
            return []

        q_vec = l2_normalize(np.asarray(query_vector, dtype=np.float32).reshape(-1))
        if q_vec.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"Query embedding dim ({q_vec.shape[0]}) does not match "
                f"index dim ({self.vectors.shape[1]})"
            )

        raw_scores = self.vectors @ q_vec
        if float(np.max(raw_scores)) < min_similarity:
            return []

        candidate_k = min(max(top_k_candidates, top_k_results), len(self.books))
        top_indices = np.argpartition(raw_scores, -candidate_k)[-candidate_k:]
        sorted_candidates = top_indices[np.argsort(raw_scores[top_indices])[::-1]]

        normalized_preferred = [g.strip().lower() for g in preferred_genres if g.strip()]
        excluded_set = {t.strip().lower() for t in exclude_titles if t.strip()}

        reranked: list[tuple[float, float, BookRecord]] = []
        for idx in sorted_candidates:
            raw_score = float(raw_scores[idx])
            if raw_score < min_similarity:
                continue
            book = self.books[int(idx)]
            if book.title.strip().lower() in excluded_set:
                continue

            boost = 0.0
            if normalized_preferred and book.genres:
                book_genres_lower = [g.lower() for g in book.genres]
                matches = sum(
                    1
                    for pref in normalized_preferred
                    if any(pref in bg or bg in pref for bg in book_genres_lower)
                )
                if matches > 0:
                    boost = min(genre_boost * matches, genre_boost * 2)

            reranked.append((raw_score + boost, raw_score, book))

        reranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [
            RetrievalHit(book=book, score=round(raw_score, 4))
            for _, raw_score, book in reranked[:top_k_results]
        ]


def build_query_text(
    search_text: str,
    genres: Sequence[str] = (),
    similar_to: str | None = None,
) -> str:
    """Assemble the query string to embed for semantic book retrieval."""
    parts = [search_text.strip()]
    clean_genres = [g.strip() for g in genres if g.strip()]
    if clean_genres:
        parts.append(f"Genres: {', '.join(clean_genres)}.")
    if similar_to and similar_to.strip():
        parts.append(f"Similar to {similar_to.strip()}.")
    return " ".join(part for part in parts if part)


def retrieve_books(
    index: BookIndex,
    embedder: TextEmbedder,
    search_text: str,
    *,
    preferred_genres: Sequence[str] = (),
    similar_to: str | None = None,
    top_k_candidates: int = 20,
    top_k_results: int = 5,
    min_similarity: float = 0.22,
) -> list[RetrievalHit]:
    """Embed structured preferences and return top matching books from the index."""
    query_text = build_query_text(search_text, preferred_genres, similar_to)
    if not query_text:
        return []
    query_vec = embedder.encode([query_text])[0]
    exclude = [similar_to] if similar_to else ()
    return index.search(
        query_vec,
        preferred_genres=preferred_genres,
        top_k_candidates=top_k_candidates,
        top_k_results=top_k_results,
        min_similarity=min_similarity,
        exclude_titles=exclude,
    )
