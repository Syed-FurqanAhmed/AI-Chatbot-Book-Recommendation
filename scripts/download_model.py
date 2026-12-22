"""Download ONNX embedding model and tokenizer into the local cache during build."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.retrieve import OnnxEmbedder


def main() -> int:
    """Pre-download tokenizer.json and ONNX weights for fast cold starts."""
    settings = get_settings()
    embedder = OnnxEmbedder(
        model_name=settings.embedding_model,
        onnx_file=settings.embedding_onnx_file,
        cache_dir=settings.embedding_cache_dir,
    )
    tokenizer_path, onnx_path = embedder.ensure_files()
    print(f"Downloaded tokenizer -> {tokenizer_path}")
    print(f"Downloaded ONNX model -> {onnx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
