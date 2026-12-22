"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the Book Recommendation Chatbot."""

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_fallback_base_url: str
    llm_fallback_api_key: str
    llm_fallback_model: str
    llm_timeout_s: float
    google_books_api_key: str
    google_books_timeout_s: float
    open_library_enabled: bool
    open_library_timeout_s: float
    moderation_enabled: bool
    moderation_model: str
    moderation_threshold: float
    embedding_model: str
    embedding_onnx_file: str
    embedding_cache_dir: Path
    data_dir: Path
    min_similarity_score: float
    top_k_candidates: int
    top_k_results: int
    max_message_chars: int
    max_history_messages: int
    rate_limit_per_min: int
    rate_limit_per_day_ip: int
    global_daily_cap: int
    trust_proxy_headers: bool

    @property
    def vectors_path(self) -> Path:
        """Path to the precomputed book embedding matrix (.npy)."""
        return self.data_dir / "vectors.npy"

    @property
    def metadata_path(self) -> Path:
        """Path to the cleaned book metadata file (.json)."""
        return self.data_dir / "books.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache runtime settings from environment variables."""
    data_dir_raw = os.getenv("DATA_DIR", "data").strip() or "data"
    return Settings(
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "qwen/qwen3.8-27b").strip(),
        llm_fallback_base_url=os.getenv("LLM_FALLBACK_BASE_URL", "").strip(),
        llm_fallback_api_key=os.getenv("LLM_FALLBACK_API_KEY", "").strip(),
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "").strip(),
        llm_timeout_s=_float_env("LLM_TIMEOUT_S", 15.0),
        google_books_api_key=os.getenv("GOOGLE_BOOKS_API_KEY", "").strip(),
        google_books_timeout_s=_float_env("GOOGLE_BOOKS_TIMEOUT_S", 3.0),
        open_library_enabled=_bool_env("OPEN_LIBRARY_ENABLED", True),
        open_library_timeout_s=_float_env("OPEN_LIBRARY_TIMEOUT_S", 3.0),
        moderation_enabled=_bool_env("MODERATION_ENABLED", True),
        moderation_model=os.getenv(
            "MODERATION_MODEL", "meta-llama/llama-prompt-guard-2-86m"
        ).strip(),
        moderation_threshold=_float_env("MODERATION_THRESHOLD", 0.80),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        embedding_onnx_file=os.getenv("EMBEDDING_ONNX_FILE", "onnx/model.onnx").strip(),
        embedding_cache_dir=Path(
            os.getenv("EMBEDDING_CACHE_DIR", "models/all-MiniLM-L6-v2").strip()
            or "models/all-MiniLM-L6-v2"
        ),
        data_dir=Path(data_dir_raw),
        min_similarity_score=_float_env("MIN_SIMILARITY_SCORE", 0.22),
        top_k_candidates=_int_env("TOP_K_CANDIDATES", 20),
        top_k_results=_int_env("TOP_K_RESULTS", 5),
        max_message_chars=_int_env("MAX_MESSAGE_CHARS", 500),
        max_history_messages=_int_env("MAX_HISTORY_MESSAGES", 8),
        rate_limit_per_min=_int_env("RATE_LIMIT_PER_MIN", 10),
        rate_limit_per_day_ip=_int_env("RATE_LIMIT_PER_DAY_IP", 60),
        global_daily_cap=_int_env("GLOBAL_DAILY_CAP", 500),
        trust_proxy_headers=_bool_env("TRUST_PROXY_HEADERS", True),
    )
