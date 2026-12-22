"""FastAPI entrypoint for the Book Recommendation Chatbot."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from app.config import Settings, get_settings
from app.enrich import GoogleBooksEnricher
from app.explain import explain_recommendations
from app.guard import RateLimiter, get_client_ip, validate_and_trim_messages
from app.llm import LLMClient, LLMError
from app.retrieve import BookIndex, OnnxEmbedder, retrieve_books
from app.schemas import (
    BookCard,
    ChatFilters,
    ChatRequest,
    ChatResponse,
    EnrichmentData,
    ErrorResponse,
    GenresResponse,
    HealthResponse,
    RetrievalHit,
)
from app.understand import understand_request

logger = logging.getLogger(__name__)

_DEFAULT_CHIPS = [
    "Fiction",
    "Fantasy",
    "Mystery",
    "Sci-Fi",
    "Romance",
    "Nonfiction",
    "Self Help",
    "History",
    "Thriller",
    "Classics",
    "Biography",
    "Psychology",
]

_EXCLUDED_META_GENRES = {
    "audiobook",
    "adult",
    "adult fiction",
    "contemporary",
    "literature",
    "novels",
}


def _compute_top_genres(book_index: BookIndex | None, limit: int = 12) -> list[str]:
    if book_index is None:
        return list(_DEFAULT_CHIPS[:limit])
    counts: Counter[str] = Counter()
    for book in book_index.books:
        for genre in book.genres:
            clean = genre.strip()
            if clean and clean.lower() not in _EXCLUDED_META_GENRES:
                counts[clean] += 1
    if not counts:
        return list(_DEFAULT_CHIPS[:limit])
    return [name for name, _ in counts.most_common(limit)]


def _has_post_enrichment_filters(filters: ChatFilters | None) -> bool:
    if filters is None:
        return False
    return any(
        [
            filters.min_year is not None,
            filters.max_year is not None,
            bool(filters.language and filters.language.strip()),
            filters.max_pages is not None,
            filters.available_only,
        ]
    )


def _passes_filters(enrichment: EnrichmentData, filters: ChatFilters | None) -> bool:
    if filters is None:
        return True
    if filters.available_only and enrichment.availability == "unknown":
        return False
    if filters.min_year is not None:
        if enrichment.published_year is None or enrichment.published_year < filters.min_year:
            return False
    if filters.max_year is not None:
        if enrichment.published_year is None or enrichment.published_year > filters.max_year:
            return False
    if filters.language and filters.language.strip():
        target_lang = filters.language.strip().lower()
        if not enrichment.language or not enrichment.language.lower().startswith(target_lang):
            return False
    if filters.max_pages is not None:
        if enrichment.page_count is None or enrichment.page_count > filters.max_pages:
            return False
    return True


def _merge_genres(primary: list[str], secondary: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for genre in [*primary, *secondary]:
        clean = genre.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            merged.append(clean)
    return merged


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize settings, rate limiter, retrieval index, LLM client, and enricher."""
    settings: Settings = get_settings()
    application.state.settings = settings
    application.state.rate_limiter = RateLimiter(
        per_min=settings.rate_limit_per_min,
        per_day_ip=settings.rate_limit_per_day_ip,
        global_daily_cap=settings.global_daily_cap,
    )
    application.state.llm_client = LLMClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        fallback_base_url=settings.llm_fallback_base_url,
        fallback_api_key=settings.llm_fallback_api_key,
        fallback_model=settings.llm_fallback_model,
        timeout_s=settings.llm_timeout_s,
    )
    application.state.enricher = GoogleBooksEnricher(
        api_key=settings.google_books_api_key,
        timeout_s=settings.google_books_timeout_s,
    )
    application.state.embedder = OnnxEmbedder(
        model_name=settings.embedding_model,
        onnx_file=settings.embedding_onnx_file,
        cache_dir=settings.embedding_cache_dir,
    )
    application.state.book_index = None

    if settings.vectors_path.exists() and settings.metadata_path.exists():
        application.state.book_index = BookIndex.load(
            settings.vectors_path,
            settings.metadata_path,
        )
    application.state.top_genres = _compute_top_genres(application.state.book_index)
    yield


app = FastAPI(
    title="Book Recommendation Chatbot",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next: RequestResponseEndpoint) -> Response:
    """Attach basic browser security headers to all HTTP responses."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a clean JSON error without exposing stack traces or user messages."""
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(error="Something went wrong. Please try again.").model_dump(),
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return service health status for hosting readiness checks."""
    return HealthResponse(status="ok")


@app.get("/api/genres", response_model=GenresResponse)
async def list_genres(request: Request) -> GenresResponse:
    """Return popular genres from the loaded catalog for optional filter chips."""
    genres: list[str] = getattr(request.app.state, "top_genres", _DEFAULT_CHIPS)
    return GenresResponse(genres=genres)


@app.post(
    "/api/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse | JSONResponse:
    """Run the 6-stage recommendation pipeline: Guard → Understand → Retrieve → Enrich → Explain → Respond."""
    settings: Settings = request.app.state.settings
    rate_limiter: RateLimiter = request.app.state.rate_limiter
    llm_client: LLMClient = request.app.state.llm_client
    enricher: GoogleBooksEnricher = request.app.state.enricher
    book_index: BookIndex | None = request.app.state.book_index
    embedder = request.app.state.embedder

    # 1. Guard: validate message window & check rate limits / daily cap
    messages, msg_check = validate_and_trim_messages(
        payload.messages,
        max_message_chars=settings.max_message_chars,
        max_history_messages=settings.max_history_messages,
    )
    if not msg_check.allowed:
        return JSONResponse(
            status_code=msg_check.status_code,
            content=ErrorResponse(error=msg_check.error or "Invalid request.").model_dump(),
        )

    client_ip = get_client_ip(request, trust_proxy_headers=settings.trust_proxy_headers)
    limit_check = rate_limiter.check_and_consume(client_ip)
    if not limit_check.allowed:
        headers = {"Retry-After": str(limit_check.retry_after_s)} if limit_check.retry_after_s else {}
        return JSONResponse(
            status_code=limit_check.status_code,
            content=ErrorResponse(error=limit_check.error or "Rate limit exceeded.").model_dump(),
            headers=headers,
        )

    if book_index is None:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                error="The book catalog index is not loaded yet. Please try again later."
            ).model_dump(),
        )

    if not llm_client.configured:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                error="The AI model service is not configured yet. Please check server settings."
            ).model_dump(),
        )

    filters = payload.filters
    if filters and filters.min_year and filters.max_year and filters.min_year > filters.max_year:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error="Minimum publication year cannot be greater than maximum year."
            ).model_dump(),
        )

    selected_genres = list(filters.genres) if filters else []

    # 2. Understand (LLM #1)
    try:
        preferences = await understand_request(
            llm_client,
            messages,
            selected_genres=selected_genres,
        )
    except LLMError:
        return JSONResponse(
            status_code=502,
            content=ErrorResponse(
                error="I'm busy right now — please try again in a moment."
            ).model_dump(),
        )

    if preferences.needs_clarification:
        question = preferences.clarifying_question or (
            "What genre or mood are you in the mood for, or what's a book you've enjoyed recently?"
        )
        return ChatResponse(reply=question, clarifying_question=question, cards=[])

    # 3. Retrieve semantically from the local NumPy index
    merged_genres = _merge_genres(selected_genres, preferences.genres)
    has_extra_filters = _has_post_enrichment_filters(filters)
    enrich_pool_size = min(10, settings.top_k_candidates) if has_extra_filters else settings.top_k_results

    hits: list[RetrievalHit] = await asyncio.to_thread(
        retrieve_books,
        book_index,
        embedder,
        preferences.search_text,
        preferred_genres=merged_genres,
        similar_to=preferences.similar_to,
        top_k_candidates=settings.top_k_candidates,
        top_k_results=enrich_pool_size,
        min_similarity=settings.min_similarity_score,
    )

    if not hits:
        return ChatResponse(
            reply=(
                "I couldn't find a strong match for that in our catalog. "
                "Try describing the genre, mood, or a similar book you liked."
            ),
            clarifying_question=None,
            cards=[],
        )

    # 4. Enrich candidates in parallel via Google Books
    candidate_books = [hit.book for hit in hits]
    enrichments = await enricher.enrich_many(candidate_books)

    if has_extra_filters:
        filtered_books = [
            book
            for book in candidate_books
            if _passes_filters(enrichments.get(book.book_id, EnrichmentData()), filters)
        ]
        if not filtered_books:
            return ChatResponse(
                reply=(
                    "I found books matching your vibe, but none met all the active filters "
                    "(year, language, length, or availability). Try loosening a filter."
                ),
                clarifying_question=None,
                cards=[],
            )
        final_books = filtered_books[: settings.top_k_results]
    else:
        final_books = candidate_books[: settings.top_k_results]

    # 5. Explain (LLM #2 — strictly grounded by book_id)
    latest_user_text = messages[-1].content
    reply, reasons = await explain_recommendations(
        llm_client,
        user_request=latest_user_text,
        books=final_books,
        preferences=preferences,
    )

    # 6. Respond with real dataset cards enriched by Google Books
    cards: list[BookCard] = []
    for book in final_books:
        info = enrichments.get(book.book_id, EnrichmentData())
        cards.append(
            BookCard(
                title=book.title,
                author=book.author,
                genres=book.genres[:4],
                why=reasons[book.book_id],
                availability=info.availability,
                link=info.link,
                cover=info.cover,
                published_year=info.published_year,
                language=info.language,
                page_count=info.page_count,
            )
        )

    return ChatResponse(reply=reply, clarifying_question=None, cards=cards)


_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if (_STATIC_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")
