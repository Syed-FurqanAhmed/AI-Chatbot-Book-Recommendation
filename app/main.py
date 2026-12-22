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

from app.answer import answer_book_question, gather_catalog_context, matches_focus_title
from app.config import Settings, get_settings
from app.enrich import GoogleBooksEnricher
from app.explain import explain_recommendations
from app.guard import RateLimiter, get_client_ip, validate_and_trim_messages
from app.llm import LLMClient, LLMError
from app.moderation import PromptGuardChecker
from app.openlibrary import OpenLibraryEnricher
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
    OpenLibraryInfo,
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
            filters.free_borrow_only,
        ]
    )


def _passes_filters(
    enrichment: EnrichmentData,
    ol_info: OpenLibraryInfo,
    filters: ChatFilters | None,
) -> bool:
    if filters is None:
        return True
    if filters.available_only and enrichment.availability == "unknown":
        return False
    if filters.free_borrow_only and ol_info.borrow_status == "none":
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
    """Initialize settings, rate limiter, safety guard, retrieval index, LLM client, and enrichers."""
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
    application.state.prompt_guard = PromptGuardChecker(
        enabled=settings.moderation_enabled,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.moderation_model,
        threshold=settings.moderation_threshold,
    )
    application.state.enricher = GoogleBooksEnricher(
        api_key=settings.google_books_api_key,
        timeout_s=settings.google_books_timeout_s,
    )
    application.state.open_library = OpenLibraryEnricher(
        enabled=settings.open_library_enabled,
        timeout_s=settings.open_library_timeout_s,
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
    version="1.1.0",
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
    """Run the pipeline: Guard → Moderation (OF4) → Understand → Retrieve → Enrich (+OF1) → Explain."""
    settings: Settings = request.app.state.settings
    rate_limiter: RateLimiter = request.app.state.rate_limiter
    llm_client: LLMClient = request.app.state.llm_client
    prompt_guard: PromptGuardChecker | None = getattr(request.app.state, "prompt_guard", None)
    enricher: GoogleBooksEnricher = request.app.state.enricher
    open_library: OpenLibraryEnricher | None = getattr(request.app.state, "open_library", None)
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

    # 1b. Optional prompt-guard safety check (OF4)
    latest_user_text = messages[-1].content
    if prompt_guard is not None:
        mod_result = await prompt_guard.check(latest_user_text)
        if not mod_result.allowed:
            msg = mod_result.reason or (
                "I can only help with book recommendations. What kind of book are you looking for?"
            )
            return ChatResponse(reply=msg, clarifying_question=msg, cards=[])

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

    # 2b. Book Q&A / comparison mode (grounded against history + catalog context)
    if preferences.intent == "book_qa":
        context_books = await asyncio.to_thread(
            gather_catalog_context,
            book_index,
            embedder,
            messages=messages,
            preferences=preferences,
        )
        single_book = (
            context_books[0]
            if (
                len(preferences.focus_books) == 1
                and context_books
                and matches_focus_title(context_books[0], preferences.focus_books[0])
            )
            else None
        )
        qa_context = [single_book] if single_book is not None else context_books
        qa_cards: list[BookCard] = []
        if single_book is not None:
            if open_library is not None:
                gb_map, ol_map = await asyncio.gather(
                    enricher.enrich_many([single_book]),
                    open_library.lookup_many([single_book]),
                )
            else:
                gb_map = await enricher.enrich_many([single_book])
                ol_map = {}
            gb_info = gb_map.get(single_book.book_id, EnrichmentData())
            ol_info = ol_map.get(single_book.book_id, OpenLibraryInfo())
            desc_snippet = " ".join(single_book.description.split())
            if len(desc_snippet) > 190:
                desc_snippet = desc_snippet[:187].rstrip() + "…"
            qa_cards.append(
                BookCard(
                    title=single_book.title,
                    author=single_book.author,
                    genres=single_book.genres[:4],
                    why=desc_snippet,
                    availability=gb_info.availability,
                    link=gb_info.link,
                    cover=gb_info.cover,
                    published_year=gb_info.published_year,
                    language=gb_info.language,
                    page_count=gb_info.page_count,
                    borrow_status=ol_info.borrow_status,
                    borrow_url=ol_info.borrow_url,
                )
            )
        try:
            answer_text = await answer_book_question(
                llm_client,
                messages=messages,
                context_books=qa_context,
                enricher=enricher,
                open_library=open_library,
            )
        except LLMError:
            return JSONResponse(
                status_code=502,
                content=ErrorResponse(
                    error="I'm busy right now — please try again in a moment."
                ).model_dump(),
            )
        return ChatResponse(reply=answer_text, clarifying_question=None, cards=qa_cards)

    # 3. Retrieve semantically from the local NumPy index (ONNX)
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

    # 4. Enrich candidates in parallel via Google Books + Open Library (OF1)
    candidate_books = [hit.book for hit in hits]
    if open_library is not None:
        enrichments, ol_results = await asyncio.gather(
            enricher.enrich_many(candidate_books),
            open_library.lookup_many(candidate_books),
        )
    else:
        enrichments = await enricher.enrich_many(candidate_books)
        ol_results = {}

    if has_extra_filters:
        filtered_books = [
            book
            for book in candidate_books
            if _passes_filters(
                enrichments.get(book.book_id, EnrichmentData()),
                ol_results.get(book.book_id, OpenLibraryInfo()),
                filters,
            )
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
    reply, reasons = await explain_recommendations(
        llm_client,
        user_request=latest_user_text,
        books=final_books,
        preferences=preferences,
    )

    # 6. Respond with real dataset cards enriched by Google Books + Open Library
    cards: list[BookCard] = []
    for book in final_books:
        info = enrichments.get(book.book_id, EnrichmentData())
        ol_info = ol_results.get(book.book_id, OpenLibraryInfo())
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
                borrow_status=ol_info.borrow_status,
                borrow_url=ol_info.borrow_url,
            )
        )

    return ChatResponse(reply=reply, clarifying_question=None, cards=cards)


_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if (_STATIC_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")
