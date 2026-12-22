"""Pydantic models for API contracts and internal pipeline stages."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AvailabilityStatus = Literal["buy", "ebook", "preview", "unknown"]
BorrowStatus = Literal["public", "borrowable", "none"]


class ChatMessage(BaseModel):
    """Single message turn passed from browser session history."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2500)


class ChatFilters(BaseModel):
    """Optional structured filters (OF2: genre chips, year, language, length, availability)."""

    genres: list[str] = Field(default_factory=list, max_length=5)
    min_year: int | None = Field(default=None, ge=1000, le=2100)
    max_year: int | None = Field(default=None, ge=1000, le=2100)
    language: str | None = Field(default=None, max_length=16)
    max_pages: int | None = Field(default=None, ge=20, le=5000)
    available_only: bool = False
    free_borrow_only: bool = False


class ChatRequest(BaseModel):
    """Incoming payload for POST /api/chat."""

    messages: list[ChatMessage] = Field(..., min_length=1, max_length=20)
    filters: ChatFilters | None = None


class BookRecord(BaseModel):
    """Cleaned book entry stored in the retrieval index."""

    book_id: int
    title: str
    author: str
    genres: list[str] = Field(default_factory=list)
    description: str


class RetrievalHit(BaseModel):
    """Book candidate paired with its retrieval similarity score."""

    book: BookRecord
    score: float


class ParsedPreferences(BaseModel):
    """Structured preferences and intent extracted by LLM call #1 (understand)."""

    intent: Literal["recommend", "book_qa", "clarify"] = "recommend"
    search_text: str = ""
    genres: list[str] = Field(default_factory=list)
    similar_to: str | None = None
    focus_books: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarifying_question: str | None = None


class EnrichmentData(BaseModel):
    """External availability and metadata returned by Google Books enrichment."""

    availability: AvailabilityStatus = "unknown"
    link: str | None = None
    cover: str | None = None
    published_year: int | None = None
    language: str | None = None
    page_count: int | None = None


class OpenLibraryInfo(BaseModel):
    """Free-borrow / public-domain status returned by Open Library (OF1)."""

    borrow_status: BorrowStatus = "none"
    borrow_url: str | None = None


class BookExplanation(BaseModel):
    """Single grounded explanation matched back to a retrieved book_id."""

    book_id: int
    why: str


class ExplanationBatch(BaseModel):
    """Structured response produced by LLM call #2 (explain)."""

    reply: str = ""
    explanations: list[BookExplanation] = Field(default_factory=list)


class BookCard(BaseModel):
    """Recommendation card returned to the frontend."""

    title: str
    author: str
    genres: list[str] = Field(default_factory=list)
    why: str
    availability: AvailabilityStatus = "unknown"
    link: str | None = None
    cover: str | None = None
    published_year: int | None = None
    language: str | None = None
    page_count: int | None = None
    borrow_status: BorrowStatus = "none"
    borrow_url: str | None = None


class ChatResponse(BaseModel):
    """Response payload for POST /api/chat."""

    reply: str
    clarifying_question: str | None = None
    cards: list[BookCard] = Field(default_factory=list)


class GenresResponse(BaseModel):
    """Top dataset genres returned for optional genre chips (OF2)."""

    genres: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health check response for GET /health."""

    status: Literal["ok"] = "ok"


class ErrorResponse(BaseModel):
    """Structured error response."""

    error: str
