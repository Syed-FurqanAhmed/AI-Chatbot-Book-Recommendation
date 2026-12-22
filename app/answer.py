"""Grounded Book Q&A and comparison handler (follow-ups about shown books & general book Q&A)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from app.enrich import GoogleBooksEnricher, _strip_series_suffix
from app.llm import (
    LLMClient,
    LLMError,
    extract_json_object,
    strip_markdown_formatting,
    strip_reasoning_and_fences,
)
from app.openlibrary import OpenLibraryEnricher
from app.prompts import BOOK_QA_SYSTEM_PROMPT
from app.retrieve import BookIndex, TextEmbedder, retrieve_books
from app.schemas import BookRecord, ChatMessage, ParsedPreferences

logger = logging.getLogger(__name__)

_NUMBERED_BOOK_RE = re.compile(r"^#(\d+)\s+(.+?)\s+by\s+(.+)$", flags=re.MULTILINE)
_RANK_REF_RE = re.compile(r"#(\d+)")


def _sanitize_xml(text: str, *, max_chars: int) -> str:
    compact = " ".join(text.split())
    if len(compact) > max_chars:
        compact = compact[: max_chars - 1].rstrip() + "…"
    return compact.replace("<", "&lt;").replace(">", "&gt;")


def parse_latest_numbered_books(messages: Sequence[ChatMessage]) -> dict[int, tuple[str, str]]:
    """Extract the most recent '#N Title by Author' list from assistant history."""
    for msg in reversed(messages):
        if msg.role != "assistant":
            continue
        found: dict[int, tuple[str, str]] = {}
        for match in _NUMBERED_BOOK_RE.finditer(msg.content):
            rank = int(match.group(1))
            title = match.group(2).strip()
            author = match.group(3).strip()
            if title:
                found[rank] = (title, author)
        if found:
            return found
    return {}


def _find_book_by_title(
    index: BookIndex,
    title: str,
    author: str = "",
) -> BookRecord | None:
    target_title = title.strip().lower()
    target_stripped = _strip_series_suffix(title).lower()
    target_author = author.strip().lower()
    if not target_title:
        return None

    partial_match: BookRecord | None = None
    best_overlap_book: BookRecord | None = None
    best_overlap_score = 0.0
    target_tokens = {tok for tok in re.findall(r"[a-z0-9]+", target_stripped) if len(tok) >= 3}

    for book in index.books:
        b_title = book.title.strip().lower()
        b_stripped = _strip_series_suffix(book.title).lower()
        b_author = book.author.strip().lower()

        if b_title == target_title and (not target_author or target_author in b_author or b_author in target_author):
            return book
        if b_stripped == target_stripped and (not target_author or target_author in b_author or b_author in target_author):
            return book
        if partial_match is None and (target_stripped == b_stripped or (len(target_stripped) >= 4 and target_stripped in b_stripped)):
            partial_match = book

        if target_tokens:
            b_tokens = {tok for tok in re.findall(r"[a-z0-9]+", b_stripped) if len(tok) >= 3}
            if b_tokens:
                overlap = len(target_tokens & b_tokens) / max(len(target_tokens), 1)
                if overlap >= 0.75 and overlap > best_overlap_score:
                    best_overlap_score = overlap
                    best_overlap_book = book

    return partial_match or best_overlap_book


def matches_focus_title(book: BookRecord, target_title: str) -> bool:
    """Return True if book reasonably matches a requested focus title (series-safe)."""
    req_tokens = {
        tok for tok in re.findall(r"[a-z0-9]+", _strip_series_suffix(target_title).lower()) if len(tok) >= 3
    }
    book_tokens = {
        tok for tok in re.findall(r"[a-z0-9]+", _strip_series_suffix(book.title).lower()) if len(tok) >= 3
    }
    if not req_tokens or not book_tokens:
        return False
    return (len(req_tokens & book_tokens) / len(req_tokens)) >= 0.75


def gather_catalog_context(
    index: BookIndex,
    embedder: TextEmbedder,
    *,
    messages: Sequence[ChatMessage],
    preferences: ParsedPreferences,
    max_books: int = 5,
) -> list[BookRecord]:
    """Gather real catalog books referenced by #N, title mentions, or semantic similarity."""
    latest_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
    numbered = parse_latest_numbered_books(messages)
    selected: list[BookRecord] = []
    seen_ids: set[int] = set()

    def _add(book: BookRecord | None) -> None:
        if book is not None and book.book_id not in seen_ids and len(selected) < max_books:
            seen_ids.add(book.book_id)
            selected.append(book)

    # 1. Explicit #N references in the latest user turn (e.g. "compare #1 and #2")
    rank_refs = [int(num) for num in _RANK_REF_RE.findall(latest_user)]
    for rank in rank_refs:
        if rank in numbered:
            title, author = numbered[rank]
            _add(_find_book_by_title(index, title, author))

    # 2. Book titles resolved by LLM #1 into focus_books
    for title in preferences.focus_books:
        _add(_find_book_by_title(index, title))

    # 3. Any title from the latest shown list mentioned explicitly in user text
    lower_user = latest_user.lower()
    if numbered:
        for _, (title, author) in sorted(numbered.items()):
            stripped = _strip_series_suffix(title).lower()
            if len(stripped) >= 4 and stripped in lower_user:
                _add(_find_book_by_title(index, title, author))

    # 4. If user asks "which of these/those" without explicit #N, pull the shown list
    if not selected and numbered and any(
        phrase in lower_user
        for phrase in ("these", "those", "them", "above", "all of", "which one", "compare")
    ):
        for _, (title, author) in sorted(numbered.items()):
            _add(_find_book_by_title(index, title, author))

    # 5. Fill remaining context via semantic search for general title/topic questions
    if len(selected) < 3:
        query = (preferences.search_text or latest_user).strip()
        if query:
            hits = retrieve_books(
                index,
                embedder,
                query,
                preferred_genres=preferences.genres,
                top_k_candidates=10,
                top_k_results=max(1, min(3, max_books - len(selected))),
                min_similarity=0.30,
            )
            for hit in hits:
                _add(hit.book)

    return selected


def _build_catalog_xml(
    books: Sequence[BookRecord],
    *,
    enricher: GoogleBooksEnricher | None,
    open_library: OpenLibraryEnricher | None,
) -> str:
    if not books:
        return "<catalog_context />"

    lines = ["<catalog_context>"]
    for book in books:
        genres = _sanitize_xml(", ".join(book.genres[:5]) if book.genres else "General", max_chars=120)
        title = _sanitize_xml(book.title, max_chars=160)
        author = _sanitize_xml(book.author, max_chars=100)
        desc = _sanitize_xml(book.description, max_chars=480)

        meta_parts: list[str] = []
        if enricher is not None:
            gb = enricher.get_cached(book)
            if gb is not None:
                if gb.published_year:
                    meta_parts.append(f"year={gb.published_year}")
                if gb.page_count:
                    meta_parts.append(f"pages={gb.page_count}")
                if gb.language:
                    meta_parts.append(f"language={gb.language}")
                meta_parts.append(f"google_books_availability={gb.availability}")
        if open_library is not None:
            ol = open_library.get_cached(book)
            if ol is not None and ol.borrow_status != "none":
                meta_parts.append(f"open_library={ol.borrow_status}")

        meta_text = "; ".join(meta_parts) if meta_parts else "not cached"
        lines.append(
            f'  <book id="{book.book_id}">\n'
            f"    <title>{title}</title>\n"
            f"    <author>{author}</author>\n"
            f"    <genres>{genres}</genres>\n"
            f"    <metadata>{meta_text}</metadata>\n"
            f"    <description>{desc}</description>\n"
            f"  </book>"
        )
    lines.append("</catalog_context>")
    return "\n".join(lines)


def _parse_answer_json(raw: str) -> str:
    data = extract_json_object(raw)
    answer = strip_markdown_formatting(str(data.get("answer") or ""))
    if not answer:
        raise ValueError("Missing non-empty 'answer' field")
    return answer[:1800]


async def answer_book_question(
    llm: LLMClient,
    *,
    messages: Sequence[ChatMessage],
    context_books: Sequence[BookRecord],
    enricher: GoogleBooksEnricher | None = None,
    open_library: OpenLibraryEnricher | None = None,
) -> str:
    """Answer a book/reading Q&A or comparison question using grounded catalog context."""
    catalog_xml = _build_catalog_xml(context_books, enricher=enricher, open_library=open_library)
    prompt_messages: list[dict[str, str]] = [
        {"role": "system", "content": BOOK_QA_SYSTEM_PROMPT},
        {"role": "system", "content": catalog_xml},
    ]
    for msg in messages:
        prompt_messages.append({"role": msg.role, "content": msg.content})

    raw_output: str | None = None
    try:
        raw_output = await llm.chat(prompt_messages, json_mode=True, temperature=0.3, max_tokens=600)
        return _parse_answer_json(raw_output)
    except (ValueError, TypeError) as parse_exc:
        logger.warning("Book Q&A JSON parse failed (%s); attempting repair retry.", parse_exc)
        try:
            repair_messages = [
                *prompt_messages,
                {"role": "assistant", "content": raw_output or ""},
                {
                    "role": "user",
                    "content": 'Return ONLY valid JSON matching {"answer": "your plain-text answer"}.',
                },
            ]
            repaired = await llm.chat(
                repair_messages,
                json_mode=True,
                temperature=0.1,
                max_tokens=600,
            )
            return _parse_answer_json(repaired)
        except (ValueError, TypeError):
            fallback = strip_markdown_formatting(strip_reasoning_and_fences(raw_output or ""))
            if fallback:
                return fallback[:1200]
            return "I couldn't format an answer right now — try rephrasing your book question."
        except LLMError:
            raise
