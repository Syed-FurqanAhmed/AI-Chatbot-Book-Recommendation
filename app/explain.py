"""Stage 5 (LLM #2): write grounded 'why this fits' explanations for retrieved books."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from app.llm import LLMClient, LLMError, extract_json_object, strip_markdown_formatting
from app.prompts import EXPLAIN_SYSTEM_PROMPT
from app.schemas import BookExplanation, BookRecord, ExplanationBatch, ParsedPreferences

logger = logging.getLogger(__name__)


def _sanitize_xml_text(text: str, *, max_chars: int) -> str:
    compact = " ".join(text.split())
    if len(compact) > max_chars:
        compact = compact[: max_chars - 1].rstrip() + "…"
    return compact.replace("<", "&lt;").replace(">", "&gt;")


def _build_books_block(books: Sequence[BookRecord]) -> str:
    lines = ["<books>"]
    for book in books:
        genres = ", ".join(book.genres[:5]) if book.genres else "General"
        desc = _sanitize_xml_text(book.description, max_chars=360)
        title = _sanitize_xml_text(book.title, max_chars=160)
        author = _sanitize_xml_text(book.author, max_chars=100)
        lines.append(
            f'  <book id="{book.book_id}">\n'
            f"    <title>{title}</title>\n"
            f"    <author>{author}</author>\n"
            f"    <genres>{genres}</genres>\n"
            f"    <description>{desc}</description>\n"
            f"  </book>"
        )
    lines.append("</books>")
    return "\n".join(lines)


def _fallback_why(book: BookRecord) -> str:
    genres = ", ".join(book.genres[:3]) if book.genres else "this category"
    snippet = " ".join(book.description.split())
    if len(snippet) > 150:
        snippet = snippet[:147].rstrip() + "…"
    return f"A strong {genres} match from our catalog: {snippet}"


def _parse_explanation_batch(raw: str, allowed_ids: set[int]) -> ExplanationBatch:
    data = extract_json_object(raw)
    reply = strip_markdown_formatting(str(data.get("reply") or ""))
    raw_items = data.get("explanations")
    valid: list[BookExplanation] = []
    seen_ids: set[int] = set()

    if isinstance(raw_items, list):
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("book_id")
            raw_why = item.get("why")
            if not isinstance(raw_id, int) or raw_id not in allowed_ids or raw_id in seen_ids:
                continue
            why = strip_markdown_formatting(str(raw_why or ""))
            if not why:
                continue
            seen_ids.add(raw_id)
            valid.append(BookExplanation(book_id=raw_id, why=why[:400]))

    return ExplanationBatch(reply=reply[:300], explanations=valid)


async def explain_recommendations(
    llm: LLMClient,
    *,
    user_request: str,
    books: Sequence[BookRecord],
    preferences: ParsedPreferences,
) -> tuple[str, dict[int, str]]:
    """Generate grounded explanations keyed strictly by dataset book_id."""
    if not books:
        return "I couldn't find a close match in the catalog. Try rephrasing or broadening your request.", {}

    allowed_ids = {book.book_id for book in books}
    safe_request = _sanitize_xml_text(user_request, max_chars=500)
    pref_summary = _sanitize_xml_text(preferences.search_text, max_chars=300)
    user_content = (
        f"<user_request>{safe_request}</user_request>\n"
        f"<extracted_preferences>{pref_summary}</extracted_preferences>\n"
        f"{_build_books_block(books)}"
    )
    prompt_messages = [
        {"role": "system", "content": EXPLAIN_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    raw_output: str | None = None
    batch: ExplanationBatch | None = None
    try:
        raw_output = await llm.chat(prompt_messages, json_mode=True, temperature=0.35, max_tokens=700)
        batch = _parse_explanation_batch(raw_output, allowed_ids)
    except (ValueError, TypeError) as parse_exc:
        logger.warning("Explain JSON parse failed (%s); attempting repair retry.", parse_exc)
        try:
            repair_messages = [
                *prompt_messages,
                {"role": "assistant", "content": raw_output or ""},
                {
                    "role": "user",
                    "content": (
                        "Return ONLY valid JSON matching "
                        '{"reply": str, "explanations": [{"book_id": int, "why": str}]}.'
                    ),
                },
            ]
            repaired = await llm.chat(
                repair_messages,
                json_mode=True,
                temperature=0.1,
                max_tokens=700,
            )
            batch = _parse_explanation_batch(repaired, allowed_ids)
        except (ValueError, TypeError, LLMError) as retry_exc:
            logger.warning("Explain repair failed (%s); using grounded fallback lines.", retry_exc)
    except LLMError as exc:
        logger.warning("Explain LLM call failed (%s); using grounded fallback lines.", exc)

    reasons: dict[int, str] = {}
    if batch is not None:
        for item in batch.explanations:
            reasons[item.book_id] = item.why

    for book in books:
        reasons.setdefault(book.book_id, _fallback_why(book))

    default_reply = f"Here are {len(books)} real picks from the catalog that fit your request."
    reply = batch.reply if (batch is not None and batch.reply) else default_reply
    return reply, reasons
