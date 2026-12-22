"""Stage 2 (LLM #1): extract structured book preferences from conversation history."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from typing import Literal

from app.llm import LLMClient, LLMError, extract_json_object, strip_markdown_formatting
from app.prompts import UNDERSTAND_SYSTEM_PROMPT
from app.schemas import ChatMessage, ParsedPreferences

logger = logging.getLogger(__name__)


def _format_conversation(
    messages: Sequence[ChatMessage],
    selected_genres: Sequence[str],
) -> list[dict[str, str]]:
    payload: list[dict[str, str]] = [{"role": "system", "content": UNDERSTAND_SYSTEM_PROMPT}]
    for msg in messages:
        payload.append({"role": msg.role, "content": msg.content})
    if selected_genres:
        chip_note = (
            f"Active genre filter chips selected by user: {', '.join(selected_genres)}. "
            "Include these in genres and search_text."
        )
        payload.append({"role": "system", "content": chip_note})
    return payload


def _parse_preferences_json(raw: str) -> ParsedPreferences:
    data = extract_json_object(raw)
    search_text = str(data.get("search_text") or "").strip()
    raw_genres = data.get("genres")
    genres: list[str] = []
    if isinstance(raw_genres, list):
        for item in raw_genres[:4]:
            label = str(item).strip()
            if label:
                genres.append(label)

    raw_similar = data.get("similar_to")
    similar_to = str(raw_similar).strip() if isinstance(raw_similar, str) and raw_similar.strip() else None

    raw_focus = data.get("focus_books")
    focus_books: list[str] = []
    if isinstance(raw_focus, list):
        for item in raw_focus[:5]:
            title = str(item).strip()
            if title:
                focus_books.append(title)

    raw_intent = str(data.get("intent") or "").strip().lower()
    raw_needs_clarification = bool(data.get("needs_clarification", False))

    intent: Literal["recommend", "book_qa", "clarify"]
    if raw_needs_clarification or raw_intent == "clarify":
        intent = "clarify"
    elif raw_intent == "book_qa":
        intent = "book_qa"
    else:
        intent = "recommend"

    needs_clarification = intent == "clarify"
    raw_q = data.get("clarifying_question")
    clarifying_question = (
        strip_markdown_formatting(str(raw_q))
        if isinstance(raw_q, str) and raw_q.strip()
        else None
    )

    if needs_clarification and not clarifying_question:
        clarifying_question = (
            "What genre or mood are you in the mood for, or is there a book you've loved recently?"
        )

    return ParsedPreferences(
        intent=intent,
        search_text=search_text,
        genres=genres,
        similar_to=similar_to,
        focus_books=focus_books,
        needs_clarification=needs_clarification,
        clarifying_question=clarifying_question if needs_clarification else None,
    )


async def understand_request(
    llm: LLMClient,
    messages: Sequence[ChatMessage],
    *,
    selected_genres: Sequence[str] = (),
) -> ParsedPreferences:
    """Call LLM #1 to extract preferences, with one JSON repair retry and safe fallback."""
    latest_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
    prompt_messages = _format_conversation(messages, selected_genres)

    raw_output: str | None = None
    try:
        raw_output = await llm.chat(prompt_messages, json_mode=True, temperature=0.1, max_tokens=500)
        prefs = _parse_preferences_json(raw_output)
    except (ValueError, TypeError) as parse_exc:
        logger.warning("Understand JSON parse failed (%s); attempting repair retry.", parse_exc)
        try:
            repair_messages = [
                *prompt_messages,
                {"role": "assistant", "content": raw_output or ""},
                {
                    "role": "user",
                    "content": (
                        "Your previous reply was not valid JSON matching the required schema. "
                        "Return ONLY the corrected JSON object."
                    ),
                },
            ]
            repaired = await llm.chat(
                repair_messages,
                json_mode=True,
                temperature=0.0,
                max_tokens=400,
            )
            prefs = _parse_preferences_json(repaired)
        except (ValueError, TypeError, LLMError) as retry_exc:
            logger.warning("Understand repair failed (%s); falling back to raw text.", retry_exc)
            prefs = ParsedPreferences(
                search_text=latest_user,
                genres=list(selected_genres),
                needs_clarification=False,
            )
    except LLMError:
        raise

    # Merge explicit UI genre chips (OF2) cleanly without duplicates.
    if selected_genres:
        merged: list[str] = []
        seen: set[str] = set()
        for g in [*selected_genres, *prefs.genres]:
            key = g.strip().lower()
            if key and key not in seen:
                seen.add(key)
                merged.append(g.strip())
        prefs.genres = merged
        # If the user clicked genre chips, don't block them with a clarifying question.
        if prefs.needs_clarification:
            prefs.intent = "recommend"
            prefs.needs_clarification = False
            prefs.clarifying_question = None
            if not prefs.search_text:
                prefs.search_text = f"{latest_user} {' '.join(selected_genres)}".strip()

    if not prefs.needs_clarification and not prefs.search_text:
        prefs.search_text = latest_user

    return prefs
