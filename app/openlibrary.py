"""Optional Open Library free-borrow / public-domain lookup (OF1)."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import httpx

from app.enrich import _strip_series_suffix, _titles_roughly_match
from app.schemas import BookRecord, OpenLibraryInfo

logger = logging.getLogger(__name__)

_OPEN_LIBRARY_SEARCH_URL = "https://openlibrary.org/search.json"
_WORK_KEY_RE = re.compile(r"^/works/OL[0-9A-Za-z]+$")
_USER_AGENT = "FolioBookChatbot/1.0 (academic-demo)"


def _map_doc_to_info(doc: dict[str, Any]) -> OpenLibraryInfo:
    raw_key = doc.get("key")
    if not isinstance(raw_key, str) or not _WORK_KEY_RE.match(raw_key.strip()):
        return OpenLibraryInfo()

    access = str(doc.get("ebook_access") or "").strip().lower()
    if access not in {"public", "borrowable"}:
        return OpenLibraryInfo()

    borrow_status = "public" if access == "public" else "borrowable"
    return OpenLibraryInfo(
        borrow_status=borrow_status,
        borrow_url=f"https://openlibrary.org{raw_key.strip()}",
    )


class OpenLibraryEnricher:
    """Async Open Library lookup checking free borrowable or public-domain copies."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        timeout_s: float = 3.0,
        max_cache_size: int = 2000,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.enabled = enabled
        self.timeout_s = timeout_s
        self.max_cache_size = max_cache_size
        self._transport = transport
        self._cache: OrderedDict[tuple[str, str], OpenLibraryInfo] = OrderedDict()

    def _cache_get(self, key: tuple[str, str]) -> OpenLibraryInfo | None:
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
        return hit

    def get_cached(self, book: BookRecord) -> OpenLibraryInfo | None:
        """Return cached Open Library metadata for a book without making a network call."""
        key = (book.title.strip().lower(), book.author.strip().lower())
        return self._cache_get(key)

    def _cache_set(self, key: tuple[str, str], value: OpenLibraryInfo) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)

    async def lookup_many(self, books: Sequence[BookRecord]) -> dict[int, OpenLibraryInfo]:
        """Look up free-borrow status in parallel; errors fall back to none."""
        if not self.enabled or not books:
            return {}

        results: dict[int, OpenLibraryInfo] = {}
        pending: list[BookRecord] = []
        for book in books:
            key = (book.title.strip().lower(), book.author.strip().lower())
            cached = self._cache_get(key)
            if cached is not None:
                results[book.book_id] = cached
            else:
                pending.append(book)

        if not pending:
            return results

        headers = {"User-Agent": _USER_AGENT}
        async with httpx.AsyncClient(
            timeout=self.timeout_s,
            headers=headers,
            transport=self._transport,
        ) as client:
            tasks = [self._lookup_one(client, book) for book in pending]
            fetched = await asyncio.gather(*tasks, return_exceptions=True)

        for book, outcome in zip(pending, fetched, strict=True):
            if isinstance(outcome, BaseException):
                logger.warning("Open Library lookup error for %r: %s", book.title, outcome)
                results[book.book_id] = OpenLibraryInfo()
                continue
            key = (book.title.strip().lower(), book.author.strip().lower())
            self._cache_set(key, outcome)
            results[book.book_id] = outcome

        return results

    async def _lookup_one(self, client: httpx.AsyncClient, book: BookRecord) -> OpenLibraryInfo:
        clean_title = _strip_series_suffix(book.title)
        primary_author = book.author.split(",")[0].strip()
        params: dict[str, str | int] = {
            "title": clean_title,
            "author": primary_author,
            "fields": "key,title,ebook_access",
            "limit": 3,
        }

        try:
            response = await client.get(_OPEN_LIBRARY_SEARCH_URL, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning("Open Library timeout/network failure for %r: %s", book.title, type(exc).__name__)
            return OpenLibraryInfo()

        if response.status_code != 200:
            logger.warning("Open Library HTTP %d for %r", response.status_code, book.title)
            return OpenLibraryInfo()

        try:
            payload = response.json()
        except ValueError:
            return OpenLibraryInfo()

        docs = payload.get("docs")
        if not isinstance(docs, list) or not docs:
            return OpenLibraryInfo()

        # Prefer public domain over borrowable if multiple matching works exist
        best: OpenLibraryInfo | None = None
        for doc in docs:
            if not isinstance(doc, dict):
                continue
            cand_title = str(doc.get("title") or "")
            if not _titles_roughly_match(book.title, cand_title):
                continue
            info = _map_doc_to_info(doc)
            if info.borrow_status == "public":
                return info
            if info.borrow_status == "borrowable" and best is None:
                best = info

        return best or OpenLibraryInfo()
