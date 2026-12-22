"""Stage 4: parallel, cached Google Books enrichment with safe URL validation."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import httpx

from app.schemas import AvailabilityStatus, BookRecord, EnrichmentData

logger = logging.getLogger(__name__)

_GOOGLE_BOOKS_URL = "https://www.googleapis.com/books/v1/volumes"
_YEAR_RE = re.compile(r"\b(\d{4})\b")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _safe_https_url(raw_url: object) -> str | None:
    if not isinstance(raw_url, str):
        return None
    url = raw_url.strip()
    if url.startswith("http://books.google.") or url.startswith("http://play.google."):
        url = "https://" + url[len("http://") :]
    if url.startswith("https://"):
        return url
    return None


def _parse_year(raw_date: object) -> int | None:
    if not isinstance(raw_date, str):
        return None
    match = _YEAR_RE.search(raw_date)
    if not match:
        return None
    year = int(match.group(1))
    return year if 1000 <= year <= 2100 else None


def _strip_series_suffix(title: str) -> str:
    """Strip Goodreads-style series suffixes like '(Harry Potter, #1)' for API lookup."""
    return re.sub(r"\s*\([^)]*#\d+[^)]*\)\s*$", "", title).strip()


def _titles_roughly_match(requested: str, candidate: str) -> bool:
    req_tokens = set(_WORD_RE.findall(_strip_series_suffix(requested).lower()))
    cand_tokens = set(_WORD_RE.findall(candidate.lower()))
    if not req_tokens or not cand_tokens:
        return False
    overlap = len(req_tokens & cand_tokens)
    return overlap >= 1 and (overlap / min(len(req_tokens), len(cand_tokens))) >= 0.5


def _map_volume_to_enrichment(item: dict[str, Any]) -> EnrichmentData:
    volume_info = item.get("volumeInfo") or {}
    sale_info = item.get("saleInfo") or {}
    access_info = item.get("accessInfo") or {}

    saleability = str(sale_info.get("saleability") or "").upper()
    is_ebook = bool(sale_info.get("isEbook", False))
    viewability = str(access_info.get("viewability") or "").upper()

    availability: AvailabilityStatus = "unknown"
    if saleability == "FOR_SALE":
        availability = "ebook" if is_ebook else "buy"
    elif saleability == "FREE":
        availability = "ebook"
    elif viewability in {"PARTIAL", "ALL_PAGES"}:
        availability = "preview"

    link = (
        _safe_https_url(sale_info.get("buyLink"))
        or _safe_https_url(volume_info.get("infoLink"))
        or _safe_https_url(volume_info.get("previewLink"))
    )

    image_links = volume_info.get("imageLinks") or {}
    cover = _safe_https_url(image_links.get("thumbnail")) or _safe_https_url(
        image_links.get("smallThumbnail")
    )

    raw_lang = volume_info.get("language")
    language = str(raw_lang).strip().lower() if isinstance(raw_lang, str) and raw_lang.strip() else None

    raw_pages = volume_info.get("pageCount")
    page_count = int(raw_pages) if isinstance(raw_pages, int) and raw_pages > 0 else None

    return EnrichmentData(
        availability=availability,
        link=link,
        cover=cover,
        published_year=_parse_year(volume_info.get("publishedDate")),
        language=language,
        page_count=page_count,
    )


class GoogleBooksEnricher:
    """Async Google Books lookup client with bounded LRU cache and per-book timeouts."""

    def __init__(
        self,
        *,
        api_key: str = "",
        timeout_s: float = 3.0,
        max_cache_size: int = 2000,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.timeout_s = timeout_s
        self.max_cache_size = max_cache_size
        self._transport = transport
        self._cache: OrderedDict[tuple[str, str], EnrichmentData] = OrderedDict()

    def _cache_get(self, key: tuple[str, str]) -> EnrichmentData | None:
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
        return hit

    def get_cached(self, book: BookRecord) -> EnrichmentData | None:
        """Return cached Google Books metadata for a book without making a network call."""
        key = (book.title.strip().lower(), book.author.strip().lower())
        return self._cache_get(key)

    def _cache_set(self, key: tuple[str, str], value: EnrichmentData) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)

    async def enrich_many(self, books: Sequence[BookRecord]) -> dict[int, EnrichmentData]:
        """Enrich multiple books concurrently; individual failures yield unknown availability."""
        if not books:
            return {}

        results: dict[int, EnrichmentData] = {}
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

        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self._transport) as client:
            tasks = [self._lookup_one(client, book) for book in pending]
            fetched = await asyncio.gather(*tasks, return_exceptions=True)

        for book, outcome in zip(pending, fetched, strict=True):
            if isinstance(outcome, BaseException):
                logger.warning("Google Books lookup error for %r: %s", book.title, outcome)
                results[book.book_id] = EnrichmentData()
                continue
            key = (book.title.strip().lower(), book.author.strip().lower())
            self._cache_set(key, outcome)
            results[book.book_id] = outcome

        return results

    async def _lookup_one(self, client: httpx.AsyncClient, book: BookRecord) -> EnrichmentData:
        clean_title = _strip_series_suffix(book.title)
        primary_author = book.author.split(",")[0].strip()
        params: dict[str, str | int] = {
            "q": f'intitle:"{clean_title}" inauthor:"{primary_author}"',
            "maxResults": 3,
            "printType": "books",
        }
        if self.api_key:
            params["key"] = self.api_key

        try:
            response = await client.get(_GOOGLE_BOOKS_URL, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning("Google Books timeout/network failure for %r: %s", book.title, type(exc).__name__)
            return EnrichmentData()

        if response.status_code != 200:
            logger.warning("Google Books HTTP %d for %r", response.status_code, book.title)
            return EnrichmentData()

        try:
            payload = response.json()
        except ValueError:
            return EnrichmentData()

        items = payload.get("items")
        if not isinstance(items, list) or not items:
            return EnrichmentData()

        for item in items:
            if not isinstance(item, dict):
                continue
            vol = item.get("volumeInfo") or {}
            cand_title = str(vol.get("title") or "")
            if _titles_roughly_match(book.title, cand_title):
                return _map_volume_to_enrichment(item)

        return EnrichmentData()
