"""Input validation, rate limiting, and daily quota guardrails."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import Request

from app.schemas import ChatMessage


@dataclass(frozen=True)
class GuardResult:
    """Decision returned by the request guard."""

    allowed: bool
    status_code: int = 200
    error: str | None = None
    retry_after_s: int | None = None


class RateLimiter:
    """In-memory per-IP minute/day limiter plus global daily request cap."""

    def __init__(
        self,
        *,
        per_min: int = 10,
        per_day_ip: int = 60,
        global_daily_cap: int = 500,
    ) -> None:
        self.per_min = per_min
        self.per_day_ip = per_day_ip
        self.global_daily_cap = global_daily_cap
        self._lock = threading.Lock()
        self._day_key: str = _current_day_key()
        self._minute_buckets: dict[str, deque[float]] = {}
        self._ip_daily_counts: dict[str, int] = {}
        self._global_daily_count: int = 0

    def _roll_day_if_needed(self) -> None:
        today = _current_day_key()
        if today != self._day_key:
            self._day_key = today
            self._ip_daily_counts.clear()
            self._global_daily_count = 0

    def check_and_consume(self, client_ip: str, *, now: float | None = None) -> GuardResult:
        """Check limits and record one request for client_ip if allowed."""
        ts = time.monotonic() if now is None else now
        safe_ip = client_ip.strip() or "unknown"

        with self._lock:
            self._roll_day_if_needed()

            if self._global_daily_count >= self.global_daily_cap:
                return GuardResult(
                    allowed=False,
                    status_code=429,
                    error="Daily demo limit reached. Please try again tomorrow.",
                    retry_after_s=3600,
                )

            ip_today = self._ip_daily_counts.get(safe_ip, 0)
            if ip_today >= self.per_day_ip:
                return GuardResult(
                    allowed=False,
                    status_code=429,
                    error="You have reached today's personal limit. Please try again tomorrow.",
                    retry_after_s=3600,
                )

            bucket = self._minute_buckets.setdefault(safe_ip, deque())
            cutoff = ts - 60.0
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.per_min:
                retry_after = max(1, int(60.0 - (ts - bucket[0])) + 1)
                return GuardResult(
                    allowed=False,
                    status_code=429,
                    error=(
                        f"Too many requests. Please wait about {retry_after} seconds and try again."
                    ),
                    retry_after_s=retry_after,
                )

            bucket.append(ts)
            self._ip_daily_counts[safe_ip] = ip_today + 1
            self._global_daily_count += 1
            return GuardResult(allowed=True)


def _current_day_key() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def get_client_ip(request: Request, *, trust_proxy_headers: bool = True) -> str:
    """Resolve client IP, honoring X-Forwarded-For behind reverse proxies."""
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded.strip():
            first_hop = forwarded.split(",", 1)[0].strip()
            if first_hop:
                return first_hop[:64]
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


def validate_and_trim_messages(
    messages: list[ChatMessage],
    *,
    max_message_chars: int = 500,
    max_history_messages: int = 8,
) -> tuple[list[ChatMessage], GuardResult]:
    """Validate incoming chat turns and trim history to the configured window."""
    if not messages:
        return [], GuardResult(
            allowed=False,
            status_code=400,
            error="Please enter a book request.",
        )

    cleaned: list[ChatMessage] = []
    for msg in messages:
        content = msg.content.replace("\x00", "").strip()
        if not content:
            continue
        cleaned.append(ChatMessage(role=msg.role, content=content))

    if not cleaned:
        return [], GuardResult(
            allowed=False,
            status_code=400,
            error="Please enter a non-empty book request.",
        )

    if cleaned[-1].role != "user":
        return [], GuardResult(
            allowed=False,
            status_code=400,
            error="The latest message must come from the user.",
        )

    if len(cleaned[-1].content) > max_message_chars:
        return [], GuardResult(
            allowed=False,
            status_code=400,
            error=f"Please keep your message under {max_message_chars} characters.",
        )

    trimmed = cleaned[-max_history_messages:]
    return trimmed, GuardResult(allowed=True)
