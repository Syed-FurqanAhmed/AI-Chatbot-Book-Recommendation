"""Optional input safety check (OF4) using Groq's open-weights Prompt Guard model."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

_FLOAT_RE = re.compile(r"(?:^|\s)(0(?:\.\d+)?|1(?:\.0+)?)(?:\s|$)")


@dataclass(frozen=True)
class ModerationResult:
    """Result returned by the prompt-injection / safety guard."""

    allowed: bool
    score: float | None = None
    reason: str | None = None


def parse_guard_score(raw_text: str) -> float | None:
    """Parse a probability score in [0.0, 1.0] from Prompt Guard output."""
    text = raw_text.strip()
    try:
        val = float(text)
    except ValueError:
        match = _FLOAT_RE.search(text)
        if not match:
            return None
        val = float(match.group(1))
    return val if 0.0 <= val <= 1.0 else None


class PromptGuardChecker:
    """Lightweight async check calling an OpenAI-compatible prompt-guard model.

    Designed as defense-in-depth (OF4): fails open with a warning if the
    upstream moderation endpoint is unreachable so temporary outages do not
    break book discovery (delimiters, JSON validation, and book_id grounding
    remain enforced downstream).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        base_url: str = "https://api.groq.com/openai/v1",
        api_key: str = "",
        model: str = "meta-llama/llama-prompt-guard-2-86m",
        threshold: float = 0.80,
        timeout_s: float = 4.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.enabled = enabled
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.threshold = threshold
        self.timeout_s = timeout_s
        self._transport = transport

    @property
    def active(self) -> bool:
        """True if moderation is enabled and has credentials configured."""
        return self.enabled and bool(self.base_url and self.api_key and self.model)

    async def check(self, text: str) -> ModerationResult:
        """Evaluate user text for prompt-injection/jailbreak risk."""
        if not self.active:
            return ModerationResult(allowed=True)

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": text}],
            "temperature": 0.0,
            "max_tokens": 32,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        try:
            async with httpx.AsyncClient(timeout=self.timeout_s, transport=self._transport) as client:
                response = await client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning("Prompt guard network error (%s); failing open.", type(exc).__name__)
            return ModerationResult(allowed=True)

        if response.status_code != 200:
            logger.warning("Prompt guard HTTP %d; failing open.", response.status_code)
            return ModerationResult(allowed=True)

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            logger.warning("Prompt guard returned malformed payload; failing open.")
            return ModerationResult(allowed=True)

        score = parse_guard_score(str(content))
        if score is None:
            logger.warning("Prompt guard score could not be parsed; failing open.")
            return ModerationResult(allowed=True)

        if score >= self.threshold:
            logger.info("Prompt guard blocked request (score=%.4f >= %.2f)", score, self.threshold)
            return ModerationResult(
                allowed=False,
                score=score,
                reason=(
                    "I can only help with book recommendations. "
                    "Tell me a genre, mood, or book you enjoyed and I'll find matches!"
                ),
            )

        return ModerationResult(allowed=True, score=score)
