"""Provider-agnostic async client for OpenAI-compatible open-weights LLM APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)
_MD_BOLD_RE = re.compile(r"\*\*([^*\n]+)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\w)\*([^*\n]+)\*(?!\w)")
_MD_UNDERSCORE_RE = re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)")
_MD_CODE_RE = re.compile(r"`([^`\n]+)`")


class LLMError(RuntimeError):
    """Raised when all configured LLM providers fail or return invalid responses."""


def strip_markdown_formatting(text: str) -> str:
    """Strip inline markdown markers (*, **, _, `) for clean plain-text UI rendering."""
    cleaned = _MD_BOLD_RE.sub(r"\1", text)
    cleaned = _MD_ITALIC_RE.sub(r"\1", cleaned)
    cleaned = _MD_UNDERSCORE_RE.sub(r"\1", cleaned)
    cleaned = _MD_CODE_RE.sub(r"\1", cleaned)
    return cleaned.strip()


@dataclass(frozen=True)
class ProviderEndpoint:
    """Single OpenAI-compatible chat-completions endpoint."""

    base_url: str
    api_key: str
    model: str
    name: str = "primary"

    @property
    def chat_url(self) -> str:
        """Full chat-completions URL."""
        return f"{self.base_url.rstrip('/')}/chat/completions"


def strip_reasoning_and_fences(raw_text: str) -> str:
    """Remove optional <think> blocks and surrounding markdown code fences."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    return cleaned


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, tolerating fences or brief wrappers."""
    cleaned = strip_reasoning_and_fences(raw_text)
    if not cleaned:
        raise ValueError("Model returned empty text")

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in model output")

    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON root must be an object")
    return parsed


class LLMClient:
    """Async chat client supporting retry and configurable fallback provider/model."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        fallback_base_url: str = "",
        fallback_api_key: str = "",
        fallback_model: str = "",
        timeout_s: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self._transport = transport
        self.endpoints: list[ProviderEndpoint] = []

        if base_url.strip() and api_key.strip() and model.strip():
            self.endpoints.append(
                ProviderEndpoint(
                    base_url=base_url.strip(),
                    api_key=api_key.strip(),
                    model=model.strip(),
                    name="primary",
                )
            )

        fb_url = fallback_base_url.strip() or (base_url.strip() if fallback_model.strip() else "")
        fb_key = fallback_api_key.strip() or (api_key.strip() if fallback_model.strip() else "")
        fb_model = fallback_model.strip()
        if fb_url and fb_key and fb_model:
            candidate = ProviderEndpoint(
                base_url=fb_url,
                api_key=fb_key,
                model=fb_model,
                name="fallback",
            )
            if not self.endpoints or (
                candidate.chat_url != self.endpoints[0].chat_url
                or candidate.model != self.endpoints[0].model
            ):
                self.endpoints.append(candidate)

    @property
    def configured(self) -> bool:
        """True if at least one provider endpoint is configured."""
        return len(self.endpoints) > 0

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = True,
        temperature: float = 0.2,
        max_tokens: int = 600,
    ) -> str:
        """Send a chat completion request with one transient retry and fallback."""
        if not self.endpoints:
            raise LLMError("No LLM provider is configured.")

        last_error: str = "LLM request failed"
        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self._transport) as client:
            for endpoint in self.endpoints:
                for attempt in range(2):
                    try:
                        return await self._post_once(
                            client,
                            endpoint,
                            messages,
                            json_mode=json_mode,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    except _RetryableProviderError as exc:
                        last_error = str(exc)
                        logger.warning(
                            "LLM %s attempt %d retryable failure: %s",
                            endpoint.name,
                            attempt + 1,
                            last_error,
                        )
                        if attempt == 0:
                            await asyncio.sleep(0.35)
                    except LLMError as exc:
                        last_error = str(exc)
                        logger.warning("LLM %s non-retryable failure: %s", endpoint.name, last_error)
                        break

        raise LLMError(last_error)

    async def _post_once(
        self,
        client: httpx.AsyncClient,
        endpoint: ProviderEndpoint,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {endpoint.api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = await client.post(endpoint.chat_url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _RetryableProviderError(f"{endpoint.name} network error: {type(exc).__name__}") from exc

        if response.status_code == 429 or response.status_code >= 500:
            raise _RetryableProviderError(f"{endpoint.name} returned HTTP {response.status_code}")

        if response.status_code >= 400:
            raise LLMError(f"{endpoint.name} returned HTTP {response.status_code}")

        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{endpoint.name} returned malformed completion payload") from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMError(f"{endpoint.name} returned empty message content")
        return content


class _RetryableProviderError(RuntimeError):
    """Internal signal for 429, 5xx, timeout, or transport errors."""
