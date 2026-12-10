"""Gemini models, through the Gemini API ``generateContent`` endpoint."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Literal

import httpx

from tagsort.fallback._http import HttpProvider
from tagsort.fallback.base import BoxFormat, Usage, VisionRequest

__all__ = ["GeminiProvider", "ThinkingLevel"]

ThinkingLevel = Literal["minimal", "low", "medium", "high"]
"""How much a Gemini model reasons before it answers (``thinkingConfig.thinkingLevel``)."""

_THINKING_LEVELS = ("minimal", "low", "medium", "high")

_REFUSED = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY"}
)


class GeminiProvider(HttpProvider):
    """Reads tags with a Gemini model through ``models/{model}:generateContent``.

    Example:
        >>> provider = GeminiProvider(api_key="...")  # doctest: +SKIP
    """

    name = "gemini"
    # Gemini is trained to report boxes as [y_min, x_min, y_max, x_max] on a 0-1000 scale.
    box_format: BoxFormat = "normalized_yxyx"
    # Measured on lot-02 (eval/reports): as accurate as larger models, fastest and among
    # the cheapest. See docs/providers.md.
    default_model = "gemini-3.5-flash-lite"
    default_max_side = 2048
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        max_side: int | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        thinking_level: ThinkingLevel | None = None,
    ) -> None:
        """Create the provider.

        Args:
            api_key: The caller's Gemini API key; only sent to Gemini, never logged.
            model: Model to request; defaults to :attr:`default_model`.
            max_side: Longest image edge to send, in pixels.
            timeout: Seconds to wait for each HTTP request.
            max_retries: Retries after rate limits, server errors and network errors.
            client: HTTP client to use, for example with a proxy. Created if omitted.
            sleep: Function used to wait between retries.
            thinking_level: How much the model reasons before it answers. Less reasoning
                costs less (output tokens); by default, the model's own level. For label
                transcription with text recognition hints, ``"minimal"`` measured as
                accurate as the default at about a third of the cost (``docs/label.md``).

        Raises:
            ValueError: If ``thinking_level`` is not minimal, low, medium or high.
        """
        if thinking_level is not None and thinking_level not in _THINKING_LEVELS:
            raise ValueError(f"thinking_level must be one of {', '.join(_THINKING_LEVELS)}")
        super().__init__(
            api_key=api_key,
            model=model,
            max_side=max_side,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
            sleep=sleep,
        )
        self._thinking_level = thinking_level

    @property
    def thinking_level(self) -> ThinkingLevel | None:
        """The reasoning level asked, or None for the model's own."""
        return self._thinking_level

    def _build(
        self, request: VisionRequest, image_base64: str
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        # The key goes in a header, never in the URL, so it cannot leak into logs.
        headers = {"x-goog-api-key": self._api_key}
        body: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "image/jpeg", "data": image_base64}},
                        {"text": request.instructions},
                    ],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": request.schema,
            },
        }
        if self._thinking_level is not None:
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self._thinking_level}
        return f"{self.base_url}/models/{self._model}:generateContent", headers, body

    def _extract(self, data: Mapping[str, Any]) -> tuple[str, str, Usage]:
        feedback = data.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise self._error(f"the image was blocked ({feedback['blockReason']})", "refused")
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise self._error("the answer has no candidate", "invalid_response")
        candidate = candidates[0] if isinstance(candidates[0], dict) else {}
        finish = candidate.get("finishReason")
        if finish in _REFUSED:
            raise self._error(f"the answer was blocked ({finish})", "refused")
        if finish == "MAX_TOKENS":
            raise self._error("the answer was cut off at the token limit", "truncated")
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        texts = (
            [
                part["text"]
                for part in parts
                if isinstance(part, dict)
                and isinstance(part.get("text"), str)
                and not part.get("thought")
            ]
            if isinstance(parts, list)
            else []
        )
        if not texts:
            raise self._error("the answer has no text", "invalid_response")
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        assert isinstance(usage, dict)
        output_tokens = int(usage.get("candidatesTokenCount") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )
        return (
            "".join(texts),
            str(data.get("modelVersion") or self._model),
            Usage(
                input_tokens=int(usage.get("promptTokenCount") or 0), output_tokens=output_tokens
            ),
        )
