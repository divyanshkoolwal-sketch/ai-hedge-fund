"""Claude API wrapper with retry logic and JSON parsing."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import anthropic

from config import Settings

logger = logging.getLogger(__name__)


class LLMClient:
    """Thin wrapper around the Anthropic Claude API."""

    def __init__(self, settings: Settings) -> None:
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.claude_model
        self._max_retries = 3

    def query(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> str:
        """Send a prompt to Claude and return the text response.

        Retries on transient errors with exponential back-off.
        """
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._client.messages.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                return response.content[0].text
            except anthropic.RateLimitError:
                wait = 2**attempt
                logger.warning("Rate limited, retrying in %ds (attempt %d/%d)", wait, attempt, self._max_retries)
                time.sleep(wait)
            except anthropic.APIStatusError as exc:
                if exc.status_code >= 500 and attempt < self._max_retries:
                    wait = 2**attempt
                    logger.warning("Server error %d, retrying in %ds", exc.status_code, wait)
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError("LLM query failed after all retries")

    def query_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Query Claude and parse the response as JSON.

        The system prompt should instruct Claude to respond with valid JSON only.
        """
        raw = self.query(system_prompt, user_prompt, max_tokens, temperature)
        return self._parse_json(raw)

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Extract JSON from Claude's response, handling markdown fences."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first line (```json or ```) and last line (```)
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Try to find JSON object in the text
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(cleaned[start:end])
            raise ValueError(f"Could not parse JSON from LLM response: {text[:200]}")
