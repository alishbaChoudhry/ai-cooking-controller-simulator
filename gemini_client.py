"""Thin Gemini API wrapper plus strict JSON handling (PRD section 8.3).

* ``GeminiClient`` talks to the Gemini API through the ``google-genai`` SDK.
* ``generate_json`` implements the invalid-JSON policy: strict parsing, ONE corrective
  retry, then rejection. Output that still fails is never executed.
* Anything that can raise is converted to ``AIServiceError`` so callers can fall back
  safely.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Protocol

from . import constants as C
from .errors import AIServiceError, InvalidAIResponse


class LLMClient(Protocol):
    """Minimal interface used by Planner / Critic / Recovery (easy to fake in tests)."""

    available: bool

    def generate_text(self, system_prompt: str, user_prompt: str) -> str: ...


class GeminiClient:
    """Gemini API client. The API key is supplied via environment / Streamlit secrets."""

    def __init__(
        self,
        api_key: str | None,
        model: str = C.DEFAULT_GEMINI_MODEL,
        timeout_s: float = C.GEMINI_TIMEOUT_S,
        temperature: float = 0.2,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self._client: Any = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise AIServiceError("The 'google-genai' package is not installed.") from exc
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)),
            )
        return self._client

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        if not self.available:
            raise AIServiceError("Gemini API key is not configured.")
        try:
            from google.genai import types

            response = self._get_client().models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=self.temperature,
                ),
            )
            text = response.text
        except AIServiceError:
            raise
        except Exception as exc:  # network, quota, auth, SDK errors ...
            raise AIServiceError(f"Gemini API call failed: {type(exc).__name__}: {exc}") from exc
        if not text or not text.strip():
            raise AIServiceError("Gemini returned an empty response.")
        return text


class SimulatedOutageClient:
    """Used by the 'Simulate Gemini outage' test toggle (acceptance test AT-12)."""

    available = True

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        raise AIServiceError("Simulated Gemini/API outage.")


# --------------------------------------------------------------------------- #
# Strict JSON parsing
# --------------------------------------------------------------------------- #
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name!r} is not allowed")


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse ``text`` as a single strict JSON object (code fences tolerated)."""
    cleaned = text.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    try:
        obj = json.loads(cleaned, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON value must be an object")
    return obj


def _correction_prompt(original: str, previous: str, problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems[:10])
    return (
        f"{original}\n\n"
        "CORRECTION REQUEST: your previous reply was rejected for these reasons:\n"
        f"{listed}\n\n"
        f"Previous reply (truncated):\n{previous[:3000]}\n\n"
        "Reply again with ONLY one corrected JSON object that satisfies every rule."
    )


def generate_json(
    llm: LLMClient,
    system_prompt: str,
    user_prompt: str,
    validate: Callable[[dict[str, Any]], list[str]] | None = None,
) -> dict[str, Any]:
    """Call Gemini and return a parsed, validated JSON object.

    Policy: strict parse -> optional validation -> one corrective retry -> reject.
    Transport errors raise ``AIServiceError`` immediately (callers decide on fallback).
    """
    if not getattr(llm, "available", False):
        raise AIServiceError("Gemini API key is not configured.")
    previous = ""
    problems: list[str] = []
    for attempt in (1, 2):
        prompt = user_prompt if attempt == 1 else _correction_prompt(user_prompt, previous, problems)
        text = llm.generate_text(system_prompt, prompt)
        try:
            obj = parse_json_object(text)
            problems = validate(obj) if validate else []
        except ValueError as exc:
            obj = None
            problems = [f"Response was not valid JSON: {exc}"]
        if not problems and obj is not None:
            return obj
        previous = text
    raise InvalidAIResponse("Gemini output was invalid twice: " + "; ".join(problems[:5]))
