from __future__ import annotations

import json
import re
from typing import Any, Callable, Protocol

from groq import Groq

from .errors import AIServiceError, InvalidAIResponse


class LLMClient(Protocol):
    available: bool

    def generate_text(self, system_prompt: str, user_prompt: str) -> str: ...


class GroqClient:
    def __init__(
        self,
        api_key: str | None,
        model: str,
        timeout_s: float = 30.0,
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
            self._client = Groq(
                api_key=self.api_key,
                timeout=self.timeout_s
            )
        return self._client

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        if not self.available:
            raise AIServiceError("Groq API key is not configured.")

        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=self.temperature,
            )

            text = response.choices[0].message.content

        except Exception as exc:
            raise AIServiceError(
                f"Groq API call failed: {type(exc).__name__}: {exc}"
            ) from exc

        if not text or not text.strip():
            raise AIServiceError("Groq returned an empty response.")

        return text


class SimulatedOutageClient:
    available = True

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        raise AIServiceError("Simulated Groq/API outage.")


_FENCE_RE = re.compile(
    r"^```(?:json)?\s*(.*?)\s*```$",
    re.DOTALL | re.IGNORECASE
)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name!r} is not allowed")


def parse_json_object(text: str) -> dict[str, Any]:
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


def _correction_prompt(
    original: str,
    previous: str,
    problems: list[str]
) -> str:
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

    if not getattr(llm, "available", False):
        raise AIServiceError("Groq API key is not configured.")

    previous = ""
    problems: list[str] = []

    for attempt in (1, 2):
        prompt = (
            user_prompt
            if attempt == 1
            else _correction_prompt(user_prompt, previous, problems)
        )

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

    raise InvalidAIResponse(
        "Groq output was invalid twice: " + "; ".join(problems[:5])
    )
