"""Critic Agent: Gemini review + mandatory Python validation (PRD 5, FR-05).

Execution gate: Gemini approval AND Python validation AND user approval.
Python validation is decisive: Gemini can never override a Python rejection, and a
Gemini failure never produces an approval.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from . import constants as C
from .errors import AIServiceError, InvalidAIResponse
from .gemini_client import LLMClient, generate_json
from .schemas import (
    CRITIC_SCHEMA_PROMPT,
    UserProfile,
    ValidationResult,
    plan_fingerprint,
    validate_critic_payload,
)
from .validation import validate_plan


@dataclass
class CriticReport:
    plan_hash: str
    python_result: ValidationResult
    gemini_approved: bool | None = None       # None = no verdict (skipped or failed)
    gemini_issues: list[str] = field(default_factory=list)
    gemini_summary: str = ""
    gemini_error: str | None = None
    bypassed: bool = False                    # OFFLINE_DEMO_MODE only; see README

    @property
    def approved(self) -> bool:
        """True only if Python validation passed AND the Critic approved (or demo bypass)."""
        return self.python_result.ok and (self.gemini_approved is True or self.bypassed)


CRITIC_SYSTEM_PROMPT = f"""\
You are the Critic Agent of a SOFTWARE-ONLY cooking simulator. Review the proposed plan for:
- sensible cooking order (e.g. water before heat, ingredients added at suitable times)
- unsafe or unrealistic temperatures, stirring speeds or waiting times
- conflicts with the user's allergies (any conflict => reject)
- ingredients the user does not have (minor => mention in issues; basic staples are fine)
- water staying above {C.LOW_WATER_ML} ml while heating
Hard limits enforced by Python regardless of your verdict: {C.MIN_TEMP_C}-{C.MAX_TEMP_C} °C, \
{C.MIN_STIR_RPM}-{C.MAX_STIR_RPM} RPM, six whitelisted commands only. Your approval can never override \
Python validation. Be strict: set "approved" to false if the plan is unsafe or clearly wrong.

{CRITIC_SCHEMA_PROMPT}"""


class Critic:
    def __init__(self, llm: LLMClient | None = None, allow_offline_bypass: bool = False) -> None:
        self.llm = llm
        self.allow_offline_bypass = allow_offline_bypass

    def review(self, plan: Any, profile: UserProfile) -> CriticReport:
        python_result = validate_plan(plan, profile.allergies, profile.ingredients, profile.servings)
        report = CriticReport(plan_fingerprint(plan), python_result)

        if not python_result.ok:
            report.gemini_summary = "Gemini review skipped: Python validation failed, which already blocks execution."
            return report

        if self.llm is None or not getattr(self.llm, "available", False):
            if self.allow_offline_bypass:
                report.bypassed = True
                report.gemini_summary = "OFFLINE DEMO MODE: Gemini Critic bypassed (Python validation still enforced)."
            else:
                report.gemini_error = "Gemini is not configured, so the Critic cannot approve this plan."
            return report

        prompt = (
            "User request:\n"
            + json.dumps(
                {
                    "dish": profile.dish,
                    "available_ingredients": profile.ingredients,
                    "preferences": profile.preferences,
                    "servings": profile.servings,
                    "allergies": profile.allergies,
                },
                ensure_ascii=False,
            )
            + "\n\nPlan to review:\n"
            + json.dumps(plan, ensure_ascii=False)
        )
        verdict: dict[str, Any] | None = None
        last_error = ""
        for _ in range(2):  # one retry for API/network failures (PRD 8.3)
            try:
                verdict = generate_json(self.llm, CRITIC_SYSTEM_PROMPT, prompt, validate_critic_payload)
                break
            except InvalidAIResponse as exc:      # already had its corrective retry
                last_error = str(exc)
                break
            except AIServiceError as exc:
                last_error = str(exc)
        if verdict is None:
            report.gemini_error = f"Critic unavailable - plan NOT approved. {last_error}"
            return report

        report.gemini_approved = bool(verdict["approved"])
        report.gemini_issues = [str(i) for i in verdict["issues"]]
        report.gemini_summary = verdict["summary"]
        return report
