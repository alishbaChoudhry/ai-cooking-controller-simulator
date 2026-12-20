"""Recovery Agent: proposes exactly ONE structured action for the active fault.

The agent has no authority. The Controller consumes the single allowed attempt,
validates the proposal against the active fault and current state, applies it only if
valid, and rechecks the sensors. If Gemini fails, no action is improvised (PRD 8.3).
"""
from __future__ import annotations

import json
from typing import Any

from .errors import AIServiceError
from .gemini_client import LLMClient, generate_json
from .schemas import RECOVERY_SCHEMA_PROMPT, RecoveryProposal, validate_recovery_payload
from .validation import validate_recovery_proposal

RECOVERY_SYSTEM_PROMPT = f"""\
You are the Recovery Agent of a SOFTWARE-ONLY cooking simulator. The cooker has hit a fault and \
Python has ALREADY switched the burner off and paused. Suggest exactly ONE corrective command. \
Python will reject anything that does not suit the fault and current state, and will recheck the \
sensors afterwards. Do not propose resuming or restarting the plan.

{RECOVERY_SCHEMA_PROMPT}"""


class RecoveryAgent:
    def __init__(self, llm: LLMClient | None) -> None:
        self.llm = llm

    def propose(self, context: dict[str, Any]) -> RecoveryProposal:
        """Return a structurally and semantically valid proposal or raise ``AIServiceError``."""
        if self.llm is None or not getattr(self.llm, "available", False):
            raise AIServiceError("Gemini API key is not configured.")

        fault_type = context["fault_type"]
        state = context["state"]
        plan_ids = context.get("plan_command_ids", [])
        holder: dict[str, RecoveryProposal] = {}

        def check(payload: dict[str, Any]) -> list[str]:
            proposal, errors = validate_recovery_payload(payload)
            if proposal is not None:
                errors = validate_recovery_proposal(proposal, fault_type, state, plan_ids)
                if not errors:
                    holder["p"] = proposal
            return errors

        prompt = "Active fault and cooker state:\n" + json.dumps(context, ensure_ascii=False, indent=2)
        generate_json(self.llm, RECOVERY_SYSTEM_PROMPT, prompt, check)
        return holder["p"]
