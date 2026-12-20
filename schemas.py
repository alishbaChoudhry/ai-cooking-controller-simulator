"""Shared data schema and strict structural validation.

Every plan, command and AI payload is treated as UNTRUSTED until it passes the
checks in this module (plus the semantic checks in ``validation.py``).

Plan format (PRD section 7)::

    {
      "recipe_name": str, "description": str, "servings": 1..6,
      "ingredients": [{"name", "quantity", "unit"}],
      "allergy_declarations": [str],           # allergens the recipe CONTAINS
      "substitutions": [{"original", "replacement"}],
      "steps": [{"step", "title", "instruction", "command_ids"}],
      "commands": [{"id", "command", "params"}]
    }

Unknown, missing or malformed keys are rejected, never "repaired".
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from . import constants as C

# --------------------------------------------------------------------------- #
# Key sets
# --------------------------------------------------------------------------- #
PLAN_KEYS = (
    "recipe_name", "description", "servings", "ingredients",
    "allergy_declarations", "substitutions", "steps", "commands",
)
INGREDIENT_KEYS = ("name", "quantity", "unit")
SUBSTITUTION_KEYS = ("original", "replacement")
STEP_KEYS = ("step", "title", "instruction", "command_ids")
COMMAND_KEYS = ("id", "command", "params")
RECOVERY_KEYS = ("fault_type", "explanation", "command")
CRITIC_KEYS = ("approved", "issues", "summary")

COMMAND_PARAM_KEYS: dict[str, tuple[str, ...]] = {
    C.CMD_SET_TEMPERATURE: ("temperature_c",),
    C.CMD_STIR: ("rpm",),
    C.CMD_ADD_INGREDIENT: ("ingredient", "quantity", "unit"),
    C.CMD_ADD_WATER: ("amount_ml",),
    C.CMD_WAIT: ("seconds",),
    C.CMD_BURNER_OFF: ("reason",),
}

_ID_RE = re.compile(C.COMMAND_ID_PATTERN)

# --------------------------------------------------------------------------- #
# Prompt-ready schema descriptions (kept next to the validators they mirror)
# --------------------------------------------------------------------------- #
PLAN_SCHEMA_PROMPT = f"""\
Return ONE JSON object with EXACTLY these keys and no others:
{{
  "recipe_name": "string (1-80 chars)",
  "description": "string (1-400 chars)",
  "servings": integer {C.MIN_SERVINGS}-{C.MAX_SERVINGS},
  "ingredients": [{{"name": "string", "quantity": number > 0, "unit": one of {list(C.SUPPORTED_UNITS)}}}],
  "allergy_declarations": ["allergen categories this recipe CONTAINS, e.g. \\"dairy\\", \\"egg\\"; [] if none"],
  "substitutions": [{{"original": "string", "replacement": "string"}}],
  "steps": [{{"step": 1, "title": "string", "instruction": "string", "command_ids": ["c1", "c2"]}}],
  "commands": [{{"id": "c1", "command": "<one of the six commands>", "params": {{...}}}}]
}}

The ONLY allowed commands and their EXACT params:
  set_temperature : {{"temperature_c": number {C.MIN_TEMP_C}-{C.MAX_TEMP_C}}}
  stir            : {{"rpm": whole number {C.MIN_STIR_RPM}-{C.MAX_STIR_RPM}}}
  add_ingredient  : {{"ingredient": "string", "quantity": number > 0, "unit": one of {list(C.SUPPORTED_UNITS)}}}
  add_water       : {{"amount_ml": number > 0, at most {C.WATER_CAPACITY_ML}}}
  wait            : {{"seconds": whole number 1-{C.MAX_WAIT_SECONDS}}}
  burner_off      : {{"reason": "non-empty string (<= {C.MAX_REASON_LEN} chars)"}}
Command ids are unique ("c1", "c2", ...). Every command id belongs to exactly one step.
"""

RECOVERY_SCHEMA_PROMPT = f"""\
Return ONE JSON object with EXACTLY these keys and no others:
{{
  "fault_type": "<the active fault type, copied exactly>",
  "explanation": "string (1-300 chars) explaining why this action helps",
  "command": {{"id": "r1", "command": "<one allowed command>", "params": {{...}}}}
}}
Propose exactly ONE command. Use the same command/params format as plans.
"""

CRITIC_SCHEMA_PROMPT = """\
Return ONE JSON object with EXACTLY these keys and no others:
{
  "approved": true or false,
  "issues": ["short strings describing problems; [] if none"],
  "summary": "one or two sentences"
}
"""


# --------------------------------------------------------------------------- #
# Small data classes
# --------------------------------------------------------------------------- #
@dataclass
class ValidationResult:
    """Outcome of Python validation. Any entry in ``errors`` blocks execution."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    allergy_conflicts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class UserProfile:
    """Form input (FR-01)."""

    dish: str
    ingredients: list[str]
    preferences: str = ""
    servings: int = 2
    allergies: list[str] = field(default_factory=list)


@dataclass
class RecoveryProposal:
    """A single structured action suggested by the Recovery Agent."""

    fault_type: str
    explanation: str
    command: dict[str, Any]


# --------------------------------------------------------------------------- #
# Primitive type checks
# --------------------------------------------------------------------------- #
def is_number(value: Any) -> bool:
    """True for finite int/float (bool, NaN and inf excluded)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_whole(value: Any) -> bool:
    return is_number(value) and float(value).is_integer()


def is_text(value: Any, max_len: int) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= max_len


def _check_keys(obj: Any, expected: tuple[str, ...], label: str, errors: list[str]) -> bool:
    if not isinstance(obj, dict):
        errors.append(f"{label} must be a JSON object.")
        return False
    missing = [k for k in expected if k not in obj]
    extra = [k for k in obj if k not in expected]
    if missing:
        errors.append(f"{label} is missing field(s): {', '.join(missing)}.")
    if extra:
        errors.append(f"{label} has unexpected field(s): {', '.join(map(str, extra))}.")
    return not missing and not extra


# --------------------------------------------------------------------------- #
# Command validation (the whitelist)
# --------------------------------------------------------------------------- #
def validate_command(cmd: Any) -> list[str]:
    """Strictly validate ONE command object. Returns a list of error strings."""
    errors: list[str] = []
    if not isinstance(cmd, dict):
        return ["Command must be a JSON object."]

    cid = cmd.get("id")
    label = f"Command '{cid}'" if isinstance(cid, str) else "Command"
    keys_ok = _check_keys(cmd, COMMAND_KEYS, label, errors)

    if "id" in cmd and not (isinstance(cid, str) and _ID_RE.match(cid)):
        errors.append(f"{label}: id must match {C.COMMAND_ID_PATTERN} (e.g. 'c1').")

    name = cmd.get("command")
    if not isinstance(name, str) or name not in C.ALLOWED_COMMANDS:
        errors.append(
            f"{label}: unsupported command {name!r}. Allowed: {', '.join(C.ALLOWED_COMMANDS)}."
        )
        return errors
    if not keys_ok and "params" not in cmd:
        return errors

    params = cmd.get("params")
    expected = COMMAND_PARAM_KEYS[name]
    if not _check_keys(params, expected, f"{label} ({name}) params", errors):
        return errors

    if name == C.CMD_SET_TEMPERATURE:
        t = params["temperature_c"]
        if not is_number(t) or not C.MIN_TEMP_C <= t <= C.MAX_TEMP_C:
            errors.append(
                f"{label}: temperature_c must be a number from {C.MIN_TEMP_C} to {C.MAX_TEMP_C} °C (got {t!r})."
            )
    elif name == C.CMD_STIR:
        r = params["rpm"]
        if not is_whole(r) or not C.MIN_STIR_RPM <= r <= C.MAX_STIR_RPM:
            errors.append(
                f"{label}: rpm must be a whole number from {C.MIN_STIR_RPM} to {C.MAX_STIR_RPM} (got {r!r})."
            )
    elif name == C.CMD_ADD_INGREDIENT:
        if not is_text(params["ingredient"], C.MAX_NAME_LEN):
            errors.append(f"{label}: ingredient must be non-empty text (max {C.MAX_NAME_LEN} chars).")
        q = params["quantity"]
        if not is_number(q) or not 0 < q <= C.MAX_INGREDIENT_QUANTITY:
            errors.append(f"{label}: quantity must be > 0 and <= {C.MAX_INGREDIENT_QUANTITY} (got {q!r}).")
        if params["unit"] not in C.SUPPORTED_UNITS:
            errors.append(f"{label}: unit {params['unit']!r} is not supported ({', '.join(C.SUPPORTED_UNITS)}).")
    elif name == C.CMD_ADD_WATER:
        a = params["amount_ml"]
        if not is_number(a) or not 0 < a <= C.WATER_CAPACITY_ML:
            errors.append(f"{label}: amount_ml must be > 0 and <= {C.WATER_CAPACITY_ML} ml (got {a!r}).")
    elif name == C.CMD_WAIT:
        s = params["seconds"]
        if not is_whole(s) or not 0 < s <= C.MAX_WAIT_SECONDS:
            errors.append(f"{label}: seconds must be a whole number from 1 to {C.MAX_WAIT_SECONDS} (got {s!r}).")
    elif name == C.CMD_BURNER_OFF:
        if not is_text(params["reason"], C.MAX_REASON_LEN):
            errors.append(f"{label}: reason must be non-empty text (max {C.MAX_REASON_LEN} chars).")
    return errors


# --------------------------------------------------------------------------- #
# Plan structure validation
# --------------------------------------------------------------------------- #
def validate_plan_structure(plan: Any) -> list[str]:
    """Strict structural validation of a full plan. Semantic checks live in validation.py."""
    errors: list[str] = []
    if not _check_keys(plan, PLAN_KEYS, "Plan", errors):
        return errors

    if not is_text(plan["recipe_name"], 80):
        errors.append("recipe_name must be non-empty text (max 80 chars).")
    if not is_text(plan["description"], 400):
        errors.append("description must be non-empty text (max 400 chars).")
    if not is_whole(plan["servings"]) or not C.MIN_SERVINGS <= plan["servings"] <= C.MAX_SERVINGS:
        errors.append(f"servings must be a whole number from {C.MIN_SERVINGS} to {C.MAX_SERVINGS}.")

    # ingredients -------------------------------------------------------------
    ingredients = plan["ingredients"]
    if not isinstance(ingredients, list) or not 1 <= len(ingredients) <= C.MAX_INGREDIENTS:
        errors.append(f"ingredients must be a list of 1 to {C.MAX_INGREDIENTS} items.")
    else:
        for i, ing in enumerate(ingredients, 1):
            label = f"Ingredient #{i}"
            if not _check_keys(ing, INGREDIENT_KEYS, label, errors):
                continue
            if not is_text(ing["name"], C.MAX_NAME_LEN):
                errors.append(f"{label}: name must be non-empty text.")
            if not is_number(ing["quantity"]) or not 0 < ing["quantity"] <= C.MAX_INGREDIENT_QUANTITY:
                errors.append(f"{label}: quantity must be > 0 and <= {C.MAX_INGREDIENT_QUANTITY}.")
            if ing["unit"] not in C.SUPPORTED_UNITS:
                errors.append(f"{label}: unit {ing['unit']!r} is not supported.")

    # allergy declarations / substitutions -----------------------------------
    decl = plan["allergy_declarations"]
    if not isinstance(decl, list) or len(decl) > 20 or not all(is_text(d, 40) for d in decl):
        errors.append("allergy_declarations must be a list (max 20) of short non-empty strings.")
    subs = plan["substitutions"]
    if not isinstance(subs, list) or len(subs) > 20:
        errors.append("substitutions must be a list (max 20).")
    else:
        for i, sub in enumerate(subs, 1):
            label = f"Substitution #{i}"
            if _check_keys(sub, SUBSTITUTION_KEYS, label, errors):
                if not all(is_text(sub[k], C.MAX_NAME_LEN) for k in SUBSTITUTION_KEYS):
                    errors.append(f"{label}: original and replacement must be non-empty text.")

    # commands ----------------------------------------------------------------
    commands = plan["commands"]
    ids: list[str] = []
    if not isinstance(commands, list) or not 1 <= len(commands) <= C.MAX_COMMANDS:
        errors.append(f"commands must be a list of 1 to {C.MAX_COMMANDS} items.")
        commands = []
    for cmd in commands:
        errors.extend(validate_command(cmd))
        if isinstance(cmd, dict) and isinstance(cmd.get("id"), str):
            ids.append(cmd["id"])
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        errors.append(f"Duplicate command id(s): {', '.join(dupes)}. Each id must be unique.")

    # steps -------------------------------------------------------------------
    steps = plan["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= C.MAX_STEPS:
        errors.append(f"steps must be a list of 1 to {C.MAX_STEPS} items.")
    else:
        referenced: list[str] = []
        for pos, step in enumerate(steps, 1):
            label = f"Step #{pos}"
            if not _check_keys(step, STEP_KEYS, label, errors):
                continue
            if not is_whole(step["step"]) or int(step["step"]) != pos:
                errors.append(f"{label}: step number must be {pos} (steps are numbered 1..n in order).")
            if not is_text(step["title"], 80) or not is_text(step["instruction"], 500):
                errors.append(f"{label}: title (<=80) and instruction (<=500) must be non-empty text.")
            cids = step["command_ids"]
            if not isinstance(cids, list) or not all(isinstance(c, str) for c in cids):
                errors.append(f"{label}: command_ids must be a list of command id strings.")
                continue
            for cid in cids:
                if cid not in ids:
                    errors.append(f"{label}: references unknown command id '{cid}'.")
                referenced.append(cid)
        for cid in sorted({c for c in referenced if referenced.count(c) > 1}):
            errors.append(f"Command id '{cid}' is assigned to more than one step.")
    return errors


def unassigned_commands(plan: dict) -> list[str]:
    """Command ids that are not part of any step (reported as a warning)."""
    assigned = {c for s in plan.get("steps", []) for c in s.get("command_ids", [])}
    return [c["id"] for c in plan.get("commands", []) if c["id"] not in assigned]


# --------------------------------------------------------------------------- #
# Recovery / critic payloads
# --------------------------------------------------------------------------- #
def validate_recovery_payload(payload: Any) -> tuple[RecoveryProposal | None, list[str]]:
    """Structural validation of a Recovery Agent response (exactly one command)."""
    errors: list[str] = []
    if not _check_keys(payload, RECOVERY_KEYS, "Recovery payload", errors):
        return None, errors
    if payload["fault_type"] not in C.FAULT_TYPES:
        errors.append(f"fault_type must be one of {', '.join(C.FAULT_TYPES)}.")
    if not is_text(payload["explanation"], 300):
        errors.append("explanation must be non-empty text (max 300 chars).")
    errors.extend(validate_command(payload["command"]))
    if errors:
        return None, errors
    return RecoveryProposal(payload["fault_type"], payload["explanation"].strip(), payload["command"]), []


def validate_critic_payload(payload: Any) -> list[str]:
    errors: list[str] = []
    if not _check_keys(payload, CRITIC_KEYS, "Critic payload", errors):
        return errors
    if not isinstance(payload["approved"], bool):
        errors.append("approved must be true or false.")
    issues = payload["issues"]
    if not isinstance(issues, list) or len(issues) > 20 or not all(isinstance(i, str) for i in issues):
        errors.append("issues must be a list (max 20) of strings.")
    if not isinstance(payload["summary"], str) or len(payload["summary"]) > 600:
        errors.append("summary must be a string (max 600 chars).")
    return errors


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def plan_fingerprint(plan: Any) -> str:
    """Stable hash of a plan; ties Critic review and user approval to exact content."""
    try:
        blob = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        blob = repr(plan)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


_NONE_WORDS = {"", "none", "no", "nil", "n/a", "na", "nothing"}


def parse_list(text: str | list[str] | None) -> list[str]:
    """Split comma / semicolon / newline separated text into a de-duplicated list."""
    if text is None:
        return []
    parts = text if isinstance(text, list) else re.split(r"[,;\n]+", str(text))
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        item = str(part).strip()
        if item.lower() in _NONE_WORDS or item.lower() in seen:
            continue
        seen.add(item.lower())
        out.append(item)
    return out


def validate_profile(profile: UserProfile) -> list[str]:
    """Required-field check for the form (FR-01)."""
    errors: list[str] = []
    if not profile.dish or not profile.dish.strip():
        errors.append("Dish name is required.")
    if not profile.ingredients:
        errors.append("List at least one available ingredient.")
    if not is_whole(profile.servings) or not C.MIN_SERVINGS <= profile.servings <= C.MAX_SERVINGS:
        errors.append(f"Servings must be between {C.MIN_SERVINGS} and {C.MAX_SERVINGS}.")
    return errors
