"""Python validation and safety checks. Python is ALWAYS the final authority.

Responsibilities (PRD 5, 7, 8.2):
* full plan validation: structure, ingredient consistency, allergy conflicts, and a
  deterministic pre-flight simulation that predicts faults before approval
* recovery-action validation: whitelist + suitability for the active fault and state
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from . import constants as C
from .schemas import (
    RecoveryProposal,
    ValidationResult,
    unassigned_commands,
    validate_command,
    validate_plan_structure,
)
from .simulator import Simulator
from .errors import SimulatorError

# --------------------------------------------------------------------------- #
# Allergy rules
# --------------------------------------------------------------------------- #
# family -> (aliases a user may type, ingredient keywords that trigger a conflict)
ALLERGEN_FAMILIES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "dairy": (
        ("dairy", "milk", "lactose", "milk products"),
        ("milk", "butter", "ghee", "cream", "yogurt", "yoghurt", "curd", "dahi",
         "cheese", "paneer", "khoa", "lassi", "whey", "casein", "malai"),
    ),
    "egg": (
        ("egg", "eggs", "anda", "anday"),
        ("egg", "anda", "anday", "mayonnaise"),
    ),
    "peanut": (
        ("peanut", "peanuts", "groundnut", "groundnuts", "moongphali"),
        ("peanut", "groundnut", "moongphali"),
    ),
    "tree nut": (
        ("tree nut", "tree nuts"),
        ("almond", "cashew", "walnut", "pistachio", "hazelnut", "pecan", "pine nut",
         "macadamia", "badam", "kaju", "akhrot", "pista"),
    ),
    "gluten": (
        ("gluten", "wheat", "celiac", "coeliac"),
        ("wheat", "flour", "atta", "maida", "semolina", "suji", "bread", "noodle",
         "pasta", "barley", "rye", "roti", "couscous", "seitan"),
    ),
    "soy": (
        ("soy", "soya", "soybean"),
        ("soy", "soya", "tofu", "edamame", "miso", "tempeh"),
    ),
    "fish": (
        ("fish",),
        ("fish", "salmon", "tuna", "cod", "anchovy", "anchovies", "sardine", "machli"),
    ),
    "shellfish": (
        ("shellfish", "shrimp", "prawn", "crab", "lobster"),
        ("shrimp", "prawn", "crab", "lobster", "shellfish", "oyster", "clam", "mussel"),
    ),
    "sesame": (
        ("sesame", "til", "tahini"),
        ("sesame", "tahini", "til"),
    ),
}
# generic words that map to several families (conservative)
_MULTI_ALIASES: dict[str, tuple[str, ...]] = {
    "nut": ("tree nut", "peanut"),
    "nuts": ("tree nut", "peanut"),
}

_NORMALISE_RE = re.compile(r"[\W_]+", re.UNICODE)


def normalise_text(text: str) -> str:
    """Lowercase and collapse punctuation so 'Peanut-Butter' == 'peanut butter'."""
    return _NORMALISE_RE.sub(" ", str(text).lower()).strip()


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    # whole-word match with optional plural: matches 'eggs' but not 'eggplant'
    return re.compile(r"(?<!\w)" + re.escape(normalise_text(keyword)) + r"(?:s|es)?(?!\w)")


@dataclass(frozen=True)
class AllergenRule:
    label: str                       # what the user typed
    patterns: tuple[re.Pattern[str], ...]

    def matches(self, text: str) -> bool:
        norm = normalise_text(text)
        return any(p.search(norm) for p in self.patterns)


def build_allergen_rules(allergies: Iterable[str]) -> list[AllergenRule]:
    rules: list[AllergenRule] = []
    for raw in allergies:
        term = normalise_text(raw)
        if not term:
            continue
        families: list[str] = list(_MULTI_ALIASES.get(term, ()))
        for fam, (aliases, _) in ALLERGEN_FAMILIES.items():
            if term == fam or term in aliases:
                families.append(fam)
        words = {term}
        for fam in dict.fromkeys(families):
            aliases, keywords = ALLERGEN_FAMILIES[fam]
            words.update(aliases)
            words.update(keywords)
        rules.append(AllergenRule(str(raw).strip(), tuple(_keyword_pattern(w) for w in sorted(words))))
    return rules


def find_allergy_conflicts(plan: dict[str, Any], allergies: Sequence[str]) -> list[str]:
    """Check ingredients, add-ingredient commands, substitutions and declarations."""
    rules = build_allergen_rules(allergies)
    if not rules:
        return []
    targets: list[tuple[str, str]] = []
    for ing in plan["ingredients"]:
        targets.append(("ingredient", ing["name"]))
    for cmd in plan["commands"]:
        if cmd["command"] == C.CMD_ADD_INGREDIENT:
            targets.append((f"command {cmd['id']} adds", cmd["params"]["ingredient"]))
    for sub in plan["substitutions"]:
        targets.append(("substitution", sub["replacement"]))
    for decl in plan["allergy_declarations"]:
        targets.append(("declared allergen", decl))

    conflicts: list[str] = []
    for rule in rules:
        for where, text in targets:
            if rule.matches(text):
                msg = f"Allergy conflict: {where} '{text}' conflicts with declared allergy '{rule.label}'."
                if msg not in conflicts:
                    conflicts.append(msg)
    return conflicts


# --------------------------------------------------------------------------- #
# Ingredient checks
# --------------------------------------------------------------------------- #
def _is_staple(name: str) -> bool:
    n = normalise_text(name)
    return any(n == normalise_text(s) or n.endswith(" " + normalise_text(s)) for s in C.PANTRY_STAPLES)


def _user_has(name: str, available: Sequence[str]) -> bool:
    n = normalise_text(name)
    for item in available:
        a = normalise_text(item)
        if a and (a in n or n in a):
            return True
    return False


def missing_ingredients(plan: dict[str, Any], available: Sequence[str]) -> list[str]:
    return [
        ing["name"] for ing in plan["ingredients"]
        if not _is_staple(ing["name"]) and not _user_has(ing["name"], available)
    ]


def ingredient_overlap(plan: dict[str, Any], available: Sequence[str]) -> float:
    """Share (0..1) of the plan's non-staple ingredients that the user has."""
    core = [i["name"] for i in plan["ingredients"] if not _is_staple(i["name"])]
    if not core:
        return 1.0
    return sum(1 for n in core if _user_has(n, available)) / len(core)


def check_ingredient_consistency(plan: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    declared = {normalise_text(i["name"]) for i in plan["ingredients"]}
    added: set[str] = set()
    for cmd in plan["commands"]:
        if cmd["command"] == C.CMD_ADD_INGREDIENT:
            name = normalise_text(cmd["params"]["ingredient"])
            added.add(name)
            if name not in declared:
                errors.append(
                    f"Command {cmd['id']} adds '{cmd['params']['ingredient']}' which is not listed in the plan ingredients."
                )
    for ing in plan["ingredients"]:
        if normalise_text(ing["name"]) not in added:
            warnings.append(f"Ingredient '{ing['name']}' is listed but never added by a command.")
    unassigned = unassigned_commands(plan)
    if unassigned:
        warnings.append(f"Command(s) not shown in any step: {', '.join(unassigned)}.")
    return errors, warnings


# --------------------------------------------------------------------------- #
# Pre-flight simulation
# --------------------------------------------------------------------------- #
def preflight_simulation(plan: dict[str, Any]) -> list[str]:
    """Dry-run the plan on a fresh simulator and report predicted faults.

    Uses exactly the same simulator, constants and fault conditions as execution.
    """
    sim = Simulator()
    for cmd in plan["commands"]:
        cid = cmd["id"]
        try:
            sim.apply_command(cmd)
        except SimulatorError as exc:
            return [f"Command {cid} cannot run: {exc}"]
        fault = sim.detect_fault()
        if fault:
            return [_predicted(fault, cid, sim)]
        if cmd["command"] == C.CMD_WAIT:
            for _ in range(int(cmd["params"]["seconds"])):
                sim.step(1.0)
                fault = sim.detect_fault()
                if fault:
                    return [_predicted(fault, cid, sim)]
    return []


def _predicted(fault: str, cid: str, sim: Simulator) -> str:
    s = sim.state
    if fault == C.FAULT_LOW_WATER:
        return (
            f"Predicted Low Water fault at command {cid} (t={s.sim_time_s:.0f}s): water would be "
            f"{s.water_ml:.0f} ml, below {C.LOW_WATER_ML} ml while heating. Add water before heating."
        )
    return f"Predicted Temperature Spike at command {cid} (t={s.sim_time_s:.0f}s): {s.temp_c:.0f} °C."


# --------------------------------------------------------------------------- #
# Full plan validation
# --------------------------------------------------------------------------- #
def validate_plan(
    plan: Any,
    allergies: Sequence[str] = (),
    available_ingredients: Sequence[str] | None = None,
    requested_servings: int | None = None,
) -> ValidationResult:
    """Validate a plan completely. ``result.ok`` is False if ANYTHING blocks execution."""
    result = ValidationResult()
    result.errors.extend(validate_plan_structure(plan))
    if result.errors:
        return result  # deeper checks assume a structurally valid plan

    errs, warns = check_ingredient_consistency(plan)
    result.errors.extend(errs)
    result.warnings.extend(warns)

    conflicts = find_allergy_conflicts(plan, allergies)
    result.allergy_conflicts = conflicts
    result.errors.extend(conflicts)

    result.errors.extend(preflight_simulation(plan))

    if available_ingredients is not None:
        missing = missing_ingredients(plan, available_ingredients)
        if missing:
            result.warnings.append("Not in your ingredient list: " + ", ".join(missing) + ".")
    if requested_servings is not None and int(plan["servings"]) != int(requested_servings):
        result.warnings.append(
            f"Plan serves {plan['servings']} but {requested_servings} serving(s) were requested."
        )
    return result


# --------------------------------------------------------------------------- #
# Recovery-action validation
# --------------------------------------------------------------------------- #
RECOVERY_ALLOWED: dict[str, tuple[str, ...]] = {
    C.FAULT_TEMP_SPIKE: (
        C.CMD_BURNER_OFF, C.CMD_SET_TEMPERATURE, C.CMD_WAIT, C.CMD_ADD_WATER, C.CMD_STIR,
    ),
    C.FAULT_LOW_WATER: (C.CMD_ADD_WATER, C.CMD_BURNER_OFF),
}


def describe_recovery_rules(fault_type: str) -> str:
    """Human/LLM-readable summary of what Python will accept for this fault."""
    allowed = RECOVERY_ALLOWED.get(fault_type, ())
    lines = [f"Allowed commands: {', '.join(allowed)}."]
    if C.CMD_SET_TEMPERATURE in allowed:
        lines.append(f"set_temperature may only target <= {C.RECOVERY_MAX_SET_TEMP_C} °C (heating stays off until the user resumes).")
    if C.CMD_WAIT in allowed:
        lines.append(f"wait may be at most {C.RECOVERY_MAX_WAIT_S} seconds (burner stays off while cooling).")
    if C.CMD_ADD_WATER in allowed:
        if fault_type == C.FAULT_LOW_WATER:
            lines.append(
                f"add_water must raise the water level to at least {C.LOW_WATER_ML} ml "
                f"and not exceed capacity {C.WATER_CAPACITY_ML} ml."
            )
        else:
            lines.append(f"add_water must not exceed capacity {C.WATER_CAPACITY_ML} ml.")
    return " ".join(lines)


def validate_recovery_action(
    command: Any,
    fault_type: str,
    state: dict[str, Any],
    plan_command_ids: Iterable[str] = (),
) -> list[str]:
    """Check a recovery/intervention command suits the active fault AND current state."""
    errors = validate_command(command)
    if errors:
        return errors
    if fault_type not in RECOVERY_ALLOWED:
        return [f"Unknown fault type {fault_type!r}."]

    name, params = command["command"], command["params"]
    if command["id"] in set(plan_command_ids):
        errors.append(f"Recovery command id '{command['id']}' collides with a plan command id.")
    if name not in RECOVERY_ALLOWED[fault_type]:
        errors.append(
            f"'{name}' is not an allowed recovery action for {fault_type} "
            f"(allowed: {', '.join(RECOVERY_ALLOWED[fault_type])})."
        )
        return errors

    water = float(state.get("water_ml", 0.0))
    if name == C.CMD_SET_TEMPERATURE and params["temperature_c"] > C.RECOVERY_MAX_SET_TEMP_C:
        errors.append(f"Recovery set_temperature must be <= {C.RECOVERY_MAX_SET_TEMP_C} °C.")
    if name == C.CMD_WAIT and params["seconds"] > C.RECOVERY_MAX_WAIT_S:
        errors.append(f"Recovery wait must be <= {C.RECOVERY_MAX_WAIT_S} seconds.")
    if name == C.CMD_ADD_WATER:
        new_total = water + float(params["amount_ml"])
        if new_total > C.WATER_CAPACITY_ML:
            errors.append(f"Adding water would exceed capacity ({new_total:.0f} > {C.WATER_CAPACITY_ML} ml).")
        if fault_type == C.FAULT_LOW_WATER and new_total < C.LOW_WATER_ML:
            errors.append(
                f"Adding {params['amount_ml']} ml would leave {new_total:.0f} ml, still below the "
                f"{C.LOW_WATER_ML} ml minimum; this action does not fit the fault."
            )
    return errors


def validate_recovery_proposal(
    proposal: Any,
    active_fault_type: str,
    state: dict[str, Any],
    plan_command_ids: Iterable[str] = (),
) -> list[str]:
    if not isinstance(proposal, RecoveryProposal):
        return ["Recovery proposal is not a structured RecoveryProposal."]
    errors: list[str] = []
    if proposal.fault_type != active_fault_type:
        errors.append(
            f"Proposal is for '{proposal.fault_type}' but the active fault is '{active_fault_type}'."
        )
    errors.extend(validate_recovery_action(proposal.command, active_fault_type, state, plan_command_ids))
    return errors
