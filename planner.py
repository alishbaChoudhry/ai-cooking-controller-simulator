"""Planner Agent: predefined recipes + Gemini generation for unknown dishes.

Gemini output is a *suggestion only*: it must pass strict parsing and full Python
validation before it is shown for approval (FR-03, AT-02). If Gemini fails, the
failure policy in PRD 8.3 applies: use a *compatible*, validated predefined recipe or
stop planning with a clear error.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import constants as C
from .errors import AIServiceError
from .gemini_client import LLMClient, generate_json
from .schemas import PLAN_SCHEMA_PROMPT, UserProfile, ValidationResult, validate_plan_structure
from .validation import ingredient_overlap, validate_plan

RECIPES_DIR = Path(__file__).resolve().parent.parent / "recipes"
MIN_FALLBACK_OVERLAP = 0.5


@dataclass
class PlanResult:
    plan: dict[str, Any] | None
    source: str                                  # predefined | gemini | fallback | none
    messages: list[str] = field(default_factory=list)
    validation: ValidationResult | None = None
    error: str | None = None
    recipe_id: str | None = None

    @property
    def ok(self) -> bool:
        return self.plan is not None and self.validation is not None and self.validation.ok


# --------------------------------------------------------------------------- #
# Predefined recipes
# --------------------------------------------------------------------------- #
def load_recipes(recipes_dir: Path = RECIPES_DIR) -> dict[str, dict[str, Any]]:
    """Load every ``*.json`` recipe (id = file name without extension)."""
    recipes: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(recipes_dir).glob("*.json")):
        with path.open(encoding="utf-8") as fh:
            recipes[path.stem] = json.load(fh)
    return recipes


def _scale_quantity(value: float, factor: float, unit: str) -> float | int:
    scaled = value * factor
    if unit == "piece":
        scaled = max(0.5, round(scaled * 2) / 2)
    elif scaled >= 10:
        scaled = round(scaled)
    else:
        scaled = round(scaled, 1) or 0.1
    return int(scaled) if float(scaled).is_integer() else scaled


def scale_plan(plan: dict[str, Any], servings: int) -> dict[str, Any]:
    """Scale ingredient and water quantities linearly to the requested servings."""
    scaled = copy.deepcopy(plan)
    factor = servings / plan["servings"]
    scaled["servings"] = servings
    if factor == 1:
        return scaled
    for ing in scaled["ingredients"]:
        ing["quantity"] = _scale_quantity(ing["quantity"], factor, ing["unit"])
    for cmd in scaled["commands"]:
        p = cmd["params"]
        if cmd["command"] == C.CMD_ADD_INGREDIENT:
            p["quantity"] = _scale_quantity(p["quantity"], factor, p["unit"])
        elif cmd["command"] == C.CMD_ADD_WATER:
            p["amount_ml"] = min(C.WATER_CAPACITY_ML, max(1, round(p["amount_ml"] * factor)))
    return scaled


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
PLANNER_SYSTEM_PROMPT = f"""\
You are the Planner Agent of a SOFTWARE-ONLY cooking simulator. You turn a dish request and the \
user's available ingredients into a structured cooking plan. You never control anything directly: \
your output is a suggestion that Python validates and rejects if it breaks any rule.

Rules:
- Output ONLY one JSON object, no prose, no markdown.
- Use only the six allowed commands, with exactly the parameters listed below.
- Use only the user's available ingredients plus basic staples (salt, oil, pepper, sugar, water).
- NEVER include any ingredient, substitution or declared allergen that conflicts with the user's allergies.
- Water must be added (add_water, at least {C.LOW_WATER_ML} ml) BEFORE any heating; water evaporates \
when hot, so keep at least {C.LOW_WATER_ML} ml in the pot for the whole plan.
- Keep temperatures at or below {C.MAX_TEMP_C} °C (prefer <= 110 °C for water-based dishes), stirring \
at most {C.MAX_STIR_RPM} RPM, and each wait at most {C.MAX_WAIT_SECONDS} seconds.
- Every ingredient used by an add_ingredient command must also appear in "ingredients".
- Finish with a burner_off command.
- Serve exactly the requested number of servings.

{PLAN_SCHEMA_PROMPT}"""


def build_planner_prompt(profile: UserProfile) -> str:
    request = {
        "dish": profile.dish,
        "available_ingredients": profile.ingredients,
        "taste_preferences": profile.preferences,
        "servings": profile.servings,
        "allergies": profile.allergies,
    }
    return "Create a cooking plan for this request:\n" + json.dumps(request, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
class Planner:
    def __init__(self, llm: LLMClient | None = None, recipes_dir: Path = RECIPES_DIR) -> None:
        self.llm = llm
        self.recipes = load_recipes(recipes_dir)

    def list_recipes(self) -> list[tuple[str, str, str]]:
        """(recipe_id, name, description) for the UI."""
        return [(rid, r["recipe_name"], r["description"]) for rid, r in self.recipes.items()]

    # ---- predefined ---------------------------------------------------------
    def from_predefined(self, recipe_id: str, profile: UserProfile) -> PlanResult:
        if recipe_id not in self.recipes:
            return PlanResult(None, "none", error=f"Unknown predefined recipe '{recipe_id}'.")
        plan = scale_plan(self.recipes[recipe_id], profile.servings)
        validation = validate_plan(plan, profile.allergies, profile.ingredients, profile.servings)
        return PlanResult(plan, "predefined", ["Loaded predefined recipe."], validation, recipe_id=recipe_id)

    # ---- Gemini -------------------------------------------------------------
    def generate(self, profile: UserProfile) -> PlanResult:
        """Ask Gemini for a plan; apply the PRD 8.3 failure policy on any problem."""
        if self.llm is None or not getattr(self.llm, "available", False):
            return self._fallback(profile, "Gemini API key is not configured")

        def check(candidate: dict[str, Any]) -> list[str]:
            return validate_plan(
                candidate, profile.allergies, profile.ingredients, profile.servings
            ).errors

        try:
            plan = generate_json(self.llm, PLANNER_SYSTEM_PROMPT, build_planner_prompt(profile), check)
        except AIServiceError as exc:
            return self._fallback(profile, str(exc))
        validation = validate_plan(plan, profile.allergies, profile.ingredients, profile.servings)
        return PlanResult(plan, "gemini", ["Plan generated by Gemini and validated by Python."], validation)

    def _fallback(self, profile: UserProfile, reason: str) -> PlanResult:
        best: tuple[float, str, dict[str, Any], ValidationResult] | None = None
        for rid, base in self.recipes.items():
            plan = scale_plan(base, profile.servings)
            validation = validate_plan(plan, profile.allergies, profile.ingredients, profile.servings)
            if not validation.ok:
                continue
            score = ingredient_overlap(plan, profile.ingredients)
            if score >= MIN_FALLBACK_OVERLAP and (best is None or score > best[0]):
                best = (score, rid, plan, validation)
        if best is None:
            return PlanResult(
                None, "none",
                error=(
                    f"Planning stopped: Gemini failed ({reason}) and no compatible predefined recipe "
                    "matches your ingredients and allergies."
                ),
            )
        _, rid, plan, validation = best
        return PlanResult(
            plan, "fallback",
            [f"Gemini failed ({reason}). Using the compatible predefined recipe '{plan['recipe_name']}' instead."],
            validation, recipe_id=rid,
        )


def check_recipe_files(recipes_dir: Path = RECIPES_DIR) -> list[str]:
    """Structural check of every shipped recipe (used by tests and CI)."""
    problems: list[str] = []
    for rid, recipe in load_recipes(recipes_dir).items():
        problems += [f"{rid}: {e}" for e in validate_plan_structure(recipe)]
    return problems
