"""Shared fixtures and fakes for the test suite (no network, no API key needed)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cooking_controller.controller import Controller, ExecutionApproval  # noqa: E402
from cooking_controller.planner import Planner  # noqa: E402
from cooking_controller.schemas import UserProfile, plan_fingerprint  # noqa: E402

PANTRY = ["rice", "moong dal", "onion", "tomato", "ghee", "cumin seeds", "turmeric",
          "chicken", "carrot", "garlic", "ginger", "potato", "eggs", "red chilli powder", "coriander powder"]


class FakeLLM:
    """Scripted LLM: returns queued responses (str) or raises queued exceptions."""

    available = True

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if not self.responses:
            raise AssertionError("FakeLLM has no more scripted responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, str) else json.dumps(item)


@pytest.fixture
def profile() -> UserProfile:
    return UserProfile("Khichdi", list(PANTRY), "", 2, [])


@pytest.fixture
def planner() -> Planner:
    return Planner(None)


@pytest.fixture
def khichdi(planner, profile):
    return planner.from_predefined("khichdi", profile).plan


def make_controller(plan, allergies=()):
    return Controller(plan, list(allergies), ExecutionApproval(plan_fingerprint(plan), True, True))


@pytest.fixture
def controller(khichdi) -> Controller:
    return make_controller(khichdi)


def run_until(ctrl: Controller, predicate, max_calls: int = 200):
    """Advance the controller in chunks until ``predicate(ctrl)`` is true."""
    for _ in range(max_calls):
        if predicate(ctrl):
            return
        ctrl.advance(100)
    raise AssertionError("condition not reached")


def tiny_plan(commands, steps=None, ingredients=None):
    """Build a minimal valid-shaped plan around the given commands."""
    steps = steps or [{"step": 1, "title": "Cook", "instruction": "Cook it.", "command_ids": [c["id"] for c in commands]}]
    return {
        "recipe_name": "Test", "description": "Test plan", "servings": 1,
        "ingredients": ingredients or [{"name": "rice", "quantity": 50, "unit": "g"}],
        "allergy_declarations": [], "substitutions": [], "steps": steps,
        "commands": copy.deepcopy(commands),
    }
