"""Schema, command whitelist, allergy and pre-flight validation (AT-01, AT-04, AT-05)."""
from __future__ import annotations

import copy

import pytest

from cooking_controller import constants as C
from cooking_controller.planner import check_recipe_files, load_recipes
from cooking_controller.schemas import validate_command, validate_plan_structure
from cooking_controller.validation import validate_plan, validate_recovery_action
from conftest import tiny_plan


def cmd(name, cid="c1", **params):
    return {"id": cid, "command": name, "params": params}


# ----------------------------------------------------------------- recipes (AT-01)
def test_three_predefined_recipes_exist_and_follow_schema():
    recipes = load_recipes()
    assert len(recipes) == 3
    assert check_recipe_files() == []


@pytest.mark.parametrize("servings", range(1, 7))
def test_all_recipes_valid_for_every_serving_size(planner, profile, servings):
    profile.servings = servings
    for rid in planner.recipes:
        result = planner.from_predefined(rid, profile)
        assert result.ok, (rid, servings, result.validation.errors)


# ------------------------------------------------------ command whitelist (AT-05)
@pytest.mark.parametrize("bad", [
    cmd("set_temperature", temperature_c=251),
    cmd("set_temperature", temperature_c=-1),
    cmd("set_temperature", temperature_c=True),
    cmd("set_temperature", temperature_c=float("nan")),
    cmd("stir", rpm=121),
    cmd("stir", rpm=-5),
    cmd("stir", rpm=60.5),
    cmd("add_ingredient", ingredient="rice", quantity=0, unit="g"),
    cmd("add_ingredient", ingredient="rice", quantity=5, unit="bucket"),
    cmd("add_ingredient", ingredient="", quantity=5, unit="g"),
    cmd("add_water", amount_ml=0),
    cmd("add_water", amount_ml=C.WATER_CAPACITY_ML + 1),
    cmd("wait", seconds=0),
    cmd("wait", seconds=C.MAX_WAIT_SECONDS + 1),
    cmd("burner_off", reason=""),
    cmd("launch_rocket", target="moon"),
    {"id": "c1", "command": "stir", "params": {"rpm": 10, "extra": 1}},      # extra param
    {"id": "c1", "command": "stir", "params": {}},                           # missing param
    {"id": "c1", "command": "stir", "params": {"rpm": 10}, "note": "hi"},    # extra field
    {"id": "c1", "command": "stir"},                                         # missing params
    {"id": "bad id!", "command": "stir", "params": {"rpm": 10}},             # malformed id
    "stir 10",
    None,
])
def test_invalid_commands_are_rejected(bad):
    assert validate_command(bad), f"should be rejected: {bad!r}"


@pytest.mark.parametrize("good", [
    cmd("set_temperature", temperature_c=250),
    cmd("set_temperature", temperature_c=0),
    cmd("stir", rpm=120),
    cmd("stir", rpm=0),
    cmd("add_ingredient", ingredient="rice", quantity=1.5, unit="cup"),
    cmd("add_water", amount_ml=200),
    cmd("wait", seconds=C.MAX_WAIT_SECONDS),
    cmd("burner_off", reason="Safety pause"),
])
def test_valid_commands_are_accepted(good):
    assert validate_command(good) == []


def test_exactly_six_commands_are_whitelisted():
    assert len(C.ALLOWED_COMMANDS) == 6


def test_plan_with_unsupported_command_is_rejected(khichdi):
    plan = copy.deepcopy(khichdi)
    plan["commands"][3] = cmd("open_door", "c4", force=True)
    result = validate_plan(plan)
    assert not result.ok
    assert any("unsupported command" in e for e in result.errors)


def test_plan_structure_rejects_unknown_keys_and_duplicate_ids(khichdi):
    plan = copy.deepcopy(khichdi)
    plan["hack"] = True
    assert validate_plan_structure(plan)
    plan = copy.deepcopy(khichdi)
    plan["commands"][1]["id"] = "c1"
    assert any("Duplicate" in e for e in validate_plan_structure(plan))


def test_servings_must_be_between_1_and_6(khichdi):
    for bad in (0, 7, 2.5, "2"):
        plan = copy.deepcopy(khichdi)
        plan["servings"] = bad
        assert not validate_plan(plan).ok


# ------------------------------------------------------------ allergies (AT-04)
def test_allergy_conflict_blocks_plan_and_names_the_conflict(khichdi):
    result = validate_plan(khichdi, ["dairy"])
    assert not result.ok
    assert any("ghee" in c for c in result.allergy_conflicts)
    assert all(c in result.errors for c in result.allergy_conflicts)


def test_allergy_alias_matching(khichdi):
    assert not validate_plan(khichdi, ["milk"]).ok      # alias of dairy
    assert not validate_plan(khichdi, ["Lactose"]).ok   # case-insensitive alias
    assert validate_plan(khichdi, ["peanut"]).ok        # unrelated allergy is fine


def test_egg_allergy_blocks_egg_curry_but_not_eggplant_word(planner, profile):
    profile.allergies = ["egg"]
    assert not planner.from_predefined("aloo_anday_curry", profile).ok
    plan = copy.deepcopy(planner.recipes["chicken_soup"])
    plan["ingredients"][1]["name"] = "eggplant"
    plan["commands"][11]["params"]["ingredient"] = "eggplant"
    assert validate_plan(plan, ["egg"]).ok              # whole-word matching


def test_substitution_and_declaration_conflicts_are_caught(planner, profile):
    plan = copy.deepcopy(planner.recipes["chicken_soup"])
    plan["substitutions"] = [{"original": "chicken", "replacement": "peanut paste"}]
    assert not validate_plan(plan, ["peanuts"]).ok
    plan = copy.deepcopy(planner.recipes["chicken_soup"])
    plan["allergy_declarations"] = ["gluten"]
    assert not validate_plan(plan, ["wheat"]).ok


def test_add_ingredient_must_be_declared(khichdi):
    plan = copy.deepcopy(khichdi)
    plan["commands"][1]["params"]["ingredient"] = "mystery spice"
    result = validate_plan(plan)
    assert any("not listed in the plan ingredients" in e for e in result.errors)


# ------------------------------------------------------- pre-flight simulation
def test_heating_without_water_is_predicted_as_low_water_fault():
    plan = tiny_plan([cmd("set_temperature", "c1", temperature_c=100), cmd("wait", "c2", seconds=10)])
    result = validate_plan(plan)
    assert any("Low Water" in e for e in result.errors)


def test_water_below_threshold_is_rejected():
    plan = tiny_plan([cmd("add_water", "c1", amount_ml=50), cmd("burner_off", "c2", reason="done")])
    assert not validate_plan(plan).ok


def test_exceeding_capacity_is_rejected():
    plan = tiny_plan([cmd("add_water", "c1", amount_ml=C.WATER_CAPACITY_ML),
                      cmd("add_water", "c2", amount_ml=100)])
    assert any("capacity" in e for e in validate_plan(plan).errors)


# --------------------------------------------------------- recovery validation
STATE_LOW = {"water_ml": 60.0}


def test_recovery_action_must_suit_the_fault():
    assert validate_recovery_action(cmd("add_water", "r1", amount_ml=200), C.FAULT_LOW_WATER, STATE_LOW) == []
    assert validate_recovery_action(cmd("add_water", "r1", amount_ml=10), C.FAULT_LOW_WATER, STATE_LOW)  # still < 100
    assert validate_recovery_action(cmd("stir", "r1", rpm=50), C.FAULT_LOW_WATER, STATE_LOW)              # not allowed
    assert validate_recovery_action(cmd("add_ingredient", "r1", ingredient="x", quantity=1, unit="g"),
                                    C.FAULT_TEMP_SPIKE, {"water_ml": 500})
    assert validate_recovery_action(cmd("set_temperature", "r1", temperature_c=240), C.FAULT_TEMP_SPIKE,
                                    {"water_ml": 500})
    assert validate_recovery_action(cmd("wait", "r1", seconds=C.RECOVERY_MAX_WAIT_S + 1), C.FAULT_TEMP_SPIKE,
                                    {"water_ml": 500})
    assert validate_recovery_action(cmd("wait", "r1", seconds=60), C.FAULT_TEMP_SPIKE, {"water_ml": 500}) == []


def test_recovery_id_cannot_collide_with_plan_ids():
    assert validate_recovery_action(cmd("add_water", "c1", amount_ml=200), C.FAULT_LOW_WATER, STATE_LOW, ["c1"])
