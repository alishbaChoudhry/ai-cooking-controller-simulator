"""Gemini-facing behaviour with a scripted fake LLM (AT-02, AT-12, PRD 8.3)."""
from __future__ import annotations

import copy
import json

import pytest

from cooking_controller import constants as C
from cooking_controller.controller import Controller, ExecutionApproval, Status
from cooking_controller.critic import Critic
from cooking_controller.errors import AIServiceError, InvalidAIResponse
from cooking_controller.gemini_client import GeminiClient, SimulatedOutageClient, generate_json, parse_json_object
from cooking_controller.planner import Planner
from cooking_controller.recovery import RecoveryAgent
from cooking_controller.schemas import UserProfile, plan_fingerprint
from conftest import FakeLLM, PANTRY, make_controller, run_until


@pytest.fixture
def pulao_profile():
    return UserProfile("Vegetable pulao", ["rice", "carrot", "onion", "tomato", "ghee"], "mild", 2, [])


@pytest.fixture
def gemini_plan(planner):
    plan = copy.deepcopy(planner.recipes["khichdi"])
    plan["recipe_name"] = "Vegetable Pulao"
    return plan


# ------------------------------------------------------------- JSON handling
def test_parse_json_object_is_strict():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    for bad in ("not json", "[1,2]", '{"a": NaN}', "", '{"a": 1} trailing'):
        with pytest.raises(ValueError):
            parse_json_object(bad)


def test_invalid_json_is_retried_once_then_succeeds():
    llm = FakeLLM("oops {", '{"ok": true}')
    assert generate_json(llm, "sys", "user") == {"ok": True}
    assert len(llm.calls) == 2
    assert "CORRECTION REQUEST" in llm.calls[1][1]


def test_invalid_json_twice_is_rejected():
    llm = FakeLLM("oops", "still oops")
    with pytest.raises(InvalidAIResponse):
        generate_json(llm, "sys", "user")
    assert len(llm.calls) == 2           # exactly one retry, no more


def test_api_error_is_not_swallowed():
    with pytest.raises(AIServiceError):
        generate_json(FakeLLM(AIServiceError("down")), "s", "u")


def test_unconfigured_client_is_unavailable():
    assert not GeminiClient("").available
    with pytest.raises(AIServiceError):
        GeminiClient("").generate_text("s", "u")


# ------------------------------------------------------------------- Planner
def test_unknown_dish_from_gemini_passes_python_validation(gemini_plan, pulao_profile):
    plan = Planner(FakeLLM(gemini_plan)).generate(pulao_profile)
    assert plan.source == "gemini" and plan.ok


def test_gemini_plan_with_allergy_conflict_is_blocked(gemini_plan, pulao_profile):
    pulao_profile.allergies = ["dairy"]            # plan contains ghee
    result = Planner(FakeLLM(gemini_plan, gemini_plan)).generate(pulao_profile)
    assert not (result.source == "gemini" and result.ok)


def test_gemini_plan_with_unsafe_temperature_never_passes(gemini_plan, pulao_profile):
    bad = copy.deepcopy(gemini_plan)
    bad["commands"][5]["params"]["temperature_c"] = 400
    llm = FakeLLM(bad, bad)
    result = Planner(llm).generate(pulao_profile)
    assert result.source != "gemini"
    assert len(llm.calls) == 2                      # one correction retry only


def test_gemini_failure_falls_back_to_compatible_predefined_recipe(planner):
    profile = UserProfile("anything", list(PANTRY), "", 2, [])
    result = Planner(FakeLLM(AIServiceError("503"))).generate(profile)
    assert result.source == "fallback" and result.ok and "Gemini failed" in result.messages[0]


def test_gemini_failure_without_compatible_recipe_stops_planning():
    profile = UserProfile("biryani", ["basmati", "saffron"], "", 2, [])
    result = Planner(SimulatedOutageClient()).generate(profile)
    assert result.plan is None and "Planning stopped" in result.error


def test_fallback_respects_allergies(planner):
    profile = UserProfile("x", list(PANTRY), "", 2, ["dairy", "egg", "chicken"])
    result = Planner(SimulatedOutageClient()).generate(profile)
    assert result.plan is None or "ghee" not in json.dumps(result.plan)


def test_no_api_key_uses_fallback():
    profile = UserProfile("x", list(PANTRY), "", 2, [])
    assert Planner(GeminiClient("")).generate(profile).source == "fallback"


# -------------------------------------------------------------------- Critic
def critic_ok():
    return {"approved": True, "issues": [], "summary": "Looks fine."}


def test_critic_requires_both_gemini_and_python(khichdi, profile):
    report = Critic(FakeLLM(critic_ok())).review(khichdi, profile)
    assert report.approved and report.plan_hash == plan_fingerprint(khichdi)


def test_gemini_approval_never_overrides_python_rejection(khichdi, profile):
    profile.allergies = ["dairy"]
    llm = FakeLLM(critic_ok())
    report = Critic(llm).review(khichdi, profile)
    assert not report.approved and not report.python_result.ok
    assert llm.calls == []                          # Python rejection short-circuits


def test_gemini_rejection_blocks(khichdi, profile):
    report = Critic(FakeLLM({"approved": False, "issues": ["too hot"], "summary": "no"})).review(khichdi, profile)
    assert not report.approved and report.python_result.ok


def test_critic_api_failure_does_not_approve(khichdi, profile):
    llm = FakeLLM(AIServiceError("down"), AIServiceError("still down"))
    report = Critic(llm).review(khichdi, profile)
    assert not report.approved and report.gemini_error
    assert len(llm.calls) == 2                      # retried once


def test_critic_invalid_json_twice_does_not_approve(khichdi, profile):
    report = Critic(FakeLLM("garbage", "garbage")).review(khichdi, profile)
    assert not report.approved and report.gemini_error


def test_critic_without_api_key_cannot_approve(khichdi, profile):
    assert not Critic(GeminiClient("")).review(khichdi, profile).approved


def test_offline_demo_bypass_only_skips_gemini_not_python(khichdi, profile):
    assert Critic(GeminiClient(""), allow_offline_bypass=True).review(khichdi, profile).approved
    profile.allergies = ["dairy"]
    assert not Critic(GeminiClient(""), allow_offline_bypass=True).review(khichdi, profile).approved


def test_outage_simulation_is_not_bypassed(khichdi, profile):
    report = Critic(SimulatedOutageClient(), allow_offline_bypass=True).review(khichdi, profile)
    assert not report.approved


# ------------------------------------------------------------------ Recovery
def start_fault(plan, fault):
    ctrl = make_controller(plan)
    ctrl.start()
    ctrl.advance(40)
    ctrl.inject_fault(fault)
    return ctrl


def test_recovery_agent_end_to_end_with_valid_gemini_answer(khichdi):
    ctrl = start_fault(khichdi, C.FAULT_LOW_WATER)
    answer = {"fault_type": C.FAULT_LOW_WATER, "explanation": "Refill the pot.",
              "command": {"id": "r1", "command": "add_water", "params": {"amount_ml": 400}}}
    out = ctrl.run_recovery(RecoveryAgent(FakeLLM(answer)).propose)
    assert out.success and ctrl.can_resume()


def test_recovery_agent_invalid_json_twice_leaves_system_paused(khichdi):
    ctrl = start_fault(khichdi, C.FAULT_LOW_WATER)
    out = ctrl.run_recovery(RecoveryAgent(FakeLLM("nope", "nope")).propose)
    assert not out.success and ctrl.status == Status.FAULT_PAUSED and not ctrl.sim.state.burner_on


def test_recovery_agent_with_two_commands_is_rejected(khichdi):
    ctrl = start_fault(khichdi, C.FAULT_LOW_WATER)
    answer = {"fault_type": C.FAULT_LOW_WATER, "explanation": "x",
              "command": [{"id": "r1", "command": "add_water", "params": {"amount_ml": 400}}]}
    out = ctrl.run_recovery(RecoveryAgent(FakeLLM(answer, answer)).propose)
    assert not out.success


def test_recovery_agent_outage_stays_paused(khichdi):
    ctrl = start_fault(khichdi, C.FAULT_TEMP_SPIKE)
    out = ctrl.run_recovery(RecoveryAgent(SimulatedOutageClient()).propose)
    assert not out.success and ctrl.fault.needs_user_help


# ----------------------------------------- Gemini failure during execution
def test_execution_continues_without_any_gemini_calls(khichdi):
    ctrl = make_controller(khichdi)                 # controller has no LLM dependency at all
    ctrl.start()
    run_until(ctrl, lambda c: c.status == Status.COMPLETED)
    assert ctrl.status == Status.COMPLETED
