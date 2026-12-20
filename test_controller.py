"""Controller, simulator and safety overrides (AT-06 .. AT-11, FR-06 .. FR-12)."""
from __future__ import annotations

import copy

import pytest

from cooking_controller import constants as C
from cooking_controller.controller import Controller, ExecutionApproval, Status
from cooking_controller.errors import AIServiceError, ExecutionBlocked
from cooking_controller.schemas import RecoveryProposal, plan_fingerprint
from conftest import make_controller, run_until, tiny_plan


def recovery(fault, command, why="because"):
    return lambda ctx: RecoveryProposal(fault, why, command)


def water_cmd(ml, cid="r1"):
    return {"id": cid, "command": "add_water", "params": {"amount_ml": ml}}


# ------------------------------------------------------------ execution gate
def test_gate_requires_critic_and_user_approval(khichdi):
    fp = plan_fingerprint(khichdi)
    with pytest.raises(ExecutionBlocked):
        Controller(khichdi, [], ExecutionApproval(fp, False, True))
    with pytest.raises(ExecutionBlocked):
        Controller(khichdi, [], ExecutionApproval(fp, True, False))


def test_gate_rejects_plan_changed_after_approval(khichdi):
    fp = plan_fingerprint(khichdi)
    edited = copy.deepcopy(khichdi)
    edited["commands"][5]["params"]["temperature_c"] = 90
    with pytest.raises(ExecutionBlocked, match="changed"):
        Controller(edited, [], ExecutionApproval(fp, True, True))


def test_python_rejection_blocks_even_with_both_approvals(khichdi):
    bad = copy.deepcopy(khichdi)
    bad["commands"][5]["params"]["temperature_c"] = 300
    with pytest.raises(ExecutionBlocked, match="Python validation"):
        Controller(bad, [], ExecutionApproval(plan_fingerprint(bad), True, True))


def test_allergy_is_enforced_by_controller_itself(khichdi):
    with pytest.raises(ExecutionBlocked):
        Controller(khichdi, ["dairy"], ExecutionApproval(plan_fingerprint(khichdi), True, True))


# --------------------------------------------------- sequential execution (AT-06)
def test_commands_run_in_order_each_id_once(controller, khichdi):
    controller.start()
    run_until(controller, lambda c: c.status == Status.COMPLETED)
    executed = [e.message.split(":")[0] for e in controller.log if e.message[:1] == "c" and ":" in e.message[:5]]
    assert executed == [c["id"] for c in khichdi["commands"]]
    assert len(set(executed)) == len(executed)
    assert controller.sim.state.burner_on is False


def test_repeated_advance_never_duplicates_a_command(controller):
    controller.start()
    for _ in range(50):
        controller.advance(7)
    ids = [e.message.split(":")[0] for e in controller.log if e.message.startswith("c") and ":" in e.message[:5]]
    assert len(ids) == len(set(ids))


def test_simulation_values_change(controller):
    controller.start()
    controller.advance(60)
    snap = controller.snapshot()
    assert snap["temp_c"] > 25 and snap["water_ml"] > 0 and snap["burner_on"]


# -------------------------------------------------------------- controls
def test_pause_freezes_progress_and_resume_needs_safe_state(controller):
    controller.start()
    controller.advance(30)
    controller.pause()
    t = controller.sim.state.sim_time_s
    controller.advance(100)
    assert controller.sim.state.sim_time_s == t and controller.status == Status.PAUSED
    assert controller.resume() and controller.status == Status.RUNNING


def test_stop_ends_session_with_heating_off(controller):
    controller.start()
    controller.advance(60)
    controller.stop()
    assert controller.status == Status.STOPPED and not controller.sim.state.burner_on
    controller.advance(100)
    assert controller.status == Status.STOPPED


def test_speed_options_and_default(controller):
    assert controller.speed == 10
    for s in (1, 5, 10):
        controller.set_speed(s)
        assert controller.speed == s
    with pytest.raises(ValueError):
        controller.set_speed(2)


def test_realtime_advance_scales_with_speed(khichdi):
    now = [0.0]
    ctrl = Controller(khichdi, [], ExecutionApproval(plan_fingerprint(khichdi), True, True), clock=lambda: now[0])
    ctrl.start()
    ctrl.set_speed(5)
    now[0] = 1.0
    ctrl.advance_realtime()
    assert ctrl.sim.state.sim_time_s == 5.0


# --------------------------------------------------- temperature spike (AT-07)
def test_temperature_above_250_triggers_shutoff_pause_critical_fault(controller):
    controller.start()
    controller.advance(40)
    assert controller.sim.state.burner_on
    controller.inject_fault(C.FAULT_TEMP_SPIKE)
    f = controller.fault
    assert controller.status == Status.FAULT_PAUSED
    assert controller.sim.state.burner_on is False
    assert f.fault_type == C.FAULT_TEMP_SPIKE and f.severity == "critical"
    controller.advance(100)  # paused: nothing moves
    assert controller.status == Status.FAULT_PAUSED


def test_exactly_250_is_not_a_fault(controller):
    controller.start()
    controller.sim.state.temp_c = 250.0
    assert controller.check_safety() is False


# ------------------------------------------------------------ low water (AT-08)
def test_water_below_100_switches_heating_off_and_pauses(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_LOW_WATER)
    assert controller.status == Status.FAULT_PAUSED
    assert controller.sim.state.burner_on is False
    assert controller.fault.fault_type == C.FAULT_LOW_WATER


def test_natural_evaporation_fault_is_detected_not_ignored():
    plan = tiny_plan([
        {"id": "c1", "command": "add_water", "params": {"amount_ml": 120}},
        {"id": "c2", "command": "set_temperature", "params": {"temperature_c": 250}},
        {"id": "c3", "command": "wait", "params": {"seconds": 5}},
        {"id": "c4", "command": "burner_off", "params": {"reason": "done"}},
    ])
    ctrl = make_controller(plan)  # 5 s at <250 C does not dry the pot -> valid
    ctrl.start()
    run_until(ctrl, lambda c: c.status == Status.COMPLETED)
    # Force a drying scenario on the simulator directly (bypassing preflight)
    ctrl2 = make_controller(plan)
    ctrl2.start()
    ctrl2.advance(3)
    ctrl2.sim.state.water_ml = 100.2
    ctrl2.sim.state.temp_c = 249
    ctrl2.advance(5)
    assert ctrl2.status == Status.FAULT_PAUSED and ctrl2.fault.fault_type == C.FAULT_LOW_WATER


# -------------------------------------------------- recovery (AT-09, AT-10)
def test_valid_recovery_is_applied_once_and_resume_is_allowed(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_LOW_WATER)
    assert not controller.can_resume()                       # resume gate before recovery
    out = controller.run_recovery(recovery(C.FAULT_LOW_WATER, water_cmd(300)))
    assert out.success and controller.fault.recovered
    assert controller.sim.state.burner_on is False           # heating still off until user resumes
    assert controller.can_resume()
    assert controller.resume() and controller.status == Status.RUNNING
    assert controller.sim.state.burner_on is True            # target restored by explicit resume
    assert controller.fault is None


def test_only_one_recovery_attempt_per_fault(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_LOW_WATER)
    calls = []

    def propose(ctx):
        calls.append(1)
        return RecoveryProposal(C.FAULT_LOW_WATER, "bad idea", water_cmd(5))   # leaves water < 100

    first = controller.run_recovery(propose)
    second = controller.run_recovery(propose)
    assert not first.success and not second.success
    assert len(calls) == 1
    assert "limit" in second.message.lower()
    assert controller.status == Status.FAULT_PAUSED and not controller.sim.state.burner_on
    assert controller.fault.needs_user_help and not controller.can_resume()


def test_unsuitable_ai_action_is_rejected_and_nothing_applied(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_TEMP_SPIKE)
    before = controller.sim.snapshot()
    bad = {"id": "r1", "command": "add_ingredient", "params": {"ingredient": "salt", "quantity": 1, "unit": "tsp"}}
    out = controller.run_recovery(recovery(C.FAULT_TEMP_SPIKE, bad))
    assert not out.success and "rejected" in out.message
    assert controller.sim.snapshot()["sim_time_s"] == before["sim_time_s"]
    assert controller.status == Status.FAULT_PAUSED and controller.fault.needs_user_help


def test_recovery_for_wrong_fault_type_is_rejected(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_LOW_WATER)
    out = controller.run_recovery(recovery(C.FAULT_TEMP_SPIKE, water_cmd(300)))
    assert not out.success


def test_gemini_failure_during_recovery_takes_no_action(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_LOW_WATER)

    def boom(ctx):
        raise AIServiceError("timeout")

    out = controller.run_recovery(boom)
    assert not out.success and "user help" in out.message
    assert controller.status == Status.FAULT_PAUSED and not controller.sim.state.burner_on
    assert controller.sim.state.water_ml < C.LOW_WATER_ML       # nothing improvised


def test_temp_spike_recovery_by_cooling_wait(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_TEMP_SPIKE)
    cool = {"id": "r1", "command": "wait", "params": {"seconds": 120}}
    out = controller.run_recovery(recovery(C.FAULT_TEMP_SPIKE, cool))
    assert out.success and controller.sim.state.temp_c <= C.MAX_TEMP_C


def test_ineffective_recovery_keeps_paused_and_asks_for_help(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_TEMP_SPIKE)
    short = {"id": "r1", "command": "wait", "params": {"seconds": 5}}      # not enough cooling
    out = controller.run_recovery(recovery(C.FAULT_TEMP_SPIKE, short))
    assert not out.success and controller.fault.needs_user_help
    assert controller.status == Status.FAULT_PAUSED and not controller.can_resume()
    # user can still help manually (validated, not an AI attempt)
    assert controller.apply_user_intervention({"id": "u1", "command": "wait", "params": {"seconds": 120}}).success
    assert controller.can_resume()


def test_resume_blocked_while_unsafe(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_LOW_WATER)
    assert controller.resume() is False and controller.status == Status.FAULT_PAUSED


def test_new_fault_gets_its_own_recovery_attempt(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_LOW_WATER)
    assert controller.run_recovery(recovery(C.FAULT_LOW_WATER, water_cmd(300))).success
    controller.resume()
    controller.inject_fault(C.FAULT_LOW_WATER)
    assert controller.can_attempt_recovery()
    assert controller.run_recovery(recovery(C.FAULT_LOW_WATER, water_cmd(300, "r2"))).success


def test_session_ends_cleanly_after_recovery(controller):
    controller.start()
    controller.advance(40)
    controller.inject_fault(C.FAULT_LOW_WATER)
    controller.run_recovery(recovery(C.FAULT_LOW_WATER, water_cmd(300)))
    controller.resume()
    run_until(controller, lambda c: c.status == Status.COMPLETED)
    assert not controller.sim.state.burner_on
