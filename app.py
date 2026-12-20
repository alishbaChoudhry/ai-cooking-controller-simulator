"""Streamlit UI for the AI-Powered Automatic Cooking Controller and Live Simulator.

Flow (PRD section 5): User -> Planner -> Critic -> Approval -> Controller -> Simulator -> Dashboard.
This file contains UI code only. Every safety decision lives in ``cooking_controller``.
"""
from __future__ import annotations

import copy
import json
from typing import Any

import pandas as pd
import streamlit as st

from cooking_controller import constants as C
from cooking_controller.config import load_settings
from cooking_controller.controller import (
    Controller,
    ExecutionApproval,
    Status,
)
from cooking_controller.critic import Critic
from cooking_controller.errors import ExecutionBlocked
from cooking_controller.gemini_client import GeminiClient, SimulatedOutageClient
from cooking_controller.planner import Planner
from cooking_controller.recovery import RecoveryAgent
from cooking_controller.schemas import UserProfile, parse_list, plan_fingerprint, validate_profile
from cooking_controller.validation import validate_plan

st.set_page_config(page_title="AI Cooking Controller", page_icon="🍲", layout="wide")

S = st.session_state
SETTINGS = load_settings()

STATUS_TEXT = {
    Status.IDLE: "⚪ IDLE",
    Status.READY: "🔵 READY",
    Status.RUNNING: "🟢 RUNNING",
    Status.PAUSED: "⏸️ PAUSED",
    Status.FAULT_PAUSED: "🛑 FAULT - PAUSED",
    Status.COMPLETED: "✅ COMPLETED",
    Status.STOPPED: "⏹️ STOPPED",
}

DEFAULT_STATE: dict[str, Any] = {
    "profile": None,
    "plan": None,
    "original_plan": None,
    "plan_source": None,
    "plan_messages": [],
    "plan_error": None,
    "critic_report": None,
    "approved_hash": None,
    "controller": None,
    "last_recovery": None,
    "notice": None,
    "edit_version": 0,
}
for _key, _val in DEFAULT_STATE.items():
    S.setdefault(_key, copy.deepcopy(_val))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def _gemini(api_key: str, model: str) -> GeminiClient:
    return GeminiClient(api_key, model)


def get_llm():
    """Return the active LLM client (real Gemini, or the outage simulator for AT-12)."""
    if S.get("outage"):
        return SimulatedOutageClient()
    return _gemini(SETTINGS.api_key, SETTINGS.model)


def reset_session() -> None:
    for key, val in DEFAULT_STATE.items():
        S[key] = copy.deepcopy(val)


def gate_passed() -> bool:
    """Critic approved + Python valid for the CURRENT plan content."""
    rep, plan = S.critic_report, S.plan
    return bool(rep and plan is not None and rep.plan_hash == plan_fingerprint(plan) and rep.approved)


def user_approved() -> bool:
    return S.plan is not None and S.approved_hash == plan_fingerprint(S.plan)


def run_review() -> None:
    """(Re)run Critic review for the current plan; any change requires fresh approval."""
    S.approved_hash = None
    critic = Critic(get_llm(), allow_offline_bypass=SETTINGS.offline_demo)
    S.critic_report = critic.review(S.plan, S.profile)


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
def cb_create_plan(choice: str, custom_dish: str, ingredients: str, prefs: str, servings: int, allergies: str) -> None:
    planner = Planner(get_llm())
    dish = custom_dish.strip() if choice == "__other__" else dict((r[0], r[1]) for r in planner.list_recipes())[choice]
    profile = UserProfile(
        dish=dish,
        ingredients=parse_list(ingredients),
        preferences=prefs.strip(),
        servings=int(servings),
        allergies=parse_list(allergies),
    )
    problems = validate_profile(profile)
    if choice == "__other__" and not custom_dish.strip():
        problems.append("Type the name of the dish you want Gemini to plan.")
    if problems:
        S.notice = ("error", "\n\n".join(problems))
        return

    S.edit_version += 1
    S.approved_hash = None
    S.critic_report = None
    S.last_recovery = None
    S.profile = profile
    result = planner.generate(profile) if choice == "__other__" else planner.from_predefined(choice, profile)
    S.plan_source = result.source
    S.plan_messages = result.messages
    S.plan_error = result.error
    S.plan = result.plan
    S.original_plan = copy.deepcopy(result.plan)
    S.notice = None
    if result.plan is not None:
        run_review()


def cb_apply_edits() -> None:
    v = S.edit_version
    try:
        S.plan = frames_to_plan(
            S.plan,
            S.get(f"df_ing_{v}"), S.get(f"df_sub_{v}"), S.get(f"df_step_{v}"), S.get(f"df_cmd_{v}"),
            int(S.get(f"ed_serv_{v}", S.plan["servings"])), S.get(f"ed_decl_{v}", ""),
        )
    except Exception as exc:  # malformed editor content must never crash or execute
        S.notice = ("error", f"Could not read your edits: {exc}")
        return
    S.edit_version += 1
    run_review()
    S.notice = ("info", "Edits applied. Python revalidated the plan and it needs fresh approval.")


def cb_reset_plan() -> None:
    S.plan = copy.deepcopy(S.original_plan)
    S.edit_version += 1
    run_review()


def cb_approve() -> None:
    if gate_passed():
        S.approved_hash = plan_fingerprint(S.plan)


def cb_start() -> None:
    plan = S.plan
    fp = plan_fingerprint(plan)
    approval = ExecutionApproval(fp, bool(S.critic_report and S.critic_report.approved), S.approved_hash == fp)
    try:
        ctrl = Controller(plan, S.profile.allergies, approval)
        ctrl.set_speed(int(S.get("speed", C.DEFAULT_SPEED)))
        ctrl.start()
    except ExecutionBlocked as exc:
        S.notice = ("error", f"Execution blocked: {exc}")
        return
    S.controller = ctrl
    S.last_recovery = None
    S.notice = None


def cb_pause() -> None:
    S.controller.pause()


def cb_resume() -> None:
    S.controller.resume()


def cb_stop() -> None:
    S.controller.stop()


def cb_inject(fault_type: str) -> None:
    S.controller.inject_fault(fault_type)


def cb_recovery() -> None:
    agent = RecoveryAgent(get_llm())
    S.last_recovery = S.controller.run_recovery(agent.propose)


def cb_recheck() -> None:
    S.controller.recheck_sensors()


def cb_manual_water(amount: float) -> None:
    cmd = {"id": "u1", "command": C.CMD_ADD_WATER, "params": {"amount_ml": amount}}
    S.last_recovery = S.controller.apply_user_intervention(cmd)


def cb_manual_cool(seconds: int) -> None:
    cmd = {"id": "u2", "command": C.CMD_WAIT, "params": {"seconds": int(seconds)}}
    S.last_recovery = S.controller.apply_user_intervention(cmd)


# --------------------------------------------------------------------------- #
# Plan <-> editor conversion
# --------------------------------------------------------------------------- #
def _py(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value.item() if hasattr(value, "item") else value


def _records(df: Any) -> list[dict[str, Any]]:
    if df is None:
        return []
    rows = []
    for rec in df.to_dict("records"):
        rec = {k: _py(v) for k, v in rec.items()}
        if all(v in (None, "") for v in rec.values()):
            continue
        rows.append(rec)
    return rows


def plan_to_frames(plan: dict[str, Any]) -> dict[str, pd.DataFrame]:
    return {
        "ing": pd.DataFrame(plan["ingredients"], columns=["name", "quantity", "unit"]),
        "sub": pd.DataFrame(plan["substitutions"], columns=["original", "replacement"]),
        "step": pd.DataFrame(
            [{**s, "command_ids": ", ".join(s["command_ids"])} for s in plan["steps"]],
            columns=["step", "title", "instruction", "command_ids"],
        ),
        "cmd": pd.DataFrame(
            [{"id": c["id"], "command": c["command"], "params": json.dumps(c["params"])} for c in plan["commands"]],
            columns=["id", "command", "params"],
        ),
    }


def frames_to_plan(base, ing_df, sub_df, step_df, cmd_df, servings: int, declarations: str) -> dict[str, Any]:
    """Build a candidate plan from the editors. It is NOT trusted: Python revalidates it."""
    plan = copy.deepcopy(base)
    plan["servings"] = servings
    plan["allergy_declarations"] = parse_list(declarations)
    plan["ingredients"] = [
        {"name": r.get("name"), "quantity": r.get("quantity"), "unit": r.get("unit")} for r in _records(ing_df)
    ]
    plan["substitutions"] = [
        {"original": r.get("original"), "replacement": r.get("replacement")} for r in _records(sub_df)
    ]
    plan["steps"] = [
        {
            "step": r.get("step"),
            "title": r.get("title"),
            "instruction": r.get("instruction"),
            "command_ids": parse_list(r.get("command_ids") or ""),
        }
        for r in _records(step_df)
    ]
    commands = []
    for r in _records(cmd_df):
        raw = r.get("params")
        try:
            params = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            params = raw  # left invalid on purpose; validation will reject it
        commands.append({"id": r.get("id"), "command": r.get("command"), "params": params})
    plan["commands"] = commands
    return plan


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar() -> None:
    with st.sidebar:
        st.header("🍲 Cooking Controller")
        st.caption("Gemini suggests. Python validates and controls.")
        if SETTINGS.has_api_key:
            st.success(f"Gemini configured ({SETTINGS.model})")
        else:
            st.warning("Gemini API key not set. Planning falls back to predefined recipes; the Critic cannot approve.")
        if SETTINGS.offline_demo:
            st.error("OFFLINE DEMO MODE is ON: the Gemini Critic gate is bypassed. Python validation and user approval still apply.")

        st.toggle("Simulate Gemini outage (test AT-12)", key="outage",
                  help="Every Gemini call fails, to demonstrate the safe fallback behaviour.")

        ctrl: Controller | None = S.controller
        if ctrl is not None:
            st.divider()
            st.subheader("Fault injection (testing)")
            can_inject = ctrl.status in (Status.RUNNING, Status.PAUSED)
            st.button("🔥 Inject Temperature Spike", on_click=cb_inject, args=(C.FAULT_TEMP_SPIKE,),
                      disabled=not can_inject, width="stretch")
            st.button("💧 Inject Low Water", on_click=cb_inject, args=(C.FAULT_LOW_WATER,),
                      disabled=not can_inject, width="stretch")
        st.divider()
        st.button("🔄 New session / reset", on_click=reset_session, width="stretch")
        st.caption(C.DISCLAIMER)


# --------------------------------------------------------------------------- #
# Section 1: request form
# --------------------------------------------------------------------------- #
def render_form() -> None:
    st.subheader("1. What would you like to cook?")
    planner = Planner(None)
    recipes = planner.list_recipes()
    options = [r[0] for r in recipes] + ["__other__"]
    names = {r[0]: f"{r[1]} (predefined)" for r in recipes}
    names["__other__"] = "Another dish (generate with Gemini)"

    c1, c2 = st.columns(2)
    with c1:
        choice = st.selectbox("Dish", options, format_func=lambda o: names[o], key="f_choice")
        custom = ""
        if choice == "__other__":
            custom = st.text_input("Dish name *", placeholder="e.g. Vegetable pulao", key="f_custom")
        servings = st.number_input("Servings (1 to 6) *", min_value=C.MIN_SERVINGS, max_value=C.MAX_SERVINGS,
                                   value=2, step=1, key="f_servings")
        allergies = st.text_input("Allergies (comma separated)", placeholder="e.g. peanut, dairy", key="f_allergies")
    with c2:
        ingredients = st.text_area("Available ingredients * (comma or line separated)", height=130,
                                   placeholder="rice, moong dal, onion, tomato, ghee, cumin seeds, turmeric", key="f_ingredients")
        prefs = st.text_input("Taste preferences", placeholder="e.g. mild, less spicy", key="f_prefs")

    st.button("Create cooking plan", type="primary", on_click=cb_create_plan,
              args=(choice, custom, ingredients, prefs, servings, allergies))


# --------------------------------------------------------------------------- #
# Section 2: plan review
# --------------------------------------------------------------------------- #
def render_report() -> None:
    rep = S.critic_report
    st.markdown("**Critic review**")
    if rep is None:
        st.info("No review yet.")
        return
    py = rep.python_result
    if py.ok:
        st.success("✅ Python validation: PASSED (schema, ingredients, allergies, limits, command whitelist, pre-flight simulation)")
    else:
        st.error("❌ Python validation: REJECTED. Nothing can run until this is fixed.")
        for e in py.errors:
            st.markdown(f"- {e}")
    for w in py.warnings:
        st.warning(w)

    if rep.bypassed:
        st.warning("⚠️ Gemini Critic: BYPASSED (offline demo mode).")
    elif rep.gemini_error:
        st.error(f"❌ Gemini Critic: no approval. {rep.gemini_error}")
    elif rep.gemini_approved is True:
        st.success("✅ Gemini Critic: APPROVED")
    elif rep.gemini_approved is False:
        st.error("❌ Gemini Critic: REJECTED")
    else:
        st.info("Gemini Critic: no verdict (skipped because Python validation failed).")
    if rep.gemini_summary:
        st.caption(rep.gemini_summary)
    for issue in rep.gemini_issues:
        st.markdown(f"- {issue}")
    if not rep.approved and py.ok:
        st.button("Retry Critic review", on_click=run_review)


def render_editors() -> None:
    plan = S.plan
    v = S.edit_version
    frames = plan_to_frames(plan)
    st.caption(
        "Edit anything, then press **Apply edits**. Python revalidates every edit, the Critic reviews again, "
        "and you must approve again. Allowed commands: " + ", ".join(C.ALLOWED_COMMANDS) + "."
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        st.number_input("Servings", min_value=C.MIN_SERVINGS, max_value=C.MAX_SERVINGS, value=int(plan["servings"]),
                        step=1, key=f"ed_serv_{v}")
    with c2:
        st.text_input("Allergens this recipe contains (comma separated)", value=", ".join(plan["allergy_declarations"]),
                      key=f"ed_decl_{v}")
    st.markdown("Ingredients")
    S[f"df_ing_{v}"] = st.data_editor(frames["ing"], num_rows="dynamic", key=f"ed_ing_{v}", width="stretch", hide_index=True)
    st.markdown("Substitutions")
    S[f"df_sub_{v}"] = st.data_editor(frames["sub"], num_rows="dynamic", key=f"ed_sub_{v}", width="stretch", hide_index=True)
    st.markdown("Steps")
    S[f"df_step_{v}"] = st.data_editor(frames["step"], num_rows="dynamic", key=f"ed_step_{v}", width="stretch", hide_index=True)
    st.markdown("Commands (params are JSON, e.g. `{\"temperature_c\": 100}`)")
    S[f"df_cmd_{v}"] = st.data_editor(frames["cmd"], num_rows="dynamic", key=f"ed_cmd_{v}", width="stretch", hide_index=True)
    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Apply edits & re-review", type="primary", on_click=cb_apply_edits)
    b2.button("Reset to original plan", on_click=cb_reset_plan)


def render_plan_section() -> None:
    plan = S.plan
    st.subheader("2. Plan, Critic review and approval")
    for msg in S.plan_messages:
        (st.warning if S.plan_source == "fallback" else st.info)(msg)
    if plan is None:
        if S.plan_error:
            st.error(S.plan_error)
        return

    st.markdown(f"### {plan['recipe_name']}  ·  serves {plan['servings']}")
    st.write(plan["description"])
    if plan["allergy_declarations"]:
        st.caption("Contains: " + ", ".join(plan["allergy_declarations"]))

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Ingredients**")
        st.dataframe(pd.DataFrame(plan["ingredients"]), hide_index=True, width="stretch")
        st.markdown("**Steps**")
        by_id = {c["id"]: c for c in plan["commands"]}
        for step in plan["steps"]:
            with st.expander(f"Step {step['step']}: {step['title']}"):
                st.write(step["instruction"])
                for cid in step["command_ids"]:
                    c = by_id.get(cid)
                    if c:
                        st.code(f"{cid}  {c['command']}  {json.dumps(c['params'])}", language="text")
    with right:
        render_report()

    with st.expander("✏️ Edit plan (every edit is revalidated and needs a fresh approval)"):
        render_editors()

    st.markdown("**Approval**")
    a1, a2, _ = st.columns([1, 1, 3])
    a1.button("✅ Approve plan", on_click=cb_approve, disabled=not gate_passed() or user_approved(),
              help="Enabled only when Python validation passed and the Gemini Critic approved this exact plan.")
    a2.button("▶️ Start simulation", type="primary", on_click=cb_start, disabled=not (gate_passed() and user_approved()))
    if user_approved():
        st.success("You approved this exact plan. Any edit will withdraw the approval.")
    elif not gate_passed():
        st.info("Approval is locked until Python validation passes and the Gemini Critic approves.")


# --------------------------------------------------------------------------- #
# Section 3: simulation
# --------------------------------------------------------------------------- #
def draw_dashboard(ctrl: Controller) -> None:
    snap = ctrl.snapshot()
    status = Status(snap["status"])
    st.markdown(f"## Status: {STATUS_TEXT[status]}")

    m = st.columns(6)
    m[0].metric("Temperature", f"{snap['temp_c']:.1f} °C", f"target {snap['target_temp_c']:.0f} °C", delta_color="off")
    m[1].metric("Water", f"{snap['water_ml']:.0f} ml", f"min {C.LOW_WATER_ML} ml", delta_color="off")
    m[2].metric("Stirring", f"{snap['stir_rpm']} RPM")
    m[3].metric("Burner", "ON 🔥" if snap["burner_on"] else "OFF")
    step_txt = f"{snap['step_number']}/{snap['total_steps']}" if snap["step_number"] else "-"
    m[4].metric("Current step", step_txt, snap["step_title"] or "", delta_color="off")
    m[5].metric("Sim time", f"{snap['sim_time_s']:.0f} s", f"{snap['speed']}x speed", delta_color="off")
    st.progress(min(1.0, snap["commands_done"] / max(1, snap["total_commands"])),
                text=f"Commands executed: {snap['commands_done']}/{snap['total_commands']}")

    hist = pd.DataFrame(list(ctrl.history))
    if len(hist) > 1:
        g1, g2 = st.columns(2)
        g1.caption("Temperature (°C) over simulated time")
        g1.line_chart(hist, x="time_s", y="temperature_c", height=170)
        g2.caption("Water level (ml) over simulated time")
        g2.line_chart(hist, x="time_s", y="water_ml", height=170)

    st.markdown("**Log**")
    rows = [{"t (s)": round(e.sim_time_s), "level": e.level.upper(), "event": e.message} for e in reversed(ctrl.log)]
    st.dataframe(pd.DataFrame(rows[:60]), hide_index=True, width="stretch", height=230)


def render_live(ctrl: Controller) -> None:
    run_every = 1.0 if ctrl.status == Status.RUNNING else None

    @st.fragment(run_every=run_every)
    def _live() -> None:
        before = ctrl.status
        if before == Status.RUNNING:
            ctrl.advance_realtime()
        draw_dashboard(ctrl)
        if ctrl.status != before:
            st.rerun()  # fault / completion: refresh controls and panels

    _live()


def render_controls(ctrl: Controller) -> None:
    c = st.columns([1, 1, 1, 3])
    c[0].button("⏸️ Pause", on_click=cb_pause, disabled=ctrl.status != Status.RUNNING, width="stretch")
    c[1].button("▶️ Resume", on_click=cb_resume, disabled=not ctrl.can_resume(), width="stretch",
                help="Enabled only after a sensor recheck confirms safe conditions.")
    c[2].button("⏹️ Stop", on_click=cb_stop, disabled=ctrl.status in (Status.COMPLETED, Status.STOPPED),
                width="stretch")
    with c[3]:
        speed = st.radio("Simulation speed", list(C.SPEED_OPTIONS), index=list(C.SPEED_OPTIONS).index(C.DEFAULT_SPEED),
                         format_func=lambda s: f"{s}x", horizontal=True, key="speed")
    ctrl.set_speed(int(speed))


def render_fault_panel(ctrl: Controller) -> None:
    fault = ctrl.fault
    if ctrl.status != Status.FAULT_PAUSED or fault is None:
        return
    st.error(f"🛑 {fault.severity.upper()} FAULT: {fault.label}\n\n{fault.message}")
    st.markdown("**Safety action taken by Python:** burner OFF, session PAUSED.")

    st.markdown("**Recovery**")
    r1, r2 = st.columns(2)
    r1.button("🤖 Ask Recovery Agent (one attempt only)", on_click=cb_recovery,
              disabled=not ctrl.can_attempt_recovery(), width="stretch")
    r2.button("🔎 Recheck sensors", on_click=cb_recheck, width="stretch")

    out = S.last_recovery
    if out is not None:
        (st.success if out.success else st.warning)(out.message)
        if out.explanation:
            st.caption(f"Recovery Agent explanation: {out.explanation}")
        if out.command:
            st.code(json.dumps(out.command), language="json")

    if fault.needs_user_help:
        st.warning("🙋 User help needed. The system stays paused with the burner off. You can apply a manual "
                   "action below (validated by Python) or stop the session.")
        m1, m2 = st.columns(2)
        with m1:
            amount = st.number_input("Add water (ml)", min_value=1, max_value=C.WATER_CAPACITY_ML, value=300, step=50)
            st.button("Add water", on_click=cb_manual_water, args=(float(amount),))
        with m2:
            secs = st.number_input("Cool down (seconds, burner off)", min_value=1, max_value=C.RECOVERY_MAX_WAIT_S,
                                   value=60, step=10)
            st.button("Cool down", on_click=cb_manual_cool, args=(int(secs),))
    if ctrl.can_resume():
        st.success("Sensors are safe. Press **Resume** when you are ready.")


def render_simulation() -> None:
    ctrl: Controller = S.controller
    st.subheader("3. Live simulation")
    render_controls(ctrl)
    render_fault_panel(ctrl)
    render_live(ctrl)
    with st.expander("Approved plan (read-only)"):
        st.json(ctrl.plan)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    render_sidebar()
    st.title("🍲 AI-Powered Automatic Cooking Controller and Live Simulator")
    st.caption("Software-only prototype. " + C.DISCLAIMER)

    if S.notice:
        kind, text = S.notice
        {"error": st.error, "info": st.info}.get(kind, st.info)(text)

    if S.controller is not None:
        render_simulation()
        return
    render_form()
    st.divider()
    render_plan_section()


main()
