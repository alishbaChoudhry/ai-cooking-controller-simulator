"""Controller: final authority over execution and safety (PRD sections 5 and 8.2).

Hard-coded behaviour implemented here, independent of anything Gemini says:

* **Execution gate** - refuses to run unless the plan passed Gemini Critic review,
  passes Python validation again, and the user approved this exact plan content.
* **Whitelist** - every command is re-validated immediately before it runs.
* **Run once** - each command id executes at most once (safe across Streamlit reruns).
* **250 °C emergency** - temperature above ``MAX_TEMP_C`` => burner off, pause, critical fault.
* **Low water** - water below ``LOW_WATER_ML`` => heating off, pause.
* **Single recovery attempt** - one AI recovery attempt per fault; any failure leaves the
  system paused with the burner off and asks the user to intervene.
* **Resume gate** - resume only after a sensor recheck is safe AND the user presses Resume.
"""
from __future__ import annotations

import copy
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from . import constants as C
from .errors import AIServiceError, ExecutionBlocked, SimulatorError
from .schemas import RecoveryProposal, plan_fingerprint, validate_command
from .simulator import Simulator
from .validation import (
    describe_recovery_rules,
    validate_plan,
    validate_recovery_action,
    validate_recovery_proposal,
)


class Status(str, Enum):
    IDLE = "idle"
    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    FAULT_PAUSED = "fault_paused"
    COMPLETED = "completed"
    STOPPED = "stopped"


FINISHED = (Status.COMPLETED, Status.STOPPED)

FAULT_LABELS = {
    C.FAULT_TEMP_SPIKE: "Temperature Spike",
    C.FAULT_LOW_WATER: "Low Water",
}


@dataclass(frozen=True)
class ExecutionApproval:
    """Evidence that the execution gate was satisfied for ONE exact plan."""

    plan_hash: str
    critic_approved: bool
    user_approved: bool


@dataclass
class LogEntry:
    sim_time_s: float
    level: str       # info | warning | error | critical
    message: str


@dataclass
class Fault:
    fault_id: int
    fault_type: str
    severity: str
    message: str
    detected_at_s: float
    recovery_attempted: bool = False
    recovered: bool = False          # sensor recheck confirmed safe conditions
    needs_user_help: bool = False
    recovery_outcome: str = ""

    @property
    def label(self) -> str:
        return FAULT_LABELS.get(self.fault_type, self.fault_type)


@dataclass
class SensorCheck:
    safe: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class RecoveryOutcome:
    success: bool
    message: str
    explanation: str = ""
    command: dict[str, Any] | None = None


class Controller:
    """Executes an approved plan on the simulator and enforces every safety rule."""

    def __init__(
        self,
        plan: dict[str, Any],
        allergies: list[str],
        approval: ExecutionApproval,
        simulator: Simulator | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # ---- execution gate (never bypassable by AI output) ----
        if not (approval.critic_approved and approval.user_approved):
            raise ExecutionBlocked("Plan needs Critic approval and explicit user approval before it can run.")
        if approval.plan_hash != plan_fingerprint(plan):
            raise ExecutionBlocked("The plan changed after it was approved. Review and approve it again.")
        result = validate_plan(plan, allergies)
        if not result.ok:
            raise ExecutionBlocked("Python validation failed: " + " | ".join(result.errors))

        self.plan = copy.deepcopy(plan)
        self.allergies = list(allergies)
        self.commands: list[dict[str, Any]] = self.plan["commands"]
        self._plan_ids = {c["id"] for c in self.commands}
        self._step_of: dict[str, dict[str, Any]] = {
            cid: step for step in self.plan["steps"] for cid in step["command_ids"]
        }
        self.sim = simulator or Simulator()
        self._clock = clock
        self._lock = threading.RLock()

        self.status = Status.READY
        self.speed = C.DEFAULT_SPEED
        self.executed_ids: set[str] = set()      # run-once guard (survives Streamlit reruns)
        self.recovery_ids: set[str] = set()
        self._idx = 0
        self._wait_remaining: float | None = None
        self._acc = 0.0
        self._last_wall: float | None = None
        self._saved_target_c = 0.0
        self._fault_counter = 0
        self.fault: Fault | None = None
        self.fault_history: list[Fault] = []
        self.log: deque[LogEntry] = deque(maxlen=500)
        self.history: deque[dict[str, float]] = deque(maxlen=2000)
        self._last_sample_t = -1e9
        self._record_history(force=True)
        self._log("info", f"Plan '{self.plan['recipe_name']}' approved and loaded ({len(self.commands)} commands).")

    # ------------------------------------------------------------------ helpers
    def _log(self, level: str, message: str) -> None:
        self.log.append(LogEntry(self.sim.state.sim_time_s, level, message))

    def _record_history(self, force: bool = False) -> None:
        s = self.sim.state
        if force or s.sim_time_s - self._last_sample_t >= 5.0:
            self._last_sample_t = s.sim_time_s
            self.history.append(
                {"time_s": round(s.sim_time_s, 1), "temperature_c": round(s.temp_c, 1), "water_ml": round(s.water_ml, 1)}
            )

    def _sensors(self) -> SensorCheck:
        """Read-only sensor evaluation using the hard-coded limits."""
        s = self.sim.state
        reasons: list[str] = []
        if s.temp_c > C.MAX_TEMP_C:
            reasons.append(f"Temperature {s.temp_c:.0f} °C is above {C.MAX_TEMP_C} °C.")
        if self.sim.water_monitoring() and s.water_ml < C.LOW_WATER_ML:
            reasons.append(f"Water {s.water_ml:.0f} ml is below {C.LOW_WATER_ML} ml.")
        return SensorCheck(not reasons, reasons)

    @property
    def current_command(self) -> dict[str, Any] | None:
        return self.commands[self._idx] if self._idx < len(self.commands) else None

    @property
    def current_step(self) -> dict[str, Any] | None:
        cmd = self.current_command
        if cmd is None:
            return None
        return self._step_of.get(cmd["id"])

    # ----------------------------------------------------------------- controls
    def set_speed(self, speed: int) -> None:
        if speed not in C.SPEED_OPTIONS:
            raise ValueError(f"Speed must be one of {C.SPEED_OPTIONS}.")
        with self._lock:
            self.speed = speed

    def start(self) -> None:
        with self._lock:
            if self.status != Status.READY:
                return
            self.status = Status.RUNNING
            self._last_wall = self._clock()
            self._log("info", "Simulation started.")

    def pause(self) -> None:
        with self._lock:
            if self.status == Status.RUNNING:
                self.status = Status.PAUSED
                self._log("info", "Paused by user. Progress is frozen.")

    def can_resume(self) -> bool:
        """Resume gate: a safe sensor recheck is required (and recovery for faults)."""
        with self._lock:
            if self.status == Status.PAUSED:
                return self._sensors().safe
            if self.status == Status.FAULT_PAUSED and self.fault is not None:
                return self.fault.recovered and self._sensors().safe
            return False

    def resume(self) -> bool:
        with self._lock:
            if not self.can_resume():
                self._log("warning", "Resume blocked: sensor recheck is not safe or the fault is not cleared.")
                return False
            if self.fault is not None:
                restore = self._saved_target_c
                self.fault_history.append(self.fault)
                self.fault = None
                if restore > 0:
                    self.sim.apply_command(
                        {"id": "resume", "command": C.CMD_SET_TEMPERATURE, "params": {"temperature_c": restore}}
                    )
                    self._log("info", f"Heating restored to {restore:.0f} °C by user resume.")
                self._saved_target_c = 0.0
            self.status = Status.RUNNING
            self._last_wall = self._clock()
            self._log("info", "Resumed by user after a safe sensor recheck.")
            return True

    def stop(self) -> None:
        with self._lock:
            if self.status in FINISHED:
                return
            self.sim.burner_off()
            self._wait_remaining = None
            self.status = Status.STOPPED
            self._log("info", "Session stopped by user. Heating is off.")

    # --------------------------------------------------------------- simulation
    def advance_realtime(self) -> None:
        """Advance by wall-clock time x speed (called from the live UI fragment)."""
        with self._lock:
            now = self._clock()
            if self.status != Status.RUNNING or self._last_wall is None:
                self._last_wall = now
                return
            dt = min(max(now - self._last_wall, 0.0), C.MAX_REAL_DT_S)
            self._last_wall = now
            self.advance(dt * self.speed)

    def advance(self, sim_seconds: float) -> None:
        """Advance simulated time in whole 1-second ticks (deterministic)."""
        with self._lock:
            if self.status != Status.RUNNING:
                return
            self._acc += max(0.0, sim_seconds)
            ticks = 0
            while self._acc >= 1.0 and self.status == Status.RUNNING and ticks < C.MAX_TICKS_PER_ADVANCE:
                self._acc -= 1.0
                self._tick()
                ticks += 1

    def _tick(self) -> None:
        if self._check_safety():          # safety is evaluated BEFORE anything else runs
            return
        self._execute_pending()
        if self.status != Status.RUNNING:
            return
        if self._check_safety():
            return
        self.sim.step(1.0)
        if self._wait_remaining is not None:
            self._wait_remaining -= 1.0
            if self._wait_remaining <= 0:
                self._wait_remaining = None
                self._idx += 1
        self._record_history()
        if self._check_safety():
            return
        if self._idx >= len(self.commands) and self._wait_remaining is None:
            self.sim.burner_off()
            self.status = Status.COMPLETED
            self._record_history(force=True)
            self._log("info", "Plan completed. Burner is off.")

    def _execute_pending(self) -> None:
        """Run instant commands in order until a Wait starts or the plan ends."""
        while (
            self.status == Status.RUNNING
            and self._wait_remaining is None
            and self._idx < len(self.commands)
        ):
            cmd = self.commands[self._idx]
            cid = cmd["id"]
            if cid in self.executed_ids:      # duplicate-execution guard
                self._log("warning", f"Skipped {cid}: already executed.")
                self._idx += 1
                continue
            errors = validate_command(cmd)     # re-validate at the last possible moment
            if errors:
                self._halt_on_bad_command(cid, errors)
                return
            self.executed_ids.add(cid)
            try:
                self.sim.apply_command(cmd)
            except SimulatorError as exc:
                self._halt_on_bad_command(cid, [str(exc)])
                return
            self._log("info", f"{cid}: {self._describe(cmd)}")
            if cmd["command"] == C.CMD_WAIT:
                self._wait_remaining = float(cmd["params"]["seconds"])
                return
            self._idx += 1

    def _halt_on_bad_command(self, cid: str, errors: list[str]) -> None:
        self.sim.burner_off()
        self._wait_remaining = None
        self.status = Status.STOPPED
        self._log("critical", f"Command {cid} rejected: {'; '.join(errors)}. Execution halted, heating off.")

    @staticmethod
    def _describe(cmd: dict[str, Any]) -> str:
        p = cmd["params"]
        name = cmd["command"]
        if name == C.CMD_SET_TEMPERATURE:
            return f"Set temperature to {p['temperature_c']} °C"
        if name == C.CMD_STIR:
            return f"Stir at {p['rpm']} RPM"
        if name == C.CMD_ADD_INGREDIENT:
            return f"Add {p['quantity']} {p['unit']} {p['ingredient']}"
        if name == C.CMD_ADD_WATER:
            return f"Add {p['amount_ml']} ml water"
        if name == C.CMD_WAIT:
            return f"Wait {p['seconds']} s"
        return f"Burner off ({p['reason']})"

    # ------------------------------------------------------------------- safety
    def _check_safety(self) -> bool:
        """Apply Python safety overrides. Returns True if a fault was raised."""
        if self.status not in (Status.RUNNING, Status.PAUSED):
            return False
        fault_type = self.sim.detect_fault()
        if fault_type is None:
            return False
        self._raise_fault(fault_type)
        return True

    def _raise_fault(self, fault_type: str) -> None:
        s = self.sim.state
        self._saved_target_c = s.target_temp_c
        self.sim.burner_off()                 # immediate, unconditional shutoff
        self._fault_counter += 1
        if fault_type == C.FAULT_TEMP_SPIKE:
            severity = "critical"
            message = (
                f"Temperature {s.temp_c:.0f} °C exceeded the {C.MAX_TEMP_C} °C limit. "
                "Burner switched off and cooking paused."
            )
        else:
            severity = "high"
            message = (
                f"Water level {s.water_ml:.0f} ml is below the {C.LOW_WATER_ML} ml minimum. "
                "Heating switched off and cooking paused."
            )
        self.fault = Fault(self._fault_counter, fault_type, severity, message, s.sim_time_s)
        self.status = Status.FAULT_PAUSED
        self._record_history(force=True)
        self._log("critical" if severity == "critical" else "error", f"{FAULT_LABELS[fault_type].upper()} FAULT: {message}")

    def check_safety(self) -> bool:
        with self._lock:
            return self._check_safety()

    def inject_fault(self, fault_type: str) -> bool:
        """Repeatable fault injection for testing/demo (PRD section 10)."""
        with self._lock:
            if self.status not in (Status.RUNNING, Status.PAUSED):
                return False
            if fault_type == C.FAULT_TEMP_SPIKE:
                self.sim.inject_temperature_spike()
            elif fault_type == C.FAULT_LOW_WATER:
                self.sim.inject_low_water()
            else:
                return False
            self._log("warning", f"TEST: {FAULT_LABELS[fault_type]} fault injected.")
            self._check_safety()
            return True

    def recheck_sensors(self) -> SensorCheck:
        """Explicit sensor recheck; marks the active fault cleared if conditions are safe."""
        with self._lock:
            check = self._sensors()
            if check.safe:
                self._log("info", "Sensor recheck: conditions are safe.")
                if self.status == Status.FAULT_PAUSED and self.fault is not None:
                    self.fault.recovered = True
            else:
                self._log("warning", "Sensor recheck: NOT safe - " + " ".join(check.reasons))
            return check

    # ----------------------------------------------------------------- recovery
    def recovery_context(self) -> dict[str, Any]:
        fault = self.fault
        return {
            "fault_type": fault.fault_type if fault else None,
            "fault_label": fault.label if fault else None,
            "fault_message": fault.message if fault else None,
            "state": self.sim.snapshot(),
            "limits": {
                "max_temp_c": C.MAX_TEMP_C,
                "low_water_ml": C.LOW_WATER_ML,
                "water_capacity_ml": C.WATER_CAPACITY_ML,
            },
            "rules": describe_recovery_rules(fault.fault_type) if fault else "",
            "recipe_name": self.plan["recipe_name"],
            "plan_command_ids": sorted(self._plan_ids),
        }

    def can_attempt_recovery(self) -> bool:
        with self._lock:
            return (
                self.status == Status.FAULT_PAUSED
                and self.fault is not None
                and not self.fault.recovery_attempted
            )

    def run_recovery(self, propose: Callable[[dict[str, Any]], RecoveryProposal]) -> RecoveryOutcome:
        """Make the single allowed AI recovery attempt for the active fault.

        The attempt is consumed BEFORE Gemini is called, so API failures, invalid
        proposals and ineffective actions all count. Whatever happens, the burner
        stays off and the status stays paused until the user resumes or stops.
        """
        with self._lock:
            fault = self.fault
            if self.status != Status.FAULT_PAUSED or fault is None:
                return RecoveryOutcome(False, "There is no active fault to recover.")
            if fault.recovery_attempted:
                fault.needs_user_help = True
                msg = (
                    f"Recovery limit reached: only {C.MAX_RECOVERY_ATTEMPTS_PER_FAULT} AI recovery attempt "
                    "is allowed per fault. Heating stays off - please intervene or stop the session."
                )
                self._log("warning", msg)
                return RecoveryOutcome(False, msg)
            fault.recovery_attempted = True

            try:
                proposal = propose(self.recovery_context())
            except AIServiceError as exc:
                return self._recovery_failed(fault, f"Recovery Agent unavailable ({exc}). No action was taken.")
            except Exception as exc:  # never let an agent bug cause improvised action
                return self._recovery_failed(fault, f"Recovery Agent error ({exc}). No action was taken.")

            errors = validate_recovery_proposal(
                proposal, fault.fault_type, self.sim.snapshot(), self._plan_ids | self.recovery_ids
            )
            if errors:
                explanation = getattr(proposal, "explanation", "")
                command = getattr(proposal, "command", None)
                return self._recovery_failed(
                    fault, "Python rejected the recovery proposal: " + " | ".join(errors), explanation, command
                )
            return self._apply_and_recheck(fault, proposal.command, proposal.explanation, "AI recovery")

    def apply_user_intervention(self, command: dict[str, Any]) -> RecoveryOutcome:
        """Manual user action after a failed recovery. Same validation, not an AI attempt."""
        with self._lock:
            fault = self.fault
            if self.status != Status.FAULT_PAUSED or fault is None:
                return RecoveryOutcome(False, "There is no active fault.")
            errors = validate_recovery_action(
                command, fault.fault_type, self.sim.snapshot(), self._plan_ids | self.recovery_ids
            )
            if errors:
                msg = "Action rejected by Python validation: " + " | ".join(errors)
                self._log("warning", msg)
                return RecoveryOutcome(False, msg, command=command)
            return self._apply_and_recheck(fault, command, "Manual user intervention.", "User intervention")

    def _apply_and_recheck(
        self, fault: Fault, command: dict[str, Any], explanation: str, source: str
    ) -> RecoveryOutcome:
        self.recovery_ids.add(command["id"])
        self._log("info", f"{source}: {self._describe(command)}. {explanation}")
        name, p = command["command"], command["params"]
        try:
            if name == C.CMD_BURNER_OFF:
                self.sim.burner_off()
                self._saved_target_c = 0.0
            elif name == C.CMD_SET_TEMPERATURE:
                # heating stays OFF during the fault; the new target is used only on resume
                self._saved_target_c = float(p["temperature_c"])
            elif name == C.CMD_WAIT:
                for _ in range(int(p["seconds"])):
                    self.sim.step(1.0)
                self._record_history(force=True)
            else:  # stir / add_water
                self.sim.apply_command(command)
        except SimulatorError as exc:
            return self._recovery_failed(fault, f"Action could not be applied: {exc}", explanation, command)

        check = self._sensors()
        if check.safe:
            fault.recovered = True
            fault.needs_user_help = False
            fault.recovery_outcome = f"{source} succeeded; sensor recheck is safe."
            self._log("info", f"{fault.recovery_outcome} You may resume.")
            return RecoveryOutcome(True, fault.recovery_outcome + " You may resume.", explanation, command)
        return self._recovery_failed(
            fault,
            "Action applied, but the sensor recheck is still unsafe: " + " ".join(check.reasons),
            explanation,
            command,
        )

    def _recovery_failed(
        self,
        fault: Fault,
        message: str,
        explanation: str = "",
        command: dict[str, Any] | None = None,
    ) -> RecoveryOutcome:
        self.sim.burner_off()
        fault.needs_user_help = True
        fault.recovery_outcome = message
        self._log("error", message + " Staying paused with the burner off - user help needed.")
        return RecoveryOutcome(False, message + " Staying paused with the burner off - user help needed.", explanation, command)

    # ---------------------------------------------------------------- reporting
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = self.sim.snapshot()
            step = self.current_step
            snap.update(
                status=self.status.value,
                speed=self.speed,
                step_number=step["step"] if step else None,
                step_title=step["title"] if step else None,
                total_steps=len(self.plan["steps"]),
                commands_done=len(self.executed_ids),
                total_commands=len(self.commands),
                waiting_s=self._wait_remaining,
            )
            return snap
