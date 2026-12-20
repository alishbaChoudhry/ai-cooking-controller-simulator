"""Deterministic cooker simulator (PRD section 9).

Pure Python, no randomness, no I/O. It models temperature, water level, stirring
speed, burner state and simulated time. It does NOT decide anything about safety
policy beyond reporting which fault condition currently holds; the Controller
owns every safety action.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from . import constants as C
from .errors import SimulatorError


@dataclass
class SimulatorState:
    temp_c: float = C.AMBIENT_TEMP_C
    target_temp_c: float = 0.0
    water_ml: float = 0.0
    stir_rpm: int = 0
    burner_on: bool = False
    water_loaded: bool = False          # becomes True once water has been added
    sim_time_s: float = 0.0
    ingredients: list[dict[str, Any]] = field(default_factory=list)


class Simulator:
    """Simulated cooker with simple, repeatable physics."""

    def __init__(self) -> None:
        self.state = SimulatorState()

    # ------------------------------------------------------------------ physics
    def step(self, dt: float = 1.0) -> None:
        """Advance simulated time by ``dt`` seconds."""
        s = self.state
        if s.burner_on and s.target_temp_c > 0:
            if s.temp_c < s.target_temp_c:
                s.temp_c = min(s.target_temp_c, s.temp_c + C.HEAT_RATE_C_PER_S * dt)
            elif s.temp_c > s.target_temp_c:
                s.temp_c = max(s.target_temp_c, s.temp_c - C.COOL_RATE_C_PER_S * dt)
        else:
            s.temp_c = max(C.AMBIENT_TEMP_C, s.temp_c - C.COOL_RATE_C_PER_S * dt)

        if s.water_ml > 0 and s.temp_c > C.EVAP_START_C:
            rate = C.EVAP_ML_PER_S_PER_10C * (s.temp_c - C.EVAP_START_C) / 10.0
            s.water_ml = max(0.0, s.water_ml - rate * dt)
        s.sim_time_s += dt

    # ---------------------------------------------------------------- commands
    def apply_command(self, cmd: dict[str, Any]) -> None:
        """Apply the *instant* effect of an already-validated command.

        ``wait`` has no instant effect; the Controller advances time for it.
        """
        name = cmd["command"]
        p = cmd["params"]
        s = self.state
        if name == C.CMD_SET_TEMPERATURE:
            s.target_temp_c = float(p["temperature_c"])
            s.burner_on = s.target_temp_c > 0
        elif name == C.CMD_STIR:
            s.stir_rpm = int(p["rpm"])
        elif name == C.CMD_ADD_INGREDIENT:
            s.ingredients.append(
                {"name": p["ingredient"], "quantity": p["quantity"], "unit": p["unit"]}
            )
        elif name == C.CMD_ADD_WATER:
            amount = float(p["amount_ml"])
            if s.water_ml + amount > C.WATER_CAPACITY_ML:
                raise SimulatorError(
                    f"Adding {amount:.0f} ml would exceed the cooker capacity of {C.WATER_CAPACITY_ML} ml."
                )
            total = s.water_ml + amount
            # cold water mixes with the pot contents (simple weighted average)
            s.temp_c = (s.temp_c * s.water_ml + C.AMBIENT_TEMP_C * amount) / total
            s.water_ml = total
            s.water_loaded = True
        elif name == C.CMD_WAIT:
            pass
        elif name == C.CMD_BURNER_OFF:
            self.burner_off()
        else:  # defensive: the whitelist is enforced before this point
            raise SimulatorError(f"Unsupported command {name!r}.")

    def burner_off(self) -> None:
        self.state.burner_on = False
        self.state.target_temp_c = 0.0

    # ------------------------------------------------------------------ sensing
    def water_monitoring(self) -> bool:
        """Low-water protection is active once water is loaded or the burner is on."""
        return self.state.water_loaded or self.state.burner_on

    def detect_fault(self) -> str | None:
        """Return the fault type whose condition currently holds, if any."""
        s = self.state
        if s.temp_c > C.MAX_TEMP_C:
            return C.FAULT_TEMP_SPIKE
        if self.water_monitoring() and s.water_ml < C.LOW_WATER_ML:
            return C.FAULT_LOW_WATER
        return None

    # ---------------------------------------------------------- fault injection
    def inject_temperature_spike(self, temp_c: float = C.INJECT_SPIKE_TEMP_C) -> None:
        self.state.temp_c = float(temp_c)

    def inject_low_water(self, water_ml: float = C.INJECT_LOW_WATER_ML) -> None:
        self.state.water_ml = float(water_ml)
        self.state.water_loaded = True

    # ---------------------------------------------------------------- reporting
    def snapshot(self) -> dict[str, Any]:
        d = asdict(self.state)
        d["temp_c"] = round(d["temp_c"], 1)
        d["water_ml"] = round(d["water_ml"], 1)
        d["sim_time_s"] = round(d["sim_time_s"], 1)
        return d
