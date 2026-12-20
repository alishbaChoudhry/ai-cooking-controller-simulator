"""Hard-coded safety limits and simulator constants.

These values are the single source of truth shared by validation, the controller
and the simulator (PRD section 7). They are deliberately plain module-level
constants: neither Gemini output, user edits nor environment variables can
change them at run time.

They are SIMULATION safeguards only and must never be presented as real
appliance specifications (PRD section 8.2).
"""
from __future__ import annotations

from typing import Final

# --------------------------------------------------------------------------- #
# Safety limits (PRD 8.2)
# --------------------------------------------------------------------------- #
MIN_TEMP_C: Final[int] = 0
MAX_TEMP_C: Final[int] = 250          # Set Temperature above this is rejected; a reading above it is an emergency
MIN_STIR_RPM: Final[int] = 0
MAX_STIR_RPM: Final[int] = 120
LOW_WATER_ML: Final[int] = 100        # configurable constant: water below this switches heating off
WATER_CAPACITY_ML: Final[int] = 3000  # simulator capacity
MAX_WAIT_SECONDS: Final[int] = 600    # per Wait command ("step maximum")
MAX_INGREDIENT_QUANTITY: Final[int] = 5000

# --------------------------------------------------------------------------- #
# Plan size / format limits
# --------------------------------------------------------------------------- #
MIN_SERVINGS: Final[int] = 1
MAX_SERVINGS: Final[int] = 6
MAX_COMMANDS: Final[int] = 80
MAX_STEPS: Final[int] = 40
MAX_INGREDIENTS: Final[int] = 40
MAX_NAME_LEN: Final[int] = 60
MAX_REASON_LEN: Final[int] = 120
COMMAND_ID_PATTERN: Final[str] = r"^[A-Za-z][A-Za-z0-9_-]{0,15}$"

# --------------------------------------------------------------------------- #
# Command whitelist (PRD 7): exactly six commands
# --------------------------------------------------------------------------- #
CMD_SET_TEMPERATURE: Final[str] = "set_temperature"
CMD_STIR: Final[str] = "stir"
CMD_ADD_INGREDIENT: Final[str] = "add_ingredient"
CMD_ADD_WATER: Final[str] = "add_water"
CMD_WAIT: Final[str] = "wait"
CMD_BURNER_OFF: Final[str] = "burner_off"

ALLOWED_COMMANDS: Final[tuple[str, ...]] = (
    CMD_SET_TEMPERATURE,
    CMD_STIR,
    CMD_ADD_INGREDIENT,
    CMD_ADD_WATER,
    CMD_WAIT,
    CMD_BURNER_OFF,
)

SUPPORTED_UNITS: Final[tuple[str, ...]] = (
    "g", "kg", "ml", "l", "piece", "tsp", "tbsp", "cup", "pinch",
)

# --------------------------------------------------------------------------- #
# Faults and recovery
# --------------------------------------------------------------------------- #
FAULT_TEMP_SPIKE: Final[str] = "temperature_spike"
FAULT_LOW_WATER: Final[str] = "low_water"
FAULT_TYPES: Final[tuple[str, ...]] = (FAULT_TEMP_SPIKE, FAULT_LOW_WATER)

MAX_RECOVERY_ATTEMPTS_PER_FAULT: Final[int] = 1   # single recovery attempt
RECOVERY_MAX_WAIT_S: Final[int] = 300             # cooling wait allowed during recovery
RECOVERY_MAX_SET_TEMP_C: Final[int] = 200         # a recovery may only lower the target below this

# --------------------------------------------------------------------------- #
# Simulation speed (PRD FR-09)
# --------------------------------------------------------------------------- #
SPEED_OPTIONS: Final[tuple[int, ...]] = (1, 5, 10)
DEFAULT_SPEED: Final[int] = 10
MAX_REAL_DT_S: Final[float] = 2.0        # cap catch-up after a throttled/background tab
MAX_TICKS_PER_ADVANCE: Final[int] = 600

# --------------------------------------------------------------------------- #
# Deterministic physics (not a realistic thermal model - PRD 3.2)
# --------------------------------------------------------------------------- #
AMBIENT_TEMP_C: Final[float] = 25.0
HEAT_RATE_C_PER_S: Final[float] = 2.5
COOL_RATE_C_PER_S: Final[float] = 0.8
EVAP_START_C: Final[float] = 90.0
EVAP_ML_PER_S_PER_10C: Final[float] = 0.10   # evaporation per simulated second per 10 degC above EVAP_START_C

# Fault-injection test values (PRD section 10: repeatable fault injection)
INJECT_SPIKE_TEMP_C: Final[float] = 275.0
INJECT_LOW_WATER_ML: Final[float] = 60.0

# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
DEFAULT_GEMINI_MODEL: Final[str] = "gemini-3.8-flash"
GEMINI_TIMEOUT_S: Final[float] = 30.0
PANTRY_STAPLES: Final[tuple[str, ...]] = (
    "salt", "water", "oil", "cooking oil", "black pepper", "pepper", "sugar",
)
DISCLAIMER: Final[str] = (
    "Software-only simulation. All thresholds (250 °C, 100 ml, 120 RPM, ...) are "
    "simulation values and are not real appliance specifications."
)
